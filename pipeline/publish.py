"""Publish only the existing Plugins products; acquisition and rendering are separate."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile


CHANNELS = ('internal', 'beta')
BUCKET = 'cdn-assets-dev'
TEMPLATE_PAYLOAD_FORMAT = 'template-svg-rendered-v3'


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise RuntimeError(f'Expected a JSON object: {path}')
    return value


def _digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _checked_file(root: Path, relative: str) -> Path:
    parts = relative.split('/')
    if any(not part or part.startswith('.') or part == '__MACOSX' or '\\' in part
           for part in parts):
        raise RuntimeError(f'Unsafe Plugins publication path: {relative}')
    path = root
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise RuntimeError(f'Symlink in Plugins publication: {path}')
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise RuntimeError(f'Missing or unsafe Plugins product: {path}')
    return path


def _jpeg(root: Path, relative: str) -> Path:
    path = _checked_file(root, relative)
    with path.open('rb') as stream:
        if stream.read(3) != b'\xff\xd8\xff':
            raise RuntimeError(f'Invalid Plugins JPEG: {path}')
    return path


def _native_products(repo: Path, builds: Path, installer_products: dict, *, require_test: bool = True) -> dict[str, Path]:
    from pipeline.test.assets.verify_update_assets import (
        verify_staged_products, verify_template_selection,
    )

    if require_test:
        tested = _json(_checked_file(builds, 'Intermediates/UpdateAssets/asset_verification_report.json'))
        if tested.get('ok') is not True:
            raise RuntimeError('Plugins Test has not passed; run Test before Publish')
    distribution = _json(_checked_file(builds, 'Packs/Manifest/pack_dlc_manifest.json'))
    entries = distribution.get('packs')
    if not isinstance(entries, list) or not entries:
        raise RuntimeError('No built Pack products; run Build and Stage first')
    products = {}
    identities = set()
    for entry in entries:
        identity = entry['content_id']
        if (not re.fullmatch(r'PACK-[A-Za-z0-9][A-Za-z0-9_-]*', identity)
                or identity.casefold() in identities):
            raise RuntimeError(f'Invalid or duplicate Pack identity: {identity}')
        identities.add(identity.casefold())
        relative = f'Packs/Built/{identity}/Cards/{identity}.jpg'
        source = _jpeg(builds, relative)
        refs = entry.get('payload_cards')
        if not isinstance(refs, list) or len(refs) != 1:
            raise RuntimeError(f'{identity}: expected one Pack payload Card')
        ref = Path(str(refs[0]).removeprefix('repo:'))
        if not ref.is_absolute():
            ref = builds / str(ref).removeprefix('Builds/')
        if ref != source:
            raise RuntimeError(f'{identity}: wrong Pack payload path: {ref}')
        staged = _jpeg(builds, f'Packs/Staged/{identity}.jpg')
        if _digest(source) != _digest(staged):
            raise RuntimeError(f'{identity}: staged Pack payload differs from Build')
        products[f'Packs/{identity}.jpg'] = staged
        products[f'Catalog/Packs/{identity}.jpg'] = staged

    if require_test:
        verified = verify_staged_products(builds, repo.parent)
        if not verified['ok']:
            raise RuntimeError('Plugins Stage verification failed: ' + '; '.join(verified['errors']))

    generation = _json(_checked_file(builds, 'Templates/Manifest/template_generation_report.json'))
    validation = _json(_checked_file(builds, 'Templates/Manifest/template_validation_report.json'))
    if generation.get('payload_format') != TEMPLATE_PAYLOAD_FORMAT:
        raise RuntimeError('Legacy Template payload format; run Plugins Build and Test before Publish')
    templates = generation.get('templates')
    if not isinstance(templates, list) or not templates:
        raise RuntimeError('No generated Templates; run Build first')
    if validation.get('status') != 'valid' or validation.get('missing_outputs'):
        raise RuntimeError('Generated Templates validation did not pass')
    errors = verify_template_selection(builds, templates, full_build=True)
    if errors:
        raise RuntimeError('Plugins Template verification failed: ' + '; '.join(errors))
    for entry in templates:
        name = entry['template']
        if entry.get('status') not in ('unchanged', 'generated') or Path(name).name != name:
            raise RuntimeError(f'Invalid generated Template record: {name}')
        products[f'Catalog/Templates/{name}.jpg'] = _jpeg(builds, f'Templates/Output/{name}.jpg')
        products[f'Templates/{name}.jpg'] = _jpeg(builds, f'Templates/Output/{name}.jpg')
    # Publish prepared database indexes separately from Card faces. Never publish source assets or model weights.
    from pipeline.payloads import source_path
    for relative in installer_products['databases'].values():
        products[relative] = source_path(builds, relative)
    for row in installer_products['installers']:
        relative = row['pack_card_image']
        if relative in products:
            raise RuntimeError(f'Duplicate Catalog product: {relative}')
        face = _jpeg(builds, f'Templates/Output/{row["template_id"]}.jpg')
        staged_face = _jpeg(builds, f'Intermediates/Packs/PackMasters/{row["content_id"]}.jpg')
        if _digest(face) != _digest(staged_face):
            raise RuntimeError(f'Stale staged Catalog face: {staged_face}')
        products[relative] = staged_face
    # Unavailable authored content Packs still have their own listing face.
    for row in distribution.get('unavailable_packs', []):
        relative = f'Catalog/Packs/{row["content_id"]}.jpg'
        if relative in products:
            raise RuntimeError(f'Duplicate unavailable Catalog product: {relative}')
        face = _jpeg(builds, f'Templates/Output/{row["template_id"]}.jpg')
        staged_face = _jpeg(builds, f'Intermediates/Packs/PackMasters/{row["content_id"]}.jpg')
        if _digest(face) != _digest(staged_face):
            raise RuntimeError(f'Stale staged Catalog face: {staged_face}')
        products[relative] = staged_face
    return products


def _native_catalog(builds: Path, installer_products: dict) -> dict:
    """Carry the existing consumer catalog metadata, without machine-local paths."""
    distribution = _json(builds / 'Packs/Manifest/pack_dlc_manifest.json')
    generation = _json(builds / 'Templates/Manifest/template_generation_report.json')
    # Source/output paths in the renderer report are absolute on the producer.
    # Carry the verified paths relative to Builds and reconstruct the same
    # report's local path fields only on the receiving machine.
    templates = [{'template': entry['template'],
                  'source': Path(entry['source']).resolve().relative_to(builds.resolve()).as_posix(),
                  'output': Path(entry['output']).resolve().relative_to(builds.resolve()).as_posix()}
                 for entry in generation['templates']]
    canonical = _json(builds / 'Intermediates/Packs/manifest.json')
    # Current Pack identity and presentation metadata, without producer paths.
    fields = ('content_id', 'pack_name', 'pack_title', 'Title', 'Description',
              'description', 'pack_kind', 'pack_section', 'pack_type', 'pack_group',
              'Type', 'Number', 'Publish Date', 'built_in', 'included', 'template_id',
              'pack_card_template', 'schema', 'payload_policy', 'download_size',
              'download_size_bytes', 'pack_size_bytes', 'size_bytes', 'category', 'tags',
              'contents', 'bound_dlcs', 'installer', 'card_references')
    def portable(value):
        if isinstance(value, dict):
            return {key: portable(item) for key, item in value.items()
                    if not key.endswith('_absolute_debug')}
        if isinstance(value, list):
            return [portable(item) for item in value]
        if isinstance(value, str) and (Path(value).is_absolute() or re.match(r'^[A-Za-z]:[\\/]', value)):
            return ''
        return value
    collection = []
    for entry in canonical['packs']:
        identity = entry['content_id']
        item = {key: portable(entry[key]) for key in fields if key in entry}
        item.update(artifact_name=identity, pack_card_image=f'Catalog/Packs/{identity}.jpg')
        collection.append(item)
    for row in distribution.get('unavailable_packs', []):
        identity = row['content_id']
        title = identity.removeprefix('PACK-').replace('-', ' ')
        collection.append({'content_id': identity, 'artifact_name': identity,
                           'pack_title': title, 'pack_name': title, 'template_id': row['template_id'],
                           'pack_section': 'Packs', 'availability': 'coming_soon',
                           'payload_kind': 'content', 'payload_files': [], 'payload_cards': [],
                           'pack_card_image': f'Catalog/Packs/{identity}.jpg',
                           'unavailable_reason': row['reason']})
    # The tested inventory describes local outputs. Publish only declarative
    # installer IDs, not producer paths, hashes or third-party payload bytes.
    installers = []
    for row in installer_products['installers']:
        item = dict(row)
        kind = item.get('payload_kind')
        if kind == 'database':
            item.update(acquisition='prepared', installer={'kind': kind, 'id': item['template_id'].removeprefix('INSTALL-DB-').casefold()})
        elif kind == 'model':
            product = (item['model_id'] if kind == 'model' else
                       item['template_id'].removeprefix('INSTALL-DB-').casefold())
            item.update(payload_files=[], acquisition='direct',
                        installer={'kind': kind, 'id': product})
            item['install_size_bytes'] = item.pop('download_size_bytes')
        installers.append(item)
    collection.extend(installers)
    # Model management is owned by Forge AI Control, independent of artwork.
    # Pleias stays with Cinter and is not a lazy Forge product.
    from pipeline.build.models.model_pipeline import entries
    forge_models = {item['ID']: {
        'name': item['Name'], 'installer': {'kind': 'model', 'id': item['ID']},
        'acquisition': 'direct', 'owner': 'forge-ai-control',
        'install_size_bytes': sum(record['bytes'] for record in installer_products['files']
                                  if record['path'] in installer_products['models'][item['ID']]),
    } for item in entries() if not item['Precision'] and item['ID'] in installer_products['models']}
    for row in installers:
        if row.get('payload_kind') == 'model':
            row['owner'] = 'cinter' if row['model_id'].startswith('pleias-') else 'forge-ai-control'
            if row['model_id'] == 'pleias-rag-1b-q4_k_m':
                row['acquisition'] = 'built_in'
                row['built_in'] = True
                row.pop('installer', None)
    builtin_model = None
    if any(entry['template'] == 'CONV-CINTER' for entry in templates):
        builtin_report = _json(builds / 'Templates/Manifest/cinter_model_payload_report.json')
        if builtin_report.get('ok') is not True:
            raise RuntimeError('Built-in Cinter model payload has not been verified')
        builtin_model = {'id': 'pleias-rag-1b-q4_k_m', 'card': 'Templates/CONV-CINTER.jpg',
                         'asset': builtin_report['asset'], 'bytes': builtin_report['embedded_bytes'],
                         'sha256': builtin_report['embedded_sha256']}
    return {'distribution': distribution, 'templates': templates, 'collection': collection,
            'builtin_model': builtin_model,
            'template_payload_format': generation['payload_format'],
            'third_party_delivery': 'prepared-indexes',
            'installers': installers, 'models': {}, 'databases': installer_products['databases'],
            'forge_models': forge_models,
            'models_without_artwork': installer_products['models_without_artwork']}


def _browser_products(repo: Path, builds: Path) -> dict[str, Path]:
    from lifecycle import _authored, SCHEMA

    root = builds / 'Intermediates/Plugins/FAQ/Approved'
    catalog_path = _checked_file(builds, 'Intermediates/Plugins/FAQ/Approved/catalog.json')
    catalog = _json(catalog_path)
    entries = catalog.get('packs')
    if catalog.get('schema') != SCHEMA or not isinstance(entries, list):
        raise RuntimeError(f'Invalid staged Browser catalog: {catalog_path}')
    approved = {entry['id']: entry for entry in _authored(repo) if entry['approved']}
    products = {'catalog.json': catalog_path}
    seen = set()
    for entry in entries:
        identity = entry.get('id')
        if identity not in approved or identity in seen:
            raise RuntimeError(f'Unapproved or repeated Browser Pack: {identity}')
        seen.add(identity)
        source = approved[identity]
        faq, metadata = f'{identity}/RAG/faq.json', f'{identity}/pack.json'
        faq_path = _checked_file(root, faq)
        meta_path = _checked_file(root, metadata)
        expected_meta = {'schema': SCHEMA, 'id': identity, 'pack_id': source['pack_id'],
                         'title': source['title'], 'visibility': 'public',
                         'review_status': 'approved', 'faq_sha256': source['source_sha256']}
        if (entry.get('faq') != faq or entry.get('metadata') != metadata
                or entry.get('pack_id') != source['pack_id'] or entry.get('title') != source['title']
                or _digest(faq_path) != source['source_sha256']
                or entry.get('faq_sha256') != source['source_sha256']
                or entry.get('metadata_sha256') != _digest(meta_path)
                or _json(meta_path) != expected_meta):
            raise RuntimeError(f'Browser Pack differs from approved source: {identity}')
        products.update({faq: faq_path, metadata: meta_path})
    if seen != set(approved):
        raise RuntimeError('Browser Stage does not contain exactly the approved Packs')
    actual = set()
    for path in root.rglob('*'):
        relative = path.relative_to(root)
        if any(part.startswith('.') or part == '__MACOSX' for part in relative.parts):
            continue
        if path.is_symlink():
            raise RuntimeError(f'Symlink in Browser Stage: {path}')
        if path.is_file():
            actual.add(relative.as_posix())
    if actual != set(products):
        raise RuntimeError('Unexpected files in Browser Stage: ' + str(sorted(actual - set(products))))
    return products


def _transport(repo: Path):
    server = repo.parent / 'CinterForgeServer'
    if not (server / 'cf/build_cinterforge/publishing/cloudflare_r2_sync.py').is_file():
        raise RuntimeError(f'Server-owned R2 transport missing: {server}')
    sys.path.insert(0, str(server))
    try:
        from cf.build_cinterforge.publishing import cloudflare_r2_sync
        return cloudflare_r2_sync
    finally:
        sys.path.remove(str(server))


def _config(r2):
    config = Path(os.environ.get('CINTERFORGE_CLOUDFLARE_CONFIG') or
                  os.environ.get('CINTER_CLOUDFLARE_CONFIG') or
                  str(Path.home() / 'cfdev/config.json')).expanduser()
    return r2._load_config(config, 'auto', required_bucket=BUCKET)


def local_catalog(repo: Path, builds: Path, destination: Path) -> dict:
    """Describe existing Build/Stage products for local development only.

    Reuse the publication record format, but never write the release manifest,
    installed user Catalog, acceptance receipt or Cloudflare objects here.
    Object keys are prospective beta keys, not proof of remote availability.
    """
    from pipeline.payloads import MANIFEST, write_json
    installer_products = _json(_checked_file(builds, MANIFEST))
    products = _native_products(repo, builds, installer_products, require_test=False)
    catalog = _native_catalog(builds, installer_products)
    approved = _browser_products(repo, builds)
    catalog['browser'] = _json(approved['catalog.json'])['packs']
    records = []
    for relative, source in sorted(products.items()):
        digest = _digest(source)
        records.append({'path': relative, 'bytes': source.stat().st_size,
                        'sha256': digest,
                        'key': f'CinterForgePlugins/Distribution/beta/Native/Objects/{digest}/{relative}'})
    manifest = {'schema': 'cinterforge.plugins.distribution.v2', 'channel': 'beta',
                'family': 'Native', 'files': records, 'catalog': catalog,
                'local_development': True}
    _distribution_records(manifest, 'beta', 'Native')
    write_json(destination, manifest)
    print(f'[Plugins Stage] local development catalog: {destination}', flush=True)
    return manifest


def publish(repo: Path, builds: Path, *, channel: str, scope: str) -> dict:
    """Validate all local inputs first; upload verified immutable bytes, then manifests."""
    if channel not in CHANNELS or scope not in ('all', 'browser'):
        raise ValueError('Plugins publication requires internal/beta and all/browser scope')
    if os.environ.get('CINTERFORGE_SETUP_DISABLE_UPLOADS') == '1':
        raise RuntimeError('Publishing disabled on Setup/test machine')
    if scope != 'all':
        raise ValueError('Browser FAQ review is not a separate Pack publication')
    from pipeline.payloads import tested
    installer_products = tested(repo, builds)
    products = {'Native': _native_products(repo, builds, installer_products)}
    # Fail closed before any network access if a producer adds an unexpected
    # raw product or tries to distribute an installer as a sealed Pack.
    for relative in products['Native']:
        if not (re.fullmatch(r'(?:Catalog/)?(?:Packs|Templates)/[^/]+\.jpg', relative)
                or relative in installer_products['databases'].values()):
            raise RuntimeError(f'Forbidden third-party publication product: {relative}')
        if relative.startswith('Packs/PACK-INSTALL-'):
            raise RuntimeError(f'Installer must not contain a Pack payload: {relative}')
    native_catalog = _native_catalog(builds, installer_products)
    # Retain review approval as metadata, not a second distributed payload.
    approved = _browser_products(repo, builds)
    native_catalog['browser'] = _json(approved['catalog.json'])['packs']
    # Keep native payloads in the private development bucket. A browser
    # approval does not authorize its corresponding full native RAG payload.
    r2 = _transport(repo)
    cfg = _config(r2)
    prefix = f'CinterForgePlugins/Distribution/{channel}'
    manifests = {}
    previous_manifests = {}
    uploaded = 0
    scratch_root = builds / 'Intermediates/Plugins/Publish'
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='verify-', dir=scratch_root) as temporary:
        scratch = Path(temporary)
        for family, files in products.items():
            records = []
            remote = r2._list_remote(cfg, f'{prefix}/{family}')
            previous_body = None
            if 'manifest.json' in remote:
                _, _, previous_body = r2._request(cfg, 'GET', key=f'{prefix}/{family}/manifest.json')
            previous_manifests[family] = previous_body
            previous = json.loads(previous_body) if previous_body is not None else {}
            previous_records = {entry['path']: entry for entry in previous.get('files', [])}
            for relative, source in sorted(files.items()):
                digest, size = _digest(source), source.stat().st_size
                suffix = f'{digest}/{relative}'
                key = f'{prefix}/{family}/Objects/{suffix}'
                record = {'path': relative, 'key': key, 'bytes': size, 'sha256': digest}
                exists = remote.get(f'Objects/{suffix}', {}).get('size') == size
                # An unchanged object in the previously verified manifest is
                # immutable by its SHA-256 key. Reuse it without transferring it.
                if not (exists and previous_records.get(relative) == record):
                    if not exists:
                        r2._put_file(cfg, key, source)
                        uploaded += 1
                    checked = scratch / 'verified-object'
                    r2._get_file(cfg, key, checked, expected_size=size)
                    if _digest(checked) != digest:
                        raise RuntimeError(f'Plugins remote SHA-256 mismatch: {key}')
                    checked.unlink()
                records.append(record)
            manifests[family] = {'schema': 'cinterforge.plugins.distribution.v2',
                                 'channel': channel, 'family': family, 'files': records}
            if family == 'Native':
                manifests[family]['catalog'] = native_catalog
            _distribution_records(manifests[family], channel, family)
        # Advance pointers only after all selected objects have been verified.
        for family, manifest in manifests.items():
            path = scratch / f'{family}.json'
            path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            key = f'{prefix}/{family}/manifest.json'
            if previous_manifests[family] != path.read_bytes():
                r2._put_file(cfg, key, path)
                _, _, body = r2._request(cfg, 'GET', key=key)
                if body != path.read_bytes():
                    raise RuntimeError(f'Plugins remote manifest mismatch: {key}')
                print(f'[Plugins publish] verified {BUCKET}/{key}', flush=True)
            else:
                print(f'[Plugins publish] unchanged {BUCKET}/{key}', flush=True)
    _record_catalog(repo, builds, manifests['Native'], products['Native'])
    return {'channel': channel, 'bucket': BUCKET, 'uploaded_objects': uploaded,
            'products': {family: len(files) for family, files in products.items()}}


# Downloaded products go to the existing producer/Stage destinations, not an
# alternate distribution tree or the installed user's Collection.
def _stage_relative(family: str, relative: str) -> str:
    if not isinstance(relative, str) or any(
        not part or part.startswith('.') or part in {'__MACOSX', 'Thumbs.db'} or '\\' in part
        or ':' in part for part in relative.split('/')
    ):
        raise RuntimeError(f'Unsafe Plugins distribution path: {relative}')
    if family == 'Native':
        if relative.startswith(('Databases/', 'Models/')):
            from pipeline.payloads import source_path
            return source_path(Path('.'), relative).as_posix()
        if re.fullmatch(r'Packs/PACK-[A-Za-z0-9][A-Za-z0-9_-]*\.jpg', relative):
            return f'Packs/Staged/{Path(relative).name}'
        if re.fullmatch(r'Catalog/Packs/PACK-[A-Za-z0-9][A-Za-z0-9_-]*\.jpg', relative):
            return f'Intermediates/Packs/PackMasters/{Path(relative).name}'
        if re.fullmatch(r'Catalog/Templates/[^/]+\.jpg', relative):
            return f'Templates/Installers/{Path(relative).name}'
        if re.fullmatch(r'Templates/[^/]+\.jpg', relative):
            return f'Templates/Output/{Path(relative).name}'
    raise RuntimeError(f'Unexpected Plugins {family} product: {relative}')


def _stage_target(builds: Path, relative: str) -> Path:
    target = builds
    for part in relative.split('/'):
        target = target / part
        if target.is_symlink():
            raise RuntimeError(f'Symlink in Plugins Stage destination: {target}')
    if target.exists() and not target.is_file():
        raise RuntimeError(f'Invalid Plugins Stage destination: {target}')
    return target


def _distribution_records(manifest: dict, channel: str, family: str) -> list[dict]:
    if (not isinstance(manifest, dict) or manifest.get('schema') != 'cinterforge.plugins.distribution.v2'
            or manifest.get('channel') != channel or manifest.get('family') != family
            or not isinstance(manifest.get('files'), list) or not manifest['files']):
        raise RuntimeError(f'Invalid Plugins {channel}/{family} distribution manifest')
    seen = set()
    for record in manifest['files']:
        if not isinstance(record, dict):
            raise RuntimeError(f'Invalid Plugins {family} distribution record')
        relative = record.get('path')
        destination = _stage_relative(family, relative)
        digest, size = record.get('sha256'), record.get('bytes')
        if (not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest)
                or type(size) is not int or size <= 0 or destination.casefold() in seen
                or record.get('key') != f'CinterForgePlugins/Distribution/{channel}/{family}/Objects/{digest}/{relative}'):
            raise RuntimeError(f'Invalid or duplicate Plugins distribution record: {relative}')
        seen.add(destination.casefold())
    paths = {record['path'] for record in manifest['files']}
    if family == 'Native':
        packs = {Path(path).name for path in paths if path.startswith('Packs/')}
        faces = {Path(path).name for path in paths if path.startswith('Catalog/Packs/')}
        templates = {Path(path).name for path in paths if path.startswith('Templates/')}
        template_faces = {Path(path).name for path in paths if path.startswith('Catalog/Templates/')}
        if not packs or not packs.issubset(faces) or not templates or templates != template_faces:
            raise RuntimeError('Incomplete Native Plugins manifest')
        collection = manifest.get('catalog', {}).get('collection', [])
        if ('catalog' in manifest and {Path(row['pack_card_image']).name for row in collection} != faces):
            raise RuntimeError('Native Plugins listing faces differ from Collection catalog')
        # The shared runtime validator enforces the independent payload and
        # catalog-only product contract on both producer and consumer.
        server = Path(__file__).resolve().parents[2] / 'CinterForgeServer'
        if str(server) not in sys.path:
            sys.path.insert(0, str(server))
        from cf.io.CinterPluginCatalog import distribution_records
        distribution_records(manifest)
    return manifest['files']


def _catalog_reports(builds: Path, manifest: dict, records: list[dict]) -> dict[str, bytes]:
    """Validate portable catalog records against the exact published file set."""
    catalog = manifest.get('catalog')
    if not isinstance(catalog, dict):
        raise RuntimeError('Native Plugins manifest is missing the Stage catalog; republish Plugins')
    if catalog.get('template_payload_format') != TEMPLATE_PAYLOAD_FORMAT:
        raise RuntimeError('Legacy Template payload distribution; republish Plugins before Setup')
    distribution = catalog.get('distribution')
    templates = catalog.get('templates')
    if (not isinstance(distribution, dict) or distribution.get('schema') != 'cinterforge.pack_dlc_manifest.v1'
            or not isinstance(distribution.get('packs'), list) or not isinstance(templates, list)):
        raise RuntimeError('Invalid Native Plugins Stage catalog')
    paths = {record['path'] for record in records}
    pack_names = {Path(path).stem for path in paths if path.startswith('Packs/')}
    pack_entries = distribution['packs']
    if (len(pack_entries) != len(pack_names) or
            {entry['content_id'] for entry in pack_entries} != pack_names):
        raise RuntimeError('Native Stage catalog does not match published Packs')
    # Distribution Setup installs Stage, not the builder's Packs/Built tree.
    # Bind the received catalog to the actual local final Pack payloads.
    staged_distribution = dict(distribution)
    staged_distribution['packs'] = [dict(entry, payload_cards=[
        f'Builds/Packs/Staged/{entry["content_id"]}.jpg'
    ]) for entry in pack_entries]
    names = {Path(path).stem for path in paths if path.startswith('Catalog/Templates/')}
    if len(templates) != len(names) or {entry['template'] for entry in templates} != names:
        raise RuntimeError('Native Stage catalog does not match published Templates')
    generation = []
    for entry in templates:
        name, source = entry['template'], entry['source']
        output = f'Templates/Output/{name}.jpg'
        if (entry['output'] != output or not isinstance(source, str)
                or not source.startswith('Templates/SVG/') or Path(source).stem != name
                or Path(source).suffix != '.svg' or any(
                    not part or part.startswith('.') or part == '__MACOSX' or '\\' in part or ':' in part
                    for part in source.split('/'))):
            raise RuntimeError(f'Invalid portable Template catalog path: {entry}')
        generation.append({'template': name, 'source': str(builds / source),
                           'output': str(builds / output), 'installer': str(builds / 'Templates/Installers' / (name + '.jpg')), 'status': 'unchanged'})
    reports = {
        'Packs/Manifest/pack_dlc_manifest.json': staged_distribution,
        'Templates/Manifest/template_generation_report.json': {
            'schema': 1, 'phase': 'setup', 'payload_format': TEMPLATE_PAYLOAD_FORMAT, 'source_root': str(builds / 'Templates/SVG'),
            'output_root': str(builds / 'Templates/Output'), 'templates': generation,
        },
    }
    return {relative: (json.dumps(value, indent=2, sort_keys=True) + '\n').encode('utf-8')
            for relative, value in reports.items()}


def _release_card_records(records: list[dict]) -> list[dict]:
    """Only the physical published Cards consumed by native application staging."""
    by_path = {row['path']: row for row in records}
    selected = []
    for row in records:
        relative = row['path']
        if relative.startswith('Catalog/') and relative.removeprefix('Catalog/') in by_path:
            full = by_path[relative.removeprefix('Catalog/')]
            if any(row[key] != full[key] for key in ('bytes', 'sha256')):
                raise RuntimeError(f'Catalog differs from full published Card: {relative}')
            # Terminal consumes the full Card, not a separate listing copy.
        elif relative.startswith(('Packs/', 'Templates/', 'Catalog/Packs/')):
            selected.append(row)
    return selected


def _release_reports_current(builds: Path, reports: dict[str, bytes]) -> bool:
    """Producer and receiver reports may use different valid payload paths."""
    try:
        for relative, data in reports.items():
            actual, expected = _json(builds / relative), json.loads(data)
            if relative.startswith('Templates/'):
                def identity(report):
                    return (report['payload_format'], sorted(
                        (row['template'], str(Path(row['output']).resolve()),
                         row['status'] in ('generated', 'unchanged'))
                        for row in report['templates']))
            else:
                def identity(report):
                    return report['schema'], sorted(row['content_id'] for row in report['packs'])
            if identity(actual) != identity(expected):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return False


def prepare_release_catalog(repo: Path, builds: Path) -> None:
    """Prepare the existing published dependency before native Build, never republish it.

    Reuse the last selected published channel (beta on a fresh checkout). When
    producer outputs and receipt diverge, reconcile only the Cards and reports
    needed by Terminal via the existing distribution receiver. No provider
    databases, model acquisition, local-development promotion or user install.
    """
    path = _stage_target(builds, 'Packs/Manifest/plugins_distribution.json')
    channel = 'beta'
    records = None
    try:
        manifest = _json(path)
        if manifest.get('channel') in CHANNELS:
            channel = manifest['channel']
        if manifest.get('local_development'):
            raise RuntimeError('Local development catalog is not a publication')
        records = _distribution_records(manifest, channel, 'Native')
        reports = _catalog_reports(builds, manifest, records)
        selected = _release_card_records(records)
    except (FileNotFoundError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f'[Plugins Setup] published Catalog needs preparation: {exc}', flush=True)
        records = None
    if records is not None:
        for row in selected:
            target = _stage_target(builds, _stage_relative('Native', row['path']))
            if not target.is_file() or target.stat().st_size != row['bytes'] or _digest(target) != row['sha256']:
                print(f'[Plugins Setup] refreshing published Card: {row["path"]}', flush=True)
                break
        else:
            if _release_reports_current(builds, reports):
                print(f'[Plugins Setup] CURRENT published {channel} Catalog', flush=True)
                return
            print('[Plugins Setup] refreshing published Catalog reports', flush=True)
    result = install(repo, builds, channel=channel, scope='all', catalog_only=True)
    print(f'[Plugins Setup] prepared published {channel} Catalog: {result["downloaded_objects"]} downloaded, {result["restored_objects"]} restored Cards', flush=True)


def install(repo: Path, builds: Path, *, channel: str, scope: str, catalog_only: bool = False) -> dict:
    """Fetch only changed published files, verify before staging, no producer execution."""
    if channel not in CHANNELS or scope not in ('all', 'browser'):
        raise ValueError('Plugins Setup requires internal/beta and all/browser scope')
    r2 = _transport(repo)
    cfg = _config(r2)
    if scope != 'all':
        raise ValueError('Browser FAQ review is not a separate Pack distribution')
    families = ('Native',)
    scratch_root = builds / 'Intermediates/Plugins/Setup'
    scratch_root.mkdir(parents=True, exist_ok=True)
    plans = {}
    downloads = restored = 0
    # Verify every selected manifest and all changed objects before replacing
    # any final staged file. A missing object or bad digest is a fatal error.
    with tempfile.TemporaryDirectory(prefix='download-', dir=scratch_root) as temporary:
        scratch = Path(temporary)
        for family in families:
            key = f'CinterForgePlugins/Distribution/{channel}/{family}/manifest.json'
            _, _, body = r2._request(cfg, 'GET', key=key)
            manifest = json.loads(body)
            records = _distribution_records(manifest, channel, family)
            if any(record['path'].startswith('Models/') for record in records):
                raise RuntimeError('Legacy model payload distribution; republish without model weights')
            if manifest.get('local_development'):
                raise RuntimeError('Local development catalog is not a publication')
            reports = _catalog_reports(builds, manifest, records) if family == 'Native' else {}
            changes = []
            for record in (_release_card_records(records) if catalog_only else records):
                relative = _stage_relative(family, record['path'])
                target = _stage_target(builds, relative)
                if (target.is_file() and target.stat().st_size == record['bytes']
                        and _digest(target) == record['sha256']):
                    continue
                candidate = scratch / relative
                candidate.parent.mkdir(parents=True, exist_ok=True)
                mirror = None
                if catalog_only and record['path'].startswith(('Packs/', 'Templates/')):
                    alias = _stage_target(builds, _stage_relative(family, 'Catalog/' + record['path']))
                    if (alias.is_file() and alias.stat().st_size == record['bytes']
                            and _digest(alias) == record['sha256']):
                        mirror = alias
                if mirror is not None:
                    shutil.copyfile(mirror, candidate)
                    restored += 1
                else:
                    r2._get_file(cfg, record['key'], candidate, expected_size=record['bytes'])
                    downloads += 1
                if candidate.stat().st_size != record['bytes'] or _digest(candidate) != record['sha256']:
                    raise RuntimeError(f'Plugins Setup checksum mismatch: {record["key"]}')
                if target.suffix == '.jpg':
                    _jpeg(scratch, relative)
                changes.append((candidate, target))
            for relative, data in reports.items():
                target = _stage_target(builds, relative)
                if ((catalog_only and _release_reports_current(builds, {relative: data})) or
                        (target.is_file() and target.read_bytes() == data)):
                    continue
                candidate = scratch / relative
                candidate.parent.mkdir(parents=True, exist_ok=True)
                candidate.write_bytes(data)
                changes.append((candidate, target))
            plans[family] = (records, changes)
        # Reconcile only generated Stage outputs owned by these manifests.
        removals = {}
        for family, (records, changes) in plans.items():
            if catalog_only:
                # This consumer owns only dependency preparation, not the full
                # developer distribution or obsolete producer outputs.
                removals[family] = []
                continue
            receipt_path = scratch_root / f'{family}-manifest.json'
            expected = {_stage_relative(family, record['path']) for record in records}
            previous = set()
            if receipt_path.is_file() and _json(receipt_path).get('schema') == 'cinterforge.plugins.distribution.v2':
                old = _json(receipt_path)
                previous = {_stage_relative(family, record['path'])
                            for record in _distribution_records(old, old.get('channel'), family)
                            if not record['path'].startswith(('Databases/', 'Models/'))}
            if family == 'Native':
                previous.update(path.relative_to(builds).as_posix()
                                for path in (builds / 'Packs/Staged').glob('PACK-*.jpg')
                                if not path.name.startswith('._'))
                for folder in ('Templates/Output', 'Templates/Installers'):
                    previous.update(path.relative_to(builds).as_posix()
                                    for path in (builds / folder).glob('*.jpg')
                                    if not path.name.startswith('.'))
            removals[family] = [_stage_target(builds, relative) for relative in sorted(previous - expected)]
        for family, (records, changes) in plans.items():
            for candidate, target in changes:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(candidate, target)
            for target in removals[family]:
                target.unlink(missing_ok=True)
            if catalog_only:
                continue
            receipt = manifest
            receipt_path = scratch_root / f'{family}-manifest.json'
            receipt_bytes = (json.dumps(receipt, indent=2, sort_keys=True) + '\n').encode('utf-8')
            if not receipt_path.is_file() or receipt_path.read_bytes() != receipt_bytes:
                receipt_path.write_bytes(receipt_bytes)
    if catalog_only:
        from pipeline.payloads import write_json
        write_json(builds / 'Packs/Manifest/plugins_distribution.json', manifest)
    else:
        _record_catalog(repo, builds, manifest, {record['path']: _stage_target(builds, _stage_relative('Native', record['path'])) for record in records})
    return {'channel': channel, 'downloaded_objects': downloads,
            **({'restored_objects': restored} if catalog_only else {}),
            'products': {family: len(records) for family, (records, _) in plans.items()}}


def _record_catalog(repo: Path, builds: Path, manifest: dict, products: dict) -> None:
    """Mirror only installer Cards into native Catalog; never install selections."""
    sys.path.insert(0, str(repo.parent / 'CinterForgeServer'))
    try:
        from cf.io.CinterIO import application_root
        from cf.io.CinterPluginCatalog import sync_catalog, write_manifest
        def fetch(record, target):
            shutil.copyfile(products[record['path']], target)
        sync_catalog(application_root(create=True), manifest, fetch)
        write_manifest(builds / 'Packs/Manifest/plugins_distribution.json', manifest)
    finally:
        sys.path.pop(0)
