"""Stage and verify independent database/model payloads and installer listings.

The existing Pack Card archive remains the content-Pack format. Large provider
files are independently content-addressed by the same private distribution;
commercial installers are only Catalog metadata and an authored Card face.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from pipeline.build.models import model_pipeline

SCHEMA = 'cinterforge.plugins.installer-products.v1'
MANIFEST = 'Packs/Manifest/installer_products.json'
TEST = 'Packs/Manifest/installer_products.test.json'
# Only individual workspace installer Cards belong to this inventory. Persona
# Packs and the Studio Collection are commerce products, not WebApp installers.
FEATURES = {
    'CinterForgeCode', 'CinterForgePublisher', 'CinterForgeVoxel',
    'CinterForgeMedia', 'CinterForgeVault', 'CinterForgeIdentifire',
}


def digest(path: Path) -> str:
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def normalized(value: str) -> str:
    return re.sub(r'[^a-z0-9]', '', value.casefold())


def converter_sources(repo: Path) -> dict:
    """Read the Converter-owned provider output mapping, not a second list."""
    path = repo.parent / 'CinterForgeConverter/build.py'
    spec = importlib.util.spec_from_file_location('cinterforge_converter_build', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SEARCH_SOURCES


def source_path(builds: Path, relative: str) -> Path:
    """Map a portable raw distribution member to the one developer product."""
    parts = relative.split('/')
    if any(not part or part.startswith('.') or part == '__MACOSX' or '\\' in part or ':' in part for part in parts):
        raise RuntimeError(f'Unsafe independent payload path: {relative}')
    if len(parts) == 3 and parts[0] == 'Databases' and parts[2].endswith('.db'):
        return builds.joinpath(*parts)
    if len(parts) >= 3 and parts[0] == 'Models' and re.fullmatch(r'[a-z0-9_-]+', parts[1]):
        model = parts[1]
        folder = builds / 'Packs/Built/Catalog'
        if model.startswith('pleias-rag-1b-'):
            folder = folder / 'pleias-rag-1b' / model.removeprefix('pleias-rag-1b-')
        else:
            folder = folder / model
        return folder.joinpath(*parts[2:])
    raise RuntimeError(f'Unexpected independent payload path: {relative}')


def _file_record(builds: Path, relative: str, source: Path) -> dict:
    if (source_path(builds, relative) != source or not source.is_file() or source.is_symlink()
            or not source.resolve().is_relative_to(builds.resolve()) or source.stat().st_size <= 0):
        raise RuntimeError(f'Missing or unsafe independent payload: {source}')
    return {'path': relative, 'bytes': source.stat().st_size, 'sha256': digest(source)}



def template_payload_reference(repo: Path, builds: Path, template: str, *, cache=None) -> dict | None:
    """Describe only the model/database bytes that are acquired outside a Card.

    Reuse the existing provider inventory and acquisition receipts. No download,
    second Card format, machine-local paths, or new distribution product.
    """
    if template.startswith('INSTALL-Mod-'):
        models = model_pipeline.entries()
        suffix = normalized(template.removeprefix('INSTALL-Mod-'))
        matches = [item for item in models if normalized(item['ID']) in suffix]
        if len(matches) != 1:
            raise RuntimeError(f'Expected one model for {template}, found {len(matches)}')
        item = matches[0]
        identity = item['ID']
        key = ('model', identity)
        if cache is not None and key in cache:
            return cache[key]
        files = model_pipeline.catalog_model_files(builds, item)
        receipt = json.loads(files['cinterforge-model.json'].read_text(encoding='utf-8'))
        records = [_file_record(builds, f'Models/{identity}/{name}', path)
                   for name, path in sorted(files.items()) if name != 'cinterforge-model.json']
        if item['Download Mode'] == 'repository':
            repository = item['HuggingFace Repo']
            if item['Precision']:
                repo_id, separator, revision = str(receipt.get('source', '')).rpartition('@')
                if not separator:
                    raise RuntimeError(f'Missing acquired repository revision for {identity}')
            else:
                repo_id, revision = receipt.get('repo_id'), receipt.get('sha')
            if repo_id != repository or not re.fullmatch(r'[0-9a-fA-F]{40}', str(revision)):
                raise RuntimeError(f'Model acquisition receipt lacks the exact upstream revision: {identity}')
            source = {'kind': 'huggingface', 'repository': repository, 'revision': revision}
        else:
            url = item['Original Download URL']
            if receipt.get('source') != url:
                raise RuntimeError(f'Model acquisition source mismatch: {identity}')
            source = {'kind': 'https', 'url': url}
        built_in = item['BuiltIn Owner'] == 'Cinter'
        reference = {'payload_kind': 'model', 'id': identity,
                     'acquisition': 'built_in' if built_in else 'direct',
                     'owner': 'cinter' if item['Precision'] else 'forge-ai-control',
                     'source': source, 'files': records, 'license': item['License'],
                     'precision': item['Precision'],
                     'install_root': f'Models/{"BuiltIn" if built_in else "Downloaded"}/{identity}'}
        if not built_in:
            reference['installer'] = {'kind': 'model', 'id': identity}
    elif template.startswith('INSTALL-DB-'):
        identity = normalized(template.removeprefix('INSTALL-DB-'))
        providers = converter_sources(repo)
        if identity not in providers:
            raise RuntimeError(f'Unknown database installer: {template}')
        key = ('database', identity)
        if cache is not None and key in cache:
            return cache[key]
        relative = 'Databases/' + providers[identity]
        record = _file_record(builds, relative, builds / relative)
        reference = {'payload_kind': 'database', 'id': identity,
                     'acquisition': 'prepared', 'installer': {'kind': 'database', 'id': identity},
                     'source': {'kind': 'plugins-distribution', 'family': 'Native',
                                'object': f'Objects/{record["sha256"]}/{relative}'},
                     'files': [record]}
    else:
        return None
    if cache is not None:
        cache[key] = reference
    return reference


def template_reference_member(template: str, reference: dict) -> str:
    """The replacement descriptor occupies the former payload's logical location."""
    if reference['payload_kind'] == 'database':
        return reference['files'][0]['path'] + '.reference.json'
    return f'Models/{reference["id"]}.reference.json'


def _listing(template: str, title: str, section: str, kind: str, **fields) -> dict:
    identity = 'PACK-' + template
    return {'content_id': identity, 'artifact_name': identity, 'template_id': template,
            'pack_name': title, 'pack_title': title, 'Title': title, 'pack_section': section,
            'pack_kind': section, 'pack_type': section, 'Type': section,
            'pack_card_image': f'Catalog/Packs/{identity}.jpg', 'payload_cards': [],
            'payload_kind': kind, 'contents': [], **fields}


def inventory(repo: Path, builds: Path) -> dict:
    root = builds / 'Templates/SVG'
    if not root.is_dir():
        raise RuntimeError(f'Missing staged SVG source: {root}')
    faces = {p.stem: p for p in root.rglob('*.svg') if not any(
        part.startswith('.') or part == '__MACOSX' for part in p.relative_to(root).parts)}
    records = {}
    listings = []
    models = model_pipeline.entries()
    model_rows = {}
    for item in models:
        files = model_pipeline.catalog_model_files(builds, item)
        paths = []
        for name, source in files.items():
            relative = f'Models/{item["ID"]}/{name}'
            records[relative] = _file_record(builds, relative, source)
            paths.append(relative)
        model_rows[item['ID']] = paths
    database_rows = {}
    for provider, name in converter_sources(repo).items():
        relative = 'Databases/' + name
        records[relative] = _file_record(builds, relative, builds / relative)
        database_rows[provider] = relative
    matched_databases = set()
    matched_features = set()
    matched_models = set()
    for template in sorted(faces, key=str.casefold):
        if template.startswith('INSTALL-DB-'):
            suffix = template.removeprefix('INSTALL-DB-')
            provider = normalized(suffix)
            if provider not in database_rows or provider in matched_databases:
                raise RuntimeError(f'Unknown or duplicate database Card: {template}')
            matched_databases.add(provider)
            path = database_rows[provider]
            listings.append(_listing(template, suffix, 'Databases', 'database',
                                     availability='available', payload_files=[path],
                                     download_size_bytes=records[path]['bytes']))
        elif template.startswith('INSTALL-Mod-'):
            matches = [item for item in models if normalized(item['ID']) in normalized(template.removeprefix('INSTALL-Mod-'))]
            if len(matches) != 1 or matches[0]['ID'] in matched_models:
                raise RuntimeError(f'Unknown or duplicate model Card: {template}')
            item = matches[0]
            matched_models.add(item['ID'])
            paths = model_rows[item['ID']]
            listings.append(_listing(template, item['Name'], 'Models', 'model',
                                     availability='available', model_id=item['ID'],
                                     payload_files=paths, download_size_bytes=sum(records[path]['bytes'] for path in paths)))
        elif template.startswith('INSTALL-WebApp-') and template.removeprefix('INSTALL-WebApp-') in FEATURES:
            sku = template.removeprefix('INSTALL-WebApp-')
            matched_features.add(sku)
            # Bundle membership is deliberately not inferred from the artwork.
            # These are stable SKU identifiers; commerce supplies grants later.
            listings.append(_listing(template, sku.removeprefix('CinterForge'), 'Applications', 'feature',
                                     availability='available', sku=sku, entitlement_required=True,
                                     payload_files=[], download_size_bytes=0))
        elif template.startswith(('INSTALL-App-', 'INSTALL-WebApp-')):
            listings.append(_listing(template, template.split('-', 2)[-1], 'Applications', 'application',
                                     availability='coming_soon', payload_files=[],
                                     download_size_bytes=0))
    if matched_databases != set(database_rows):
        raise RuntimeError(f'Missing authored database Cards: {sorted(set(database_rows) - matched_databases)}')
    if matched_features != set(FEATURES):
        raise RuntimeError(f'Missing authored feature installer Cards: {sorted(set(FEATURES) - matched_features)}')
    # All model products are published, even those without individual artwork.
    # Preserve a separate inventory for Forge consumers of these models.
    for row in listings:
        face = builds / 'Templates/Output' / (row['template_id'] + '.jpg')
        if not face.is_file():
            raise RuntimeError(f'Missing generated installer Card: {face}')
        with face.open('rb') as stream:
            if stream.read(3) != b'\xff\xd8\xff':
                raise RuntimeError(f'Invalid generated installer Card: {face}')
    return {'schema': SCHEMA, 'files': list(sorted(records.values(), key=lambda x: x['path'])),
            'installers': listings, 'models': model_rows,
            'databases': database_rows, 'models_without_artwork': sorted(set(model_rows) - matched_models)}


def write_json(path: Path, value: dict) -> None:
    data = (json.dumps(value, indent=2, sort_keys=True) + '\n').encode('utf-8')
    if path.is_file() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.next')
    try:
        pending.write_bytes(data)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def stage(repo: Path, builds: Path) -> dict:
    result = inventory(repo, builds)
    # Copy complete reference/enablement Cards into the established PackMasters output.
    # Build prunes stale generated Pack masters before this Stage runs.
    distribution = json.loads((builds / 'Packs/Manifest/pack_dlc_manifest.json').read_text())
    for row in [*result['installers'], *distribution.get('unavailable_packs', [])]:
        face = builds / 'Templates/Output' / (row['template_id'] + '.jpg')
        target = builds / 'Intermediates/Packs/PackMasters' / (row['content_id'] + '.jpg')
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or digest(target) != digest(face):
            shutil.copy2(face, target)
    write_json(builds / MANIFEST, result)
    # A changed Stage invalidates the prior Test receipt by its manifest hash.
    print(f'[Plugins Stage] {len(result["databases"])} databases, {len(result["models"])} models, '
          f'{len(result["installers"])} installer Cards', flush=True)
    return result


def test(repo: Path, builds: Path) -> dict:
    result = inventory(repo, builds)
    manifest = builds / MANIFEST
    if not manifest.is_file() or json.loads(manifest.read_text()) != result:
        raise RuntimeError('Independent payload Stage is stale; run Plugins Stage')
    write_json(builds / TEST, {'schema': SCHEMA, 'manifest_sha256': digest(manifest), 'result': 'pass'})
    return result


def tested(repo: Path, builds: Path) -> dict:
    manifest = builds / MANIFEST
    receipt = builds / TEST
    if not manifest.is_file() or not receipt.is_file():
        raise RuntimeError('Run Plugins Stage and Test before publishing model/database products')
    expected = {'schema': SCHEMA, 'manifest_sha256': digest(manifest), 'result': 'pass'}
    if json.loads(receipt.read_text()) != expected:
        raise RuntimeError('Independent payload Test receipt is stale')
    result = inventory(repo, builds)
    if json.loads(manifest.read_text()) != result:
        raise RuntimeError('Independent payloads changed since Stage/Test')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('stage', 'test'))
    parser.add_argument('--builds', required=True, type=Path)
    args = parser.parse_args()
    globals()[args.phase](REPO, args.builds.resolve())


if __name__ == '__main__':
    main()
