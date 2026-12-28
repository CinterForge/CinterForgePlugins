#!/usr/bin/env python3
"""Plugins owns full source acquisition, RAG, model-card, asset and Pack production.

Browser scope remains review-gated and does not execute native/acquisition
producers; full scope executes the relocated owner pipeline with no Server
maintenance fallback. Producer path/import repair follows this cutover.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from uuid import uuid4

SCHEMA = 'cinterforge.plugins.browser-packs.v1'
FAQ_SCHEMA = 'cinterforge.faq.browser.v1'
CONV_ID = re.compile(r'CONV-[A-Z0-9-]+\Z')
ALLOWED_VISIBILITY = {'internal', 'public', 'public-review'}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _path(builds: Path, part: str) -> Path:
    return builds / 'Intermediates/Plugins/FAQ' / part


def _authored(repo: Path) -> list[dict]:
    source = repo / 'Templates'
    if not source.is_dir():
        raise RuntimeError(f'Plugins templates missing: {source}')
    found = []
    for file in sorted(source.glob('CONV-*/RAG/faq.json')):
        if file.is_symlink() or any(item.is_symlink() for item in file.parents if item != repo.parent):
            raise RuntimeError(f'Symlink in Plugins authored source: {file}')
        payload = json.loads(file.read_text(encoding='utf-8'))
        conv = file.parent.parent.name
        if (payload.get('schema') != FAQ_SCHEMA or not CONV_ID.fullmatch(conv)
                or payload.get('conv_type') != conv):
            raise RuntimeError(f'Invalid CONV FAQ identity: {file}')
        if not isinstance(payload.get('entries'), list) or not payload['entries']:
            raise RuntimeError(f'Empty CONV FAQ: {file}')
        identifiers = set()
        for entry in payload['entries']:
            if not isinstance(entry, dict) or not isinstance(entry.get('id'), str):
                raise RuntimeError(f'Invalid CONV FAQ entry: {file}')
            if entry['id'] in identifiers or not entry.get('answer') or not entry.get('questions'):
                raise RuntimeError(f'Duplicate/incomplete FAQ entry: {file}')
            identifiers.add(entry['id'])
        visibility = payload.get('visibility')
        if visibility not in ALLOWED_VISIBILITY:
            raise RuntimeError(f'Unknown Pack visibility {visibility!r}: {file}')
        review = payload.get('review_status')
        approved = visibility == 'public' and review == 'approved'
        if visibility == 'public' and review != 'approved':
            raise RuntimeError(f'Public Pack lacks explicit review approval: {file}')
        found.append({'id': conv, 'pack_id': str(payload.get('pack_id') or ''),
                      'title': str(payload.get('title') or conv),
                      'visibility': visibility, 'review_status': review,
                      'approved': approved, 'source': file,
                      'source_sha256': sha256(file)})
    if not found:
        raise RuntimeError(f'No authored Plugins CONV FAQs in {source}')
    return found



def _build_python(builds: Path, rag_topics: tuple[str, ...]) -> Path:
    """Provision a Plugins-owned build interpreter, never the Server's cinterenv.

    Setup owns this environment under sibling Builds. The lightweight Cinter
    corpus needs only Python's stdlib; workbook-based topics provision openpyxl
    on demand through their *build* interpreter, not by mutating global Python.
    """
    import os
    from pathlib import Path

    root = builds / 'Dependencies/Python/Plugins'
    python = root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not python.is_file():
        # sys._base_executable points outside any caller-activated cinterenv.
        # Using a unique Builds directory keeps setup/tooling reproducible.
        base = getattr(sys, '_base_executable', None) or sys.executable
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([base, '-m', 'venv', str(root)], check=True)
    if not python.is_file():
        raise RuntimeError(f'Plugins Python build environment was not provisioned: {python}')

    # The first full-topic dependency is the editable Minecraft workbook.
    # Other topic producers currently use Python stdlib; extend this table as
    # actual migrated producers declare additional requirements.
    if not rag_topics or any(t in {'minecraft', 'craftmaster'} for t in rag_topics):
        probe = subprocess.run([str(python), '-c', 'import openpyxl'], capture_output=True)
        if probe.returncode:
            subprocess.run([str(python), '-m', 'pip', 'install', '--disable-pip-version-check',
                            '--no-input', 'openpyxl==3.1.5'], check=True)
    return python


def setup(repo: Path, builds: Path, *, scope: str = "browser",
          rag_topics: tuple[str, ...] = ()) -> dict:
    """Prepare Plugins inputs; RAG acquisition runs only in the full Setup scope.

    Website/WebApp uses the browser-only scope to avoid silently launching a
    network/data-warehouse rebuild during an ordinary Hugo site build. Direct
    Plugins Setup performs source-owned RAG preparation in the full scope.
    """
    entries = _authored(repo)
    index = builds / 'Intermediates/Plugins/source_index.json'
    index.parent.mkdir(parents=True, exist_ok=True)
    report = {'schema': SCHEMA, 'phase': 'setup', 'packs': [
        {key: value for key, value in entry.items() if key != 'source'} | {
            'source': entry['source'].relative_to(repo).as_posix()}
        for entry in entries
    ]}
    if scope not in {'browser', 'all'}:
        raise ValueError(f'Unknown Plugins Setup scope: {scope}')
    if scope == 'all':
        from pipeline.production import execute as execute_producers
        owner_report = execute_producers('setup', builds, tuple(rag_topics))
        report['owner_cutover'] = {'ok': owner_report['ok'], 'stages': len(owner_report['completed'])}
        # Full-setup acquisition/RAG production is now driven by the owning
        # pipeline.production graph; do not also execute the legacy RAG block.
        index.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        return report
    report['scope'] = scope
    index.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return report


def _prepare_dir(builds: Path, destination: Path) -> Path:
    temporary = builds / 'Intermediates/Plugins' / f'{destination.name}-{uuid4().hex}'
    temporary.mkdir(parents=True)
    return temporary


def _replace_dir(destination: Path, candidate: Path, builds: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    retired = builds / 'Intermediates/Plugins' / f'retired-{uuid4().hex}'
    if destination.exists():
        destination.rename(retired)
    try:
        candidate.rename(destination)
    except BaseException:
        if retired.exists() and not destination.exists():
            retired.rename(destination)
        raise
    if retired.exists():
        try:
            shutil.rmtree(retired)
        except OSError:
            # A macOS Finder writer cannot invalidate a successfully promoted Pack.
            print(f'[Plugins] retired artifact pending cleanup: {retired}', flush=True)



def _reviewable_generated_rags(builds: Path, conv_ids: set[str]) -> dict[str, dict]:
    """Validate Setup-produced RAGs for *internal review*, never public release.

    FAQ approval is not approval to publish arbitrary generated RAG records.
    In particular, repository-scan RAGs can contain internal HopeDocs text.
    Only the three fixed runtime filenames are copied into Review; the public
    Browser Stage remains the explicitly approved FAQ-only subset.
    """
    output: dict[str, dict] = {}
    for manifest_file in sorted((builds / 'Templates/RAG').glob('*/manifest.json')):
        manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
        conv = manifest.get('template_id') or manifest.get('owner_template')
        if conv not in conv_ids:
            continue
        if conv in output:
            raise RuntimeError(f'Multiple generated RAGs claim {conv}')
        if manifest_file.is_symlink() or manifest_file.parent.is_symlink():
            raise RuntimeError(f'Untrusted generated RAG symlink: {manifest_file}')
        if manifest.get('schema') != 'cinterforge.rag.manifest.v1' or manifest.get('stand_in') is True:
            raise RuntimeError(f'Invalid/stand-in generated RAG for {conv}: {manifest_file}')
        if manifest.get('records_file') != 'records.jsonl' or manifest.get('sources_file') != 'sources.json':
            raise RuntimeError(f'Unsafe generated RAG filenames for {conv}')
        files = {}
        for name in ('records.jsonl', 'manifest.json', 'sources.json'):
            source = manifest_file.parent / name
            if not source.is_file() or source.is_symlink():
                raise RuntimeError(f'Incomplete generated RAG for {conv}: {source}')
            files[name] = {'source': source, 'sha256': sha256(source)}
        if files['records.jsonl']['sha256'] != manifest.get('records_sha256'):
            raise RuntimeError(f'Generated RAG hash mismatch for {conv}')
        with files['records.jsonl']['source'].open('rb') as stream:
            count = sum(bool(line.strip()) for line in stream)
        if not isinstance(manifest.get('record_count'), int) or count < 1 or count != manifest['record_count']:
            raise RuntimeError(f'Generated RAG record count mismatch for {conv}')
        source_meta = json.loads(files['sources.json']['source'].read_text(encoding='utf-8'))
        if source_meta.get('topic_id') != manifest.get('topic_id'):
            raise RuntimeError(f'Generated RAG sources mismatch for {conv}')
        output[conv] = {'topic_id': manifest.get('topic_id'), 'record_count': count, 'files': files}
    return output


def _verify_review_rags(repo: Path, builds: Path) -> int:
    """Check review previews independently of public Browser Stage acceptance."""
    review = _path(builds, 'Review')
    catalog = review / 'review-rags.json'
    if not catalog.is_file():
        raise RuntimeError('Build Plugins before testing RAG review previews')
    payload = json.loads(catalog.read_text(encoding='utf-8'))
    if payload.get('schema') != SCHEMA or not isinstance(payload.get('rags'), list):
        raise RuntimeError('Invalid Plugins RAG review catalog')
    authored = {e['id']: e for e in _authored(repo)}
    observed = set()
    for entry in payload['rags']:
        conv = entry.get('id')
        if conv not in authored or conv in observed or not CONV_ID.fullmatch(conv):
            raise RuntimeError(f'Invalid Plugins RAG review Pack identity: {conv}')
        observed.add(conv)
        for name in ('records.jsonl', 'manifest.json', 'sources.json'):
            dest = review / conv / 'RAG' / name
            if dest.is_symlink() or not dest.is_file() or sha256(dest) != entry.get('sha256', {}).get(name):
                raise RuntimeError(f'Plugins RAG review hash mismatch: {dest}')
        manifest = json.loads((review / conv / 'RAG/manifest.json').read_text(encoding='utf-8'))
        if manifest.get('template_id') != conv or manifest.get('record_count') != entry.get('record_count'):
            raise RuntimeError(f'Plugins RAG review manifest mismatch: {conv}')
    return len(observed)

def build(repo: Path, builds: Path, *, scope: str = 'all') -> dict:
    if scope == 'all':
        from pipeline.production import execute as execute_producers
        execute_producers('build', builds)
    entries = _authored(repo)
    rag_candidates = _reviewable_generated_rags(builds, {e['id'] for e in entries})
    review_root = _path(builds, 'Review')
    built_root = _path(builds, 'Built')
    review = _prepare_dir(builds, review_root)
    built = _prepare_dir(builds, built_root)
    rag_catalog = []
    for entry in entries:
        # Always retain a review copy when there is generated native RAG data.
        # An approved FAQ alone never authorizes publishing the RAG corpus.
        targets = ([built] if entry['approved'] else [review])
        if entry['approved'] and entry['id'] in rag_candidates:
            targets.append(review)
        for root in targets:
            target = root / entry['id']
            (target / 'RAG').mkdir(parents=True)
            shutil.copyfile(entry['source'], target / 'RAG/faq.json')
            (target / 'pack.json').write_text(json.dumps({
                'schema': SCHEMA, 'id': entry['id'], 'pack_id': entry['pack_id'],
                'title': entry['title'], 'visibility': entry['visibility'],
                'review_status': entry['review_status'],
                'faq_sha256': sha256(target / 'RAG/faq.json'),
            }, sort_keys=True, indent=2) + '\n', encoding='utf-8')
        candidate = rag_candidates.get(entry['id'])
        if candidate:
            review_rag = review / entry['id'] / 'RAG'
            sha = {}
            for name, data in candidate['files'].items():
                shutil.copy2(data['source'], review_rag / name)
                sha[name] = data['sha256']
            rag_catalog.append({'id': entry['id'], 'topic_id': candidate['topic_id'],
                                'record_count': candidate['record_count'], 'sha256': sha,
                                'release_status': 'review-only'})
    (review / 'review-rags.json').write_text(json.dumps({
        'schema': SCHEMA, 'rags': rag_catalog,
        'warning': 'Review-only native RAG data; never embed in public Browser Stage',
    }, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    _replace_dir(review_root, review, builds)
    _replace_dir(built_root, built, builds)
    # Show *which* persisted Setup outputs were included. A selective Setup
    # (e.g. --rag-topics cinter) does not clear other valid generated RAGs;
    # reporting only the aggregate count obscured this distinction.
    return {'schema': SCHEMA, 'review_packs': len(entries) - sum(e['approved'] for e in entries),
            'approved_packs': sum(e['approved'] for e in entries),
            'rag_review_candidates': len(rag_catalog), 'rag_records_for_review': sum(x['record_count'] for x in rag_catalog),
            'rag_review_sources': [{'id': x['id'], 'topic_id': x['topic_id'], 'record_count': x['record_count']}
                                   for x in rag_catalog]}


def stage(repo: Path, builds: Path, *, scope: str = 'all') -> dict:
    """Stage only explicitly approved sources; never infer approval from a ZIP."""
    if scope == 'all':
        from pipeline.production import execute as execute_producers
        execute_producers('stage', builds)
    entries = _authored(repo)
    staged_root = _path(builds, 'Approved')
    staged = _prepare_dir(builds, staged_root)
    records = []
    for entry in entries:
        if not entry['approved']:
            continue
        source = _path(builds, 'Built') / entry['id']
        faq = source / 'RAG/faq.json'
        meta = source / 'pack.json'
        if not faq.is_file() or not meta.is_file() or sha256(faq) != entry['source_sha256']:
            raise RuntimeError(f'Build Plugins before staging {entry["id"]}')
        dest = staged / entry['id']
        shutil.copytree(source, dest)
        records.append({'id': entry['id'], 'pack_id': entry['pack_id'],
                        'title': entry['title'], 'faq': f'{entry["id"]}/RAG/faq.json',
                        'faq_sha256': sha256(faq), 'metadata': f'{entry["id"]}/pack.json',
                        'metadata_sha256': sha256(meta)})
    (staged / 'catalog.json').write_text(json.dumps({'schema': SCHEMA, 'packs': records},
                                     indent=2, sort_keys=True) + '\n', encoding='utf-8')
    _replace_dir(staged_root, staged, builds)
    return {'schema': SCHEMA, 'staged_packs': len(records)}


def test(repo: Path, builds: Path, *, scope: str = 'all') -> dict:
    if scope == 'all':
        from pipeline.production import execute as execute_producers
        execute_producers('test', builds)
    staged = _path(builds, 'Approved')
    catalog_file = staged / 'catalog.json'
    if not catalog_file.is_file():
        raise RuntimeError('Stage Plugins before testing')
    catalog = json.loads(catalog_file.read_text(encoding='utf-8'))
    if catalog.get('schema') != SCHEMA or not isinstance(catalog.get('packs'), list):
        raise RuntimeError('Invalid staged Plugins catalog')
    authored = {entry['id']: entry for entry in _authored(repo)}
    observed = set()
    for pack in catalog['packs']:
        ident = pack.get('id')
        if ident not in authored or not authored[ident]['approved'] or ident in observed:
            raise RuntimeError(f'Unknown, private, or repeated staged Plugins Pack: {ident}')
        observed.add(ident)
        for field, digest_field in (('faq', 'faq_sha256'), ('metadata', 'metadata_sha256')):
            relative = pack.get(field)
            if not isinstance(relative, str) or not relative.startswith(ident + '/') or '..' in Path(relative).parts:
                raise RuntimeError(f'Invalid staged Pack path: {relative}')
            if sha256(staged / relative) != pack.get(digest_field):
                raise RuntimeError(f'Staged Plugins hash mismatch: {relative}')
    if observed != {entry['id'] for entry in authored.values() if entry['approved']}:
        raise RuntimeError('Staged Plugins set differs from approved source inputs')
    if {path.name for path in staged.iterdir() if path.is_dir()} != observed:
        raise RuntimeError('Unlisted Pack data in staged Browser tree')
    review_rags = _verify_review_rags(repo, builds)
    return {'schema': SCHEMA, 'verified_packs': len(observed), 'verified_review_rags': review_rags}


# UCReg is maintainer-only and has its own Python environment. No part of
# ordinary Plugins Setup or a consumer install provisions these packages.
UCREG_REQUIREMENTS = (
    'requests==2.32.3', 'openpyxl==3.1.5', 'dload==0.6',
    'Pillow==11.3.0', 'piexif==1.1.2', 'pygltflib==1.16.2',
    'pytesseract==0.3.10', 'numpy==2.2.6', 'scipy==1.15.3',
    'pandas==2.2.3', 'boto3==1.40.0',
)


def run_ucreg(phase: str, repo: Path, builds: Path) -> None:
    import os

    environment = os.environ.copy()
    environment['CINTER_BUILDS_ROOT'] = str(builds)
    root = builds / 'Dependencies/Python/UCReg'
    python = root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    phases = ('setup', 'build', 'stage', 'test', 'publish') if phase == 'all' else (phase,)
    for step in phases:
        if step == 'setup':
            if not python.is_file():
                root.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([sys.executable, '-m', 'venv', str(root)], check=True)
            # Install only when a declared dependency is absent or differs.
            probe = ('from importlib.metadata import version; import sys; '
                     'assert all(version(n) == v for n, v in '
                     '(r.split("==", 1) for r in sys.argv[1:]))')
            if subprocess.run([str(python), '-c', probe, *UCREG_REQUIREMENTS],
                              capture_output=True).returncode:
                subprocess.run([str(python), '-m', 'pip', 'install',
                                '--disable-pip-version-check', '--no-input',
                                *UCREG_REQUIREMENTS], check=True)
            subprocess.run([str(python), '-m', 'pip', 'check'], check=True)
        if not python.is_file():
            raise RuntimeError(f'UCReg environment missing: {python}; run ./Cinter setup UCReg')
        subprocess.run([str(python), '-m', 'pipeline.setup.registry.create_registry',
                        '--lifecycle-phase', step], cwd=repo, env=environment, check=True)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Accept the shared full-lifecycle spelling as well as the existing
    # Plugins shorthand. Both dispatch to the same owner graph below.
    if argv[:3] == ['all', 'all', 'publish']:
        argv[1:3] = ['publish']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('setup', 'build', 'stage', 'test', 'publish', 'all'))
    parser.add_argument('product', choices=('plugins', 'models', 'dev', 'all', 'publish', 'UCReg'))
    parser.add_argument('channel', nargs='?', choices=('internal', 'beta'))
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--builds', type=Path)
    parser.add_argument('--scope', choices=('browser', 'all'), default='all',
                        help='Full owning producer graph, or browser-only FAQ validation and review')
    parser.add_argument('--rag-topics', nargs='+', default=[],
                        help='Setup: select RAG topic(s) for incremental owner-controlled preparation')
    parser.add_argument('--local-catalog', type=Path, help='Stage-only local development manifest; no publication')
    parser.add_argument('--prepared-only', action='store_true',
                        help='Developer setup: install existing prepared model and database products')
    parser.add_argument('--model', help='Setup models: acquire a Forge model or the official Pleias tokenizer into native storage')
    parser.add_argument('--dry-run', action='store_true',
                        help='Plan model lifecycle without network access or source mutation')
    args = parser.parse_args(argv)
    repo = args.repo_root.resolve()
    builds = (args.builds or repo.parent / 'Builds').resolve()
    if args.product == 'dev':
        if (args.phase != 'setup' or args.scope != 'all' or args.channel or args.dry_run or
                args.model or args.rag_topics or args.local_catalog):
            parser.error('use setup dev [--prepared-only]')
        from pipeline.development_install import install_prepared
        from pipeline.build.models.model_pipeline import native_root, prepare_catalog
        if not args.prepared_only:
            # Standalone developer Setup acquires missing prepared products via
            # their existing owner entry points, not a second downloader.
            converter = repo.parent / 'CinterForgeConverter'
            subprocess.run([sys.executable, '-B', str(converter / 'build.py'), 'setup-databases'], cwd=converter, check=True)
            subprocess.run([sys.executable, '-B', str(converter / 'build.py'), 'databases', '--builds', str(builds)], cwd=converter, check=True)
            prepare_catalog(builds)
        result = install_prepared(repo, builds, native_root())
        print(f'[Plugins setup dev] {json.dumps(result, sort_keys=True)}', flush=True)
        return 0
    if args.prepared_only:
        parser.error('--prepared-only requires setup dev')
    if args.model is not None:
        if ((args.phase, args.product, args.scope) != ('setup', 'models', 'all') or
                args.channel or args.dry_run or args.rag_topics or args.local_catalog is not None or
                args.builds is not None or args.repo_root.resolve() != Path(__file__).resolve().parent):
            parser.error('--model requires setup models --model ID with no other scope or destination options')
        from pipeline.build.models.model_pipeline import install_forge_model, install_pleias_tokenizer, native_root
        destination = (install_pleias_tokenizer(native_root()) if args.model == "pleias-rag-1b-q4_k_m"
                       else install_forge_model(args.model, native_root()))
        print(f'[Plugins setup models] acquired {args.model}: {destination}; inference not verified', flush=True)
        return 0
    if args.local_catalog is not None:
        if (args.phase, args.product, args.scope) != ('stage', 'plugins', 'all') or args.channel or args.dry_run:
            parser.error('--local-catalog requires stage plugins')
        destination = args.local_catalog.resolve()
        allowed = builds / 'Intermediates/CinterForgeTerminal/Dev'
        if not destination.is_relative_to(allowed) or destination.name != 'plugins_local.json':
            parser.error('Local catalog must be under the Terminal development intermediates')
        result = stage(repo, builds, scope=args.scope)
        from pipeline.publish import local_catalog
        local_catalog(repo, builds, destination)
        print(f'[Plugins stage] {json.dumps(result, sort_keys=True)}', flush=True)
        return 0
    if args.product == 'UCReg':
        if args.channel or args.dry_run or args.rag_topics or args.scope != 'all':
            parser.error('UCReg has an independent live lifecycle without distribution channels')
        if args.phase in ('all', 'publish'):
            subprocess.run([sys.executable, '-B', str(repo.parent / 'CinterForgeServer/cf/hosted/federation_publish.py')], check=True)
        run_ucreg(args.phase, repo, builds)
        return 0
    if args.rag_topics and (args.phase != 'setup' or args.scope != 'all'):
        parser.error('--rag-topics requires setup --scope all')
    if args.channel and args.scope != 'all':
        parser.error('distribution uses a single Catalog; browser scope is review-only')
    if args.phase == 'all':
        if args.product != 'publish' or not args.channel or args.dry_run:
            parser.error('use all all publish internal|beta')
        subprocess.run([sys.executable, '-B', str(repo.parent / 'CinterForgeServer/cf/hosted/federation_publish.py')], check=True)
        # Run the owning Setup graph before consuming its outputs. Existing
        # producers decide whether acquisition, RAG and the Cinter
        # BuiltIn model need preparation; optional models remain separate.
        for phase in ('setup', 'build', 'stage', 'test'):
            result = globals()[phase](repo, builds, scope=args.scope)
            print(f'[Plugins {phase}] {json.dumps(result, sort_keys=True)}', flush=True)
        from pipeline.publish import publish
        result = publish(repo, builds, channel=args.channel, scope=args.scope)
        print(f'[Plugins publish] {json.dumps(result, sort_keys=True)}', flush=True)
        return 0
    if args.phase == 'setup' and args.channel:
        if args.product not in ('plugins', 'all') or args.dry_run or args.rag_topics:
            parser.error('use setup plugins internal|beta')
        from pipeline.publish import install
        result = install(repo, builds, channel=args.channel, scope=args.scope)
        print(f'[Plugins setup] {json.dumps(result, sort_keys=True)}', flush=True)
        return 0
    if args.product == 'publish':
        parser.error('publish is only a product for all publish internal|beta')
    if args.phase == 'publish':
        if args.product not in ('plugins', 'all') or not args.channel or args.dry_run:
            parser.error('use publish plugins internal|beta')
        subprocess.run([sys.executable, '-B', str(repo.parent / 'CinterForgeServer/cf/hosted/federation_publish.py')], check=True)
        from pipeline.publish import publish
        result = publish(repo, builds, channel=args.channel, scope=args.scope)
        print(f'[Plugins publish] {json.dumps(result, sort_keys=True)}', flush=True)
        return 0
    if args.channel or args.product == 'all':
        parser.error('channel and all product are supported only for distribution Setup/Publish')
    if args.product == 'models':
        if args.rag_topics:
            parser.error('--rag-topics is for plugins, not models')
        from pipeline.build.models.lifecycle import execute as execute_models
        result = execute_models(args.phase, builds, dry_run=args.dry_run)
        print(f'[Plugins models {args.phase}] {json.dumps(result, sort_keys=True)}', flush=True)
        return 0
    if args.dry_run:
        parser.error('--dry-run is for models; use owner lifecycle plan for plugins')
    result = (setup(repo, builds, scope=args.scope, rag_topics=tuple(args.rag_topics))
              if args.phase == 'setup' else globals()[args.phase](repo, builds, scope=args.scope))
    print(f'[Plugins {args.phase}] {json.dumps(result, sort_keys=True)}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
