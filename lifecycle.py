#!/usr/bin/env python3
"""CinterForgePlugins-owned Setup -> Build -> Stage -> Test for browser-safe Packs.

Authored CONV FAQs are a small, real first slice of the Plugins product.  The
larger acquisition/Registry/RAG and SVG/render producers will move from Server
maintenance once source ownership, inputs and tests have been reconciled.
Review drafts remain in Builds/Packs/Plugins/Review; only explicitly approved
public Packs can enter Builds/Packs/Plugins/Staged/Browser.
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
    return builds / 'Packs/Plugins' / part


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
        workspace = repo.parent
        rag_builder = repo / 'RAG/build_all_rags.py'
        if not rag_builder.is_file():
            raise RuntimeError(f'Plugins RAG source missing: {rag_builder}')
        command = [sys.executable, str(rag_builder), '--repo-root', str(workspace),
                   '--output-root', str(builds / 'Intermediates/RAG')]
        if rag_topics:
            command.extend(['--topics', *rag_topics])
        # The RAG producer owns its per-topic dirty fingerprints and cache. Any
        # failure (including absent protected Registry corpora) fails Setup.
        subprocess.run(command, cwd=repo, check=True)
        rag_report = builds / 'Intermediates/RAG/build_all_report.json'
        if not rag_report.is_file():
            raise RuntimeError(f'Plugins RAG Setup produced no report: {rag_report}')
        payload = json.loads(rag_report.read_text(encoding='utf-8'))
        if not payload.get('ok'):
            raise RuntimeError('Plugins RAG source setup is incomplete')
        report['rags'] = {'ok': True, 'topics': [r.get('topic_id') for r in payload.get('topics', [])]}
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


def build(repo: Path, builds: Path) -> dict:
    entries = _authored(repo)
    review_root = _path(builds, 'Review')
    built_root = _path(builds, 'Built')
    review = _prepare_dir(builds, review_root)
    built = _prepare_dir(builds, built_root)
    for entry in entries:
        target = (built if entry['approved'] else review) / entry['id']
        (target / 'RAG').mkdir(parents=True)
        shutil.copyfile(entry['source'], target / 'RAG/faq.json')
        (target / 'pack.json').write_text(json.dumps({
            'schema': SCHEMA, 'id': entry['id'], 'pack_id': entry['pack_id'],
            'title': entry['title'], 'visibility': entry['visibility'],
            'review_status': entry['review_status'],
            'faq_sha256': sha256(target / 'RAG/faq.json'),
        }, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    _replace_dir(review_root, review, builds)
    _replace_dir(built_root, built, builds)
    return {'schema': SCHEMA, 'review_packs': len(entries) - sum(e['approved'] for e in entries),
            'approved_packs': sum(e['approved'] for e in entries)}


def stage(repo: Path, builds: Path) -> dict:
    """Stage only explicitly approved sources; never infer approval from a ZIP."""
    entries = _authored(repo)
    staged_root = _path(builds, 'Staged/Browser')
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


def test(repo: Path, builds: Path) -> dict:
    staged = _path(builds, 'Staged/Browser')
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
    return {'schema': SCHEMA, 'verified_packs': len(observed)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('setup', 'build', 'stage', 'test'))
    parser.add_argument('product', choices=('plugins',))
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--builds', type=Path)
    parser.add_argument('--scope', choices=('browser', 'all'), default='all',
                        help='Setup: full Plugins RAG inputs, or browser-only FAQ validation')
    parser.add_argument('--rag-topics', nargs='+', default=[],
                        help='Setup: select RAG topic(s) for incremental owner-controlled preparation')
    args = parser.parse_args(argv)
    repo = args.repo_root.resolve()
    builds = (args.builds or repo.parent / 'Builds').resolve()
    if args.rag_topics and (args.phase != 'setup' or args.scope != 'all'):
        parser.error('--rag-topics requires setup --scope all')
    result = (setup(repo, builds, scope=args.scope, rag_topics=tuple(args.rag_topics))
              if args.phase == 'setup' else globals()[args.phase](repo, builds))
    print(f'[Plugins {args.phase}] {json.dumps(result, sort_keys=True)}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
