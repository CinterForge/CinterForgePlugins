#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

# Support direct invocation without depending on the caller's PYTHONPATH.
_CINTERFORGE_SERVER_ROOT = Path(__file__).resolve().parents[3]
if str(_CINTERFORGE_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(_CINTERFORGE_SERVER_ROOT))

# Allow this script to be executed directly while importing shared build_cinterforge modules.
_BUILD_CINTERFORGE_ROOT = Path(__file__).resolve().parent.parent
if str(_BUILD_CINTERFORGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BUILD_CINTERFORGE_ROOT))

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable


def builds_root(repo_root: Path) -> Path:
    """Delegate build-root ownership to the existing CinterIO resolver."""
    from cf.io.CinterIO import cinterforgeBuildsRootPath

    return cinterforgeBuildsRootPath(repo_root)

VOLATILE_NAMES = {'.DS_Store', 'Thumbs.db'}
VOLATILE_DIRS = {'__pycache__', '.git', '.svn'}
REGISTRY_SOURCE_EXCLUDED_DIRS = {'RawImages', 'Registry'}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def add_path(h: 'hashlib._Hash', label_root: Path, path: Path) -> None:
    try:
        rel = path.relative_to(label_root).as_posix()
    except ValueError:
        rel = path.as_posix()
    h.update(rel.encode('utf-8', errors='surrogateescape'))
    h.update(b'\0')
    if not path.is_file():
        h.update(b'missing\0')
        return
    st = path.stat()
    h.update(str(st.st_size).encode('ascii'))
    h.update(b'\0')
    h.update(sha256_file(path).encode('ascii'))
    h.update(b'\0')


def iter_tree(root: Path, *, excluded_dirs: set[str] | None = None) -> Iterable[Path]:
    excluded = set(excluded_dirs or set()) | VOLATILE_DIRS
    if not root.is_dir():
        return
    for path in sorted(root.rglob('*'), key=lambda p: p.as_posix().lower()):
        if not path.is_file() or path.name in VOLATILE_NAMES or path.name.startswith('._'):
            continue
        try:
            rel = path.relative_to(root)
        except ValueError:
            continue
        if any(part in excluded for part in rel.parts[:-1]):
            continue
        yield path


def digest_paths(label_root: Path, paths: Iterable[Path]) -> tuple[str, int]:
    h = hashlib.sha256()
    count = 0
    for path in paths:
        add_path(h, label_root, path)
        count += 1
    return h.hexdigest(), count


def registry_state(repo_root: Path, source_root: Path) -> dict[str, object]:
    script_root = repo_root / 'CinterForgeServer' / 'cinter' / 'build_cinterforge' / 'registry'
    source_paths = list(iter_tree(source_root, excluded_dirs=REGISTRY_SOURCE_EXCLUDED_DIRS) or [])
    code_paths = [p for p in iter_tree(script_root) or [] if p.suffix.lower() in {'.py', '.json', '.xlsx', '.csv'}]
    digest, count = digest_paths(repo_root, [*source_paths, *code_paths])
    from cf.io.CinterIO import cinterforgeRegistryOutputPath
    output = cinterforgeRegistryOutputPath(repo_root)
    required = [
        output / 'RegistryManifest.json',
        output / 'Upload' / 'RegistryManifest.json',
        output / 'Upload' / 'Cards.zip',
        output / 'Upload' / 'CardIndex.zip',
    ]
    # Registry -> RAG is part of the product contract. A CSV-only Registry
    # checkpoint is incomplete even if desktop card lookup already works.
    compact_by_publisher = {
        'WIZCST': 'ScryfallCompact.jsonl',
        'KONAMI': 'YuGiOhCompact.jsonl',
        'POKEMN': 'PokemonCompact.jsonl',
    }
    for publisher, compact_name in compact_by_publisher.items():
        required.extend([
            output / publisher / 'Cards.csv',
            output / publisher / 'Sets.csv',
            output / publisher / compact_name,
            output / publisher / 'CardRecognitionIndex.jsonl',
            output / publisher / 'CardImageSignatures.jsonl',
        ])
    missing = [str(path) for path in required if not path.is_file()]
    return {
        'schema': 'cinterforge.producer.registry-input-state.v1',
        'digest': digest,
        'files': count,
        'source_root': str(source_root),
        'outputs_complete': not missing,
        'missing_outputs': missing,
    }


def rag_state(repo_root: Path) -> dict[str, object]:
    rag_root = repo_root / 'CinterForgeServer' / 'cinter' / 'build_cinterforge' / 'rag'
    assistants_root = repo_root / 'CinterForgePlugins' / 'Assistants'
    paths = [p for p in iter_tree(rag_root) or [] if p.suffix.lower() not in {'.pyc'}]
    # Only authoritative Assistant inputs participate in producer dirtiness.
    # Data/RAG is generated output: hashing it here creates a self-invalidating
    # cycle because build_assistant_rags.py refreshes that tree before this state
    # is computed.  Assistant.json, Editable, and Knowledge are author-owned
    # inputs; remote/external sources are refreshed by build_assistant_rags.py.
    for assistant_dir in sorted((p for p in assistants_root.iterdir() if p.is_dir()), key=lambda p: p.name.casefold()) if assistants_root.is_dir() else []:
        assistant_metadata = assistant_dir / 'Assistant.json'
        if assistant_metadata.is_file():
            paths.append(assistant_metadata)
        for child_name in ('Editable', 'Knowledge'):
            paths.extend(iter_tree(assistant_dir / child_name) or [])
    # Fingerprint exactly the authored document roots the Cinter RAG producer
    # consumes, rather than an obsolete in-repository directory.
    rag_source_root = repo_root / 'CinterForgePlugins' / 'RAG'
    if str(rag_source_root) not in sys.path:
        sys.path.insert(0, str(rag_source_root))
    from repo_rag import cinter_document_roots
    for doc_root in cinter_document_roots(repo_root):
        paths.extend(iter_tree(doc_root) or [])
    from cf.io.CinterIO import cinterforgeRegistryOutputPath
    output = cinterforgeRegistryOutputPath(repo_root)
    registry_inputs = [
        output / 'WIZCST' / 'ScryfallCompact.jsonl',
        output / 'KONAMI' / 'YuGiOhCompact.jsonl',
        output / 'POKEMN' / 'PokemonCompact.jsonl',
    ]
    digest, count = digest_paths(repo_root, [*paths, *registry_inputs])
    # The RAG topic CSV is the current authoritative topic catalog.  The
    # retired AssistantProjects.json and per-project Assistant.json manifests
    # are not part of the current plugin architecture.
    catalog = repo_root / 'CinterForgePlugins' / 'RAG' / 'CinterForge RAGs - RAG Topics.csv'
    if not catalog.is_file():
        raise RuntimeError(f'RAG topic catalog is missing: {catalog}')
    paths.append(catalog)
    with catalog.open('r', encoding='utf-8-sig', newline='') as stream:
        topics = list(csv.DictReader(stream))
    if not topics:
        raise RuntimeError(f'RAG topic catalog is empty: {catalog}')

    required_topics: set[str] = set()
    for row in topics:
        topic = str(row.get('topic_id') or '').strip()
        if not topic:
            raise RuntimeError(f'RAG topic catalog contains a row without topic_id: {catalog}')
        if topic in required_topics:
            raise RuntimeError(f'Duplicate RAG topic in catalog: {topic}')
        required_topics.add(topic)

    # Rembrandt is built separately by the Assistant RAG orchestrator; the
    # retired Hero builder is intentionally not a required producer.
    required_topics.add('rembrandt')
    required_files = ('manifest.json', 'records.jsonl', 'sources.json')
    missing: list[str] = []
    for topic in sorted(required_topics):
        output_root = builds_root(repo_root) / 'RAG' / topic
        for filename in required_files:
            output_file = output_root / filename
            if not output_file.is_file():
                missing.append(str(output_file))
    digest, count = digest_paths(repo_root, [*paths, *registry_inputs, catalog])
    return {
        'schema': 'cinterforge.producer.rag-input-state.v2',
        'digest': digest,
        'files': count,
        'outputs_complete': not missing,
        'missing_outputs': missing,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo-root', type=Path, required=True)
    parser.add_argument('--kind', choices=('registry', 'rag'), required=True)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()

    repo_root = args.repo_root.expanduser().resolve()
    if args.kind == 'registry':
        from cf.io.CinterIO import cinterforgeRegistrySourcePath
        source_root = (args.source_root.expanduser().resolve()
                       if args.source_root else cinterforgeRegistrySourcePath(repo_root))
        state = registry_state(repo_root, source_root)
    else:
        state = rag_state(repo_root)

    text = json.dumps(state, indent=2, sort_keys=True) + '\n'
    if args.output:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding='utf-8')
    else:
        print(text, end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
