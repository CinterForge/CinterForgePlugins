#!/usr/bin/env python3
"""Deterministic source/document repository scanner for internal RAGs."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

TEXT_EXTENSIONS = {
    '.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.m', '.mm', '.swift',
    '.py', '.pyi', '.js', '.jsx', '.ts', '.tsx', '.json', '.jsonl', '.md',
    '.markdown', '.txt', '.rst', '.toml', '.yaml', '.yml', '.xml', '.plist',
    '.pbxproj', '.xcconfig', '.sh', '.bash', '.zsh', '.ps1', '.bat', '.cmd',
    '.cmake', '.gradle', '.java', '.kt', '.kts', '.html', '.htm', '.css',
    '.scss', '.sass', '.sql', '.csv', '.tsv', '.ini', '.cfg', '.conf',
    '.properties', '.vdf', '.manifest', '.rc', '.sln', '.vcxproj', '.filters',
    '.workspace', '.spec', '.strings', '.entitlements', '.storyboard', '.xib',
}

# Cinter explicitly excludes images and video rather than indexing their names.
IMAGE_VIDEO_EXTENSIONS = {
    '.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.tif', '.tiff', '.heic',
    '.ico', '.icns', '.psd', '.ai', '.svg', '.mp4', '.mov', '.avi', '.mkv',
    '.webm', '.m4v',
}

# Other known binary/container/model formats are not text sources.
BINARY_EXTENSIONS = {
    '.mp3', '.wav', '.m4a', '.flac', '.ogg', '.usdz', '.usd', '.usda', '.usdc',
    '.obj', '.fbx', '.glb', '.gltf', '.stl', '.onnx', '.gguf', '.safetensors',
    '.bin', '.pt', '.pth', '.ckpt', '.zip', '.7z', '.rar', '.gz', '.bz2', '.xz',
    '.dmg', '.pkg', '.exe', '.dll', '.dylib', '.so', '.a', '.lib', '.ttf',
    '.otf', '.woff', '.woff2',
}

EXCLUDED_NAMES = {
    '.git', '.svn', '.hg', '__pycache__', '.pytest_cache', '.mypy_cache',
    '.ruff_cache', '.idea', '.vscode', 'node_modules', 'DerivedData', 'Builds',
    'build', 'dist', 'target', '.next', '.cache', 'coverage', 'Pods', 'Carthage',
    'cinterenv', 'audioenv', 'openvoiceenv', 'websites', 'Intermediates', 'Progress',
}

MAX_TEXT_BYTES = 2_000_000
SPECIAL_TEXT_NAMES = {
    'Makefile', 'Dockerfile', 'README', 'LICENSE', 'requirements.txt',
    '.python-version', '.gitmodules', '.gitattributes',
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _read_gitignore_patterns(root: Path) -> list[tuple[Path, str, bool]]:
    rules: list[tuple[Path, str, bool]] = []
    for path in root.rglob('.gitignore'):
        try:
            lines = path.read_text(encoding='utf-8', errors='ignore').splitlines()
        except Exception:
            continue
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            negated = line.startswith('!')
            pattern = line[1:] if negated else line
            rules.append((path.parent, pattern.replace('\\', '/'), negated))
    return rules


def _ignored_by_gitignore(path: Path, is_dir: bool, rules: list[tuple[Path, str, bool]]) -> bool:
    ignored = False
    for base, pattern, negated in rules:
        try:
            relative = path.relative_to(base).as_posix()
        except ValueError:
            continue
        normalized = pattern.lstrip('/')
        candidates = [relative, path.name]
        matched = any(
            fnmatch.fnmatch(candidate, normalized)
            or fnmatch.fnmatch(candidate, normalized.rstrip('/') + '/**')
            for candidate in candidates
        )
        if pattern.endswith('/') and is_dir:
            prefix = normalized.rstrip('/')
            matched = matched or relative == prefix or relative.startswith(prefix + '/')
        if matched:
            ignored = not negated
    return ignored


def _looks_like_text(path: Path) -> bool:
    suffix = path.suffix.lower()
    if suffix in IMAGE_VIDEO_EXTENSIONS or suffix in BINARY_EXTENSIONS or suffix == '.pdf':
        return False
    if suffix in TEXT_EXTENSIONS or path.name in SPECIAL_TEXT_NAMES:
        return True
    try:
        sample = path.read_bytes()[:8192]
    except Exception:
        return False
    return b'\0' not in sample


def _read_pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages: list[str] = []
        for page in reader.pages:
            try:
                text = page.extract_text() or ''
            except Exception:
                text = ''
            if text.strip():
                pages.append(text)
        return '\n\n'.join(pages)
    except Exception:
        return ''


def cinter_document_roots(repo_root: Path) -> list[Path]:
    """Discover authored Cinter documentation in the sibling workspace.

    Documentation is source material, not generated Builds content. HopeDocs is
    the established authoring repository; CinterForgeDocs may exist during the
    naming migration. Prefer those sources when installed, otherwise use the
    CinterForge checkout's authored README files without scanning Builds.
    """
    repo_root = Path(repo_root).resolve()
    candidates = (
        repo_root / "Hope" / "HopeDocs",
        repo_root.parent / "HopeDocs",
        repo_root.parent / "CinterForgeDocs",
        repo_root / "CinterForgeDocs",
    )
    authored_docs = list(dict.fromkeys(p for p in candidates if p.is_dir()))
    if authored_docs:
        return authored_docs

    # A clean CinterForge checkout can run update-data without the optional
    # sibling documentation repository. Use authored documentation already in
    # this checkout; never invent an empty HopeDocs directory or index Builds.
    fallback = (
        repo_root / "README.md",
        repo_root / "CinterForgeWebApp" / "readmes",
        repo_root / "CinterForgePlugins" / "RAG" / "README.md",
    )
    return [p for p in fallback if p.is_file() or p.is_dir()]


def _relative(path: Path, scan_root: Path) -> str:
    """Use portable relative identities for workspace-sibling document repos."""
    path = Path(path).resolve()
    scan_root = Path(scan_root).resolve()
    if path.is_relative_to(scan_root):
        return path.relative_to(scan_root).as_posix()
    if path.is_relative_to(scan_root.parent):
        return "../" + path.relative_to(scan_root.parent).as_posix()
    return str(path)


def _iter_candidate_files(
    *,
    scan_root: Path,
    roots: list[Path],
    explicit_excludes: list[Path] | None,
    respect_gitignore: bool,
) -> Iterator[Path]:
    rules = _read_gitignore_patterns(scan_root) if respect_gitignore else []
    explicit = {path.resolve() for path in (explicit_excludes or [])}

    for configured in roots:
        root = configured.resolve()
        if root.is_file():
            if root not in explicit and not _ignored_by_gitignore(root, False, rules):
                yield root
            continue
        if not root.is_dir():
            continue

        for dirpath, dirnames, filenames in os.walk(root):
            current = Path(dirpath)
            kept_dirs: list[str] = []
            for name in dirnames:
                child = current / name
                if (
                    name in EXCLUDED_NAMES
                    or child.resolve() in explicit
                    or _ignored_by_gitignore(child, True, rules)
                ):
                    continue
                kept_dirs.append(name)
            dirnames[:] = kept_dirs

            for name in filenames:
                path = current / name
                if path.name == '.gitignore':
                    continue
                if path.resolve() in explicit or _ignored_by_gitignore(path, False, rules):
                    continue
                yield path


def source_fingerprint_files(
    *,
    scan_root: Path,
    roots: list[Path],
    explicit_excludes: list[Path] | None = None,
    respect_gitignore: bool = True,
    max_text_bytes: int | None = MAX_TEXT_BYTES,
    include_pdf_text: bool = False,
    include_media_filenames: bool = True,
) -> list[Path]:
    """Return exactly the source files that can affect the generated records."""
    result: list[Path] = []
    for path in _iter_candidate_files(
        scan_root=scan_root,
        roots=roots,
        explicit_excludes=explicit_excludes,
        respect_gitignore=respect_gitignore,
    ):
        suffix = path.suffix.lower()
        if suffix in IMAGE_VIDEO_EXTENSIONS:
            if include_media_filenames:
                result.append(path)
            continue
        if suffix in BINARY_EXTENSIONS:
            continue
        if suffix == '.pdf':
            if include_pdf_text:
                result.append(path)
            elif include_media_filenames:
                result.append(path)
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if max_text_bytes is not None and size > max_text_bytes:
            continue
        if _looks_like_text(path):
            result.append(path)
    return result


def collect_records(
    *,
    scan_root: Path,
    roots: list[Path],
    topic_id: str,
    corpus_id: str,
    explicit_excludes: list[Path] | None = None,
    respect_gitignore: bool = True,
    max_text_bytes: int | None = MAX_TEXT_BYTES,
    include_pdf_text: bool = False,
    include_media_filenames: bool = True,
) -> tuple[list[dict], dict]:
    records: list[dict] = []
    media: list[str] = []
    excluded: list[str] = []

    for path in _iter_candidate_files(
        scan_root=scan_root,
        roots=roots,
        explicit_excludes=explicit_excludes,
        respect_gitignore=respect_gitignore,
    ):
        relative = _relative(path, scan_root)
        suffix = path.suffix.lower()

        if suffix in IMAGE_VIDEO_EXTENSIONS:
            if include_media_filenames:
                media.append(relative)
            continue
        if suffix in BINARY_EXTENSIONS:
            excluded.append(relative)
            continue

        if suffix == '.pdf':
            if not include_pdf_text:
                if include_media_filenames:
                    media.append(relative)
                continue
            text = _read_pdf_text(path)
            if not text.strip():
                excluded.append(relative)
                continue
        else:
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if max_text_bytes is not None and size > max_text_bytes:
                excluded.append(relative)
                continue
            if not _looks_like_text(path):
                excluded.append(relative)
                continue
            try:
                text = path.read_text(encoding='utf-8', errors='replace')
            except Exception:
                excluded.append(relative)
                continue

        records.append(
            {
                'id': f'repo:{relative}',
                'topic_id': topic_id,
                'corpus_id': corpus_id,
                'function': 'repository.file.lookup',
                'domain': 'repository_source',
                'kind': 'source_document',
                'title': relative,
                'path': relative,
                'text': f'Repository path: {relative}\n\n{text}',
            }
        )

    gitignore_note = (
        'Every recursively discovered .gitignore rule is respected.'
        if respect_gitignore
        else '.gitignore rules are intentionally ignored for this internal scan.'
    )
    media_note = (
        'Image and video files are excluded completely.'
        if not include_media_filenames
        else 'Media, image, video, and other asset files are indexed by filename only.'
    )
    records.insert(
        0,
        {
            'id': f'{topic_id}:repository-structure',
            'topic_id': topic_id,
            'corpus_id': corpus_id,
            'function': 'repository.structure',
            'domain': 'repository_structure',
            'kind': 'direct_answer',
            'title': 'Repository structure',
            'text': (
                'Repository root: '
                + Path(scan_root).name
                + '\nIncluded roots:\n'
                + '\n'.join(
                    f'- {_relative(path, scan_root)}'
                    for path in roots
                )
                + f'\nGenerated and dependency trees are excluded. {gitignore_note} {media_note}'
            ),
            'paths': [_relative(path, scan_root) for path in roots],
        },
    )

    for relative in sorted(set(media)):
        records.append(
            {
                'id': f'repo-media:{relative}',
                'topic_id': topic_id,
                'corpus_id': corpus_id,
                'function': 'repository.asset.lookup',
                'domain': 'repository_asset',
                'kind': 'filename_only',
                'title': relative,
                'path': relative,
                'text': f'Repository media/asset filename: {relative}',
            }
        )

    return records, {
        'gitignore_files': len(_read_gitignore_patterns(scan_root)) if respect_gitignore else 0,
        'media_filename_records': len(set(media)),
        'excluded_entries': len(excluded),
    }


def write_repo_rag(
    *,
    topic_id: str,
    corpus_id: str,
    pack_card_id: str = "",
    template_id: str,
    scan_root: Path,
    roots: list[Path],
    out_root: Path,
    explicit_excludes: list[Path] | None = None,
    respect_gitignore: bool = True,
    max_text_bytes: int | None = MAX_TEXT_BYTES,
    include_pdf_text: bool = False,
    include_media_filenames: bool = True,
) -> dict:
    records, stats = collect_records(
        scan_root=scan_root,
        roots=roots,
        topic_id=topic_id,
        corpus_id=corpus_id,
        explicit_excludes=explicit_excludes,
        respect_gitignore=respect_gitignore,
        max_text_bytes=max_text_bytes,
        include_pdf_text=include_pdf_text,
        include_media_filenames=include_media_filenames,
    )

    out_root.mkdir(parents=True, exist_ok=True)
    records_path = out_root / 'records.jsonl'
    records_path.write_text(
        ''.join(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n' for record in records),
        encoding='utf-8',
    )

    generated_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        'schema': 'cinterforge.rag.manifest.v1',
        'topic_id': topic_id,
        'corpus_id': corpus_id,
        'template_id': template_id,
        'record_count': len(records),
        'records_file': 'records.jsonl',
        'records_sha256': _sha256(records_path),
        'sources_file': 'sources.json',
        'generated_at': generated_at,
    }

    if pack_card_id:
        manifest['pack_card_id'] = pack_card_id

    if topic_id == 'cinter':
        publishers = {'CONV-CINTER': 'CFHELP', 'CONV-HOPE': 'HOPE'}
        if template_id not in publishers or corpus_id != 'rag.cinter':
            raise ValueError(f'Invalid Cinter repository RAG owner: {template_id}/{corpus_id}')
        manifest.update(
            {
                'rag_pack_id': corpus_id,
                'owner_template': template_id,
                'publisher': publishers[template_id],
                'game': 'cinter',
                'files': [
                    {'path': 'records.jsonl', 'kind': 'records'},
                    {'path': 'sources.json', 'kind': 'sources'},
                ],
            }
        )

    sources = {
        'schema': 'cinterforge.rag.sources.v1',
        'topic_id': topic_id,
        'corpus_id': corpus_id,
        'source_kind': 'recursive_repository_scan',
        'scan_root': Path(scan_root).name,
        'roots': [_relative(path, scan_root) for path in roots],
        **stats,
    }
    report = {
        'ok': bool(records),
        'topic_id': topic_id,
        'corpus_id': corpus_id,
        'record_count': len(records),
        'output': str(out_root),
        **stats,
    }

    for name, payload in (
        ('manifest.json', manifest),
        ('sources.json', sources),
        ('build_report.json', report),
    ):
        (out_root / name).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    return report
