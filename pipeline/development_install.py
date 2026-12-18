"""Install verified, prepared Plugins payloads for full local development only.

No publication, entitlement grant or model inference occurs here. The owner
producers prepare model weights and indexes; the existing tokenizer installer
may acquire the pinned tokenizer if it is missing. Runtime paths are native.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import tempfile

from pipeline.build.models import model_pipeline
from pipeline.payloads import converter_sources


def digest(path: Path) -> str:
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def checked_path(root: Path, relative: Path) -> Path:
    if relative.is_absolute() or not relative.parts or any(
            part in ('', '.', '..') or part.startswith('.') for part in relative.parts):
        raise ValueError(f'Unsafe payload path: {relative}')
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise RuntimeError(f'Symlink in native development payload: {path}')
    return path


def copy_verified(source: Path, target: Path, scratch: Path) -> bool:
    if not source.is_file() or source.is_symlink() or not source.stat().st_size:
        raise RuntimeError(f'Missing or unsafe prepared payload: {source}')
    expected = digest(source)
    if target.is_file() and target.stat().st_size == source.stat().st_size and digest(target) == expected:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='DevPayload-', dir=scratch) as work:
        candidate = Path(work) / target.name
        shutil.copyfile(source, candidate)
        if digest(candidate) != expected:
            raise RuntimeError(f'Development payload copy verification failed: {target}')
        os.replace(candidate, target)
    return True


def install_prepared(repo: Path, builds: Path, native: Path) -> dict:
    # Validate the entire prepared inventory before copying any member.
    models = [(row, model_pipeline.catalog_model_files(builds, row))
              for row in model_pipeline.entries()]
    databases = converter_sources(repo)
    if not databases:
        raise RuntimeError('Converter provider catalog is empty')
    for provider, relative in databases.items():
        source = builds / 'Databases' / relative
        if not source.is_file() or source.is_symlink() or source.stat().st_size < 4096:
            raise RuntimeError(f'Missing prepared {provider} database: {source}; run Plugins setup dev')
        with source.open('rb') as stream:
            if stream.read(16) != b'SQLite format 3\x00':
                raise RuntimeError(f'Invalid prepared SQLite database: {source}')
    scratch = checked_path(native, Path('Intermediates'))
    scratch.mkdir(parents=True, exist_ok=True)
    checked_path(native, Path('Models/BuiltIn/pleias-rag-1b-q4_k_m/tokenizer.json'))
    checked_path(native, Path('Models/BuiltIn/pleias-rag-1b-q4_k_m/tokenizer-receipt.json'))
    tokenizer = model_pipeline.install_pleias_tokenizer(native)
    tokenizer_receipt = tokenizer.with_name('tokenizer-receipt.json')
    changed = 0
    model_ids = []
    for row, files in models:
        identity = row['ID']
        section = 'BuiltIn' if row['BuiltIn Owner'] == 'Cinter' else 'Downloaded'
        relative_root = Path('Models') / section / identity
        checked_path(native, relative_root)
        if row['BuiltIn Owner'] == 'Cinter':
            # Preserve the one existing authoritative Q4 installation contract.
            for name in files:
                checked_path(native, relative_root / name)
            model_pipeline.stage_cinter_model(builds, native)
        else:
            # Publish the acquisition receipt last. No release packaging or
            # source download is performed by this developer-only promotion.
            for name, source in files.items():
                if name == 'cinterforge-model.json':
                    continue
                changed += copy_verified(source, checked_path(native, relative_root / name), scratch)
            if row['Precision']:
                for source in (tokenizer, tokenizer_receipt):
                    changed += copy_verified(source, checked_path(native, relative_root / source.name), scratch)
            receipt = files['cinterforge-model.json']
            changed += copy_verified(receipt, checked_path(native, relative_root / receipt.name), scratch)
        model_ids.append(identity)
        print(f'[Plugins dev] verified model {identity}: {native / relative_root}', flush=True)
    for provider, relative in databases.items():
        source = builds / 'Databases' / relative
        target = checked_path(native, Path('DataSources') / relative)
        changed += copy_verified(source, target, scratch)
        print(f'[Plugins dev] verified database {provider}: {target}', flush=True)
    return {'models': model_ids, 'databases': list(databases), 'changed_files': changed, # Optional models and databases; Q4 has its own receipt.
            'inference_verified': False}
