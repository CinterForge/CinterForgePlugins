#!/usr/bin/env python3
"""One-time source/content layout migration. Run from the Cinter repository root."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--apply', action='store_true', help='Perform changes (default: preview only)')
args = parser.parse_args()
repo = Path.cwd() / 'CinterForge'
plugins = repo / 'CinterForgePlugins'
svg_root = repo / 'Builds/Templates/SVG'
rag_root = repo / 'Builds/Templates/RAG'
if not plugins.is_dir() or not svg_root.is_dir():
    sys.exit('ERROR: Run from Cinter root; expected CinterForge/CinterForgePlugins and Builds/Templates/SVG')

moves = []
deletes = []
issues = []

# Move authored RAG content only. Keep scripts, source-code README files,
# module files, and application JSON definitions in the repository.
content_ext = {'.csv', '.tsv', '.xlsx', '.xls', '.jsonl', '.parquet', '.sqlite', '.db', '.jar', '.gz', '.zip', '.txt', '.pdf', '.md'}
code_ext = {'.py', '.js', '.ts', '.sh', '.ps1', '.json', '.yaml', '.yml', '.toml', '.html', '.css'}
rag_source = plugins / 'RAG'
if rag_source.is_dir():
    for file in sorted(rag_source.rglob('*')):
        if not file.is_file() or file.name.startswith('.') or '__pycache__' in file.parts:
            continue
        if file.suffix.lower() in content_ext and file.name.lower() != 'readme.md':
            moves.append((file, rag_root / 'RAG' / file.relative_to(rag_source)))

assistants = plugins / 'Assistants'
if assistants.is_dir():
    for knowledge in sorted(assistants.glob('*/Knowledge')):
        for file in sorted(knowledge.rglob('*')):
            if not file.is_file() or file.name.startswith('.') or '__pycache__' in file.parts:
                continue
            if file.suffix.lower() in content_ext and file.name.lower() != 'readme.md':
                moves.append((file, rag_root / 'Assistants' / knowledge.parent.name / 'Knowledge' / file.relative_to(knowledge)))

# Registry archives are data, not legacy SVG rendering artifacts. Preserve them
# in the existing registry output location, and never overwrite differing data.
registry_root = repo / 'Builds/Registry/zips'
registry_names = {'WIZCST.zip', 'POKEMN.zip', 'KONAMI.zip'}
registry_moves = []
registry_identical = []

def same_content(first, second):
    if first.stat().st_size != second.stat().st_size:
        return False
    def digest(path):
        hash_value = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                hash_value.update(chunk)
        return hash_value.digest()
    return digest(first) == digest(second)

for source in sorted(svg_root.rglob('*.zip')):
    if source.name not in registry_names or 'Registry' not in source.parts:
        continue
    destination = registry_root / source.name
    if destination.is_file():
        if same_content(source, destination):
            registry_identical.append((source, destination))
        else:
            issues.append(f'REGISTRY CONFLICT (different content, will not overwrite): {source} -> {destination}')
    elif destination.exists():
        issues.append(f'REGISTRY DESTINATION IS NOT A FILE: {destination}')
    else:
        registry_moves.append((source, destination))

# SVG tree becomes SVG-only. Never modify the contents of an SVG.
svgs = sorted(svg_root.rglob('*.svg'))
for file in sorted(svg_root.rglob('*')):
    if file.is_file() and file.suffix.lower() != '.svg':
        if file in {src for src, _ in registry_moves} or file in {src for src, _ in registry_identical}:
            continue
        deletes.append(file)

# Delete template PSDs and matching JSON. Preserve JSON definitions in PluginCode,
# Pack manifests, and other application configuration.
psds = sorted(plugins.rglob('*.psd'))
for psd in psds:
    deletes.append(psd)
    json_file = psd.with_suffix('.json')
    if json_file.is_file():
        deletes.append(json_file)
    for folder in (psd.parent / psd.stem / 'textures', psd.parent / (psd.stem + '_textures')):
        if folder.is_dir():
            deletes.append(folder)

# Other legacy texture directories within template source locations.
for folder in sorted(assistants.rglob('*')) if assistants.is_dir() else []:
    if folder.is_dir() and folder.name.lower() in {'textures', 'layers'} and 'PluginCode' not in folder.parts:
        deletes.append(folder)

# Reject conflicting destinations, including case-insensitive collisions.
seen = {}
for source, dest in moves:
    key = str(dest).casefold()
    if key in seen:
        issues.append(f'DUPLICATE destination: {dest} from {source} and {seen[key]}')
    seen[key] = source
    if dest.exists():
        issues.append(f'DESTINATION ALREADY EXISTS (will not overwrite): {dest}')

# Avoid nested duplicate deletions and protect all RAG move sources.
move_sources = {src for src, _ in moves}
deletes = sorted(set(deletes), key=lambda p: (len(p.parts), str(p)))
selected = []
for item in deletes:
    if any(parent == item or parent in item.parents for parent in selected):
        continue
    if item in move_sources or (item.is_dir() and any(item in p.parents for p in move_sources)):
        issues.append(f'DELETION overlaps RAG content move: {item}')
        continue
    selected.append(item)

print(f'MODE: {"APPLY" if args.apply else "PREVIEW ONLY"}')
print(f'Canonical SVGs retained: {len(svgs)}')
print(f'RAG files to move: {len(moves)}')
print(f'Registry ZIPs to move: {len(registry_moves)}; identical copies already present: {len(registry_identical)}')
print(f'Legacy files/folders to delete: {len(selected)}')
for source, dest in registry_moves:
    print(f'MOVE REGISTRY {source.relative_to(repo)} -> {dest.relative_to(repo)}')
for source, dest in registry_identical:
    print(f'KEEP REGISTRY {dest.relative_to(repo)} (identical to {source.relative_to(repo)}; source copy will be removed)')
for source, dest in moves:
    print(f'MOVE   {source.relative_to(repo)} -> {dest.relative_to(repo)}')
for item in selected:
    print(f'DELETE {item.relative_to(repo)}')
if issues:
    print('\nERRORS (no changes made):')
    for issue in issues:
        print('  ' + issue)
    sys.exit(1)
if not args.apply:
    print('\nPreview complete. Run with --apply to execute.')
    sys.exit(0)

# Preserve registry archives before cleaning the SVG-only tree.
for source, dest in registry_moves:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        sys.exit(f'ERROR: Registry destination appeared during migration: {dest}')
    shutil.move(str(source), str(dest))
for source, dest in registry_identical:
    if not dest.is_file() or not same_content(source, dest):
        sys.exit(f'ERROR: Registry destination changed during migration: {dest}')
    source.unlink()

# Move content before any deletion; no overwrites.
for source, dest in moves:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(dest))
for item in selected:
    if item.is_dir():
        shutil.rmtree(item)
    elif item.exists():
        item.unlink()

# Remove empty directories left behind without touching source files.
for base in (rag_source, assistants, svg_root):
    if base.exists():
        for directory in sorted((p for p in base.rglob('*') if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            try:
                directory.rmdir()
            except OSError:
                pass

print('\nLayout migration complete. Code paths and Cloudflare sync NOT changed.')
