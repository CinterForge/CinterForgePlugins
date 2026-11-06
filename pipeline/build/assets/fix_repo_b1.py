#!/usr/bin/env python3
"""One-time layout migration and inventory. Run from the Cinter repository root."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import csv
import io
import os
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--apply', action='store_true', help='Perform changes (default: preview only)')
args = parser.parse_args()
cinter_root = Path.cwd().resolve()
repo = cinter_root / 'CinterForge'
builds_root = cinter_root.parent / 'Builds'
plugins = repo / 'CinterForgePlugins'
svg_root = builds_root / 'Templates/SVG'
rag_root = builds_root / 'Templates/RAG'
if not plugins.is_dir() or not builds_root.is_dir() or not svg_root.is_dir():
    sys.exit('ERROR: Run from Cinter root; expected CinterForge/CinterForgePlugins and ../Builds/Templates/SVG')

def display_path(path):
    return path.relative_to(cinter_root.parent).as_posix()


moves = []
deletes = []
issues = []

# Move authored RAG content only. Keep scripts, source-code README files,
# module files, and application JSON definitions in the repository.
content_ext = {'.csv', '.tsv', '.xlsx', '.xls', '.jsonl', '.parquet', '.sqlite', '.db', '.jar', '.gz', '.log', '.zip', '.txt', '.pdf', '.md'}
code_ext = {'.py', '.js', '.ts', '.sh', '.ps1', '.json', '.yaml', '.yml', '.toml', '.html', '.css'}
rag_source = plugins / 'RAG'
if rag_source.is_dir():
    for file in sorted(rag_source.rglob('*')):
        if not file.is_file() or file.name.startswith('.') or '__pycache__' in file.parts:
            continue
        if file.suffix.lower() in content_ext and file.name.lower() != 'readme.md':
            destination_root = builds_root / 'CraftMaster/Minecraft' if file.relative_to(rag_source).parts[:2] in {('minecraft', 'logs'), ('minecraft', 'versions')} else rag_root
            moves.append((file, destination_root / (file.relative_to(rag_source).relative_to('minecraft') if destination_root != rag_root else file.relative_to(rag_source))))

# Correct the previous migration destination on an already-migrated checkout.
# Preserve files and refuse to overwrite anything in the canonical destination.
old_minecraft_root = builds_root / '.CraftMaster/Minecraft'
new_minecraft_root = builds_root / 'CraftMaster/Minecraft'
if old_minecraft_root.is_dir():
    for file in sorted(old_minecraft_root.rglob('*')):
        if file.is_file():
            moves.append((file, new_minecraft_root / file.relative_to(old_minecraft_root)))

assistants = plugins / 'Assistants'
if assistants.is_dir():
    for knowledge in sorted(assistants.glob('*/Knowledge')):
        for file in sorted(knowledge.rglob('*')):
            if not file.is_file() or file.name.startswith('.') or '__pycache__' in file.parts:
                continue
            if file.suffix.lower() in content_ext and file.name.lower() != 'readme.md':
                moves.append((file, rag_root / 'Assistants' / knowledge.parent.name / 'Knowledge' / file.relative_to(knowledge)))

# Preserve registry ZIPs before removing legacy SVG rendering artifacts.
registry_root = builds_root / 'Registry/zips'
registry_names = {'WIZCST.zip', 'POKEMN.zip', 'KONAMI.zip'}
registry_moves = []
registry_identical = []

def same_content(first, second):
    if first.stat().st_size != second.stat().st_size:
        return False
    def digest(path):
        value = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                value.update(chunk)
        return value.digest()
    return digest(first) == digest(second)

for source in sorted(svg_root.rglob('*.zip')):
    if source.name not in registry_names or 'Registry' not in source.parts:
        continue
    destination = registry_root / source.name
    if destination.is_file():
        if same_content(source, destination):
            registry_identical.append((source, destination))
        else:
            issues.append(f'REGISTRY CONFLICT (different content): {source} -> {destination}')
    elif destination.exists():
        issues.append(f'REGISTRY DESTINATION IS NOT A FILE: {destination}')
    else:
        registry_moves.append((source, destination))

registry_sources = {source for source, _ in registry_moves + registry_identical}

# SVG tree becomes SVG-only. Never modify the contents of an SVG.
svgs = sorted(svg_root.rglob('*.svg'))
for file in sorted(svg_root.rglob('*')):
    if file.is_file() and file.suffix.lower() != '.svg' and file not in registry_sources:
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
print(f'Legacy files/folders to delete: {len(selected)}')
for source, dest in registry_moves:
    print(f'MOVE REGISTRY {display_path(source)} -> {display_path(dest)}')
for source, dest in registry_identical:
    print(f'KEEP REGISTRY {display_path(dest)} (identical; remove source copy)')
for source, dest in moves:
    print(f'MOVE   {display_path(source)} -> {display_path(dest)}')
for item in selected:
    print(f'DELETE {display_path(item)}')
if (repo / 'Builds').exists():
    issues.append(f'LEGACY BUILDS DIRECTORY STILL EXISTS: {display_path(repo / "Builds")}')
if issues:
    print('\nERRORS (no changes made):')
    for issue in issues:
        print('  ' + issue)
    if args.apply:
        sys.exit(1)
if not args.apply:
    print('\nPreview complete. No migration changes made. Generating inventory report.')
else:
    print('\nApplying migration.')

if args.apply:
    # Preserve registry data before deleting legacy SVG-tree files.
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

    # Remove the old misspelled output directory once its contents are relocated.
    old_root = builds_root / '.CraftMaster'
    if old_root.is_dir():
        for directory in sorted((p for p in old_root.rglob('*') if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            try:
                directory.rmdir()
            except OSError:
                pass
        try:
            old_root.rmdir()
        except OSError:
            pass

# Record both the source repository and the external Builds tree. This report is
# generated in preview and apply modes so it can be shared before any mutation.
inventory_zip = builds_root / 'CinterForge_Directory_Inventory.zip'
rows = io.StringIO(newline='')
writer = csv.writer(rows)
writer.writerow(('path', 'type', 'size_bytes'))
file_count = 0
folder_count = 0
for tree in (repo, builds_root):
    for directory, folder_names, file_names in os.walk(tree, followlinks=False):
        folder_names.sort()
        file_names.sort()
        directory_path = Path(directory)
        writer.writerow((display_path(directory_path) + '/', 'directory', ''))
        folder_count += 1
        for filename in file_names:
            file_path = directory_path / filename
            if file_path == inventory_zip:
                continue
            if file_path.is_symlink():
                writer.writerow((display_path(file_path), 'symlink', ''))
            else:
                writer.writerow((display_path(file_path), 'file', file_path.stat().st_size))
            file_count += 1

checks = io.StringIO(newline='')
check_writer = csv.writer(checks)
check_writer.writerow(('check', 'status', 'path'))
for label, path in (
    ('External Builds', builds_root),
    ('Shared', builds_root / 'Shared'),
    ('Research', builds_root / 'Research'),
    ('SVG templates', svg_root),
    ('RAG templates', rag_root),
    ('CraftMaster Minecraft', builds_root / 'CraftMaster/Minecraft'),
    ('WIZCST registry', registry_root / 'WIZCST.zip'),
    ('POKEMN registry', registry_root / 'POKEMN.zip'),
    ('KONAMI registry', registry_root / 'KONAMI.zip'),
):
    status = 'OK' if path.exists() else 'MISSING'
    check_writer.writerow((label, status, display_path(path)))
    print(f'{status}: {label} ({display_path(path)})')
for label, path in (
    ('Legacy in-repo Builds', repo / 'Builds'),
    ('Legacy hidden CraftMaster', builds_root / '.CraftMaster'),
):
    status = 'STALE' if path.exists() else 'OK'
    check_writer.writerow((label, status, display_path(path)))
    print(f'{status}: {label} ({display_path(path)})')

inventory_zip.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(inventory_zip, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    archive.writestr('CinterForge_Directory_Inventory.csv', rows.getvalue())
    archive.writestr('Builds_Layout_Checks.csv', checks.getvalue())
print(f'Inventory report: {display_path(inventory_zip)} ({folder_count} folders, {file_count} files)')
if args.apply:
    print('Layout migration complete. Code paths and Cloudflare sync NOT changed.')
else:
    print('Preview report complete. Run with --apply to execute migration if needed.')
