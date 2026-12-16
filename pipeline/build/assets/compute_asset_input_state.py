#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

# Support direct invocation without depending on the caller's PYTHONPATH.
_CINTERFORGE_SERVER_ROOT = Path(__file__).resolve().parents[4] / "CinterForgeServer"
if str(_CINTERFORGE_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(_CINTERFORGE_SERVER_ROOT))

# Allow this script to be executed directly while importing shared build_cinterforge modules.
_BUILD_CINTERFORGE_ROOT = Path(__file__).resolve().parents[4] / "CinterForgeServer" / "cf" / "build_cinterforge"
if str(_BUILD_CINTERFORGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BUILD_CINTERFORGE_ROOT))

if str(Path(__file__).resolve().parents[3]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import hashlib
import json
from pathlib import Path

def builds_root(repo_root: Path) -> Path:
    """Delegate build-root ownership to the shared CinterFileIO service."""
    from cf.io.CinterIO import cinterforgeBuildsRootPath

    return cinterforgeBuildsRootPath(repo_root)

VOLATILE_NAMES = {'.DS_Store', 'Thumbs.db'}
VOLATILE_JSON_KEYS = {
    'generated_at', 'generated_at_utc', 'generated_at_unix',
    'updated_at', 'updated_at_utc', 'updated_at_unix',
}

from common.unicode_paths import assistant_project_entries, resolve_existing_path
from common.input_csv import family_files

def canonical_json(value):
    if isinstance(value, dict):
        return {k: canonical_json(v) for k, v in sorted(value.items()) if k not in VOLATILE_JSON_KEYS}
    if isinstance(value, list):
        return [canonical_json(v) for v in value]
    return value


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    if path.suffix.lower() == '.json':
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
            h.update(json.dumps(canonical_json(value), sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
            return h.hexdigest()
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()



def registry_manifest_digest(path: Path) -> str:
    """Return the stable publisher-data digest carried by RegistryManifest.json.

    Registry generation rewrites presentation/report metadata on every run.  Asset
    dirtiness must follow the manifest's content digest, not those volatile bytes.
    """
    if not path.is_file():
        return 'missing'
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return file_digest(path)
    if isinstance(value, dict):
        digest = value.get('digest')
        if isinstance(digest, str) and digest.strip():
            return digest.strip()
    return file_digest(path)

def add_file(h, root: Path, path: Path) -> None:
    try:
        rel = path.relative_to(root).as_posix()
    except ValueError:
        rel = path.as_posix()
    h.update(rel.encode('utf-8', errors='surrogateescape'))
    h.update(b'\0')
    if not path.is_file():
        h.update(b'missing\0')
        return
    h.update(str(path.stat().st_size).encode('ascii'))
    h.update(b'\0')
    h.update(file_digest(path).encode('ascii'))
    h.update(b'\0')


def iter_inputs(root: Path):
    if not root.is_dir():
        return
    for path in sorted(root.rglob('*'), key=lambda p: p.as_posix().lower()):
        if not path.is_file() or any(part.startswith('.') or part in VOLATILE_NAMES or part == '__MACOSX' for part in path.relative_to(root).parts):
            continue
        if '__pycache__' in path.parts:
            continue
        yield path


def tree_digest(repo_root: Path, root: Path) -> str:
    h = hashlib.sha256()
    for path in iter_inputs(root) or []:
        add_file(h, repo_root, path)
    return h.hexdigest()


def files_digest(repo_root: Path, paths: list[Path]) -> str:
    h = hashlib.sha256()
    for path in paths:
        add_file(h, repo_root, path)
    return h.hexdigest()


def compute(repo_root: Path) -> dict[str, object]:
    script_root = repo_root / 'CinterForgePlugins' / 'pipeline'
    templates_root = builds_root(repo_root) / 'Templates' / 'SVG'
    assistants_root = repo_root / 'CinterForgePlugins' / 'Assistants'

    # Hash the actual current authored and producer inputs. The SVG cutover
    # invalidates the historical retired-input fingerprint.
    aggregate = hashlib.sha256()
    files = 0
    for path in iter_inputs(templates_root) or []:
        add_file(aggregate, repo_root, path)
        files += 1

    registry_inputs = [
        builds_root(repo_root) / 'Registry' / 'Output' / 'RegistryManifest.json',
        builds_root(repo_root) / 'Registry' / 'Output' / 'Upload' / 'RegistryManifest.json',
    ]
    input_root = repo_root / 'CinterForgeServer' / 'cf' / 'build_cinterforge' / 'input'
    pack_inputs = family_files(input_root / 'CinterForge Packs')
    dlc_inputs = family_files(input_root / 'CinterForge DLCs')
    if not pack_inputs or not dlc_inputs:
        missing = []
        if not pack_inputs:
            missing.append('CinterForge Packs')
        if not dlc_inputs:
            missing.append('CinterForge DLCs')
        raise FileNotFoundError(f"Required authored CSV families missing in {input_root}: {', '.join(missing)}")
    installer_inputs = sorted(assistants_root.rglob('INSTALL-Mod.install.json'))
    generator_inputs = [
        script_root / 'build' / 'assets' / 'generate_build_assets.py',
        script_root / 'build' / 'assets' / 'select_dirty_asset_targets.py',
        repo_root / 'CinterForgeServer' / 'cf' / 'imaging' / 'svg_card_compositor.py',
        repo_root / 'CinterForgeServer' / 'cf' / 'imaging' / 'svg_template_controls.py',
        repo_root / 'CinterForgeServer' / 'cf' / 'io' / 'CinterUCI.py',
    ]
    fixed_inputs = registry_inputs + pack_inputs + dlc_inputs + installer_inputs + generator_inputs + [
        builds_root(repo_root) / 'Packs' / 'Built' / 'cinterforge_dlcs.json',
        builds_root(repo_root) / 'Steam' / 'SteamPipe' / 'PlugIns' / 'generative_models.json',
        repo_root / 'CinterForgeWebApp' / 'data' / 'generative_models.json',
    ]
    for path in fixed_inputs:
        add_file(aggregate, repo_root, path)
        files += 1

    from pipeline.build.models.compute_dlc_state import compute as compute_dlc_state
    dlc_digest = str(compute_dlc_state(repo_root).get('digest') or '')
    if not dlc_digest:
        raise RuntimeError("DLC state producer returned no digest")
    aggregate.update(b'dlc-state\0')
    aggregate.update(dlc_digest.encode('utf-8', errors='replace'))
    aggregate.update(b'\0')

    # Track authored templates by the canonical SVG template IDs, not removed PSD files.
    # Each SVG is a separately watched template input.
    template_components: dict[str, str] = {}
    template_paths: dict[str, Path] = {}
    if templates_root.is_dir():
        for svg in sorted(templates_root.rglob('*.svg'), key=lambda p: p.as_posix().casefold()):
            if not svg.is_file() or any(part.startswith('.') or part == '__MACOSX' for part in svg.relative_to(templates_root).parts):
                continue
            template_id = svg.stem
            previous = template_paths.get(template_id.casefold())
            if previous is not None:
                raise RuntimeError(
                    f'Duplicate template ID {template_id!r} in Templates/SVG: '
                    f'{previous} and {svg}'
                )
            template_paths[template_id.casefold()] = svg
            # Include the repository-relative path as well as file contents so a
            # template move between Assistant owners is a real watched change.
            template_components[template_id] = files_digest(repo_root, [svg])

    # Assistant projects are authored plugin folders, not necessarily metadata
    # projects. Their CONV template definitions live in PluginCode. Never require
    # generated Assistant.json/Templates.json merely to fingerprint asset inputs.
    assistant_rag_components: dict[str, str] = {}
    rag_root = builds_root(repo_root) / 'RAG'
    rag_digest = tree_digest(repo_root, rag_root) if rag_root.is_dir() else 'missing'

    for entry in assistant_project_entries(repo_root):
        if not entry['available']:
            continue
        assistant_dir = Path(entry['path'])
        plugin_code = assistant_dir / 'PluginCode'
        if not plugin_code.is_dir():
            continue
        for definition in sorted(plugin_code.glob('CONV-*.template.json')):
            try:
                payload = json.loads(definition.read_text(encoding='utf-8'))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(f'Invalid conversation template {definition}: {exc}') from exc
            if not isinstance(payload, dict):
                raise RuntimeError(f'Conversation template must be an object: {definition}')
            template_id = str(payload.get('id') or '').strip()
            if template_id != definition.name.removesuffix('.template.json'):
                raise RuntimeError(f'Conversation template ID mismatch: {definition}')
            if template_id in assistant_rag_components:
                raise RuntimeError(f'Duplicate conversation template ID: {template_id}')
            # A shared RAG digest deliberately over-invalidates CONV templates,
            # rather than guessing an Assistant ID absent from authored metadata.
            assistant_rag_components[template_id] = rag_digest
            aggregate.update(b'assistant-rag\0')
            aggregate.update(template_id.encode('utf-8'))
            aggregate.update(b'\0')
            aggregate.update(rag_digest.encode('ascii'))
            aggregate.update(b'\0')

    registry_digest = registry_manifest_digest(registry_inputs[0])
    upload_registry_digest = registry_manifest_digest(registry_inputs[1])
    components = {
        'templates': template_components,
        'assistant_rags': assistant_rag_components,
        # Stable publisher-data identity.  Do not use the rewritten manifest bytes.
        'registry_manifest_digest': registry_digest,
        'registry_upload_manifest_digest': upload_registry_digest,
        # Retained for state-file readability/backward compatibility only.
        'registry': files_digest(repo_root, [registry_inputs[0], registry_inputs[1]]),
        'dlc': files_digest(repo_root, dlc_inputs) + ':' + dlc_digest,
        'pack_definitions': files_digest(repo_root, pack_inputs + installer_inputs),
        'generator': files_digest(repo_root, generator_inputs),
    }
    return {
        'schema': 'cinterforge.asset-input-state.v2',
        'digest': aggregate.hexdigest(),
        'files': files,
        'dlc_digest': dlc_digest,
        'components': components,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo-root', required=True)
    parser.add_argument('--output')
    args = parser.parse_args()
    state = compute(Path(args.repo_root).resolve())
    text = json.dumps(state, indent=2, sort_keys=True) + '\n'
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding='utf-8')
    else:
        print(state['digest'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
