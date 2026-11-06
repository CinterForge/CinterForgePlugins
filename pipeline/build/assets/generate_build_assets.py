#!/usr/bin/env python3
"""
generate_build_assets.py

Build-time CinterForge content generator.

This script owns work that used to happen opportunistically during
initializeServer(): PSD/template card generation, pack assembly, and product
metadata cards that are derived from build manifests.  It is intentionally safe
to run repeatedly from both macOS and Windows build wrappers; files are only
rewritten when their source inputs are newer or their content changes.
"""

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

import argparse
import csv
import hashlib
import json
import mimetypes
import os
import re
from pathlib import Path
from common.input_csv import family_exists, load_csv_workbook
import shutil
import subprocess
import sys
from datetime import datetime
from typing import Any
import zipfile

SCRIPT_DIR = Path(__file__).resolve().parent
SERVER_DIR = SCRIPT_DIR.parents[3] / "CinterForgeServer"
REPO_ROOT_DEFAULT = SCRIPT_DIR.parents[3]


def builds_root(repo_root: Path) -> Path:
    """Delegate build-root ownership to the shared CinterFileIO service."""
    from cf.io.CinterIO import cinterforgeBuildsRootPath

    return cinterforgeBuildsRootPath(repo_root)

# Make this script runnable directly from the build folder without relying on a
# caller-provided PYTHONPATH.
for candidate in (str(SERVER_DIR), str(REPO_ROOT_DEFAULT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from common.unicode_paths import assistant_project_entries, resolve_existing_path

# CinterForge/PSD dependencies are imported lazily.  Setup uses this script only
# to package Research/Examples, and that path should not require psd_tools/Pillow.
_CINTER_HELPERS_LOADED = False
psd_to_json = None
UCI = None
writeEXIF = None
_copy_if_newer = None
_safe_mtime = None
_should_rebuild_template_zip = None
_should_regenerate_template_json = None
_template_runtime_asset_paths = None
cinterforge_safe_uci_identifier = None
hydrate_template_json_metadata = None
_get_cached_embedded_json_blobs = None


def _load_cinter_build_helpers() -> None:
    global _CINTER_HELPERS_LOADED
    global psd_to_json, UCI, writeEXIF
    global _copy_if_newer, _safe_mtime, _should_rebuild_template_zip, _should_regenerate_template_json, _template_runtime_asset_paths
    global cinterforge_safe_uci_identifier, hydrate_template_json_metadata, _get_cached_embedded_json_blobs
    if _CINTER_HELPERS_LOADED:
        return
    try:
        from cf.imaging.cinter_psd import psd_to_json as _psd_to_json
        from cf.io.CinterUCI import UCI as _UCI, writeEXIF as _writeEXIF, get_cached_embedded_json_blobs as _get_cached_embedded_json_blobs_fn
        from cf.io.CinterFileIO import (
            _copy_if_newer as _copy_if_newer_fn,
            _safe_mtime as _safe_mtime_fn,
            _should_rebuild_template_zip as _should_rebuild_template_zip_fn,
            _should_regenerate_template_json as _should_regenerate_template_json_fn,
            _template_runtime_asset_paths as _template_runtime_asset_paths_fn,
            cinterforge_safe_uci_identifier as _safe_identifier_fn,
            hydrate_template_json_metadata as _hydrate_template_json_metadata_fn,
        )
    except Exception as exc:
        fail(f"CinterForge build helpers unavailable. Run setup/install requirements first. Detail: {exc}")
    psd_to_json = _psd_to_json
    UCI = _UCI
    writeEXIF = _writeEXIF
    _copy_if_newer = _copy_if_newer_fn
    _safe_mtime = _safe_mtime_fn
    _should_rebuild_template_zip = _should_rebuild_template_zip_fn
    _should_regenerate_template_json = _should_regenerate_template_json_fn
    _template_runtime_asset_paths = _template_runtime_asset_paths_fn
    cinterforge_safe_uci_identifier = _safe_identifier_fn
    hydrate_template_json_metadata = _hydrate_template_json_metadata_fn
    _get_cached_embedded_json_blobs = _get_cached_embedded_json_blobs_fn
    _CINTER_HELPERS_LOADED = True


def log(message: str) -> None:
    print(f"[generate_build_assets] {message}", flush=True)


def fail(message: str) -> None:
    print(f"[generate_build_assets] ERROR: {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)




_ASSISTANT_TEMPLATE_SOURCE_CACHE: dict[str, dict[str, object]] | None = None


def _ensure_interactive_fiction_template_source_registration(repo_root: Path) -> None:
    """Compatibility hook; Agatha is now an ordinary declared Assistant project.

    Template ownership comes from CinterForgePlugins/Assistants/Agatha Assistant/
    Templates.json via _sync_declared_assistant_template_sources().
    """
    return

def _sync_declared_assistant_template_sources(repo_root: Path) -> None:
    """Register authored PSDs directly from available Assistant projects.

    Assistant-root Templates.json is not part of the current project contract.
    Builds is generated output and must never be scanned for authored inputs.
    The generated source manifest is a routing index, not a source of truth.
    """
    manifest_path = builds_root(repo_root) / "Manifest" / "assistant_template_sources.json"
    project_entries = assistant_project_entries(repo_root)
    authored_rows: list[dict[str, object]] = []
    seen_paths: set[str] = set()

    for entry in project_entries:
        if not bool(entry.get("available")):
            continue
        project = resolve_existing_path(Path(entry["path"]))
        if not project.is_dir():
            fail(f"Declared Assistant project directory is missing: {project}")
        assistant_id = str(entry.get("assistant_id") or "").strip()
        if not assistant_id:
            fail(f"Assistant project has no declared assistant_id: {project}")

        for psd in sorted(project.rglob("*.psd"), key=lambda item: item.as_posix().casefold()):
            if any(part.startswith("._") for part in psd.relative_to(project).parts):
                continue
            resolved = psd.resolve()
            key = str(resolved).casefold()
            if key in seen_paths:
                continue
            seen_paths.add(key)
            if not resolved.is_relative_to(project.resolve()):
                fail(f"Assistant template escapes its owning project: {psd}")
            authored_rows.append({
                "assistant_id": assistant_id,
                "assistant_name": project.name,
                "kind": "assistant_local",
                "source_path": (Path(repo_root.name) / resolved.relative_to(repo_root)).as_posix()
                    if resolved.is_relative_to(repo_root) else str(resolved),
                "project_path": (Path(repo_root.name) / project.relative_to(repo_root)).as_posix()
                    if project.is_relative_to(repo_root) else str(project),
                "output_stem": psd.stem,
            })

    # Keep registrations belonging to unavailable optional external projects,
    # but never use generated Builds paths as a discovery mechanism.
    previous_rows: list[object] = []
    if manifest_path.is_file():
        previous = _safe_json_load(manifest_path)
        if not isinstance(previous, dict) or not isinstance(previous.get("sources"), list):
            fail(f"Assistant template source manifest is invalid: {manifest_path}")
        previous_rows = previous["sources"]

    available_ids = {
        str(entry.get("assistant_id") or "").strip().casefold()
        for entry in project_entries if bool(entry.get("available"))
    }
    for row in previous_rows:
        if not isinstance(row, dict):
            fail(f"Assistant template source manifest contains an invalid row: {manifest_path}")
        if str(row.get("assistant_id") or "").strip().casefold() in available_ids:
            continue
        raw_path = str(row.get("source_path") or "").strip()
        if not raw_path:
            continue
        source = Path(raw_path)
        if not source.is_absolute():
            source = repo_root.parent / source
        # Retain only external authored project inputs. Generated Builds snapshots
        # and unrelated filesystem paths are never sources of truth.
        if source.is_file() and source.resolve().is_relative_to(
            (repo_root / "CinterForgePlugins" / "Assistants").resolve()
        ):
            authored_rows.append(row)

    payload = {"schema": "cinterforge.assistant-template-sources.v1", "sources": authored_rows}
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if not manifest_path.is_file() or manifest_path.read_text(encoding="utf-8") != serialized:
        manifest_path.write_text(serialized, encoding="utf-8")
        global _ASSISTANT_TEMPLATE_SOURCE_CACHE
        _ASSISTANT_TEMPLATE_SOURCE_CACHE = None
        log(f"indexed authored Assistant templates: assistants={len(available_ids)} psds={len(authored_rows)}")


def _index_staged_assistant_template_sources(repo_root: Path) -> None:
    """Ensure every staged Assistant PSD is represented in the generated source index.

    ``Builds/Templates/Input/AssistantTemplates`` is the restored/published source
    snapshot used by Update Artwork.  ``assistant_template_sources.json`` is only
    a generated routing/index file and must never be allowed to lag behind that
    snapshot.  Earlier code rebuilt rows only from each Assistant ``Templates.json``;
    that fails when the published source-template package legitimately contains a
    newer explicitly-owned PSD before the project metadata/index has been refreshed.

    This reconciliation is deterministic and ownership-safe: staged PSDs are added
    only when their top-level Assistant folder can be mapped to an available Assistant
    project or to an already-declared manifest owner (the latter covers generated
    specialist sources such as Interactive Fiction).  Unknown top-level folders still
    fail loudly instead of being silently adopted.
    """
    manifest_path = builds_root(repo_root) / "Manifest" / "assistant_template_sources.json"
    staged_root = builds_root(repo_root) / "Templates" / "Input" / "AssistantTemplates"
    if not staged_root.is_dir():
        return

    payload: dict[str, object] = {"schema": "cinterforge.assistant-template-sources.v1", "sources": []}
    if manifest_path.is_file():
        loaded = _safe_json_load(manifest_path)
        if not isinstance(loaded, dict):
            fail(f"Assistant template source manifest is not an object: {manifest_path}")
        payload = dict(loaded)
    raw_sources = payload.get("sources")
    if raw_sources is None:
        raw_sources = []
    if not isinstance(raw_sources, list):
        fail(f"Assistant template source manifest has no sources list: {manifest_path}")

    # Resolve existing rows once so we can preserve their authored ownership metadata.
    represented: dict[str, dict[str, object]] = {}
    owner_by_folder: dict[str, dict[str, object]] = {}
    normalized_rows: list[object] = list(raw_sources)
    for row in raw_sources:
        if not isinstance(row, dict):
            continue
        raw_path = str(row.get("source_path") or "").strip()
        if not raw_path:
            continue
        path = Path(raw_path)
        if not path.is_absolute():
            path = repo_root.parent / path
        path = resolve_existing_path(path)
        represented[str(path.resolve(strict=False)).casefold()] = row
        try:
            rel = path.resolve(strict=False).relative_to(staged_root.resolve())
        except ValueError:
            continue
        if not rel.parts:
            continue
        owner_by_folder.setdefault(rel.parts[0].casefold(), {
            "assistant_id": str(row.get("assistant_id") or "").strip(),
            "assistant_name": str(row.get("assistant_name") or rel.parts[0]).strip() or rel.parts[0],
            "kind": str(row.get("kind") or "builds").strip() or "builds",
            "project_path": str(row.get("project_path") or "").strip(),
        })

    # Prefer live Assistant project metadata whenever that project is available.
    # Optional external Assistants are special: a clean maintainer/consumer machine may
    # not have their external volume mounted, while the published source-template
    # snapshot can still legitimately contain their PSDs.  The Assistant project
    # catalog is authoritative ownership metadata even when such an optional project
    # is unavailable, so retain enough identity to index those staged PSDs safely.
    for entry in assistant_project_entries(repo_root):
        available = bool(entry.get("available"))
        optional = bool(entry.get("optional"))
        project = Path(entry["path"] if available else entry.get("requested") or entry["path"])
        assistant_name = project.name
        assistant_id = str(entry.get("assistant_id") or "").strip()
        if not available:
            if not optional or not assistant_id:
                continue
            owner_by_folder[assistant_name.casefold()] = {
                "assistant_id": assistant_id,
                "assistant_name": assistant_name,
                "kind": str(entry.get("kind") or "external").strip() or "external",
                "project_path": str(entry.get("relative") or "").strip(),
            }
            log(
                "using declared ownership for unavailable optional Assistant template source: "
                f"assistant={assistant_id} folder={assistant_name}"
            )
            continue
        templates_path = project / "Templates.json"
        if templates_path.is_file():
            manifest = _safe_json_load(templates_path)
            if isinstance(manifest, dict):
                assistant_id = str(manifest.get("assistant_id") or assistant_id).strip()
                source = manifest.get("template_source")
                kind = str(source.get("kind") or "builds").strip() if isinstance(source, dict) else "builds"
            else:
                kind = "builds"
        else:
            kind = str(entry.get("kind") or "builds").strip() or "builds"
        if not assistant_id:
            assistant_id = assistant_name.removesuffix(" Assistant").strip().casefold().replace(" ", "-")
        project_text = (Path(repo_root.name) / project.relative_to(repo_root)).as_posix() \
            if project.is_relative_to(repo_root) else (project.relative_to(repo_root.parent).as_posix() \
            if project.is_relative_to(repo_root.parent) else str(project))
        owner_by_folder[assistant_name.casefold()] = {
            "assistant_id": assistant_id,
            "assistant_name": assistant_name,
            "kind": kind,
            "project_path": project_text,
        }

    added: list[str] = []
    unknown_roots: set[str] = set()
    for psd in sorted(staged_root.rglob("*.psd"), key=lambda path: path.as_posix().casefold()):
        rel = psd.relative_to(staged_root)
        if any(part == ".DS_Store" or part.startswith("._") for part in rel.parts):
            continue
        key = str(psd.resolve()).casefold()
        if key in represented:
            continue
        if not rel.parts:
            continue
        assistant_root = rel.parts[0]
        owner = owner_by_folder.get(assistant_root.casefold())
        if owner is None:
            unknown_roots.add(assistant_root)
            continue
        project_path = str(owner.get("project_path") or "").strip()
        if not project_path:
            # A staged specialist source may have ownership from an existing row but
            # no project tree.  Its PSD folder itself is the safe companion fallback.
            project_path = (Path(repo_root.name) / psd.parent.relative_to(repo_root)).as_posix()
        row = {
            "assistant_id": str(owner.get("assistant_id") or "").strip(),
            "assistant_name": str(owner.get("assistant_name") or assistant_root).strip() or assistant_root,
            "kind": str(owner.get("kind") or "builds").strip() or "builds",
            "source_path": (Path(repo_root.name) / psd.relative_to(repo_root)).as_posix(),
            "project_path": project_path,
            "output_stem": psd.stem,
        }
        normalized_rows.append(row)
        represented[key] = row
        added.append(psd.name)

    if unknown_roots:
        fail(
            "Staged Assistant template folder(s) have no ownership metadata and cannot "
            "be indexed safely: " + ", ".join(sorted(unknown_roots, key=str.casefold))
        )

    if not added:
        return
    payload["sources"] = normalized_rows
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    global _ASSISTANT_TEMPLATE_SOURCE_CACHE
    _ASSISTANT_TEMPLATE_SOURCE_CACHE = None
    log(
        "indexed staged Assistant template source registration(s): "
        f"count={len(added)} files={', '.join(sorted(added, key=str.casefold))}"
    )


def _reconcile_stale_staged_assistant_template_sources(repo_root: Path) -> None:
    """Remove stale manifest rows for PSDs no longer present in the staged source tree.

    ``assistant_template_sources.json`` is generated build metadata.  The actual
    staged source tree under ``Builds/Templates/Input/AssistantTemplates`` is the
    authoritative snapshot restored by setup.  If a PSD was removed upstream, a
    stale manifest row must not make every unrelated artwork update fail before
    dirty-target selection can even run.

    We only prune rows whose declared source is inside that staged AssistantTemplates
    tree and whose file is now absent.  External/authoritative project paths keep the
    existing fail-loud behavior.  Conversely, PSDs that *do* exist in the staged tree
    but are missing from the manifest are still rejected later as registration errors.
    """
    manifest_path = builds_root(repo_root) / "Manifest" / "assistant_template_sources.json"
    if not manifest_path.is_file():
        return
    payload = _safe_json_load(manifest_path)
    if not isinstance(payload, dict):
        fail(f"Assistant template source manifest is not an object: {manifest_path}")
    rows = payload.get("sources")
    if not isinstance(rows, list):
        fail(f"Assistant template source manifest has no sources list: {manifest_path}")

    staged_root = (builds_root(repo_root) / "Templates" / "Input" / "AssistantTemplates").resolve()
    kept: list[object] = []
    removed: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            kept.append(row)
            continue
        raw = str(row.get("source_path") or "").strip()
        if not raw:
            kept.append(row)
            continue
        path = Path(raw)
        if not path.is_absolute():
            path = repo_root.parent / path
        path = path.resolve()
        try:
            path.relative_to(staged_root)
            is_staged = True
        except ValueError:
            is_staged = False
        if is_staged and not path.is_file():
            removed.append(path.name)
            continue
        kept.append(row)

    if not removed:
        return
    payload["sources"] = kept
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    global _ASSISTANT_TEMPLATE_SOURCE_CACHE
    _ASSISTANT_TEMPLATE_SOURCE_CACHE = None
    log(
        "pruned stale staged Assistant template source registration(s): "
        + ", ".join(sorted(removed, key=str.casefold))
    )


def _assistant_template_source_records(repo_root: Path) -> list[dict[str, object]]:
    """Load the resolved Assistant template source manifest supplied by the caller.

    The manifest is authoritative after CinterForgePlugins/Templates was removed.
    Every PSD basename must be unique because spreadsheet rows still identify PSDs
    by their authored filename.
    """
    _ensure_interactive_fiction_template_source_registration(repo_root)
    _sync_declared_assistant_template_sources(repo_root)
    manifest_value = os.environ.get("CINTERFORGE_ASSISTANT_TEMPLATE_SOURCES", "").strip()
    if not manifest_value:
        candidate = builds_root(repo_root) / "Manifest" / "assistant_template_sources.json"
        if not candidate.is_file():
            return []
        manifest_path = candidate
    else:
        manifest_path = Path(manifest_value).expanduser().resolve()
    if not manifest_path.is_file():
        fail(f"Assistant template source manifest not found: {manifest_path}")
    payload = _safe_json_load(manifest_path)
    rows = payload.get("sources") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        fail(f"Assistant template source manifest has no sources list: {manifest_path}")
    result=[]
    for row in rows:
        if not isinstance(row, dict):
            fail(f"Assistant template source manifest contains a non-object source row: {manifest_path}")
        source_path = Path(str(row.get("source_path") or ""))
        if not source_path.is_absolute():
            source_path = repo_root.parent / source_path
        source_path = resolve_existing_path(source_path)
        project_path = Path(str(row.get("project_path") or ""))
        if not project_path.is_absolute():
            project_path = repo_root.parent / project_path
        project_path = resolve_existing_path(project_path)
        normalized=dict(row)
        normalized["source_path_resolved"] = source_path
        normalized["project_path_resolved"] = project_path
        result.append(normalized)
    return result

def _assistant_template_source_index(repo_root: Path) -> dict[str, dict[str, object]]:
    global _ASSISTANT_TEMPLATE_SOURCE_CACHE
    if _ASSISTANT_TEMPLATE_SOURCE_CACHE is not None:
        return _ASSISTANT_TEMPLATE_SOURCE_CACHE
    index: dict[str, dict[str, object]] = {}
    for row in _assistant_template_source_records(repo_root):
        path = row["source_path_resolved"]
        key = Path(path).name.casefold()
        if key in index:
            fail(f"Duplicate Assistant PSD filename in source manifest: {Path(path).name}")
        index[key] = row
    _ASSISTANT_TEMPLATE_SOURCE_CACHE = index
    return index

def _resolve_assistant_psd_by_filename(repo_root: Path, filename: str) -> Path | None:
    """Resolve one authored PSD only through the Assistant source manifest.

    The generated Assistant source manifest is authoritative.  A PSD that exists
    in the staged AssistantTemplates mirror but is not registered is a build
    configuration error, not an alternate discovery path.  Silently accepting
    such files hides a broken Assistant registration and lets published assets
    diverge from the declared Assistant project catalog.
    """
    basename = Path(filename).name
    key = basename.casefold()
    row = _assistant_template_source_index(repo_root).get(key)
    if row:
        path = Path(row["source_path_resolved"])
        if not path.is_file():
            fail(f"Declared Assistant template PSD is missing: {path}")
        return path

    return None


def _resolve_source_routing_psd(
    repo_root: Path,
    manifest_path: Path,
    template_id: str,
    relative_path: Path,
) -> Path:
    """Resolve a source-card routing PSD without coupling it to PluginCode.

    Assistant projects are authoritative for PSD placement.  A routing manifest
    stays beside its JavaScript/JSON plugin metadata, but its ``template_path``
    is matched first against the Assistant source manifest by filename/output
    identity.  Only genuinely legacy, non-Assistant manifests fall back to a
    path beside the routing manifest.
    """
    index = _assistant_template_source_index(repo_root)
    filename_key = relative_path.name.casefold()
    row = index.get(filename_key)

    if row is None:
        # Be tolerant of a manifest that omits/renames template_path while still
        # declaring the authoritative template_id.  output_stem is unique by
        # contract in assistant_template_sources.json.
        matches = [
            candidate
            for candidate in index.values()
            if str(candidate.get("output_stem") or "").casefold()
            == template_id.casefold()
        ]
        if len(matches) > 1:
            fail(
                f"Assistant source manifest ambiguously resolves source-card "
                f"template_id {template_id}: {len(matches)} matches"
            )
        if matches:
            row = matches[0]

    if row is not None:
        path = Path(row["source_path_resolved"])
        if not path.is_file():
            fail(f"Declared Assistant template PSD is missing: {path}")
        return path

    return manifest_path.parent / relative_path

def _assistant_template_generation_sources(repo_root: Path) -> list[tuple[Path, Path]]:
    """Return PSDs declared by authored Assistant projects, never Builds snapshots.

    Source registration is generated from CinterForgePlugins/Assistants.
    A stale or downloaded Builds/Templates/Input mirror cannot introduce sources
    or invalidate an otherwise correct authored project.
    """
    pairs: list[tuple[Path, Path]] = []
    represented_names: dict[str, Path] = {}
    for row in _assistant_template_source_records(repo_root):
        psd = Path(row["source_path_resolved"])
        project = Path(row["project_path_resolved"])
        if not psd.is_file():
            fail(f"Declared Assistant template PSD is missing: {psd}")
        key = psd.name.casefold()
        existing = represented_names.get(key)
        if existing is not None and existing.resolve() != psd.resolve():
            fail(f"Duplicate Assistant PSD filename in authored Assistant projects: {psd.name}: {existing}, {psd}")
        represented_names[key] = psd
        companion = project / "PluginCode"
        if not companion.is_dir():
            companion = psd.parent
        pairs.append((psd, companion))
    return pairs


def build_dlc_root(repo_root: Path) -> Path:
    """Build-time root for product-managed Pack/DLC content.

    User cards stay outside this tree.  New generated product content mirrors the
    Legacy helper only. Build outputs use Models, SteamPipe and Manifest.
    """
    return builds_root(repo_root) / "SteamPipe"


def build_templates_root(repo_root: Path) -> Path:
    """Build-time raw/generated template asset root.

    Setup may refresh this folder because it is source/input material for
    card rendering. Runtime does not read from this folder; installed runtime
    PlugIns are synchronized from DLC/Models into Builds/SteamPipe/PlugIns.
    """
    return builds_root(repo_root) / "Templates" / "Output"


def build_models_root(repo_root: Path) -> Path:
    return builds_root(repo_root) / "Models"


def pack_payload_authority_marker_path(repo_root: Path) -> Path:
    """Marker proving local Pack payload cards were generated intentionally.

    Update/setup flows may still run Cloudflare asset sync after local Pack
    generation.  This marker tells every later sync step that the local
    Builds/Models/*/Cards Pack payload cards are authoritative and must not
    be overlaid by pack-models downloads unless a maintainer explicitly opts in.
    """
    return build_models_root(repo_root) / ".pack_payload_cards_local_authoritative.json"


def _write_pack_payload_authority_marker(repo_root: Path, payload_cards: list[Path], source_spreadsheet: Path | None) -> None:
    """Record that Pack payload cards in Builds/Models are locally generated."""
    if not payload_cards:
        return
    marker = pack_payload_authority_marker_path(repo_root)
    payload = _stable_generated_at_payload(marker, {
        "schema": "cinterforge.pack_payload_cards.local_authority.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "reason": "generate_build_assets staged local Pack payload cards",
        "source_spreadsheet": _display_path(repo_root, source_spreadsheet) if source_spreadsheet else "",
        "models_root": _display_path(repo_root, build_models_root(repo_root)),
        "count": len(payload_cards),
        "cards": [_display_path(repo_root, card) for card in payload_cards],
    })
    _write_if_changed(marker, json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"))
    log(f"marked local Pack payload cards authoritative: {_display_path(repo_root, marker)} cards={len(payload_cards)}")


def build_pack_masters_root(repo_root: Path) -> Path:
    """Generated Pack master cards used only by setup/finalize automation."""

    return build_intermediates_root(repo_root) / "Packs" / "PackMasters"


def build_packs_root(repo_root: Path) -> Path:
    return build_pack_masters_root(repo_root)


def legacy_build_packs_root(repo_root: Path) -> Path:
    return builds_root(repo_root) / "SteamPipe" / "Packs"


def build_plugins_root(repo_root: Path) -> Path:
    return builds_root(repo_root) / "SteamPipe" / "PlugIns"


def build_manifests_root(repo_root: Path) -> Path:
    return builds_root(repo_root) / "Manifest"


def build_intermediates_root(repo_root: Path) -> Path:
    """Build scratch root for generated intermediates.

    Keep scratch ZIP/JSON/base render files outside Builds/DLC so the DLC tree
    mirrors the Steam/runtime depot layout and contains only uploadable or
    runtime-shaped product content.
    """
    return builds_root(repo_root) / "Intermediates"


def build_packs_intermediates_root(repo_root: Path) -> Path:
    return build_intermediates_root(repo_root) / "Packs"


def build_mods_root(repo_root: Path) -> Path:
    # MOD/DLC master cards are setup/finalize sources, not runtime installed
    # plugin content. Keep them with the other generated DLC intermediates.
    return build_intermediates_root(repo_root) / "Packs" / "MODMasters"


def legacy_build_mods_root(repo_root: Path) -> Path:
    return legacy_build_packs_root(repo_root) / "MODS"


def build_mods_intermediates_root(repo_root: Path) -> Path:
    return build_intermediates_root(repo_root) / "MODS"

def _remove_legacy_dlc_intermediate_root(repo_root: Path, folder_name: str) -> None:
    """Remove old generated scratch folders that used to live under Builds/DLC."""
    legacy_root = builds_root(repo_root) / "Intermediates" / "DLC" / folder_name
    if not legacy_root.exists():
        return
    try:
        shutil.rmtree(legacy_root)
        log(f"removed legacy DLC intermediate folder: {_display_path(repo_root, legacy_root)}")
    except Exception as exc:
        log(f"WARNING: failed to remove legacy DLC intermediate folder {legacy_root}: {exc}")



def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_if_changed(path: Path, data: bytes) -> bool:
    if path.exists() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def _safe_json_load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _safe_json_load_or_none(path: Path) -> Any | None:
    try:
        if path.is_file():
            return _safe_json_load(path)
    except Exception:
        return None
    return None


def _strip_generated_at(value: Any) -> Any:
    """Return value with volatile generated_at fields removed.

    Build outputs should be incremental.  Timestamps are useful for inspection,
    but they must not make every Xcode build dirty.  This helper lets us keep
    the first timestamp for unchanged payloads and only refresh it when the
    meaningful content changes.
    """
    if isinstance(value, dict):
        return {k: _strip_generated_at(v) for k, v in value.items() if k != "generated_at"}
    if isinstance(value, list):
        return [_strip_generated_at(v) for v in value]
    return value


def _stable_generated_at_payload(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Preserve generated_at when a JSON payload is otherwise unchanged."""
    existing = _safe_json_load_or_none(path)
    if isinstance(existing, dict) and _strip_generated_at(existing) == _strip_generated_at(payload):
        old_stamp = existing.get("generated_at")
        if old_stamp:
            payload = dict(payload)
            payload["generated_at"] = old_stamp
            return payload
    if not payload.get("generated_at"):
        payload = dict(payload)
        payload["generated_at"] = datetime.now().isoformat(timespec="seconds")
    return payload



def _zip_info_for_path(arcname: str, source_path: Path | None = None) -> zipfile.ZipInfo:
    """Return deterministic ZipInfo for generated build archives.

    zipfile.writestr() defaults to the current clock time.  Do not copy
    source-file mtimes into pack archives either: PSD/template rendering can
    refresh card file timestamps without changing the card bytes, and those
    mtimes would make the zip bytes different on every Xcode build.
    """
    zi = zipfile.ZipInfo(arcname)
    zi.date_time = (1980, 1, 1, 0, 0, 0)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = 0o644 << 16
    return zi


def _template_asset_path_strings(value: Any) -> list[str]:
    """Collect local asset-path strings from PSD-exported template JSON.

    The web compositor intentionally reads the paths written by psd_to_json
    (for example ``layers/0001 Background.png``).  Build setup therefore packs
    those exact files beside the JSON so automation can materialize the same
    paths without changing compositor behavior.
    """

    out: list[str] = []
    image_exts = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                key_text = str(key or "").lower()
                if isinstance(child, str):
                    text = child.replace("\\", "/").strip()
                    clean = text.split("?", 1)[0].split("#", 1)[0]
                    if clean.lower().endswith(image_exts) or key_text in {"src", "source", "path", "url", "image", "image_uri", "source_image"}:
                        out.append(text)
                else:
                    visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)
        elif isinstance(node, str):
            text = node.replace("\\", "/").strip()
            clean = text.split("?", 1)[0].split("#", 1)[0]
            if clean.lower().endswith(image_exts):
                out.append(text)

    visit(value)
    seen: set[str] = set()
    deduped: list[str] = []
    for item in out:
        if not item or item.startswith(("data:", "http://", "https://", "template-card://")):
            continue
        safe = item.lstrip("/")
        if not safe or ".." in Path(safe).parts:
            continue
        key = safe.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(safe)
    return deduped


def _write_template_payload_zip(zip_path: Path, template_id: str, template_json_path: Path, template_face_path: Path | None = None, template_card_path: Path | None = None) -> bool:
    """Write the self-contained template payload zip used by writeEXIF.

    MOD/Pack cards must contain the renderable template, not just the flattened
    card face.  The zip includes the PSD JSON, every referenced layer image that
    exists beside it, the flattened template/card JPG as a debug/source artifact,
    and, when available, the complete generated template card JPEG from
    Builds/Templates.  Embedding the whole template card gives automation one
    durable object to preserve during later re-face runs without recursively
    appending prior Pack/MOD outputs.
    """

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = zip_path.with_suffix(zip_path.suffix + ".tmp")
    try:
        template_json = json.loads(template_json_path.read_text(encoding="utf-8")) if template_json_path.is_file() else {}
    except Exception as exc:
        fail(f"Template JSON could not be read for {template_id}: {template_json_path} ({exc})")
        template_json = {}

    json_arcname = f"{template_id}.json"
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr(_zip_info_for_path(json_arcname, template_json_path), json.dumps(template_json, indent=2, ensure_ascii=False).encode("utf-8"))
        if template_face_path and template_face_path.is_file():
            zf.writestr(_zip_info_for_path(f"Templates/{template_id}.jpg", template_face_path), template_face_path.read_bytes())
        if template_card_path and template_card_path.is_file():
            # Preserve the complete generated template card, including its own
            # payload.  This is intentionally a single stable source card from
            # Builds/Templates, not the Pack/MOD card being written, so repeated
            # generate/finalize runs do not nest previous outputs and grow forever.
            zf.writestr(_zip_info_for_path(f"TemplateCards/{template_id}.jpg", template_card_path), template_card_path.read_bytes())
        base_dir = template_json_path.parent
        for rel in _template_asset_path_strings(template_json):
            source = (base_dir / rel).resolve()
            try:
                # Only pack files generated under the intermediate/template output
                # tree. Missing paths are logged by the automation staging pass.
                if not source.is_file() or base_dir.resolve() not in source.parents and source != base_dir.resolve():
                    continue
            except Exception:
                continue
            zf.writestr(_zip_info_for_path(rel, source), source.read_bytes())
    if zip_path.exists() and _sha256_file(tmp_path) == _sha256_file(zip_path):
        tmp_path.unlink()
        return False
    tmp_path.replace(zip_path)
    return True



def _template_payload_zip_has_template_card(zip_path: Path, template_id: str) -> bool:
    """Return true when a template payload zip contains the complete template card.

    Earlier Pack/MOD template payloads were built from the PSD sidecar folder only.
    Those zips can still be newer than the PSD JSON/base image, so timestamp checks
    alone leave MOD cards with tiny ~150 KB template bundles and no full generated
    template card.  The contract for Pack thumbnails, Pack payload cards, and MOD
    cards now requires TemplateCards/<template>.jpg so re-rendering can preserve one
    complete template source without nesting prior Pack/MOD outputs.
    """
    if not zip_path.is_file():
        return False
    expected = f"TemplateCards/{template_id}.jpg"
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            return expected in set(zf.namelist())
    except Exception as exc:
        log(f"template payload zip unreadable; will rebuild {zip_path}: {exc}")
        return False



def _card_has_embedded_template_bundle(card_path: Path, template_id: str) -> bool:
    """Return true when a generated card already embeds a renderable template bundle.

    Setup and app-finalize both need Pack thumbnails to be self-contained in the
    same way MOD cards are self-contained.  The check is intentionally generic:
    it looks for the embedded template_json plus an asset list/package manifest
    rather than testing specific PACK-* names or filesystem paths.
    """
    if not card_path.is_file():
        return False
    if _get_cached_embedded_json_blobs is None:
        return False
    try:
        blobs = _get_cached_embedded_json_blobs(str(card_path)) or {}
    except Exception as exc:
        log(f"WARNING: could not inspect embedded template bundle for {card_path.name}: {exc}")
        return False

    template_json = blobs.get("template_json")
    asset_list = blobs.get("asset_list")
    if not isinstance(template_json, dict) or not isinstance(asset_list, list) or not asset_list:
        return False

    expected = str(template_id or "").strip().lower()
    if not expected:
        return True

    # Prefer explicit path/name/id evidence, but do not fail cards produced by
    # older payload writers that correctly expose template_json without naming
    # it exactly after the template id.
    for asset in asset_list:
        if not isinstance(asset, dict):
            continue
        path = str(asset.get("path") or asset.get("id") or asset.get("name") or "").replace("\\", "/").lower()
        role = str(asset.get("role") or "").lower()
        if expected in path and (path.endswith(".json") or role in {"properties-json", "template-definition"}):
            return True
    return True


def _embedded_card_pack_template_ids(card_path: Path) -> set[str]:
    """Return top-level Pack template ids recorded in an existing card.

    PackMasters are artwork outputs, so setup normally preserves an existing
    face.  After introducing the separate ``pack_path`` column, however, an old
    PackMaster may still identify itself as an INSTALL-Mod/content template.
    In that case preserving the file keeps the exact bug we are trying to fix:
    automation composites Pack text over the child/MOD PSD and authored Pack
    smart-object artwork disappears.

    Only top-level Pack face fields are considered here.  Nested installer and
    content-template fields intentionally do not count, because those identify
    cards inside the Pack rather than the visible PackMaster face.
    """
    if not card_path.is_file() or _get_cached_embedded_json_blobs is None:
        return set()
    try:
        blobs = _get_cached_embedded_json_blobs(str(card_path)) or {}
    except Exception as exc:
        log(f"WARNING: could not inspect PackMaster template identity for {card_path.name}: {exc}")
        return set()

    ids: set[str] = set()
    id_fields = (
        "template_id",
        "template",
        "template_name",
        "pack_template_id",
        "pack_template",
        "pack_template_name",
    )
    path_fields = (
        "template_path",
        "template_card_path",
        "template_card_ref",
        "template_source_ref",
        "pack_path",
        "pack_template_path",
    )
    for blob_name in ("card_json", "package_manifest"):
        blob = blobs.get(blob_name)
        if not isinstance(blob, dict):
            continue
        for key in id_fields:
            value = str(blob.get(key) or "").strip()
            if value:
                ids.add(_template_name_from_path(value) or value)
        for key in path_fields:
            value = str(blob.get(key) or "").strip()
            if value:
                derived = _template_name_from_path(value)
                if derived:
                    ids.add(derived)
    return {value for value in ids if value}



def _jpeg_visible_payload_stripped_bytes(card_path: Path) -> tuple[bytes, int]:
    """Return only the visible JPEG bytes and the stripped appended-payload size.

    CinterForge cards append their payload after the JPEG EOI marker. When a
    previously smart Pack thumbnail is reused as the visual face for a new Pack
    payload, that old appended payload must not be copied into the Pack archive
    or into the new payload-card input. The new writeEXIF call will append the
    current Pack archive exactly once.
    """
    data = card_path.read_bytes()
    if not data.startswith(b"\xff\xd8"):
        return data, 0
    eoi = data.find(b"\xff\xd9")
    if eoi < 0:
        return data, 0
    visible_end = eoi + 2
    stripped = max(0, len(data) - visible_end)
    return data[:visible_end], stripped


def _rewrite_file_as_visible_jpeg_only(card_path: Path, *, label: str) -> int:
    """Strip any existing appended CinterForge payload from a copied JPEG card."""
    try:
        visible, stripped = _jpeg_visible_payload_stripped_bytes(card_path)
    except Exception as exc:
        log(f"WARNING: failed to inspect {label} for nested payload stripping: {card_path}: {exc}")
        return 0
    if stripped <= 0:
        return 0
    card_path.write_bytes(visible)
    log(f"stripped old appended payload from {label}: {_display_path(REPO_ROOT_DEFAULT, card_path) if card_path.is_absolute() else card_path} removed={_format_bytes_display(stripped)}")
    return stripped

def _write_pack_zip_if_changed(pack_path: Path, pack_manifest: dict[str, Any], cards: list[Path], template_json: Path | None = None, template_face: Path | None = None, template_card: Path | None = None, play_payloads: list[tuple[str, Path]] | None = None, template_svg: Path | None = None) -> bool:
    """Write a deterministic inspectable pack zip only when content changes.

    Runtime launch extracts ``Templates/*.jpg`` from Pack payload cards into
    ``Builds/SteamPipe/PlugIns/Templates``.  That folder is card-driven template
    discovery, not a generic Pack preview bucket.  Keep the Pack wrapper/thumbnail
    face out of ``Templates/`` so launch never has to guess whether a copied JPG
    is a renderable template or merely the product-facing Pack card.
    """
    pack_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = pack_path.with_suffix('.zip.tmp')
    manifest_bytes = json.dumps(pack_manifest, indent=2, ensure_ascii=False, sort_keys=True).encode('utf-8')
    with zipfile.ZipFile(tmp_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        # The renderable template is carried by the embedded template card.
        # PSD-derived JSON and its compositor textures are build intermediates,
        # never Pack payload assets. Keep pack.json as product metadata below.
        # The Pack master already supplies the visible JPEG face. Embedding a
        # second Preview JPEG inside its payload duplicates that image and can
        # carry stale artwork. Only editable SVG and declared assets belong here.
        if template_card and template_card.is_file():
            # Preserve the full generated template card as a stable source
            # artifact inside the install payload archive.  This is the
            # Builds/Templates card, not the Pack thumbnail being written, so
            # repeated generate/finalize runs cannot recursively nest old Pack
            # outputs and grow forever.
            # Launch hydrates runtime template cards by extracting installable
            # render templates from Templates/*.jpg.  This is safe because this
            # branch writes the authoritative Builds/Templates card, not the
            # Pack wrapper/thumbnail face.
            zf.writestr(_zip_info_for_path(f'Templates/{template_card.name}', template_card), template_card.read_bytes())
        # The Pack's own editable template must travel with the installed card.
        # Do not rely on a template-card reference or JSON compositor output.
        if template_svg is None or not template_svg.is_file():
            raise RuntimeError(f"Pack {pack_path.name} has no SVG template to embed: {template_svg}")
        zf.writestr(
            _zip_info_for_path(f"SVG/{template_svg.name}", template_svg),
            template_svg.read_bytes(),
        )
        zf.writestr(_zip_info_for_path('pack.json'), manifest_bytes)
        # Interactive Fiction STORY relationships carry the complete project-owned
        # Play closure. This makes the ordinary Pack payload the one artifact that
        # Publish/Setup must transport; they do not need IF-specific side channels.
        for story_id, play_root in sorted(play_payloads or [], key=lambda item: item[0].casefold()):
            if not (play_root / 'index.html').is_file():
                raise RuntimeError(f'{story_id}: Play payload is missing index.html: {play_root}')
            for source in sorted((path for path in play_root.rglob('*') if path.is_file()), key=lambda path: path.as_posix().casefold()):
                relative = source.relative_to(play_root).as_posix()
                zf.writestr(_zip_info_for_path(f'Play/{story_id}/{relative}', source), source.read_bytes())
        for card_path in sorted(cards, key=lambda item: item.name.lower()):
            if not card_path.is_file():
                raise FileNotFoundError(
                    f"Pack {pack_path.name} requires a missing embedded card: {card_path}"
                )
            # Child MOD cards belong under MODS/.  Child template/support cards
            # remain under Templates/ because launch intentionally materializes
            # only those runtime-template cards from installed Pack payloads.
            try:
                metadata = _read_card_json(card_path)
            except Exception:
                metadata = {}
            card_type = str(metadata.get('card_type') or '') if isinstance(metadata, dict) else ''
            path_text = card_path.as_posix().replace('\\', '/')
            is_mod_card = card_type.upper().startswith('CINTER-MODS') or '/MODS/' in f'/{path_text}'
            arc_root = 'MODS' if is_mod_card else 'Templates'
            zf.writestr(_zip_info_for_path(f'{arc_root}/{card_path.name}', card_path), card_path.read_bytes())
    if pack_path.exists() and _sha256_file(tmp_path) == _sha256_file(pack_path):
        tmp_path.unlink()
        return False
    tmp_path.replace(pack_path)
    return True

def _validate_pack_payload_archive(pack_path: Path, expected_svg: Path, cards: list[Path]) -> None:
    """Reject stale or legacy Pack payloads before they reach a DLC card.

    A timestamp alone cannot prove that an archive was created by the SVG
    pipeline. Validate the exact archive that the installer will consume.
    """
    if not pack_path.is_file():
        fail(f"Pack payload archive was not generated: {pack_path}")
    if not expected_svg.is_file():
        fail(f"Pack source SVG is missing: {expected_svg}")

    with zipfile.ZipFile(pack_path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            fail(f"Pack payload has duplicate archive entries: {pack_path}")
        svg_names = [name for name in names if name.startswith("SVG/") and name.lower().endswith(".svg")]
        expected_name = f"SVG/{expected_svg.name}"
        if svg_names != [expected_name]:
            fail(f"Pack payload SVG mismatch: {pack_path}: {svg_names}; expected {expected_name}")
        if archive.read(expected_name) != expected_svg.read_bytes():
            fail(f"Pack payload carries an outdated SVG: {pack_path}: {expected_name}")
        forbidden = [
            name for name in names
            if name.startswith(("Preview/", "Textures/", "TemplateCards/"))
            or (name.lower().endswith(".json") and name != "pack.json"
                and not name.startswith("Play/"))
        ]
        if forbidden:
            fail(f"Pack payload contains legacy compositor entries: {pack_path}: {forbidden}")
        for card in cards:
            if not card.is_file():
                fail(f"Pack references missing card: {card}")
            matches = [name for name in names if name in (f"Templates/{card.name}", f"MODS/{card.name}")]
            if len(matches) != 1:
                fail(f"Pack payload must contain exactly one copy of {card.name}: {pack_path}")
            if archive.read(matches[0]) != card.read_bytes():
                fail(f"Pack payload carries an outdated card: {pack_path}: {card.name}")


def _is_newer_than_any(output_path: Path, source_paths: list[Path]) -> bool:
    """True when output exists and is at least as new as every existing source."""
    if not output_path.is_file():
        return False
    out_mtime = _safe_mtime(str(output_path)) if _safe_mtime else output_path.stat().st_mtime
    for src in source_paths:
        if src and src.is_file():
            src_mtime = _safe_mtime(str(src)) if _safe_mtime else src.stat().st_mtime
            if src_mtime > out_mtime:
                return False
    return True


def _copy_tree_zip(source_dir: Path, zip_path: Path) -> bool:
    """Create a deterministic zip of source_dir when source contents changed."""
    source_dir = source_dir.resolve()
    if not source_dir.is_dir():
        return False
    entries = [p for p in sorted(source_dir.rglob("*"), key=lambda p: p.relative_to(source_dir).as_posix().lower()) if p.is_file()]
    digest = hashlib.sha256()
    for p in entries:
        rel = p.relative_to(source_dir).as_posix()
        if any(part == ".DS_Store" or part.startswith("._") for part in p.relative_to(source_dir).parts):
            continue
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_sha256_file(p).encode("ascii"))
        digest.update(b"\0")
    digest_text = digest.hexdigest()
    stamp_path = zip_path.with_suffix(zip_path.suffix + ".sha256")
    if zip_path.exists() and stamp_path.exists() and stamp_path.read_text(encoding="utf-8").strip() == digest_text:
        return False
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = zip_path.with_suffix(zip_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in entries:
            rel = p.relative_to(source_dir).as_posix()
            if any(part == ".DS_Store" or part.startswith("._") for part in p.relative_to(source_dir).parts):
                continue
            info = zipfile.ZipInfo(rel)
            # Stable timestamp keeps checksum changes tied to content/path changes.
            info.date_time = (2026, 1, 1, 0, 0, 0)
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, p.read_bytes())
    tmp_path.replace(zip_path)
    stamp_path.write_text(digest_text + "\n", encoding="utf-8")
    return True


def package_examples(repo_root: Path, cinter_root: Path | None = None) -> Path | None:
    """Zip Research/Examples into Builds/ExamplesUpload/Examples.zip when changed."""
    cinter_root = (cinter_root or repo_root.parent).resolve()
    source_dir = Path(os.environ.get("CINTERFORGE_EXAMPLES_SOURCE_DIR", "")).expanduser() if os.environ.get("CINTERFORGE_EXAMPLES_SOURCE_DIR") else cinter_root / "Research" / "Examples"
    if not source_dir.is_dir():
        log(f"Examples source folder not found; skipped: {source_dir}")
        return None
    zip_path = builds_root(repo_root) / "ExamplesUpload" / "Examples.zip"
    changed = _copy_tree_zip(source_dir, zip_path)
    log(("Updated" if changed else "Unchanged") + f" example archive: {zip_path}")
    return zip_path


def _registry_archive_for_template(repo_root: Path, template_name: str) -> Path | None:
    registry_publishers = {
        "UCREG-SCRY": "WIZCST",
        "UCREG-PTCG": "POKEMN",
        "UCREG-YGDB": "KONAMI",
    }
    publisher = registry_publishers.get(template_name.upper())
    if not publisher:
        return None
    path = builds_root(repo_root) / "Registry" / "Output" / f"{publisher}.zip"
    if path.is_file():
        return path
    zips_path = builds_root(repo_root) / "Registry" / "Output" / "zips" / f"{publisher}.zip"
    if zips_path.is_file():
        return zips_path
    log(f"Registry archive missing for {template_name}; expected {path} or {zips_path}")
    return None




def _resolve_artwork_placeholder(repo_root: Path) -> Path:
    """Resolve the single required checked-in artwork placeholder image.

    `repo_root` is the CinterForge product repo root, for example:
        ../CinterMain/CinterForge

    The placeholder is intentionally a fixed build input.  Do not search
    alternate trees and do not generate substitutes; a missing file is a real
    build error because it means the source layout or path wiring is wrong.
    """
    candidate = repo_root / "CinterForgeWebApp" / "static" / "Assets" / "Images" / "ArtworkPlaceholder.png"
    if candidate.is_file():
        log(f"Artwork placeholder resolved: {candidate}")
        return candidate

    fail(f"Artwork placeholder image not found: {candidate}")
    return candidate

def _render_psd_flat_image(psd_path: Path, image_path: Path, sidecar_json_path: Path) -> None:
    """Render the flattened PSD image used as the visible card face.

    Pack and MODS cards are product/build cards, not user-authored template
    instances.  Their visible image is the checked-in PSD itself; payload assets
    are embedded separately into the JPEG by writeEXIF().
    """
    _load_cinter_build_helpers()
    if not psd_path.is_file():
        fail(f"Required PSD image source not found: {psd_path}")
    image_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_json_path.parent.mkdir(parents=True, exist_ok=True)
    # The sidecar JSON is part of the card package contract, not a disposable
    # render byproduct.  A Pack card can keep an up-to-date flattened JPG while
    # its sidecar JSON is missing or stale; in that state writeEXIF embeds only
    # pack.json and Collection falls back to the wrong template panel.
    image_mtime = _safe_mtime(str(image_path)) if image_path.is_file() else 0.0
    sidecar_mtime = _safe_mtime(str(sidecar_json_path)) if sidecar_json_path.is_file() else 0.0
    psd_mtime = _safe_mtime(str(psd_path))
    needs_render = (not image_path.is_file()) or (not sidecar_json_path.is_file()) or (psd_mtime > image_mtime) or (psd_mtime > sidecar_mtime)
    if needs_render:
        log(f"render PSD image/template JSON {psd_path} -> {image_path}, {sidecar_json_path}")
        psd_to_json(str(psd_path), str(image_path), str(sidecar_json_path))




def _template_sidecar_output(root: Path, stem: str) -> tuple[Path, Path]:
    """Return isolated base image/template JSON paths for one PSD render.

    psd_to_json writes relative layer images beside the JSON, normally under a
    plain ``layers/`` folder.  Reusing one intermediate directory for many PSDs
    lets later renders overwrite earlier ``layers/0001...`` files.  Keep each
    template render in its own folder so layer references remain local to the
    sidecar JSON that names them.
    """
    safe_stem = _safe_output_stem(stem or "Template", "Template")
    folder = root / safe_stem
    return folder / f"{safe_stem}.base.jpg", folder / f"{safe_stem}.base.json"


def _remove_shared_layers_folder(root: Path, label: str) -> None:
    """Delete stale shared intermediate layer output from older builds.

    Only the generated intermediate ``layers`` folder is removed.  Current
    renders are isolated under one folder per Pack/MOD template.
    """
    layers = root / "layers"
    if not layers.is_dir():
        return
    try:
        shutil.rmtree(layers)
        log(f"removed stale shared {label} layers folder {layers}")
    except Exception as exc:
        fail(f"Failed removing stale shared {label} layers folder {layers}: {exc}")


def _prune_generated_sidecar_folders(root: Path, keep_dirs: list[Path], label: str) -> None:
    """Remove obsolete per-template sidecar folders from generated intermediates."""
    if not root.is_dir():
        return
    keep = {p.resolve() for p in keep_dirs}
    for child in root.iterdir():
        if not child.is_dir():
            continue
        if child.name == "layers":
            continue
        try:
            resolved = child.resolve()
        except Exception:
            continue
        if resolved in keep:
            continue
        # Be conservative: only prune folders that look like our generated
        # sidecar folders.  They should contain .base JSON/JPG files or a layers
        # subfolder created by psd_to_json.
        looks_generated = any(grand.name.endswith((".base.json", ".base.jpg")) for grand in child.iterdir() if grand.is_file()) or (child / "layers").is_dir()
        if not looks_generated:
            continue
        shutil.rmtree(child)
        log(f"removed stale generated {label} sidecar folder {child}")

def _pack_template_psd(repo_root: Path, template_name: str) -> Path:
    candidate = repo_root / "CinterForgePlugins" / "Templates" / template_name / f"{template_name}.psd"
    if not candidate.is_file():
        fail(f"Pack template PSD not found: {candidate}")
    return candidate


def _safe_output_stem(name: str, fallback: str = "Card") -> str:
    """Return a readable filesystem-safe output stem.

    Build products should remain inspectable in Finder, so this deliberately
    preserves spaces and common punctuation instead of turning every display
    name into an opaque id.  Path separators and shell-hostile characters are
    normalized because the result is used as a filename only.
    """
    raw = str(name or fallback or "Card").strip()
    cleaned_chars: list[str] = []
    for ch in raw:
        if ch.isalnum() or ch in (" ", "-", "_", ".", "(", ")", "+", "&"):
            cleaned_chars.append(ch)
        else:
            cleaned_chars.append("-")
    cleaned = " ".join("".join(cleaned_chars).split()).strip(" .-_")
    return (cleaned or fallback or "Card")[:120]


def _unique_output_path(root: Path, stem: str, suffix: str, used_names: set[str]) -> Path:
    """Choose a stable unique output path within one generated-output folder."""
    base = _safe_output_stem(stem)
    candidate = f"{base}{suffix}"
    index = 2
    while candidate.lower() in used_names:
        candidate = f"{base}-{index}{suffix}"
        index += 1
    used_names.add(candidate.lower())
    return root / candidate


def _prune_generated_files(root: Path, keep_paths: list[Path], suffixes: tuple[str, ...]) -> None:
    """Remove stale generated files from a build-output folder.

    This only touches files with the supplied suffixes directly under root.  It
    keeps build folders honest after names or output locations change, without
    deleting source assets or nested user content.
    """
    if not root.is_dir():
        return
    keep = {p.resolve() for p in keep_paths}
    suffixes_lc = tuple(s.lower() for s in suffixes)
    for child in root.iterdir():
        if not child.is_file():
            continue
        if child.suffix.lower() not in suffixes_lc:
            continue
        if child.resolve() in keep:
            continue
        child.unlink()
        log(f"removed stale generated file {child}")


def _card_has_embedded_registry(card_image_path: Path, publisher: str) -> bool:
    try:
        from cf.io.CinterUCI import get_embedded_asset_from_card
        for embedded_name in (f"Assets/Registry/{publisher}.zip", f"Registry/{publisher}.zip", f"{publisher}.zip"):
            if get_embedded_asset_from_card(str(card_image_path), embedded_name):
                return True
    except Exception as exc:
        log(f"embedded registry check failed for {card_image_path.name}: {exc}")
    return False


def _template_source_fingerprint(paths: list[Path]) -> str:
    """Hash authored/runtime source inputs for one generated template card.

    Loose Builds/Templates JSON and ZIP files are intentionally deleted after
    embedding, so they cannot be used as freshness sentinels.  This digest is
    persisted outside that transient folder and changes only when a real source
    input changes.
    """
    digest = hashlib.sha256()
    unique_paths = sorted({Path(path).expanduser().resolve() for path in paths}, key=lambda path: str(path).lower())
    for path in unique_paths:
        encoded = str(path).encode("utf-8", errors="surrogateescape")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        if not path.is_file():
            digest.update(b"\0missing\0")
            continue
        digest.update(b"\0file\0")
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    return digest.hexdigest()




def _assistant_generated_rag_files(repo_root: Path, source_row: dict[str, object], template_name: str) -> tuple[Path | None, list[Path]]:
    """Bind generated RAG to its CONV card by identical normalized name."""
    if not template_name.upper().startswith("CONV-"):
        return None, []
    import unicodedata
    name = unicodedata.normalize("NFC", template_name[5:]).casefold()
    rag_root = builds_root(Path(repo_root).resolve()) / "Templates" / "RAG"
    rag_dir = rag_root / name
    if not rag_dir.is_dir():
        raise RuntimeError(f"Missing generated RAG for {template_name}: {rag_dir}")
    required = ("manifest.json", "records.jsonl", "sources.json")
    missing = [item for item in required if not (rag_dir / item).is_file()]
    if missing:
        raise RuntimeError(f"Incomplete RAG for {template_name}: {rag_dir}; missing={missing}")
    files = [path for path in sorted(rag_dir.rglob("*")) if path.is_file() and not path.name.startswith(".")]
    return rag_dir, files


def _stage_assistant_generated_rag(template_folder: Path, rag_dir: Path | None, rag_files: list[Path]) -> list[str]:
    """Stage one Builds/RAG Assistant tree into a generated conversation card."""
    staged_root = template_folder / "RAG"
    if staged_root.exists():
        shutil.rmtree(staged_root)
    if not rag_dir or not rag_files:
        return []
    staged_names: list[str] = []
    for source in rag_files:
        relative = source.relative_to(rag_dir)
        destination = staged_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        staged_names.append((Path("RAG") / relative).as_posix())
    return staged_names

# Increment when the embedded template payload contract changes. The stamp is
# included in source fingerprints so existing cards migrate on --update-assets.
TEMPLATE_PAYLOAD_FORMAT = "template-svg-rendered-v2"


def _render_svg_card_face(svg_path: Path, jpeg_path: Path) -> None:
    """Render the exact SVG carried by a template card into its visible JPEG face.

    This is build-time rendering; no browser compositor or PSD preview is used.
    """
    import io

    try:
        import cairosvg
        from PIL import Image
    except ImportError as exc:
        fail(f"SVG card rendering requires CairoSVG and Pillow: {exc}")

    try:
        png_bytes = cairosvg.svg2png(url=str(svg_path))
        with Image.open(io.BytesIO(png_bytes)) as rendered:
            if rendered.width <= 0 or rendered.height <= 0:
                fail(f"SVG rendered to an empty image: {svg_path}")
            # Flatten alpha over white without stretching the authored geometry.
            rgba = rendered.convert("RGBA")
            background = Image.new("RGB", rgba.size, "white")
            background.paste(rgba, mask=rgba.getchannel("A"))
            background.save(jpeg_path, format="JPEG", quality=95, subsampling=0)
    except Exception as exc:
        fail(f"Failed to render SVG card face {svg_path}: {exc}")


def _render_product_svg(psd_path: Path, intermediate_json: Path, jpeg_path: Path) -> Path:
    """Build a product face from its SVG, retaining PSD conversion as an input route.

    Authored SVGs take precedence. Generated SVGs are intermediates, never
    written back over an authored file.
    """
    authored_svg = psd_path.with_suffix(".svg")
    if authored_svg.is_file():
        svg_path = authored_svg
    else:
        from cf.imaging.json_to_svg import convert_json_to_svg

        if not intermediate_json.is_file():
            fail(f"Cannot build SVG without template JSON: {intermediate_json}")
        svg_path = intermediate_json.with_suffix(".svg")
        convert_json_to_svg(intermediate_json, svg_path)
        if not svg_path.is_file():
            fail(f"SVG conversion produced no file: {svg_path}")

    jpeg_path.parent.mkdir(parents=True, exist_ok=True)
    _render_svg_card_face(svg_path, jpeg_path)
    return svg_path


def _embed_product_svg(jpeg_path: Path, svg_path: Path, metadata: dict[str, Any]) -> None:
    """Attach only the SVG template to a product face; metadata stays in EXIF."""
    archive_path = jpeg_path.parent / f"{jpeg_path.stem}.svg-payload.zip"
    try:
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(svg_path, svg_path.name)
        writeEXIF(str(jpeg_path), json.dumps(metadata, ensure_ascii=False), "", str(archive_path))
    finally:
        archive_path.unlink(missing_ok=True)


def _cinter_card_model_source(repo_root: Path) -> tuple[Path, dict[str, Any]]:
    """Resolve the sole card-embedded model from the authored HuggingFace catalog."""
    catalog = SCRIPT_DIR / "input" / "HuggingFace.csv"
    with catalog.open(encoding="utf-8-sig", newline="") as stream:
        selected = [row for row in csv.DictReader(stream) if row.get("Card Payload") == "Cinter"]
    if len(selected) != 1 or selected[0].get("Precision") != "q4_k_m":
        raise RuntimeError("HuggingFace.csv must designate exactly Pleias Q4_K_M for Cinter")
    row = selected[0]
    folder = builds_root(repo_root) / "Models" / "Catalog" / "pleias-rag-1b" / "q4_k_m"
    model = folder / row["File Name"]
    manifest = folder / "cinterforge-model.json"
    if not model.is_file() or not manifest.is_file():
        raise RuntimeError(f"Cinter card requires prepared Pleias Q4 model and manifest: {folder}; run --update-data")
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if metadata.get("precision") != "q4_k_m" or metadata.get("filename") != model.name:
        raise RuntimeError(f"Pleias Q4 preparation manifest disagrees with HuggingFace.csv: {manifest}")
    if model.stat().st_size != metadata.get("size"):
        raise RuntimeError(f"Pleias Q4 size mismatch: {model}")
    return model, metadata


def _cinter_card_report(repo_root: Path, model: Path, card: Path, status: str) -> None:
    """Verify embedded model by inspecting the card's native v3 block manifest."""
    from cf.io.CinterUCI import _read_embedded_payload_blocks_from_card, _v3_asset_manifest_from_blocks
    output = builds_root(repo_root) / "Templates" / "Manifest" / "cinter_model_payload_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema": "cinterforge.cinter-model-payload.v1", "card": str(card),
              "source": str(model), "asset": f"Models/{model.name}",
              "expected_bytes": model.stat().st_size, "generation": status, "ok": False}
    try:
        blocks, version = _read_embedded_payload_blocks_from_card(str(card))
        manifest = _v3_asset_manifest_from_blocks(blocks)
        matches = [entry for entry in (manifest or {}).get("assets", [])
                   if entry.get("path") == report["asset"]]
        if version != 3 or len(matches) != 1:
            raise RuntimeError("Cinter card missing exactly one Pleias Q4 native payload block")
        entry = matches[0]
        payload = blocks[int(entry["block"])]
        report["embedded_bytes"] = len(payload)
        report["source_sha256"] = _sha256_file(model)
        report["embedded_sha256"] = hashlib.sha256(payload).hexdigest()
        report["ok"] = (len(payload) == report["expected_bytes"] and
                        report["source_sha256"] == report["embedded_sha256"])
        if not report["ok"]:
            raise RuntimeError("Embedded Pleias Q4 does not match prepared model")
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Cinter model payload verification: ok={report['ok']} report={output}")
    if not report["ok"]:
        raise RuntimeError(f"Cinter model payload verification failed; see {output}")


def generate_template_cards(repo_root: Path, *, only_templates: set[str] | None = None, force_templates: set[str] | None = None) -> list[Path]:
    """Build template JPEG cards directly from canonical Builds/Templates/SVG.

    The migrated SVGs are authored inputs. They are never rewritten, converted
    from PSD/JSON, or reconstructed from generated card faces. Both native setup
    launchers invoke this same platform-neutral implementation.
    """
    import tempfile
    import xml.etree.ElementTree as ET

    from cf.io.CinterFileIO import infer_template_plugin_metadata, cinterforge_safe_uci_identifier
    from cf.io.CinterUCI import UCI, writeEXIF

    svg_root = builds_root(repo_root) / "Templates" / "SVG"
    dest_root = build_templates_root(repo_root)
    fingerprint_dir = builds_root(repo_root) / "Intermediates" / "Dirty" / "Templates"
    report_path = builds_root(repo_root) / "Templates" / "Manifest" / "template_generation_report.json"
    requested = {name.strip() for name in (only_templates or set()) if name.strip()}
    forced = {name.strip() for name in (force_templates or set()) if name.strip()}
    results: list[dict[str, Any]] = []
    generated: list[Path] = []

    def report() -> None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps({"schema": 1, "source_root": str(svg_root),
                        "output_root": str(dest_root), "templates": results},
                       indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    if not svg_root.is_dir():
        fail(f"Canonical SVG template directory is missing: {svg_root}")

    svg_sources: dict[str, Path] = {}
    for source in sorted(svg_root.rglob("*.svg"), key=lambda path: path.as_posix().casefold()):
        if source.name.startswith("._") or not source.is_file():
            continue
        key = source.stem.casefold()
        if key in svg_sources:
            fail(f"Duplicate canonical SVG template ID {source.stem}: {svg_sources[key]} and {source}")
        svg_sources[key] = source
    log(f"canonical SVG discovery: root={svg_root} templates={len(svg_sources)} requested={len(requested)}")
    if not svg_sources:
        fail(f"No canonical SVG templates found in {svg_root}")

    missing = sorted((name for name in requested if name.casefold() not in svg_sources), key=str.casefold)
    if missing:
        for name in missing:
            results.append({"template": name, "status": "missing", "reason": "No canonical SVG"})
        report()
        fail(f"Dirty template IDs have no canonical SVG in {svg_root}: {missing}")

    requested_keys = {name.casefold() for name in requested}
    forced_keys = {name.casefold() for name in forced}
    selected = [
        source for source in svg_sources.values()
        if not requested_keys or source.stem.casefold() in requested_keys
    ]
    fingerprint_dir.mkdir(parents=True, exist_ok=True)
    dest_root.mkdir(parents=True, exist_ok=True)

    for index, source in enumerate(selected, start=1):
        name = source.stem
        output = dest_root / f"{name}.jpg"
        fingerprint_path = fingerprint_dir / f"{name}.sha256"
        record: dict[str, Any] = {"template": name, "source": str(source), "output": str(output)}
        results.append(record)
        try:
            ET.parse(source)
            fingerprint = hashlib.sha256((TEMPLATE_PAYLOAD_FORMAT + ":svg-native-v1:").encode("ascii") + source.read_bytes()).hexdigest()
            previous = fingerprint_path.read_text(encoding="utf-8").strip() if fingerprint_path.is_file() else ""
            if name.casefold() == "conv-cinter":
                model, model_metadata = _cinter_card_model_source(repo_root)
                fingerprint = hashlib.sha256((fingerprint + ":" +
                    _sha256_file(model)).encode("ascii")).hexdigest()
            if name.casefold() not in forced_keys and output.is_file() and previous == fingerprint:
                if name.casefold() == "conv-cinter":
                    _cinter_card_report(repo_root, model, output, "unchanged")
                record["status"] = "unchanged"
                generated.append(output)
                log(f"SVG template unchanged: {name}")
                continue

            with tempfile.TemporaryDirectory(prefix="template-svg-", dir=dest_root) as work:
                work_dir = Path(work)
                jpeg = work_dir / f"{name}.jpg"
                payload_zip = work_dir / f"{name}.zip"
                _render_svg_card_face(source, jpeg)
                uci = UCI("")
                uci.initialize_from_generated_card(
                    "CINTER", "PLGN", datetime.now().strftime("%Y%m%d"),
                    cinterforge_safe_uci_identifier(name, 8), str(index + 1), "en",
                )
                plugin = infer_template_plugin_metadata(name, index, "")
                metadata = {
                    "uci": uci.getCardUCIString(),
                    "template_name": name,
                    "template_id": name,
                    "templateId": name,
                    "templatePlugin": plugin,
                    "pluginType": plugin["pluginType"],
                    "cardType": plugin["cardType"],
                    "kind": plugin["kind"],
                    "workspaceRoles": plugin["workspaceRoles"],
                    "aliases": plugin["aliases"],
                    "asset_list": [{"path": source.name, "name": source.name,
                                    "mime": "image/svg+xml", "size": source.stat().st_size,
                                    "role": "source"}],
                    "cinterui": {"source_files": [source.name]},
                }
                with zipfile.ZipFile(payload_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    archive.write(source, source.name)
                    if name.casefold() == "conv-cinter":
                        archive.write(model, f"Models/{model.name}", compress_type=zipfile.ZIP_STORED)
                writeEXIF(str(jpeg), json.dumps(metadata, ensure_ascii=False), "", str(payload_zip))
                os.replace(jpeg, output)
            if name.casefold() == "conv-cinter":
                _cinter_card_report(repo_root, model, output, "generated")
            fingerprint_path.write_text(fingerprint + "\n", encoding="utf-8")
            record["status"] = "generated"
            record["bytes"] = output.stat().st_size
            generated.append(output)
            log(f"SVG template generated: {name} source={source} output={output}")
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
            report()
            fail(f"SVG template generation failed: {name} source={source}: {exc}")

    report()
    log(f"SVG template generation complete: selected={len(selected)} generated={sum(r['status'] == 'generated' for r in results)} unchanged={sum(r['status'] == 'unchanged' for r in results)} report={report_path}")
    return generated


def _read_card_json(card_path: Path) -> dict[str, Any]:
    try:
        from cf.io.CinterUCI import getCardJSON
        data = getCardJSON(str(card_path))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def _find_pack_spreadsheet(repo_root: Path) -> Path | None:
    """Return the authored Pack CSV family identifier when installed."""
    family = Path("CinterForge Packs")
    return family if family_exists(family) else None

def _normalize_pack_type(raw_value: Any) -> str:
    """Normalize spreadsheet Type into the user-facing Pack folder/section."""
    text = str(raw_value or "").strip()
    if not text:
        return "Pack"
    lowered = text.lower()
    if lowered in {"maker", "collection", "collections"}:
        return "Collection"
    if lowered in {"cinter", "forge", "identifire"}:
        return text[:1].upper() + text[1:].lower()
    return _safe_output_stem(text, "Pack")


def _repo_relative_path_from_workbook(repo_root: Path, value: Any) -> Path | None:
    """Resolve workbook paths that may include the CinterForge repo folder name."""
    text = str(value or "").strip().replace("\\", "/")
    if not text:
        return None
    path = Path(text).expanduser()
    if path.is_absolute():
        return path
    parts = list(Path(text).parts)
    if parts and parts[0] == repo_root.name:
        path = Path(*parts[1:]) if len(parts) > 1 else Path("")
    return repo_root / path


def _require_safe_relative_path(value: Any, *, field: str, owner: str) -> Path:
    """Return a normalized relative path, failing for absolute/escaping paths."""
    text = str(value or "").strip().replace("\\", "/")
    if not text:
        fail(f"{owner} has empty {field}")
    rel = Path(text)
    if rel.is_absolute() or ".." in rel.parts:
        fail(f"{owner} {field} must be a safe relative path, got: {text}")
    if any(part in {"", "."} for part in rel.parts):
        fail(f"{owner} {field} is not a clean relative path: {text}")
    return rel


def _copy_payload_source_to_folder(source: Path, destination: Path) -> list[Path]:
    """Copy a required payload file/folder into a generated template folder."""
    copied: list[Path] = []
    if destination.exists():
        if destination.is_dir():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    if source.is_dir():
        for child in sorted(source.rglob("*"), key=lambda p: p.relative_to(source).as_posix().lower()):
            if not child.is_file():
                continue
            rel = child.relative_to(source)
            if any(part == ".DS_Store" or part.startswith("._") for part in rel.parts):
                continue
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(child, target)
            copied.append(target)
    elif source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied.append(destination)
    else:
        fail(f"Payload source missing: {source}")
    return copied


def _load_template_payload_specs(repo_root: Path, template_dir: Path, template_name: str) -> tuple[list[dict[str, Any]], list[Path]]:
    """Read optional <template_id>.payload.json for external build payloads.

    The manifest belongs beside the PSD/JS so the template owns its own card
    payload wiring.  The payload bytes themselves can stay out of source control;
    this manifest points to the staged/downloaded build output and generation
    fails loudly when a required payload is missing.
    """
    manifest_path = template_dir / f"{template_name}.payload.json"
    if not manifest_path.is_file():
        return [], []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        fail(f"Invalid template payload manifest {manifest_path}: {exc}")
    manifest_template_id = str(data.get("template_id") or template_name).strip()
    if manifest_template_id != template_name:
        fail(f"Payload manifest {manifest_path} template_id={manifest_template_id!r} does not match PSD template {template_name!r}")
    raw_payloads = data.get("payloads")
    if not isinstance(raw_payloads, list):
        fail(f"Payload manifest {manifest_path} must contain payloads: []")
    specs: list[dict[str, Any]] = []
    watched = [manifest_path]
    for index, raw in enumerate(raw_payloads, start=1):
        if not isinstance(raw, dict):
            fail(f"Payload manifest {manifest_path} payload #{index} must be an object")
        payload_id = str(raw.get("id") or f"payload-{index}").strip()
        owner = f"payload {payload_id} in {manifest_path.name}"
        source_path = _repo_relative_path_from_workbook(repo_root, raw.get("path"))
        if source_path is None:
            fail(f"{owner} is missing path")
        required = bool(raw.get("required", True))
        embed_as = _require_safe_relative_path(raw.get("embed_as") or f"Assets/Payloads/{payload_id}", field="embed_as", owner=owner)
        specs.append({
            "id": payload_id,
            "kind": str(raw.get("kind") or "external_payload"),
            "source": str(raw.get("source") or "external_build"),
            "source_path": source_path,
            "embed_as": embed_as,
            "required": required,
            "owner": owner,
        })
        # Missing external payloads must not block unrelated template/artwork
        # updates.  Keep the declared path in the fingerprint inputs so its
        # later appearance is detected, but enforce requiredness only when this
        # specific template is actually rebuilt and the payload is copied.
        watched.append(source_path)
        if source_path.is_dir():
            watched.extend([child for child in source_path.rglob("*") if child.is_file()])
    return specs, watched


def _copy_template_payloads(repo_root: Path, template_folder: Path, payload_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy external payload specs into the generated template folder."""
    copied_payloads: list[dict[str, Any]] = []
    for spec in payload_specs:
        source_path = Path(spec["source_path"])
        required = bool(spec.get("required", True))
        owner = str(spec.get("owner") or f"payload {spec.get('id', '')}").strip()
        if not source_path.exists():
            if required:
                fail(f"{owner} required source path does not exist: {source_path}")
            log(f"optional {owner} skipped; source path does not exist: {source_path}")
            continue
        embed_as = Path(spec["embed_as"])
        destination = template_folder / embed_as
        copied_files = _copy_payload_source_to_folder(source_path, destination)
        total_bytes = sum(p.stat().st_size for p in copied_files if p.is_file())
        copied_payloads.append({
            "id": spec["id"],
            "kind": spec["kind"],
            "source": spec["source"],
            "source_path": _display_path(repo_root, source_path),
            "embed_as": embed_as.as_posix(),
            "required": bool(spec.get("required", True)),
            "file_count": len(copied_files),
            "size_bytes": total_bytes,
        })
        log(f"embedded external template payload {spec['id']} -> {embed_as.as_posix()} ({len(copied_files)} files, {total_bytes} bytes)")
    return copied_payloads


def _validate_source_routing_manifests(repo_root: Path, template_dir: Path) -> list[Path]:
    """Validate optional source-card routing manifests against authoritative PSD sources.

    Routing metadata may live with plugin code while its PSDs are managed by an
    Assistant project.  In that case ``assistant_template_sources.json`` is the
    source of truth.  Legacy/non-Assistant manifests continue to resolve PSDs
    beside the routing manifest.
    """
    manifests = sorted(template_dir.glob("*.sources.json"), key=lambda p: p.name.lower())
    for manifest_path in manifests:
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            fail(f"Invalid source routing manifest {manifest_path}: {exc}")
        cards = data.get("source_cards")
        if not isinstance(cards, list) or not cards:
            fail(f"Source routing manifest {manifest_path} must contain non-empty source_cards: []")
        seen: set[str] = set()
        for index, entry in enumerate(cards, start=1):
            if not isinstance(entry, dict):
                fail(f"Source routing manifest {manifest_path} source_cards[{index}] must be an object")
            template_id = str(entry.get("template_id") or "").strip()
            if not template_id:
                fail(f"Source routing manifest {manifest_path} source_cards[{index}] is missing template_id")
            if template_id in seen:
                fail(f"Source routing manifest {manifest_path} duplicates template_id {template_id}")
            seen.add(template_id)
            template_path_value = entry.get("template_path") or f"{template_id}.psd"
            rel = _require_safe_relative_path(template_path_value, field="template_path", owner=f"source_cards[{template_id}]")

            psd_path = _resolve_source_routing_psd(
                repo_root,
                manifest_path,
                template_id,
                rel,
            )

            if not psd_path.is_file():
                fail(f"Source routing manifest {manifest_path} points to missing PSD for {template_id}: {psd_path}")
            if psd_path.stem != template_id:
                fail(f"Source routing manifest {manifest_path} template_id {template_id} does not match PSD stem {psd_path.stem}")
            extensions = entry.get("extensions") or []
            mime_types = entry.get("mime_types") or []
            if not isinstance(extensions, list) or not isinstance(mime_types, list):
                fail(f"Source routing manifest {manifest_path} entry {template_id} must use list fields for extensions and mime_types")
            if not extensions and not mime_types:
                fail(f"Source routing manifest {manifest_path} entry {template_id} has no extensions or mime_types")
    return manifests


def _resolve_pack_psd_column(repo_root: Path, row: dict[str, Any], column_names: tuple[str, ...], *, label: str, pack_name: str, artifact_name: str, required: bool = True, allow_missing: bool = False) -> Path | None:
    """Resolve a Pack spreadsheet PSD path column and fail with row context.

    Pack rows now carry two separate PSD contracts:
    ``pack_path`` is the visible Pack thumbnail/card template, while
    ``template_path`` is the template used for child cards or installer MOD
    cards inside that Pack.  Keeping those paths distinct prevents INSTALL-Mod
    artwork slots from being treated as authored Pack artwork.
    """
    value = _spreadsheet_row_value(row, *column_names)
    if not str(value or "").strip():
        if required:
            fail(f"Pack spreadsheet row is missing {label} for {pack_name} ({artifact_name}). Add {label} to the row.")
        return None
    resolved = _repo_relative_path_from_workbook(repo_root, value)
    if resolved is None:
        fail(f"Pack spreadsheet {label} could not be resolved for {pack_name} ({artifact_name}): {value}")

    # Assistant metadata owns every migrated PSD, even when a downloaded legacy
    # Templates tree happens to recreate the old workbook path.  Resolve by the
    # authored PSD filename first so the same template cannot enter dependency
    # maps twice under both its obsolete and authoritative physical locations.
    assistant_resolved = _resolve_assistant_psd_by_filename(repo_root, Path(str(value)).name)
    if assistant_resolved is not None:
        if assistant_resolved.resolve() != resolved.resolve():
            log(f"resolved Pack spreadsheet {label} through authoritative Assistant metadata: {value} -> {assistant_resolved}")
        resolved = assistant_resolved
    elif not resolved.is_file():
        if allow_missing:
            if required:
                log(
                    f"deferred missing Pack spreadsheet {label} for {pack_name} ({artifact_name}) "
                    f"until dirty-target generation selects that Pack: {resolved}"
                )
                return resolved
            log(
                f"ignored stale optional Pack spreadsheet {label} for {pack_name} ({artifact_name}); "
                f"exact Cards rows do not require that PSD unless installer/mapping metadata still references it: {resolved}"
            )
            return None
        fail(f"Pack spreadsheet {label} does not exist for {pack_name} ({artifact_name}): {resolved}")
    if resolved.suffix.lower() != ".psd":
        fail(f"Pack spreadsheet {label} must point to a PSD for {pack_name} ({artifact_name}): {resolved}")
    return resolved


def _pack_template_path_from_row(repo_root: Path, row: dict[str, Any], pack_name: str, artifact_name: str) -> Path | None:
    """Resolve the optional child/installer template_path for a Pack row.

    ``pack_path`` is the visible Pack face.  ``template_path`` is only for Pack
    contents: wildcard child-card expansion and INSTALL-Mod payload validation.
    Rows that list exact Cards do not need a separate content template, so this
    resolver is intentionally optional.
    """
    return _resolve_pack_psd_column(
        repo_root,
        row,
        (
            # New workbooks separate the visible Pack face from the template
            # used for Pack contents.  Prefer the explicit child/card-template
            # columns before legacy template_path so stale shared INSTALL-Mod
            # values cannot override the Pack-specific contract.
            "content_template_path", "Content Template Path",
            "card_template_path", "Card Template Path",
            "cards_template_path", "Cards Template Path",
            "child_template_path", "Child Template Path",
            "child_card_template_path", "Child Card Template Path",
            "Pack Card Template Path", "Pack Contents Template Path",
            "Card Template", "Cards Template", "Content Template",
            "template_path", "Template Path", "Template PSD", "PSD Path",
        ),
        label="template_path",
        pack_name=pack_name,
        artifact_name=artifact_name,
        required=False,
        allow_missing=True,
    )


def _pack_face_path_from_row(repo_root: Path, row: dict[str, Any], pack_name: str, artifact_name: str) -> Path:
    """Resolve the visible Pack card PSD declared by required ``pack_path``.

    Spreadsheet parsing must remain data-only.  Update Artwork intentionally
    evaluates every enabled Pack row before it knows which Pack masters are
    actually dirty; failing here on an unrelated historical Pack PSD makes one
    stale row block every artwork update.  Keep the column itself required, but
    defer the file-existence check until ``generate_packs`` has applied the exact
    dirty Pack selection.  The selected Pack is still validated by
    ``_pack_template_psd_from_spec`` immediately before any rendering/packaging.

    Falling back to ``template_path`` remains forbidden: INSTALL-Mod templates
    are content templates, not visible Pack faces.
    """
    return _resolve_pack_psd_column(
        repo_root,
        row,
        ("pack_path", "Pack Path", "Pack PSD", "Pack Template", "Pack Template Path", "pack_template_path"),
        label="pack_path",
        pack_name=pack_name,
        artifact_name=artifact_name,
        required=True,
        allow_missing=True,
    ) or Path()


def _template_id_from_template_path(template_path: Path) -> str:
    """Use the concrete PSD stem as the embedded template id."""
    return _safe_output_stem(template_path.stem, "PackTemplate")


def _pack_template_psd_from_spec(repo_root: Path, spec: dict[str, Any]) -> Path:
    """Resolve the visible Pack thumbnail PSD from spreadsheet pack_path."""
    template_path = spec.get("pack_path") or spec.get("pack_template_path") or spec.get("template_path")
    if not template_path:
        fail(f"Pack row {spec.get('name') or spec.get('title')} has no pack_path. Pack template inference is not allowed.")
    candidate = Path(str(template_path)).expanduser()
    if not candidate.is_file():
        fail(f"Pack pack_path no longer exists for {spec.get('name') or spec.get('title')}: {candidate}")
    return candidate


def _pack_content_template_psd_from_spec(repo_root: Path, spec: dict[str, Any]) -> Path:
    """Resolve the child/installer template PSD from spreadsheet template_path."""
    template_path = spec.get("content_template_path") or spec.get("template_path")
    if not template_path:
        fail(f"Pack row {spec.get('name') or spec.get('title')} has no template_path for child card/installer contents.")
    candidate = Path(str(template_path)).expanduser()
    if not candidate.is_file():
        fail(f"Pack template_path no longer exists for {spec.get('name') or spec.get('title')}: {candidate}")
    return candidate


def _pack_card_output_path(repo_root: Path, row_card_path: Any, pack_type: str, fallback_name: str) -> Path:
    """Return the setup/automation-only Pack master card path.

    Workbook rows may still point at the old runtime-looking
    Builds/SteamPipe/PlugIns/Packs or Builds/SteamPipe/Packs locations.  Treat those values
    as names only: generated Pack masters now live under
    Builds/Intermediates/Packs/PackMasters/<Type> so the DLC tree does not contain
    source/build artifacts.
    """
    normalized_type = _normalize_pack_type(pack_type)
    raw = str(row_card_path or "").strip().replace("\\", "/")
    filename = _safe_output_stem(fallback_name, "Pack") + ".jpg"
    if raw:
        raw_path = Path(raw)
        if raw_path.suffix.lower() == ".jpg":
            filename = raw_path.name
        elif raw_path.name:
            filename = f"{raw_path.name}.jpg"
        parts = [str(part) for part in raw_path.parts]
        if "Intermediates" in parts and "PackMasters" in parts:
            resolved = _repo_relative_path_from_workbook(repo_root, raw)
            if resolved:
                return resolved if resolved.suffix.lower() == ".jpg" else resolved.with_suffix(".jpg")
    return build_packs_root(repo_root) / normalized_type / filename


def _pack_artifact_name_from_row(row: dict[str, Any]) -> str:
    card_path = _spreadsheet_row_value(row, "Card Path", "CardPath", "Output Path")
    if card_path:
        name = Path(str(card_path).replace("\\", "/")).name
        if name:
            return Path(name).stem
    return _safe_output_stem(_spreadsheet_row_value(row, "Pack Name", "Title", "Name"), "Pack")


def _pack_publish_date(value: Any) -> str:
    text = str(value or "").strip()
    if not text or text.lower() in {"current_day", "current day", "today", "now"}:
        return datetime.now().strftime("%Y-%m-%d")
    return text


def _steam_appid_and_name(value: Any) -> tuple[str, str]:
    """Split spreadsheet cells like "4921790 CinterForge - Foo"."""
    text = str(value or "").strip()
    if not text:
        return "", ""
    parts = text.split(None, 1)
    if parts and parts[0].isdigit():
        return parts[0], (parts[1].strip() if len(parts) > 1 else "")
    return "", text


def _pack_mapping_key(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("cinterforge -", "")
    text = text.replace("cinterforge", "")
    text = text.replace("pack", "")
    return "".join(ch for ch in text if ch.isalnum())


def _pack_mapping_aliases(spec: dict[str, Any]) -> list[str]:
    """Return DLC Mapping candidate headings from workbook data only.

    Pack rows may provide explicit mapping aliases in columns such as
    ``DLC Mapping`` or ``Mapping Alias``.  Otherwise the row's own product
    names/titles are used.  Template-family/product-specific fallback tables are
    intentionally avoided here; if a human-readable pack name does not match the
    DLC Mappings tab, the workbook should carry the alias instead of code.
    """
    values = [
        spec.get("artifact_name"), spec.get("name"), spec.get("title"),
        spec.get("steam_app_name"), spec.get("pack_name"), spec.get("raw_type"),
    ]
    values.extend(spec.get("mapping_aliases") or [])
    out: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in out:
            out.append(text)
    return out


def _load_pack_dlc_mappings(path: Path | None) -> dict[str, list[dict[str, Any]]]:
    """Read the optional DLC Mappings tab from CinterForge Packs CSV inputs.

    Format supported by the current workbook:
      Heading row:  <Pack/section name>
      DLC row:      <DLC AppID and name> | <platform/support label>

    Returned keys are normalized heading aliases.  Disabled rows are ignored when
    an Enabled/Disabled column is present, but the current free-form mapping tab
    does not require headers.
    """
    if not path or not family_exists(path):
        return {}
    try:
        wb = load_csv_workbook(path)
    except Exception as exc:
        log(f"WARNING: could not read Pack DLC mappings {path}: {exc}")
        return {}
    if "DLC Mappings" not in wb.sheetnames:
        return {}
    ws = wb["DLC Mappings"]
    mappings: dict[str, list[dict[str, Any]]] = {}
    current_heading = ""
    for row_number, values in enumerate(ws.iter_rows(values_only=True), start=1):
        cells = [str(v).strip() if v is not None else "" for v in values]
        if not any(cells):
            continue
        first = cells[0]
        app_id, dlc_name = _steam_appid_and_name(first)
        if app_id:
            if not current_heading:
                log(f"WARNING: DLC mapping row {row_number} has DLC before a heading: {first}")
                continue
            entry = {
                "appid": app_id,
                "app_id": app_id,
                "name": dlc_name or first,
                "display_name": dlc_name or first,
                "support": cells[1] if len(cells) > 1 else "",
                "platform": cells[1] if len(cells) > 1 else "",
                "models_folder_name": _dlc_models_folder_name(dlc_name or first),
                "models_folder": f"DLC/Models/{_dlc_models_folder_name(dlc_name or first)}",
                "expected_install_path": f"DLC/Models/{_dlc_models_folder_name(dlc_name or first)}",
                "source_sheet": "DLC Mappings",
                "source_row": row_number,
            }
            mappings.setdefault(_pack_mapping_key(current_heading), []).append(entry)
            continue
        current_heading = first
        mappings.setdefault(_pack_mapping_key(current_heading), [])
    return mappings


def _mapped_dlcs_for_pack(spec: dict[str, Any], mappings: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    if not mappings:
        return []
    for alias in _pack_mapping_aliases(spec):
        key = _pack_mapping_key(alias)
        if key in mappings and mappings[key]:
            return list(mappings[key])
    # Conservative fallback: allow partial heading/name containment after both
    # sides are normalized, but only when exactly one mapping matches.
    candidate_keys = {_pack_mapping_key(alias) for alias in _pack_mapping_aliases(spec) if _pack_mapping_key(alias)}
    hits: list[list[dict[str, Any]]] = []
    for heading_key, entries in mappings.items():
        if not entries:
            continue
        if any(heading_key in key or key in heading_key for key in candidate_keys):
            hits.append(entries)
    return list(hits[0]) if len(hits) == 1 else []


def _steam_safe_folder_name(value: Any, fallback: str = "DLC") -> str:
    """Return a readable Steam-depot folder name that is safe on macOS/Windows.

    Steam DLC names can contain punctuation such as ``Magic: The Gathering``.
    The installed depot path must also work on Windows, so strip filesystem
    separator/control characters while preserving the human-readable product
    name as much as possible.
    """
    text = str(value or "").strip().replace("\\", "/")
    text = Path(text).name.strip() if text else ""
    if not text:
        text = fallback
    for ch in '<>:"/\\|?*':
        text = text.replace(ch, "")
    text = " ".join(text.split()).strip(" .")
    return text or fallback


def _pack_models_folder_name(spec: dict[str, Any]) -> str:
    """Return the Pack DLC depot folder for a Pack spreadsheet row.

    Packs are their own Steam DLCs.  Their fully-loaded Pack payload card is
    staged into Builds/Models/<Pack Steam Name>/Cards, not into any mapped
    model/content DLC folder.  The Pack card metadata still records bound DLCs
    so the runtime can manage/install/remove the associated model downloads.
    """
    return _steam_safe_folder_name(
        spec.get("steam_app_name")
        or spec.get("pack_name")
        or spec.get("name")
        or spec.get("title")
        or spec.get("artifact_name")
        or spec.get("steam_app_id")
        or "Pack",
        "Pack",
    )


def _dlc_models_folder_name(value: Any) -> str:
    """Return the on-disk DLC/Models folder name for a DLC display name.

    Steam product names in the Packs spreadsheet are usually prefixed with
    ``CinterForge -`` while the build/upload folders are intentionally shorter
    names such as ``SDXL ONNX Turbo``.  Keep that normalization in one place so
    Pack smart thumbnails, payload-card staging, and Steam depot paths agree.
    """
    text = str(value or "").strip().replace("\\", "/")
    if not text:
        return ""
    text = Path(text).name.strip()
    lowered = text.lower()
    prefix = "cinterforge -"
    if lowered.startswith(prefix):
        text = text[len(prefix):].strip()
    while "  " in text:
        text = text.replace("  ", " ")
    return text


def _dlc_payload_cards_dir(repo_root: Path, dlc_entry: dict[str, Any]) -> Path:
    folder_name = _dlc_models_folder_name(
        dlc_entry.get("models_folder_name")
        or dlc_entry.get("folder_name")
        or dlc_entry.get("name")
        or dlc_entry.get("display_name")
        or dlc_entry.get("appid")
        or "DLC"
    ) or "DLC"
    return build_models_root(repo_root) / folder_name / "Cards"


def _pack_payload_card_path(repo_root: Path, spec: dict[str, Any], safe_name: str) -> Path:
    """Return the canonical heavy Pack payload card path for a Pack row."""

    pack_folder_name = _pack_models_folder_name(spec)
    return build_models_root(repo_root) / pack_folder_name / "Cards" / f"{safe_name}.jpg"


def _write_pack_payload_card(
    repo_root: Path,
    source_card_image: Path,
    pack_path: Path,
    pack_manifest: dict[str, Any],
    spec: dict[str, Any],
    safe_name: str,
    pack_download_size: str,
) -> Path | None:
    """Stage one fully-loaded Pack card into that Pack's own DLC depot folder.

    Packs are Steam DLCs.  The smart thumbnail lives in Builds/SteamPipe/Packs for the
    UI, but the payload-filled card must be uploaded through the Pack's own depot
    rooted at Builds/Models/<Pack Steam Name>.  Mapped model/content DLCs are
    recorded in metadata only; Pack payload cards are not copied into those model
    folders.
    """
    if not source_card_image.is_file():
        fail(f"Missing Pack card face for payload staging: {source_card_image}")
    if not pack_path.is_file():
        fail(f"Missing Pack payload archive for payload staging: {pack_path}")

    # Validate the exact archive that will be embedded, not a separate staging
    # directory. Missing SVGs or legacy template compositor assets are fatal.
    with zipfile.ZipFile(pack_path) as archive:
        entries = archive.namelist()
        svg_entries = [name for name in entries if name.startswith("SVG/") and name.lower().endswith(".svg")]
        if len(svg_entries) != 1:
            fail(f"Pack payload must contain exactly one own SVG: {pack_path} ({svg_entries})")
        legacy_entries = [name for name in entries if name.startswith("Preview/") or name.startswith("Textures/")]
        if legacy_entries:
            fail(f"Pack payload contains legacy preview/texture assets: {pack_path}: {legacy_entries}")

    payload_card_path = _pack_payload_card_path(repo_root, spec, safe_name)
    cards_dir = payload_card_path.parent
    pack_folder_name = cards_dir.parent.name
    cards_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_card_image, payload_card_path)
    # The source Pack master may already be a smart card from a previous
    # automation/finalize cycle. Strip that old appended payload before writeEXIF
    # writes the current Pack payload, so replacement means replacement instead
    # of recursive growth.
    _rewrite_file_as_visible_jpeg_only(payload_card_path, label="Pack payload-card face")

    payload = dict(pack_manifest)
    payload.update({
        "schema": "cinterforge.pack.payload.v1",
        "smart_thumbnail": False,
        "contains_payload": True,
        "payload_policy": "embedded_pack_payload",
        "payload_card_role": "steam_pack_dlc_payload_card",
        "pack_archive": pack_path.name,
        "pack_intermediate": _display_path(repo_root, pack_path),
        "download_size": pack_download_size,
        "Download Size (text)": pack_download_size,
        "steam_app_id": str(spec.get("steam_app_id") or pack_manifest.get("steam_app_id") or ""),
        "steam_app_name": str(spec.get("steam_app_name") or pack_manifest.get("steam_app_name") or pack_folder_name),
        "pack_models_folder": _display_path(repo_root, cards_dir.parent),
        "models_folder": _display_path(repo_root, cards_dir.parent),
        "payload_card_image": _display_path(repo_root, payload_card_path),
    })
    writeEXIF(str(payload_card_path), json.dumps(payload, ensure_ascii=False), "", str(pack_path))
    log(f"wrote pack payload card {_display_path(repo_root, payload_card_path)} -> pack depot root {_display_path(repo_root, cards_dir.parent)}")
    return payload_card_path


def _remove_misplaced_pack_payload_cards(repo_root: Path, safe_name: str, correct_payload_card: Path | None) -> None:
    """Remove old generated Pack payload cards from mapped model DLC folders.

    A previous generator version copied Pack payload cards into each bound model
    DLC.  Only remove the exact generated Pack filename and never touch arbitrary
    user/model content.
    """
    models_root = build_models_root(repo_root)
    if not models_root.is_dir():
        return
    correct = correct_payload_card.resolve() if correct_payload_card else None
    for candidate in models_root.glob(f"*/Cards/{safe_name}.jpg"):
        try:
            if correct and candidate.resolve() == correct:
                continue
            candidate.unlink()
            log(f"removed misplaced Pack payload card {_display_path(repo_root, candidate)}")
        except Exception as exc:
            log(f"WARNING: failed to remove misplaced Pack payload card {candidate}: {exc}")


def _parse_alias_list_cell(value: Any) -> list[str]:
    """Parse semicolon/comma/newline separated spreadsheet alias cells."""
    text = str(value or "").strip()
    if not text:
        return []
    parts = [part.strip() for part in re.split(r"[;,\n]+", text) if part.strip()]
    out: list[str] = []
    for part in parts:
        if part not in out:
            out.append(part)
    return out




def _unavailable_external_template_mirrors(repo_root: Path) -> list[tuple[str, Path]]:
    """Return declared build-template mirrors for unavailable optional Assistants."""
    result: list[tuple[str, Path]] = []
    for entry in assistant_project_entries(repo_root):
        if bool(entry.get("available")) or not bool(entry.get("optional", False)):
            continue
        assistant_id = str(entry.get("assistant_id") or "").strip()
        build_mirror = str(entry.get("build_mirror") or "").strip()
        if not assistant_id or not build_mirror:
            fail(f"Unavailable optional external Assistant entry is incomplete: {entry}")
        assistant_name = Path(build_mirror).name
        mirror = builds_root(repo_root) / "Templates" / "Input" / "AssistantTemplates" / assistant_name
        result.append((assistant_id, mirror))
    return result


def _pack_row_unavailable_external_assistant(repo_root: Path, row: dict[str, Any]) -> str | None:
    raw_paths = [
        _spreadsheet_row_value(row, "pack_path", "Pack Path", "Pack PSD", "Pack Template", "Pack Template Path", "pack_template_path"),
        _spreadsheet_row_value(row, "template_path", "Template Path", "Template PSD", "PSD Path"),
    ]
    for assistant_id, mirror in _unavailable_external_template_mirrors(repo_root):
        mirror_key = os.path.normcase(str(mirror.resolve(strict=False)))
        for raw in raw_paths:
            if not str(raw or "").strip():
                continue
            candidate = _repo_relative_path_from_workbook(repo_root, raw)
            if candidate is None:
                continue
            candidate_key = os.path.normcase(str(candidate.resolve(strict=False)))
            try:
                common = os.path.commonpath([mirror_key, candidate_key])
            except ValueError:
                continue
            if common == mirror_key:
                return assistant_id
    return None


def _iter_pack_spreadsheet_specs(path: Path, repo_root: Path) -> list[dict[str, Any]]:
    """Read enabled Pack rows from CinterForge Packs CSV inputs."""
    try:
        wb = load_csv_workbook(path)
    except Exception as exc:
        log(f"WARNING: could not read Pack spreadsheet {path}: {exc}")
        return []

    specs: list[dict[str, Any]] = []
    for ws in wb.worksheets:
        if ws.title.strip().lower() in {"instructions", "sheet3"}:
            continue
        rows = ws.iter_rows(values_only=True)
        try:
            headers = next(rows)
        except StopIteration:
            continue
        header_names = [str(h).strip() if h is not None else "" for h in headers]
        lowered = {h.lower() for h in header_names if h}
        if "pack name" not in lowered and "title" not in lowered:
            continue
        for row_values in rows:
            row = {header_names[i]: row_values[i] if i < len(row_values) else None for i in range(len(header_names)) if header_names[i]}
            if not any(v not in (None, "") for v in row.values()):
                continue
            if not _spreadsheet_row_enabled(row):
                continue
            artifact_name = _pack_artifact_name_from_row(row)
            unavailable_assistant = _pack_row_unavailable_external_assistant(repo_root, row)
            pack_type_raw = _spreadsheet_row_value(row, "Type", "Pack Type", "Section")
            normalized_type = _normalize_pack_type(pack_type_raw)
            title = _spreadsheet_row_value(row, "Title", "Pack Name", "Name") or artifact_name
            pack_name = _spreadsheet_row_value(row, "Pack Name", "Title", "Name") or title
            steam_app_id, steam_app_name = _steam_appid_and_name(_spreadsheet_row_value(row, "DLC", "Pack DLC", "Steam App", "Steam AppID", "AppID"))
            card_path = _pack_card_output_path(repo_root, _spreadsheet_row_value(row, "Card Path", "CardPath", "Output Path"), pack_type_raw, artifact_name)
            pack_path = _pack_face_path_from_row(repo_root, row, pack_name, artifact_name)
            content_template_path = _pack_template_path_from_row(repo_root, row, pack_name, artifact_name)
            template_id = _template_id_from_template_path(pack_path)
            content_template_id = _template_id_from_template_path(content_template_path or pack_path)
            row_label = f"{pack_name} ({artifact_name})"
            cards, expand_variants = _parse_pack_cards_cell(_spreadsheet_row_value(row, "Cards", "Card List", "Card Payloads", "Contents"), row_label)
            required_count = _parse_pack_count_cell(_spreadsheet_row_value(row, "Count", "Card Count", "Required Count"), row_label)
            if expand_variants and content_template_path is None:
                # Use the Pack PSD folder only as a folder hint for wildcard
                # expansion.  _expand_pack_variant_cards_from_template_path()
                # excludes PACK-* wrapper PSDs and their matching base template,
                # so this does not turn the visible Pack face into Pack content.
                content_template_path = pack_path
                content_template_id = _template_id_from_template_path(content_template_path)
            if not cards and not expand_variants and required_count not in (0, None):
                fail(f"Pack row {row_label} has Count={required_count} but no Cards data")
            spec: dict[str, Any] = {
                "kind": normalized_type,
                "raw_type": pack_type_raw,
                "name": pack_name,
                "title": title,
                "description": _spreadsheet_row_value(row, "Description", "Enriched Description", "Long Description"),
                "steam_app_id": steam_app_id,
                "steam_app_name": steam_app_name,
                "number": _spreadsheet_row_value(row, "Number", "No", "Index"),
                "publish_date": _pack_publish_date(_spreadsheet_cell(row, "Publish Date", "Date")),
                "artwork_path": _spreadsheet_row_value(row, "artwork_path", "Artwork Path", "Artwork", "Thumbnail"),
                "template": template_id,
                "template_path": pack_path.as_posix(),
                "pack_path": pack_path.as_posix(),
                "pack_template_path": pack_path.as_posix(),
                "content_template": content_template_id,
                "content_template_path": content_template_path.as_posix() if content_template_path else "",
                "cards": cards,
                "expand_variants": expand_variants,
                "required_count": required_count,
                "artifact_name": artifact_name,
                "pack_card_path": card_path,
                "pack_folder": normalized_type,
                "mapping_aliases": _parse_alias_list_cell(_spreadsheet_row_value(row, "DLC Mapping", "DLC Mapping Alias", "DLC Mapping Aliases", "Mapping", "Mapping Alias", "Mapping Aliases", "DLC Mappings Heading")),
                "_spreadsheet": True,
                "_source": path.as_posix(),
                "_sheet": ws.title,
                "owner_assistant_id": unavailable_assistant or "",
                "owner_assistant_available": unavailable_assistant is None,
            }
            specs.append(spec)
    return specs


def _pack_spec_key(spec: dict[str, Any]) -> str:
    return _normalize_mod_lookup_key(spec.get("artifact_name") or spec.get("name") or spec.get("title"))


def _parse_pack_cards_cell(value: Any, row_label: str) -> tuple[list[str], bool]:
    """Parse the Pack workbook Cards cell.

    Data contract:
      [] or blank          -> no card payloads
      [*]                  -> expand concrete PSD variants from template_path's folder
      JSON list            -> exact generated card stems
      [A,B,C]              -> exact generated card stems without JSON quoting
      ;/comma/newline text -> exact generated card stems

    The workbook is the source of truth.  Supporting simple spreadsheet list
    syntax is not a fallback; it is an explicit data format that keeps Pack rows
    readable for non-programmers while still failing if a named card is missing.
    """
    text = str(value or "").strip()
    if not text or text == "[]":
        return [], False
    if text.replace(" ", "") == "[*]":
        return [], True
    parsed: Any = None
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
        except Exception:
            # Spreadsheet-friendly bracket list: [A,B,C].  Tokens are still
            # exact generated card IDs; no keyword matching or inference occurs.
            inner = text[1:-1].strip()
            if not inner:
                return [], False
            parts = re.split(r"[;,\n]+", inner)
            names = [part.strip().strip('"').strip("'") for part in parts if part.strip().strip('"').strip("'")]
            if names == ["*"]:
                return [], True
            return names, False
    if parsed is not None:
        if not isinstance(parsed, list):
            fail(f"Pack row {row_label} Cards JSON must be a list")
        names = [str(item).strip() for item in parsed if str(item or "").strip()]
        if names == ["*"]:
            return [], True
        return names, False
    parts = re.split(r"[;,\n]+", text)
    names = [part.strip().strip('"').strip("'") for part in parts if part.strip().strip('"').strip("'")]
    if names == ["*"]:
        return [], True
    return names, False


def _parse_pack_count_cell(value: Any, row_label: str) -> int | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        numeric = float(text)
    except Exception:
        fail(f"Pack row {row_label} Count must be numeric, got: {text}")
    if numeric < 0 or int(numeric) != numeric:
        fail(f"Pack row {row_label} Count must be a non-negative whole number, got: {text}")
    return int(numeric)


def _expand_pack_variant_cards_from_template_path(template_root: Path, pack_template_psd: Path) -> list[str]:
    """Expand [*] using concrete content-card PSD siblings.

    Pack folders can contain both content card templates and a visible Pack
    wrapper PSD, for example CRAFTMASTER-Skin.psd plus
    PACK-CRAFTMASTER-Skin.psd.  The Pack wrapper is generated into
    Builds/Templates so automation can render Pack thumbnails, but it is not a
    child card inside the Pack archive.  Exclude PACK-* files from wildcard
    expansion so Count continues to describe only the authored content cards.
    """
    sibling_psds = sorted(
        [p for p in pack_template_psd.parent.glob("*.psd") if p.is_file() and not p.name.startswith(".")],
        key=lambda p: p.stem.lower(),
    )
    variant_stems: list[str] = []
    skipped_pack_wrappers: list[str] = []
    wrapper_base_stem = pack_template_psd.stem[5:] if pack_template_psd.stem.upper().startswith("PACK-") else ""
    for psd in sibling_psds:
        if psd.stem == pack_template_psd.stem:
            continue
        if wrapper_base_stem and psd.stem == wrapper_base_stem:
            # When Cards=[*] is anchored from PACK-<Template>.psd, the
            # unprefixed <Template>.psd is the editable source template, not a
            # child card variant.  Do not count it as Pack content.
            continue
        if psd.stem.upper().startswith("PACK-"):
            skipped_pack_wrappers.append(psd.stem)
            continue
        variant_stems.append(psd.stem)
    names = variant_stems if variant_stems else [pack_template_psd.stem]
    if skipped_pack_wrappers:
        log(f"Pack Cards=[*] ignored Pack wrapper PSD(s) beside {pack_template_psd.stem}: {skipped_pack_wrappers}")
    missing = [name for name in names if not (template_root / f"{name}.jpg").is_file()]
    if missing:
        fail(f"Pack Cards=[*] for {pack_template_psd} expanded to missing generated template cards: {missing}")
    return names


def _pack_data_reference_catalog(repo_root: Path) -> dict[str, dict[str, Any]]:
    """Return exact non-card relationship IDs accepted by Pack ``Cards`` cells.

    ``Cards`` is the authored list of things a Pack provides.  Most entries are
    generated template-card IDs, but model/data Packs also reference a DLC
    workbook tab or a RAG topic tab.  Those relationship entries are metadata;
    they are not expected to exist as ``Builds/Templates/Output/<name>.jpg``.
    """
    catalog: dict[str, dict[str, Any]] = {}

    def add(reference_id: Any, *, kind: str, source: Path, extra: dict[str, Any] | None = None) -> None:
        key = str(reference_id or "").strip()
        if not key:
            return
        entry: dict[str, Any] = {
            "id": key,
            "kind": kind,
            "source": _display_path(repo_root, source),
        }
        if extra:
            entry.update(extra)
        catalog[key] = entry

    try:
        from openpyxl import load_workbook
    except Exception as exc:
        fail(f"openpyxl is required to resolve Pack data relationships: {exc}")

    # IF story IDs in Pack Cards cells are product relationships to standalone story Packs.
    try:
        from cf.ifserver.data.project_catalog import generate_projects_manifest

        # update-data writes this manifest only after resolving Agatha's authored
        # project membership into the runnable story products.  Keep that
        # distinction here too: an authored Series such as STORY-Frobozz is a
        # valid Pack relationship, but it is intentionally absent from this
        # runnable-product manifest and therefore owns no Play payload.
        runnable_manifest = (
            builds_root(repo_root)
            / "InteractiveFiction"
            / "Intermediates"
            / "ProductStaging"
            / "Interactive Fiction Starter Pack"
            / "interactive_fiction.json"
        )
        runnable_story_ids: set[str] | None = None
        if runnable_manifest.is_file():
            runnable_payload = json.loads(runnable_manifest.read_text(encoding="utf-8"))
            items = runnable_payload.get("items")
            if not isinstance(items, list):
                fail(f"Interactive Fiction runnable-product manifest is missing items[]: {runnable_manifest}")
            runnable_story_ids = {
                str(item.get("story_id") or "").strip()
                for item in items
                if isinstance(item, dict) and str(item.get("story_id") or "").strip()
            }

        # Production project authority lives under Builds/InteractiveFiction/Projects.
        # Preserve project_type here. Series/metaprojects are valid authored Pack
        # relationships, but deliberately have no standalone Play closure.
        project_catalog = generate_projects_manifest(
            mode="editor",
            publish=False,
            include_files=False,
        )
        for project in project_catalog.get("projects", []):
            if not isinstance(project, dict):
                continue
            story_id = str(project.get("id") or "").strip()
            if not story_id:
                continue
            project_type = str(project.get("project_type") or "Story").strip() or "Story"
            project_root = builds_root(repo_root) / "InteractiveFiction" / "Projects" / story_id
            source = project_root if project_type == "Series" else project_root / "Play"
            add(
                story_id,
                kind="interactive-fiction-story-pack",
                source=source,
                extra={
                    "story_id": story_id,
                    "title": str(project.get("title") or story_id.removeprefix("STORY-").replace("-", " ")),
                    "project_type": project_type,
                    "runtime_pack_required": (
                        story_id in runnable_story_ids
                        if runnable_story_ids is not None
                        else project_type != "Series"
                    ),
                },
            )
    except Exception as exc:
        fail(f"Could not enumerate Interactive Fiction story Pack relationships: {exc}")

    dlc_workbook = _find_dlc_spreadsheet(repo_root)
    if dlc_workbook and family_exists(dlc_workbook):
        wb = load_csv_workbook(dlc_workbook)
        for ws in wb.worksheets:
            add(ws.title, kind="dlc-sheet", source=dlc_workbook, extra={"sheet": ws.title})

    # Pack Cards cells may also name a heading from the authored DLC Mappings
    # worksheet in CinterForge Packs CSV inputs.  A heading is a relationship object,
    # not a generated template card, and therefore must be accepted exactly the
    # same way DLC workbook sheet names and RAG topic IDs are accepted.  This is
    # particularly important for the Interactive Fiction Assistant Pack, whose
    # authored Cards list contains ``Interactive Fiction Starter Pack`` to bind
    # the Assistant pack to its installer DLC mapping.
    pack_workbook = _find_pack_spreadsheet(repo_root)
    if pack_workbook and family_exists(pack_workbook):
        wb = load_csv_workbook(pack_workbook)
        if "DLC Mappings" in wb.sheetnames:
            ws = wb["DLC Mappings"]
            current_heading = ""
            current_row = 0
            mapping_rows: dict[str, list[dict[str, str]]] = {}
            for row_number, values in enumerate(ws.iter_rows(values_only=True), start=1):
                cells = [str(v).strip() if v is not None else "" for v in values]
                if not any(cells):
                    continue
                first = cells[0]
                app_id, dlc_name = _steam_appid_and_name(first)
                if app_id:
                    if current_heading:
                        mapping_rows.setdefault(current_heading, []).append({
                            "appid": app_id,
                            "name": dlc_name or first,
                            "support": cells[1] if len(cells) > 1 else "",
                        })
                    continue
                current_heading = first
                current_row = row_number
                mapping_rows.setdefault(current_heading, [])
                add(
                    current_heading,
                    kind="pack-dlc-mapping",
                    source=pack_workbook,
                    extra={"sheet": "DLC Mappings", "source_row": current_row},
                )
            # Preserve the concrete mapped DLC rows as useful Pack metadata.
            for heading, rows in mapping_rows.items():
                if heading in catalog:
                    catalog[heading]["dlcs"] = rows

    rag_workbook = repo_root / "CinterForgePlugins" / "RAG" / "CinterForge RAGs.xlsx"
    import csv
    topic_rows: dict[str, dict[str, Any]] = {}
    topics_csv = rag_workbook.with_name(rag_workbook.stem + " - RAG Topics.csv")
    if topics_csv.is_file():
        with topics_csv.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                topic_id = str(row.get("topic_id") or "").strip()
                if topic_id:
                    topic_rows[topic_id.lower()] = row
    for csv_path in sorted(rag_workbook.parent.glob(rag_workbook.stem + " - *.csv")):
        sheet = csv_path.stem[len(rag_workbook.stem) + 3:]
        if sheet in {"README", "RAG Topics"}:
            continue
        row = topic_rows.get(sheet.lower(), {})
        add(
            sheet,
            kind="rag-topic",
            source=csv_path,
            extra={
                "sheet": sheet,
                "topic_id": str(row.get("topic_id") or sheet).strip(),
                "corpus_id": str(row.get("corpus_id") or "").strip(),
                "template_id": str(row.get("template_id") or "").strip(),
                "owning_pack_card_id": str(row.get("owning_pack_card_id") or "").strip(),
            },
        )
    return catalog


def _folder_owned_pack_cards(repo_root: Path, spec: dict[str, Any]) -> list[str] | None:
    """Discover Pack children from canonical SVG card folders, never a registry.

    The Pack SVG folder supplies the Pack identity (including its Steam DLC ID).
    The card's immediate named folder supplies ownership.  Spreadsheet Cards
    cells are legacy and are not consulted when a matching folder exists.
    """
    import re
    import unicodedata

    svg_root = builds_root(repo_root) / "Templates" / "SVG"
    if not svg_root.is_dir():
        return None

    def tokens(value: str) -> tuple[str, ...]:
        normalized = unicodedata.normalize("NFKD", value).casefold()
        return tuple(re.findall(r"[a-z0-9]+", normalized))

    def pack_label(folder: Path) -> tuple[str, ...]:
        # FORGE-Creative-Suite-4921470 -> creative suite
        parts = list(tokens(folder.name))
        if parts and parts[-1].isdigit():
            parts.pop()
        if parts and parts[0] in {"forge", "collection", "cinter", "identifire", "brewery", "story"}:
            parts.pop(0)
        return tuple(parts)

    steam_id = str(spec.get("steam_app_id") or "").strip()
    candidates = []
    for packs_dir in svg_root.glob("*/Packs (*)"):
        for folder in packs_dir.iterdir():
            if folder.is_dir() and (not steam_id or folder.name.endswith("-" + steam_id)):
                candidates.append(folder)
    if steam_id and not candidates:
        return None
    if len(candidates) > 1:
        fail(f"Ambiguous authored Pack folder for DLC {steam_id}: {candidates}")
    if not candidates:
        return None
    owner = candidates[0]
    owner_tokens = pack_label(owner)
    # Match the named card folder to the authored Pack folder, not filenames.
    # A nested Experience/<name> folder uses the final named folder.
    cards_dir = next(iter(owner.parent.parent.glob("Cards (*)")), None)
    if cards_dir is None:
        return None
    matched: list[Path] = []
    for card in cards_dir.rglob("*.svg"):
        if not card.is_file() or card.name.startswith("._"):
            continue
        folder_tokens = tokens(card.parent.name)
        # Folder name can include a category suffix, e.g. CraftMaster Skin.
        belongs = (folder_tokens == owner_tokens or
                   (owner_tokens and len(folder_tokens) > len(owner_tokens)
                    and folder_tokens[:len(owner_tokens)] == owner_tokens))
        if belongs:
            matched.append(card)
    if not matched:
        return None
    ids = [card.stem for card in sorted(matched, key=lambda p: p.as_posix().casefold())]
    if len({name.casefold() for name in ids}) != len(ids):
        fail(f"Duplicate SVG card identities in Pack folder {owner}: {ids}")
    return ids


def _resolve_pack_card_references(
    repo_root: Path,
    template_root: Path,
    explicit_names: list[str],
    data_catalog: dict[str, dict[str, Any]],
) -> tuple[list[Path], list[dict[str, Any]], list[str]]:
    """Resolve exact Pack references as template cards or spreadsheet data IDs."""
    all_cards = sorted([p for p in template_root.glob("*.jpg") if p.is_file()], key=lambda p: p.stem.lower())
    by_stem = {p.stem: p for p in all_cards}
    selected: list[Path] = []
    relationships: list[dict[str, Any]] = []
    missing: list[str] = []
    seen: set[str] = set()
    for name in explicit_names:
        key = str(name or "").strip()
        if not key or key in seen:
            continue
        seen.add(key)
        card = by_stem.get(key)
        if card is not None:
            selected.append(card)
            relationships.append({"id": key, "kind": "template-card", "card": _display_path(repo_root, card)})
            continue
        relation = data_catalog.get(key)
        if relation is not None:
            relationships.append(dict(relation))
            continue
        missing.append(key)
    return selected, relationships, missing




def _optional_unavailable_assistant_for_missing_cards(
    repo_root: Path,
    missing_cards: list[str],
) -> str | None:
    """Return the optional unavailable Assistant owning all missing template IDs.

    Consumer/setup machines may intentionally lack an externally-authored
    Assistant project (for example Lagomorph's Google Drive mirror), while the
    published source-template archive and finalized Pack artifacts remain
    authoritative. In that case Pack priming must preserve the published Pack
    instead of treating absent locally-generated child cards as corruption.
    """
    if not missing_cards:
        return None
    template_sources_root = builds_root(repo_root) / "Templates" / "Input" / "AssistantTemplates"
    missing_set = {str(name).strip() for name in missing_cards if str(name).strip()}
    if not missing_set:
        return None

    for entry in assistant_project_entries(repo_root):
        if bool(entry.get("available")) or bool(entry.get("required", True)):
            continue
        requested = Path(str(entry.get("requested") or ""))
        assistant_name = requested.name
        source_root = template_sources_root / assistant_name
        if not source_root.is_dir():
            continue
        # Canonical template ownership is defined by SVGs, not removed PSDs.
        # Optional Assistants may be absent locally while their staged SVG
        # templates and published Pack products remain available.
        owned_stems = {
            path.stem
            for path in source_root.rglob("*.svg")
            if path.is_file()
        }
        if missing_set.issubset(owned_stems):
            return assistant_name
    return None


def _assistant_project_paths(repo_root: Path) -> list[Path]:
    """Return available configured Assistant project roots."""
    projects: list[Path] = []
    for entry in assistant_project_entries(repo_root):
        if not bool(entry["available"]):
            log(
                "skipping unavailable optional Assistant project: "
                f"{entry['requested']}"
            )
            continue
        projects.append(Path(entry["path"]))
    return projects


def _assistant_owned_file(repo_root: Path, filename: str) -> Path | None:
    """Resolve one uniquely owned Assistant metadata/plugin file by filename."""
    matches: list[Path] = []
    for project in _assistant_project_paths(repo_root):
        for candidate in (project / "PluginCode" / filename, project / filename):
            if candidate.is_file() and candidate not in matches:
                matches.append(candidate)
    if len(matches) > 1:
        fail(f"Assistant-owned file {filename} is ambiguous: {', '.join(str(p) for p in matches)}")
    return matches[0] if matches else None


def _install_manifest_path(repo_root: Path) -> Path:
    """Return the uniquely Assistant-owned installer relationship manifest."""
    resolved = _assistant_owned_file(repo_root, "INSTALL-Mod.install.json")
    if resolved is not None:
        return resolved
    return builds_root(repo_root) / "Manifest" / "INSTALL-Mod.install.json"


def _load_install_manifest(repo_root: Path, *, required: bool = False) -> tuple[list[dict[str, Any]], list[Path]]:
    """Read INSTALL-Mod.install.json, the data bridge for installer Packs.

    The Pack spreadsheet says what a Pack contains and how the Pack card is
    rendered.  The DLC spreadsheet says which external downloads exist.  This
    manifest connects those two pieces of data: which Pack is an installer,
    which external download groups it represents, and which support cards are
    mandatory for that installer Pack.  No names or template families are
    inferred from code.
    """
    manifest_path = _install_manifest_path(repo_root)
    if not manifest_path.is_file():
        if required:
            fail(f"Installer manifest is required but missing: {manifest_path}")
        return [], []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        fail(f"Invalid installer manifest {manifest_path}: {exc}")
    installers = data.get("installers")
    if not isinstance(installers, list):
        fail(f"Installer manifest {manifest_path} must contain installers: []")
    out: list[dict[str, Any]] = []
    watched = [manifest_path]
    for index, raw in enumerate(installers, start=1):
        if not isinstance(raw, dict):
            fail(f"Installer manifest {manifest_path} installers[{index}] must be an object")
        owner = str(raw.get("pack_artifact") or raw.get("pack_name") or f"installers[{index}]").strip()
        if not owner:
            fail(f"Installer manifest {manifest_path} installers[{index}] is missing pack_artifact/pack_name")
        template_value = raw.get("template_id") or raw.get("template_path")
        template_filename = Path(str(template_value or "")).name
        if template_filename and not template_filename.lower().endswith(".psd"):
            template_filename += ".psd"
        template_path = _resolve_assistant_psd_by_filename(repo_root, template_filename) if template_filename else None
        if template_path is None:
            template_path = _repo_relative_path_from_workbook(repo_root, raw.get("template_path"))
        if template_path is None:
            fail(f"Installer manifest entry {owner} is missing template_id/template_path")
        # INSTALL-Mod.install.json is relationship metadata for the entire product
        # catalog. Update Artwork is intentionally selective, so merely loading
        # the manifest must not require every historical installer PSD to still
        # exist. Keep the declared path and defer the existence check until a
        # selected Pack/MOD actually consumes that installer. This preserves
        # fail-loud behavior for the item being rendered without allowing an
        # unrelated stale installer row to block all artwork updates.
        if template_path.suffix.lower() != ".psd":
            fail(f"Installer manifest entry {owner} template_path must point to a PSD: {template_path}")
        template_id = str(raw.get("template_id") or template_path.stem).strip()
        if template_id != template_path.stem:
            fail(f"Installer manifest entry {owner} template_id={template_id!r} does not match PSD stem {template_path.stem!r}")
        required_cards = raw.get("required_cards") or []
        external_downloads = raw.get("external_downloads") or []
        if not isinstance(required_cards, list):
            fail(f"Installer manifest entry {owner} required_cards must be a list")
        if not isinstance(external_downloads, list) or not external_downloads:
            fail(f"Installer manifest entry {owner} external_downloads must be a non-empty list")
        cleaned = dict(raw)
        cleaned["pack_artifact"] = owner
        cleaned["template_id"] = template_id
        cleaned["template_path"] = template_path.as_posix()
        cleaned["required_cards"] = [str(v).strip() for v in required_cards if str(v or "").strip()]
        cleaned["external_downloads"] = [str(v).strip() for v in external_downloads if str(v or "").strip()]
        if not cleaned["external_downloads"]:
            fail(f"Installer manifest entry {owner} external_downloads did not contain any names")
        out.append(cleaned)
        if template_path.is_file():
            watched.append(template_path)
    return out, watched


def _install_manifest_keys_for_spec(spec: dict[str, Any]) -> list[str]:
    values = [
        spec.get("artifact_name"), spec.get("name"), spec.get("title"),
        spec.get("steam_app_name"), spec.get("pack_name"),
    ]
    keys: list[str] = []
    for value in values:
        key = _pack_mapping_key(value)
        if key and key not in keys:
            keys.append(key)
    return keys


def _install_manifest_index(installers: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for entry in installers:
        for field in ("pack_artifact", "pack_name", "title", "steam_app_name"):
            key = _pack_mapping_key(entry.get(field))
            if not key:
                continue
            existing = index.get(key)
            if existing and existing is not entry:
                fail(f"Installer manifest key {key!r} is ambiguous between {existing.get('pack_artifact')} and {entry.get('pack_artifact')}")
            index[key] = entry
    return index


def _install_manifest_for_spec(spec: dict[str, Any], index: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    for key in _install_manifest_keys_for_spec(spec):
        if key in index:
            return index[key]
    return None


def _external_download_data_keys(json_items: list[dict[str, Any]], spreadsheet_items: list[dict[str, Any]]) -> set[str]:
    """Return normalized names that exist in the external download data."""
    keys: set[str] = set()
    for item in _merge_dlc_items(json_items, spreadsheet_items):
        for field in ("id", "name", "Name", "display_name", "sheet", "category", "Category", "bucket", "file_name", "File Name"):
            key = _pack_mapping_key(item.get(field))
            if key:
                keys.add(key)
    return keys


def _external_download_name_exists(name: str, data_keys: set[str]) -> bool:
    key = _pack_mapping_key(name)
    if not key:
        return False
    if key in data_keys:
        return True
    return any(key in existing or existing in key for existing in data_keys)


def _validate_installer_pack_contract(spec: dict[str, Any], installer: dict[str, Any] | None, explicit_cards: list[str], external_data_keys: set[str]) -> None:
    """Validate installer metadata against Pack data and DLC/download data."""
    pack_name = str(spec.get("name") or spec.get("title") or spec.get("artifact_name"))
    if installer is None:
        return
    expected_template = Path(str(installer.get("template_path") or "")).resolve()
    actual_template = Path(str(spec.get("content_template_path") or spec.get("template_path") or "")).resolve()
    expected_template_id = str(installer.get("template_id") or expected_template.stem).strip()
    actual_template_id = str(spec.get("content_template") or actual_template.stem).strip()
    if expected_template_id != actual_template_id:
        fail(
            f"Installer manifest for {pack_name} uses template_id {expected_template_id!r} "
            f"({expected_template}), but Pack row uses {actual_template_id!r} ({actual_template})"
        )
    explicit_set = {str(card).strip() for card in explicit_cards if str(card).strip()}
    missing_required_cards = [card for card in installer.get("required_cards") or [] if card not in explicit_set]
    if missing_required_cards:
        fail(f"Installer manifest for {pack_name} requires cards not present in Pack row Cards: {missing_required_cards}")
    missing_downloads = [name for name in installer.get("external_downloads") or [] if not _external_download_name_exists(str(name), external_data_keys)]
    if missing_downloads:
        fail(f"Installer manifest for {pack_name} references external_downloads not found in DLC download data: {missing_downloads}")

def _infer_pack_content_role(card_path: Path, metadata: dict[str, Any]) -> str:
    nested_mod = metadata.get("mod") if isinstance(metadata.get("mod"), dict) else {}
    for value in (metadata.get("role"), metadata.get("pack_role"), nested_mod.get("role"), nested_mod.get("kind"), nested_mod.get("type")):
        text = str(value or "").strip()
        if text:
            return text
    card_type = str(metadata.get("card_type") or "").lower()
    if "mods" in card_type or "builds/mods" in card_path.as_posix().lower():
        return "mod"
    return "template_or_support"


def _infer_pack_content_platform(card_path: Path, metadata: dict[str, Any]) -> str:
    nested_mod = metadata.get("mod") if isinstance(metadata.get("mod"), dict) else {}
    for value in (metadata.get("platform"), metadata.get("support"), nested_mod.get("platform"), nested_mod.get("support"), nested_mod.get("bucket")):
        text = str(value or "").strip()
        if text:
            return text
    return "all"


def _pack_content_entry(repo_root: Path, card_path: Path) -> dict[str, Any]:
    metadata = _read_card_json(card_path)
    nested_mod = metadata.get("mod") if isinstance(metadata.get("mod"), dict) else {}
    title = str(metadata.get("title") or metadata.get("Title") or metadata.get("name") or nested_mod.get("name") or card_path.stem).strip()
    card_type = str(metadata.get("card_type") or "")
    kind = "mod" if "MODS" in card_type.upper() or "/Builds/SteamPipe/Packs/MODS/" in f"/{card_path.as_posix()}" else "template"
    entry = {
        "title": title,
        "name": card_path.stem,
        "kind": kind,
        "role": _infer_pack_content_role(card_path, metadata),
        "platform": _infer_pack_content_platform(card_path, metadata),
        "card": _display_path(repo_root, card_path),
        "card_type": card_type,
        "template_id": str(metadata.get("template_id") or nested_mod.get("template_id") or ""),
        "download_size": str(metadata.get("download_size") or metadata.get("Download Size (text)") or nested_mod.get("download_size") or ""),
    }
    return entry


def _merge_discovered_pack_entries(
    previous_entries: list[dict[str, Any]],
    rebuilt_entries: list[dict[str, Any]],
    discovered_pack_ids: set[str],
) -> list[dict[str, Any]]:
    """Publish one authoritative row per currently discovered Pack.

    During an incremental update, unchanged rows retain their previously
    generated metadata, but removed/disabled Packs are no longer discoverable.
    Generated paths may move, so never key this catalog by the image path.
    """
    merged_entries: dict[str, dict[str, Any]] = {}
    for entry in previous_entries:
        if not isinstance(entry, dict):
            continue
        artifact_id = str(entry.get("artifact_name") or Path(str(entry.get("pack_card_image") or "")).stem).strip()
        if artifact_id in discovered_pack_ids:
            merged_entries[artifact_id] = entry
    for entry in rebuilt_entries:
        artifact_id = str(entry["artifact_name"])
        if artifact_id in discovered_pack_ids:
            merged_entries[artifact_id] = entry
    return list(merged_entries.values())


def generate_packs(
    repo_root: Path,
    preserve_rendered_packs: bool = False,
    force_reembed: bool = False,
    *,
    write_pack_archives: bool = True,
    stage_payload_cards: bool = True,
    require_rendered_pack_masters: bool = False,
    selected_card_stems: set[str] | None = None,
) -> dict[str, Any]:
    """Assemble spreadsheet-backed Pack archives and Pack card JPEGs.

    Enabled rows from CinterForge Packs CSV inputs are the source of truth when the
    workbook is present.  Generated master cards are grouped under
    Builds/Intermediates/Packs/PackMasters/<Type> because they are setup/finalize
    sources, not runtime-installed Pack content.  Each pack manifest records the child cards inside the pack,
    including MOD/DLC and LoRA cards, for the right-side Properties inspector.

    setup --generate-assets is the baseline-install authority for Packs: it
    rebuilds Pack smart thumbnails, writes Pack archives, and stages DLC/Models
    Pack payload cards so a clean app launch has the structures it needs.
    app-finalize runs later from automation: it preserves both MOD faces and
    Pack thumbnail faces rendered by the browser, then refreshes metadata and
    stages payload cards from those rendered faces. Pack/MOD cards record which
    template they need, but do not embed template bundles; automation resolves
    the actual render source from Builds/Templates/Output/<template>.jpg.
    """
    _load_cinter_build_helpers()
    # Pack generation consumes the build-time template cards from Builds/Templates.
    # Runtime DLC/PlugIns is derived later from installed/staged DLC/Models cards;
    # using it here would deadlock setup because PlugIns intentionally does not
    # exist until after Pack cards have been generated and app-finalized.
    template_root = build_templates_root(repo_root)
    mods_root = build_mods_root(repo_root)
    packs_root = build_packs_root(repo_root)
    legacy_packs_root = legacy_build_packs_root(repo_root)
    _remove_legacy_dlc_intermediate_root(repo_root, "PacksIntermediates")
    intermediates_root = build_packs_intermediates_root(repo_root)
    packs_root.mkdir(parents=True, exist_ok=True)
    intermediates_root.mkdir(parents=True, exist_ok=True)

    pack_spreadsheet = _find_pack_spreadsheet(repo_root)
    pack_specs = _iter_pack_spreadsheet_specs(pack_spreadsheet, repo_root) if pack_spreadsheet else []
    pack_dlc_mappings = _load_pack_dlc_mappings(pack_spreadsheet) if pack_spreadsheet else {}
    installers, install_manifest_sources = _load_install_manifest(repo_root, required=False)
    installer_index = _install_manifest_index(installers)
    dlc_manifest = repo_root / "CinterForgeServer" / "cinter" / "build_cinterforge" / "dlc" / "cinterforge_dlcs.json"
    dlc_spreadsheet = _find_dlc_spreadsheet(repo_root)
    json_items = _iter_dlc_items(_safe_json_load(dlc_manifest)) if dlc_manifest.is_file() else []
    spreadsheet_items = _iter_dlc_spreadsheet_items(dlc_spreadsheet) if dlc_spreadsheet else []
    external_download_keys = _external_download_data_keys(json_items, spreadsheet_items)
    if pack_spreadsheet:
        log(f"Pack spreadsheet source found: {pack_spreadsheet}")
    if installers:
        log(f"Installer manifest source found: {_install_manifest_path(repo_root)} ({len(installers)} installers)")
    if pack_spreadsheet and not pack_specs:
        fail(f"Pack spreadsheet contained no enabled Pack rows: {pack_spreadsheet}")
    if not pack_specs:
        fail("No enabled Pack spreadsheet rows found. CinterForge Packs CSV inputs with template_path is required for Pack generation.")

    result: dict[str, Any] = {"zips": [], "cards": [], "payload_cards": [], "jsons": [], "manifest": "", "entries": []}
    if not template_root.is_dir():
        log(f"Build-time template card folder not found; skipped pack thumbnail generation: {template_root}")
        return result

    manifest_entries: list[dict[str, Any]] = []
    discovered_pack_ids: set[str] = set()
    written_zips: list[Path] = []
    written_cards: list[Path] = []
    written_payload_cards: list[Path] = []
    written_jsons: list[Path] = []
    written_sidecar_dirs: list[Path] = []
    data_reference_catalog = _pack_data_reference_catalog(repo_root)
    relationship_sources = sorted({repo_root / str(entry["source"]) for entry in data_reference_catalog.values() if entry.get("source")})
    source_mtime_paths = [p for p in [pack_spreadsheet] if p and p.is_file()] + install_manifest_sources + [p for p in relationship_sources if p.is_file()]

    for spec in pack_specs:
        artifact_name = str(spec.get("artifact_name") or f"{spec['kind']}-{spec['name']}")
        safe_name = cinterforge_safe_uci_identifier(artifact_name, 48).replace("_", "-") or "Pack"
        pack_path = intermediates_root / f"{safe_name}.zip"
        pack_json_path = intermediates_root / f"{safe_name}.json"
        pack_card_path = Path(spec.get("pack_card_path") or (packs_root / f"{safe_name}.jpg"))
        owner_assistant_id = str(spec.get("owner_assistant_id") or "").strip()
        if owner_assistant_id and not bool(spec.get("owner_assistant_available", True)):
            log(
                "skipped Pack for unavailable optional Assistant: "
                f"pack={spec.get('name')} assistant={owner_assistant_id}"
            )
            continue
        # Discovery is authoritative even when only dirty Pack faces are rebuilt.
        # A removed/disabled Pack must disappear from the generated catalog.
        discovered_pack_ids.add(safe_name)
        if selected_card_stems is not None and pack_card_path.stem not in selected_card_stems:
            continue
        pack_template_psd = _pack_template_psd_from_spec(repo_root, spec)

        explicit = list(spec.get("cards") or [])
        folder_cards = _folder_owned_pack_cards(repo_root, spec)
        if folder_cards is not None:
            explicit = folder_cards
            spec["cards"] = explicit
            spec["expand_variants"] = False
            spec["required_count"] = len(explicit)
            log(f"Pack folder ownership: {spec.get('name')} -> {len(explicit)} SVG cards")
        bound_dlcs = _mapped_dlcs_for_pack(spec, pack_dlc_mappings)
        installer_spec = _install_manifest_for_spec(spec, installer_index)

        # An exact-Cards Pack does not consume template_path unless that Pack
        # actually has installer/DLC content.  Story UI Packs deliberately carry
        # a placeholder installer template_path for the separate downloadable
        # story product; requiring that PSD while rendering the UI Pack makes an
        # unrelated historical/missing installer placeholder block Update Assets.
        # Wildcard Packs and installer/DLC Packs still validate their content PSD
        # strictly and fail loudly when it is missing.
        needs_content_template = bool(spec.get("expand_variants") or installer_spec or bound_dlcs)
        content_template_psd = (
            _pack_content_template_psd_from_spec(repo_root, spec)
            if needs_content_template and spec.get("content_template_path")
            else pack_template_psd
        )
        pack_template_name = _template_id_from_template_path(pack_template_psd)
        content_template_name = _template_id_from_template_path(content_template_psd)

        if spec.get("expand_variants"):
            explicit = _expand_pack_variant_cards_from_template_path(template_root, content_template_psd)
            spec["cards"] = explicit
        required_value = spec.get("required_count")
        required = int(required_value) if required_value is not None else len(explicit)
        cards, card_references, missing_cards = _resolve_pack_card_references(
            repo_root, template_root, explicit, data_reference_catalog
        )
        play_payloads: list[tuple[str, Path]] = []
        for reference_id in explicit:
            reference = data_reference_catalog.get(str(reference_id or '').strip())
            if not reference or reference.get('kind') != 'interactive-fiction-story-pack':
                continue
            story_id = str(reference.get('story_id') or reference_id).strip()
            project_type = str(reference.get('project_type') or 'Story').strip() or 'Story'
            runtime_pack_required = bool(reference.get('runtime_pack_required', project_type != 'Series'))
            if not runtime_pack_required:
                # Agatha-authored non-runnable projects remain first-class Pack
                # relationships, but update-data did not publish a standalone
                # story product for them, so there is deliberately no Play payload.
                continue
            play_root = repo_root / str(reference['source'])
            if not (play_root / 'index.html').is_file():
                fail(f"{story_id}: Update Assets requires a built Play/index.html: {play_root}")
            play_payloads.append((story_id, play_root))
        _validate_installer_pack_contract(spec, installer_spec, explicit, external_download_keys)

        # Spreadsheet rows are product definitions. Missing or extra children stop
        # setup immediately instead of silently publishing incomplete Pack cards.
        if missing_cards:
            fail(f"pack '{spec.get('name')}' is missing exact Cards entries: {missing_cards}")
        if len(card_references) != required:
            fail(f"pack '{spec.get('name')}' resolved {len(card_references)} Cards entries but Count is {required}. Cards={explicit}")
        if required == 0 and not (installer_spec and installer_spec.get("external_downloads")):
            fail(f"pack '{spec.get('name')}' has Count=0 but no installer manifest external_downloads; empty packs must be backed by INSTALL-Mod.install.json")

        pack_base_image_path, pack_image_json = _template_sidecar_output(intermediates_root, safe_name)
        written_sidecar_dirs.append(pack_image_json.parent)
        contents = [_pack_content_entry(repo_root, p) for p in cards]
        pack_title = str(spec.get("title") or spec.get("name") or artifact_name)
        pack_kind = _normalize_pack_type(spec.get("kind") or spec.get("raw_type"))
        pack_manifest = {
            "pack_name": spec.get("name") or pack_title,
            "pack_title": pack_title,
            "Title": pack_title,
            "schema": "cinterforge.pack.thumbnail.v1",
            "smart_thumbnail": True,
            "payload_policy": "metadata_only_no_embedded_pack_payload",
            "steam_app_id": str(spec.get("steam_app_id") or ""),
            "steam_app_name": str(spec.get("steam_app_name") or ""),
            "bound_dlcs": bound_dlcs,
            "installer": {
                "template_id": installer_spec.get("template_id"),
                "template_path": _display_path(repo_root, Path(str(installer_spec.get("template_path")))),
                "required_cards": list(installer_spec.get("required_cards") or []),
                "external_downloads": list(installer_spec.get("external_downloads") or []),
                "required": bool(installer_spec.get("required", True)),
                "uninstallable": bool(installer_spec.get("uninstallable", True)),
            } if installer_spec else {},
            "models_root": "Models",
            "pack_masters_root": "Intermediates/Packs/PackMasters",
            "legacy_packs_root": "SteamPipe/Packs",
            "plugins_root": "DLC/PlugIns",
            "pack_kind": pack_kind,
            "pack_type": pack_kind,
            "pack_section": pack_kind,
            "steam_section": pack_kind,
            "pack_group": pack_kind,
            "Type": pack_kind,
            "Number": str(spec.get("number") or ""),
            "Publish Date": str(spec.get("publish_date") or _pack_publish_date("current_day")),
            "Description": str(spec.get("description") or ""),
            "built_in": bool(spec.get("builtin")),
            "pack_card_template": pack_template_name,
            "template_id": pack_template_name,
            "template_path": _display_path(repo_root, pack_template_psd),
            "pack_path": _display_path(repo_root, pack_template_psd),
            "pack_template_path": _display_path(repo_root, pack_template_psd),
            "content_template": content_template_name,
            "content_template_path": _display_path(repo_root, content_template_psd),
            "template_card_ref": f"repo:Builds/Templates/Output/{pack_template_name}.jpg",
            "template_source_ref": f"repo:Builds/Templates/Output/{pack_template_name}.jpg",
            "template_card_path": _display_path(repo_root, builds_root(repo_root) / "Templates" / "Output" / f"{pack_template_name}.jpg"),
            "pack_card_image": _display_path(repo_root, pack_card_path),
            "pack_archive": _display_path(repo_root, pack_path),
            "depends_on": list(spec.get("depends_on") or []),
            "aliases": spec.get("aliases", {}),
            "artifact_name": safe_name,
            "source_spreadsheet": _display_path(repo_root, pack_spreadsheet) if pack_spreadsheet else "",
            "source_sheet": str(spec.get("_sheet") or ""),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "cards": [_display_path(repo_root, p) for p in cards],
            "card_references": card_references,
            "authored_card_ids": explicit,
            "contents": contents,
            "included_cards": contents,
            "content_count": len(contents),
            "missing_cards": missing_cards,
            "missing_count": max(0, required - len(card_references)),
        }
        pack_manifest = _stable_generated_at_payload(pack_json_path, pack_manifest)
        pack_json_changed = _write_if_changed(pack_json_path, json.dumps(pack_manifest, indent=2, ensure_ascii=False).encode("utf-8"))

        # Pack faces are rendered from SVG below. Do not render an additional
        # PSD-derived preview: it is not a card payload and can become stale.
        pack_render_image_path = pack_base_image_path
        existing_pack_master_face = pack_card_path.is_file()
        stale_pack_master_template = False
        if existing_pack_master_face:
            embedded_template_ids = _embedded_card_pack_template_ids(pack_card_path)
            if embedded_template_ids and pack_template_name not in embedded_template_ids:
                stale_pack_master_template = True
                existing_pack_master_face = False
                log(
                    "existing PackMaster face uses a stale template; will rebuild from pack_path "
                    f"instead of preserving wrong artwork target={_display_path(repo_root, pack_card_path)} "
                    f"expected={pack_template_name} found={sorted(embedded_template_ids)}"
                )

        # Pack and MOD faces embed their own SVG. Template-card references in
        # metadata remain identity/lookup hints, not substitutes for the payload.
        pack_template_card_path = builds_root(repo_root) / "Templates" / "Output" / f"{pack_template_name}.jpg"

        # Rebuild the SVG face whenever its source or included card data changes.
        pack_card_sources = [pack_json_path, pack_image_json, pack_template_psd, pack_template_psd.with_suffix(".svg"), content_template_psd] + cards + source_mtime_paths
        template_changed = pack_template_psd.is_file() and pack_card_path.is_file() and _safe_mtime(str(pack_template_psd)) > _safe_mtime(str(pack_card_path))
        thumbnail_inputs_changed = (not pack_card_path.is_file()) or (not _is_newer_than_any(pack_card_path, pack_card_sources))

        # The build owns the rendered face. Re-render when source, metadata, or
        # packaged assets change, even if a previous master already exists.
        needs_pack_card = thumbnail_inputs_changed or template_changed or force_reembed
        needs_reembed = needs_pack_card

        now = datetime.now()
        uci = UCI("")
        number_text = str(spec.get("number") or len(written_cards) + 1)
        uci.initialize_from_generated_card("CINTER", "PACK", now.strftime("%Y%m%d"), cinterforge_safe_uci_identifier(artifact_name, 8), number_text, "en")
        pack_payload = dict(pack_manifest)
        payload_card_path = _pack_payload_card_path(repo_root, spec, safe_name)
        payload_card_ref = _display_path(repo_root, payload_card_path)
        pack_payload.update({
            "schema": "cinterforge.pack.thumbnail.v1",
            "smart_thumbnail": True,
            "contains_payload": False,
            "payload_policy": "reference_payload_card",
            "payload_card_role": "steam_pack_dlc_payload_reference",
            "payload_card_image": payload_card_ref,
            "payload_card_ref": payload_card_ref,
            "payload_card_path": payload_card_ref,
            "pack_models_folder": _display_path(repo_root, payload_card_path.parent.parent),
            "models_folder": _display_path(repo_root, payload_card_path.parent.parent),
            "uci": uci.getCardUCIString(),
            "card_type": "CINTER-PACK",
            "template_id": pack_template_name,
            "template_path": _display_path(repo_root, pack_template_psd),
            "pack_path": _display_path(repo_root, pack_template_psd),
            "pack_template_path": _display_path(repo_root, pack_template_psd),
            "content_template": content_template_name,
            "content_template_path": _display_path(repo_root, content_template_psd),
            "template_card_ref": f"repo:Builds/Templates/Output/{pack_template_name}.jpg",
            "template_source_ref": f"repo:Builds/Templates/Output/{pack_template_name}.jpg",
            "template_card_path": _display_path(repo_root, pack_template_card_path),
            "pack_archive": pack_path.name,
            "pack_intermediate": _display_path(repo_root, pack_path),
            "download_size": pack_download_size,
            "Download Size (text)": pack_download_size,
            "Number": number_text,
            "Title": pack_title,
            "Type": pack_kind,
            "Publish Date": str(spec.get("publish_date") or _pack_publish_date("current_day")),
            "Description": str(spec.get("description") or ""),
        })

        if needs_pack_card:
            svg_path = _render_product_svg(pack_template_psd, pack_image_json, pack_card_path)
            _embed_product_svg(pack_card_path, svg_path, pack_payload)
            log(f"rendered SVG Pack master {pack_card_path.name} template={pack_template_name}")

        # Build the install archive only after rendering the current Pack face.
        # Otherwise it can contain a stale face from the preceding build.
        pack_zip_sources = (
            [pack_json_path, pack_image_json, pack_template_psd, content_template_psd,
             pack_card_path, pack_template_card_path]
            + cards + source_mtime_paths
            + [path for _, play_root in play_payloads for path in play_root.rglob("*") if path.is_file()]
        )
        pack_inputs_current = _is_newer_than_any(pack_path, pack_zip_sources)
        if not write_pack_archives:
            log(f"pack archive writing disabled by caller; skipped {pack_path.name}")
        elif not pack_inputs_current or needs_pack_card:
            pack_zip_changed = _write_pack_zip_if_changed(
                pack_path,
                pack_manifest,
                cards,
                pack_image_json,
                pack_card_path,
                pack_template_card_path,
                play_payloads=play_payloads,
                template_svg=svg_path if needs_pack_card else (
                    pack_template_psd.with_suffix(".svg")
                    if pack_template_psd.with_suffix(".svg").is_file()
                    else pack_image_json.with_suffix(".svg")
                ),
            )
            log(f"{'wrote' if pack_zip_changed else 'unchanged'} pack intermediate {pack_path.name}")
        else:
            log(f"unchanged pack intermediate {pack_path.name}")

        if write_pack_archives:
            current_svg = (
                pack_template_psd.with_suffix(".svg")
                if pack_template_psd.with_suffix(".svg").is_file()
                else pack_image_json.with_suffix(".svg")
            )
            _validate_pack_payload_archive(pack_path, current_svg, cards)

        pack_size_bytes = pack_path.stat().st_size if pack_path.is_file() else 0
        pack_download_size = _apply_download_size_aliases(pack_manifest, "", size_bytes=pack_size_bytes)
        pack_json_size_changed = _write_if_changed(
            pack_json_path,
            json.dumps(pack_manifest, indent=2, ensure_ascii=False).encode("utf-8"),
        )
        pack_json_changed = pack_json_changed or pack_json_size_changed

        # Preserve the SVG payload attached to the Pack master.  The install
        # archive writer strips the appended bytes only from its Preview entry;
        # stripping the source here would destroy the editable SVG on every run.

        staged_payload_cards: list[Path] = []
        if stage_payload_cards:
            payload_source_card = pack_card_path if pack_card_path.is_file() else pack_base_image_path
            staged_payload_card = _write_pack_payload_card(
                repo_root=repo_root,
                source_card_image=payload_source_card,
                pack_path=pack_path,
                pack_manifest=pack_manifest,
                spec=spec,
                safe_name=safe_name,
                pack_download_size=pack_download_size,
            )
            # _remove_misplaced_pack_payload_cards(repo_root, safe_name, staged_payload_card)
            staged_payload_cards = [staged_payload_card] if staged_payload_card else []
            written_payload_cards.extend(staged_payload_cards)
            pack_manifest["payload_cards"] = [_display_path(repo_root, p) for p in staged_payload_cards]
            pack_manifest["pack_models_folder"] = _display_path(repo_root, (staged_payload_card.parent.parent if staged_payload_card else build_models_root(repo_root) / _pack_models_folder_name(spec)))
        else:
            # Explicit diagnostic mode only.  setup --generate-assets normally
            # stages these Pack payload cards so the app can unpack templates and
            # build its in-app DLC inventory from installed Pack content.
            pack_manifest["payload_cards"] = []
            pack_manifest["pack_models_folder"] = _display_path(repo_root, build_models_root(repo_root) / _pack_models_folder_name(spec))
            log(f"Pack DLC payload staging disabled by caller for {safe_name}")
        pack_json_payload_changed = _write_if_changed(pack_json_path, json.dumps(pack_manifest, indent=2, ensure_ascii=False).encode("utf-8"))
        pack_json_changed = pack_json_changed or pack_json_payload_changed

        written_zips.append(pack_path)
        written_cards.append(pack_card_path)
        written_jsons.append(pack_json_path)
        manifest_entries.append(pack_manifest)

    manifest_path = intermediates_root / "manifest.json"
    if selected_card_stems is not None and manifest_path.is_file():
        previous_manifest = _safe_json_load(manifest_path)
        previous_entries = previous_manifest.get("packs") if isinstance(previous_manifest, dict) and isinstance(previous_manifest.get("packs"), list) else []
        manifest_entries = _merge_discovered_pack_entries(previous_entries, manifest_entries, discovered_pack_ids)
    packs_manifest_payload = _stable_generated_at_payload(manifest_path, {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "count": len(manifest_entries),
        "cards_folder": _display_path(repo_root, packs_root),
        "intermediates_folder": _display_path(repo_root, intermediates_root),
        "source_spreadsheet": _display_path(repo_root, pack_spreadsheet) if pack_spreadsheet else "",
        "sections": sorted({str(entry.get("pack_section") or entry.get("pack_kind") or "Pack") for entry in manifest_entries}),
        "packs": manifest_entries,
    })
    packs_manifest_bytes = json.dumps(packs_manifest_payload, indent=2, ensure_ascii=False).encode("utf-8")
    _write_if_changed(manifest_path, packs_manifest_bytes)

    pack_dlc_manifest_path = build_manifests_root(repo_root) / "pack_dlc_manifest.json"
    pack_dlc_payload = _stable_generated_at_payload(pack_dlc_manifest_path, {
        "schema": "cinterforge.pack_dlc_manifest.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_spreadsheet": _display_path(repo_root, pack_spreadsheet) if pack_spreadsheet else "",
        "build_roots": {
            "models": "Builds/Models",
            "pack_masters": "Builds/Intermediates/Packs/PackMasters",
            "legacy_packs": "Builds/SteamPipe/Packs",
            "plugins": "Builds/SteamPipe/PlugIns",
            "manifests": "Builds/Manifest",
            "intermediates": "Builds/Intermediates",
        },
        "runtime_roots": {
            "cards": "Cards",
            "models": "Models",
            "packs": "SteamPipe/Packs",
            "plugins": "SteamPipe/PlugIns",
            "manifests": "Manifest",
        },
        "packs": [
            {
                "pack_name": entry.get("pack_name"),
                "pack_title": entry.get("pack_title"),
                "steam_app_id": entry.get("steam_app_id"),
                "steam_app_name": entry.get("steam_app_name"),
                "pack_card_image": entry.get("pack_card_image"),
                "payload_cards": entry.get("payload_cards") or [],
                "bound_dlcs": entry.get("bound_dlcs") or [],
            }
            for entry in manifest_entries
        ],
    })
    _write_if_changed(pack_dlc_manifest_path, json.dumps(pack_dlc_payload, indent=2, ensure_ascii=False).encode("utf-8"))

    # The generated Packs manifest is also source data for the Collection UI.
    # Keep these checked-in webapp locations synchronized with the build
    # intermediate manifest so the UI can drive rows, properties, and pack
    # content browsing from data instead of hard-coded filenames.
    collection_manifest_paths = [
        repo_root / "CinterForgeWebApp" / "static" / "Code" / "Workspaces" / "Collection" / "cinterforge_packs.json",
        repo_root / "CinterForgeWebApp" / "data" / "cinterforge_packs.json",
    ]
    for collection_manifest_path in collection_manifest_paths:
        if _write_if_changed(collection_manifest_path, packs_manifest_bytes):
            log(f"wrote Collection Pack manifest: {_display_path(repo_root, collection_manifest_path)}")

    if selected_card_stems is None:
        _prune_generated_files(packs_root, written_cards, (".jpg", ".zip"))
    # New Pack masters live under Builds/Intermediates/Packs/PackMasters.  Leave
    # user/runtime PlugIns content alone, but prune old generated masters from
    # the legacy Builds/SteamPipe/Packs tree once the replacement masters exist.
    if selected_card_stems is None and legacy_packs_root.exists():
        _prune_generated_files(legacy_packs_root, [], (".jpg", ".zip"))
    keep_intermediates = written_zips + written_jsons + [manifest_path]
    if selected_card_stems is None:
        _prune_generated_files(intermediates_root, keep_intermediates, (".zip", ".json"))
        _remove_shared_layers_folder(intermediates_root, "Pack")
        _prune_generated_sidecar_folders(intermediates_root, written_sidecar_dirs, "Pack")
    log(f"Pack cards ready: {len(written_cards)}")

    result["zips"] = written_zips
    result["cards"] = written_cards
    result["payload_cards"] = written_payload_cards
    result["jsons"] = written_jsons
    result["manifest"] = manifest_path
    result["entries"] = manifest_entries
    return result

def _iter_dlc_items(dlc_json: dict[str, Any]) -> list[dict[str, Any]]:
    items: dict[str, dict[str, Any]] = {}
    for dlc in dlc_json.get("dlcs", []) or []:
        for model in dlc.get("models", []) or []:
            spreadsheet = model.get("spreadsheet") or {}
            row = spreadsheet.get("row") if isinstance(spreadsheet.get("row"), dict) else {}
            model_id = str(spreadsheet.get("model_id") or row.get("ID") or model.get("id") or "").strip()
            if not model_id:
                continue
            # The baked manifest can contain duplicated inherited files inside
            # accelerator DLCs. Prefer rows that still carry spreadsheet metadata.
            has_spreadsheet_name = bool(spreadsheet.get("name") or row.get("Name"))
            existing = items.get(model_id)
            if existing and (existing.get("_has_spreadsheet_name") or not has_spreadsheet_name):
                continue
            model_name = str(spreadsheet.get("name") or row.get("Name") or model.get("name") or model_id).strip()
            model_path = str(model.get("path") or spreadsheet.get("output_folder") or "").strip()
            # Baked DLC manifests can include internal payload folders that are
            # named exactly "model" under a parent DLC. Those folders are not
            # standalone user-visible MODs, and emitting a product card named
            # model.jpg hides bad source metadata. Real spreadsheet rows still
            # win above; only skip unannotated internal payload folders.
            if not has_spreadsheet_name and model_id.lower() == "model" and model_name.lower() == "model":
                log(f"skipped internal DLC model payload folder: {model_path or model_id}")
                continue
            merged = {
                "id": model_id,
                "name": model_name,
                "description": spreadsheet.get("description") or row.get("Description") or "",
                "sheet": spreadsheet.get("sheet") or row.get("Sheet") or dlc.get("name") or "",
                "bucket": spreadsheet.get("bucket") or row.get("Bucket") or "DLC",
                "file_name": spreadsheet.get("file_name") or row.get("File Name") or "",
                "download_url": spreadsheet.get("download_url") or row.get("Download URL") or "",
                "model_card": spreadsheet.get("model_card") or row.get("Model Card") or "",
                "path": model_path,
                "size_bytes": model.get("size_bytes") or 0,
                "_has_spreadsheet_name": has_spreadsheet_name,
            }
            items[model_id] = merged
    for installer in dlc_json.get("installers", []) or dlc_json.get("tools", []) or []:
        installer_id = str(installer.get("id") or installer.get("ID") or installer.get("name") or installer.get("Name") or "").strip()
        if not installer_id:
            continue
        items[installer_id] = {
            "id": installer_id,
            "name": installer.get("name") or installer.get("Name") or installer_id,
            "description": installer.get("description") or installer.get("Description") or "",
            "sheet": installer.get("sheet") or installer.get("Sheet") or "Installer",
            "bucket": installer.get("bucket") or installer.get("Bucket") or "Installer",
            "file_name": installer.get("file_name") or installer.get("File Name") or "",
            "download_url": installer.get("download_url") or installer.get("Download URL") or "",
            "model_card": installer.get("model_card") or installer.get("Model Card") or "",
            "path": installer.get("path") or "",
            "size_bytes": installer.get("size_bytes") or 0,
            "_has_spreadsheet_name": True,
        }
    return [v for _k, v in sorted(items.items(), key=lambda kv: str(kv[1].get("name", kv[0])).lower())]




def _find_dlc_spreadsheet(repo_root: Path) -> Path | None:
    """Return the authored DLC CSV family identifier when installed."""
    family = Path("CinterForge DLCs")
    return family if family_exists(family) else None

def _spreadsheet_cell(row: dict[str, Any], *names: str) -> Any:
    lowered = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
    for name in names:
        v = lowered.get(name.strip().lower())
        if v not in (None, ""):
            return v
    return ""


def _spreadsheet_row_enabled(row: dict[str, Any]) -> bool:
    """Return whether a DLC workbook row should produce a MOD/DLC card.

    The DLC downloader already treats Category=DISABLED as authoritative data.
    Card generation must use the same contract instead of letting a disabled row
    leak into the generated MOD manifest and then fail later because no staged
    card exists.
    """

    disabled_values = {"1", "true", "yes", "y", "disabled", "skip", "exclude"}
    disabled = str(_spreadsheet_cell(row, "Disabled", "Skip", "Exclude", "Hidden")).strip().lower()
    if disabled in disabled_values:
        return False
    category = str(_spreadsheet_cell(row, "Category", "Type", "Bucket", "Status")).strip().lower()
    if category in disabled_values:
        return False
    enabled = str(_spreadsheet_cell(row, "Enabled", "Active", "Include")).strip().lower()
    if enabled and enabled in {"0", "false", "no", "n", "disabled", "skip", "exclude"}:
        return False
    return True


def _spreadsheet_row_value(row: dict[str, Any], *names: str) -> str:
    value = _spreadsheet_cell(row, *names)
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _iter_dlc_spreadsheet_items(path: Path) -> list[dict[str, Any]]:
    """Read DLC/tool rows directly from the source workbook.

    The workbook is intentionally treated as an optional supplement to the baked
    JSON manifest.  This lets setup/build reports see newly added entries such as
    Bonjour before the JSON generation path has been refreshed.
    """
    try:
        wb = load_csv_workbook(path)
    except Exception as exc:
        log(f"WARNING: could not read DLC spreadsheet {path}: {exc}")
        return []

    items: dict[str, dict[str, Any]] = {}
    ignored_sheets = {"instructions", "sheet3"}
    for ws in wb.worksheets:
        if ws.title.strip().lower() in ignored_sheets:
            continue
        rows = ws.iter_rows(values_only=True)
        try:
            headers = next(rows)
        except StopIteration:
            continue
        header_names = [str(h).strip() if h is not None else "" for h in headers]
        if not any(h.lower() == "id" for h in header_names) or not any(h.lower() == "name" for h in header_names):
            continue
        for row_values in rows:
            row = {header_names[i]: row_values[i] if i < len(row_values) else None for i in range(len(header_names)) if header_names[i]}
            if not _spreadsheet_row_enabled(row):
                continue
            item_id = _spreadsheet_row_value(row, "ID", "Model ID", "Installer ID")
            name = _spreadsheet_row_value(row, "Name", "Title")
            if not item_id and not name:
                continue
            if not item_id:
                item_id = cinterforge_safe_uci_identifier(name, 32) if cinterforge_safe_uci_identifier else name.lower().replace(" ", "-")
            enriched_description = _spreadsheet_row_value(
                row,
                "Enriched Description", "EnrichedDescription", "Long Description", "Detailed Description",
                "Full Description", "Rich Description", "Description Long"
            )
            short_description = _spreadsheet_row_value(row, "Description", "Short Description")
            category = _spreadsheet_row_value(row, "Category", "Type", "Bucket")
            item = {
                "id": item_id,
                "name": name or item_id,
                # The INSTALL-Mod visible text field is Enriched Description.
                # Keep the short description separate so automation never renders
                # the abbreviated workbook text into the long body area.
                "description": enriched_description,
                "short_description": short_description,
                "enriched_description": enriched_description,
                "Enriched Description": enriched_description,
                "category": category,
                "Category": category,
                "sheet": ws.title,
                "bucket": category or "DLC",
                "file_name": _spreadsheet_row_value(row, "File Name", "Filename"),
                "download_url": _spreadsheet_row_value(row, "Download URL", "URL"),
                "model_card": _spreadsheet_row_value(row, "Model Card", "ModelCard"),
                "repo": _spreadsheet_row_value(row, "Repo", "repo"),
                "size": _spreadsheet_row_value(row, "Size"),
                "showcase_image": _spreadsheet_row_value(row, "Showcase Image", "Showcase", "Thumbnail", "Artwork", "Artwork Path"),
                "output_folder": _spreadsheet_row_value(row, "Output Folder", "Model Folder", "Model Dir", "Output Path"),
                # Preserve explicit MOD-card template assignments from the source
                # workbook.  These were previously discarded here, which made a
                # correctly configured external tool row (such as Bonjour) look
                # unassigned later in _mod_template_psds_for_item().
                "template_id": _spreadsheet_row_value(
                    row,
                    "Template ID", "Template", "Installer Template ID", "MOD Template ID",
                ),
                "template_path": _spreadsheet_row_value(
                    row,
                    "Template Path", "Template PSD", "PSD Path", "Installer Template Path",
                    "MOD Template Path", "Card Template Path",
                ),
                "path": "",
                "size_bytes": 0,
                "_has_spreadsheet_name": True,
                "_source": path.as_posix(),
            }
            download_size_value = _format_download_size(item.get("size"))
            if download_size_value:
                _apply_download_size_aliases(item, download_size_value)
            # Prefer direct spreadsheet rows over older baked JSON entries.
            items[item_id] = item
    return [v for _k, v in sorted(items.items(), key=lambda kv: str(kv[1].get("name", kv[0])).lower())]


def _normalize_mod_lookup_key(value: Any) -> str:
    """Normalize MOD names/ids for deterministic generated-combo matching."""
    text = str(value or "").strip().lower()
    return "".join(ch for ch in text if ch.isalnum())


def _clean_mod_item_for_payload(item: dict[str, Any] | None) -> dict[str, Any]:
    """Return a serializable MOD item without generator-private fields."""
    if not item:
        return {}
    return {k: v for k, v in item.items() if not str(k).startswith("_")}


def _lookup_mod_component(index: dict[str, dict[str, Any]], aliases: list[str]) -> dict[str, Any] | None:
    for alias in aliases:
        hit = index.get(_normalize_mod_lookup_key(alias))
        if hit:
            return hit
    return None



def _add_mod_assignment_key(index: dict[str, list[Path]], key: str, template_path: Path, owner: str) -> None:
    """Bind a normalized DLC/download key to one or more installer templates.

    Some downloadable add-ons, especially SDXL LoRA/style payloads, are valid
    members of more than one pack because the same file can be installed for
    multiple compatible base models.  Treat those repeated spreadsheet mappings
    as explicit one-to-many data instead of guessing a single owner.
    """
    if not key:
        return
    existing = index.setdefault(key, [])
    if template_path not in existing:
        if existing:
            log(f"DLC/MOD template assignment key {key!r} is shared by multiple templates; added {template_path} ({owner})")
        existing.append(template_path)


def _build_mod_template_assignment_index(repo_root: Path, pack_spreadsheet: Path | None) -> dict[str, list[Path]]:
    """Map DLC/model rows to install-card PSDs using explicit data files.

    INSTALL-Mod.install.json is the primary bridge from external download names
    to concrete installer PSDs.  The legacy DLC Mappings sheet remains accepted
    only as explicit workbook data, not as a naming fallback.
    """
    if not pack_spreadsheet or not family_exists(pack_spreadsheet):
        fail("MOD generation requires CinterForge Packs CSV inputs and INSTALL-Mod.install.json for template_path assignment")
    pack_specs = _iter_pack_spreadsheet_specs(pack_spreadsheet, repo_root)
    mappings = _load_pack_dlc_mappings(pack_spreadsheet)
    installers, _watched = _load_install_manifest(repo_root, required=False)
    index: dict[str, list[Path]] = {}

    for installer in installers:
        template_path = Path(str(installer.get("template_path") or ""))
        owner = str(installer.get("pack_artifact") or template_path.name)
        assignment_values: list[Any] = list(installer.get("external_downloads") or [])

        # Required support-card IDs are also explicit installer metadata.  They
        # provide the stable product identity when a workbook row uses a more
        # platform-specific display name (for example, a card ID ending in the
        # product name while the DLC row appends a platform).  Add both the full
        # ID and its final namespace component; matching remains data-driven and
        # generic rather than special-casing any product or template family.
        for required_card in installer.get("required_cards") or []:
            text = str(required_card or "").strip()
            if not text:
                continue
            assignment_values.append(text)
            parts = [part for part in re.split(r"[-_:/.\\]+", text) if part]
            if parts:
                assignment_values.append(parts[-1])

        for value in assignment_values:
            _add_mod_assignment_key(index, _pack_mapping_key(value), template_path, owner)

    for spec in pack_specs:
        bound = _mapped_dlcs_for_pack(spec, mappings) if mappings else []
        if not bound:
            continue
        template_path = _pack_content_template_psd_from_spec(repo_root, spec)
        owner = str(spec.get("name") or spec.get("title") or template_path.name)
        for value in (spec.get("name"), spec.get("title"), spec.get("steam_app_name"), spec.get("artifact_name")):
            _add_mod_assignment_key(index, _pack_mapping_key(value), template_path, owner)
        for entry in bound:
            for value in (entry.get("name"), entry.get("display_name"), entry.get("models_folder_name"), entry.get("mapping_heading")):
                _add_mod_assignment_key(index, _pack_mapping_key(value), template_path, owner)

    if not index:
        fail("MOD generation found no external download -> template_path assignments. Add INSTALL-Mod.install.json to the owning Assistant PluginCode folder.")
    return index


def _mod_template_assignment_keys(item: dict[str, Any]) -> list[str]:
    """Return normalized assignment keys from explicit DLC workbook/manifest data.

    MOD install-template assignment is data-driven by INSTALL-Mod.install.json and
    the Pack workbook's DLC Mappings tab.  This helper only normalizes values
    already present on the DLC row/manifest; it does not infer template families
    from model names.
    """
    values: list[Any] = []
    for field in (
        "id", "ID", "model_id", "Model ID", "name", "Name", "title", "Title",
        "display_name", "Display Name", "file_name", "File Name", "repo", "Repo",
        "output_folder", "Output Folder", "path", "Path", "sheet", "Sheet",
        "category", "Category", "bucket", "Bucket", "models_folder_name",
    ):
        if field in item:
            values.append(item.get(field))
    out: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        candidates = [text]
        try:
            candidate_path = Path(text.replace("\\", "/"))
            if candidate_path.name and candidate_path.name != text:
                candidates.append(candidate_path.name)
            if candidate_path.stem and candidate_path.stem not in candidates:
                candidates.append(candidate_path.stem)
        except Exception:
            pass
        for candidate in candidates:
            key = _pack_mapping_key(candidate)
            if key and key not in out:
                out.append(key)
    return out


def _mod_template_psds_for_item(repo_root: Path, item: dict[str, Any], assignment_index: dict[str, list[Path]]) -> list[Path]:
    """Resolve all MOD card templates from explicit data assignments only."""
    # A DLC/tool row may directly name its installer template.  Honor that
    # authoritative workbook value before consulting Pack mappings or the
    # installer relationship manifest.  The spreadsheet reader must preserve
    # these columns; otherwise valid rows are silently classified as unmapped.
    explicit_template = str(item.get("template_path") or item.get("template_id") or "").strip()
    if explicit_template:
        template_filename = Path(explicit_template).name
        if template_filename and not template_filename.lower().endswith(".psd"):
            template_filename += ".psd"
        resolved = _resolve_assistant_psd_by_filename(repo_root, template_filename) if template_filename else None
        if resolved is None and item.get("template_path"):
            resolved = _repo_relative_path_from_workbook(repo_root, item.get("template_path"))
        if resolved is None or not resolved.is_file():
            fail(
                "DLC/MOD row has an explicit template assignment that could not be resolved: "
                f"item={item.get('name') or item.get('id')} template={explicit_template!r}"
            )
        if resolved.suffix.lower() != ".psd":
            fail(
                "DLC/MOD row template assignment must point to a PSD: "
                f"item={item.get('name') or item.get('id')} template={resolved}"
            )
        return [resolved]

    keys = _mod_template_assignment_keys(item)
    hits: list[Path] = []

    def _add_hits(paths: list[Path]) -> None:
        for path in paths:
            if path not in hits:
                hits.append(path)

    for key in keys:
        if key in assignment_index:
            _add_hits(assignment_index[key])
    if hits:
        return hits

    # Allow containment only between normalized data values. This is matching
    # spreadsheet names such as "Imaging - Depth, Uprez, Rembg" to a DLC sheet
    # named "Imaging"; it is not template-family inference.  If explicit pack
    # data maps a shared add-on into multiple compatible templates, return all of
    # them so separate self-contained MOD cards can be generated.
    for key in keys:
        for assigned_key, template_paths in assignment_index.items():
            if key and assigned_key and (key in assigned_key or assigned_key in key):
                _add_hits(template_paths)
    return hits


def _merge_dlc_items(json_items: list[dict[str, Any]], spreadsheet_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only enabled spreadsheet-backed MOD/DLC rows.

    The downloaded JSON manifest is still useful for diagnostics and future
    metadata, but product-facing MOD/DLC cards must correspond to explicit,
    enabled rows in the DLC workbook.  This prevents stale/generated/internal
    entries and old ONNX combo records from creating cards that are not present
    in the source spreadsheet.
    """

    _ = json_items
    merged: dict[str, dict[str, Any]] = {}
    for item in spreadsheet_items:
        key = str(item.get("id") or item.get("name") or "").strip()
        if key:
            merged[key] = item
    return [v for _k, v in sorted(merged.items(), key=lambda kv: str(kv[1].get("name", kv[0])).lower())]


def generate_mod_cards(
    repo_root: Path,
    preserve_rendered_mods: bool = False,
    force_reembed: bool = False,
    *,
    require_rendered_mod_masters: bool = False,
    selected_card_stems: set[str] | None = None,
) -> dict[str, Any]:
    """Generate MOD install cards and MODS intermediate metadata.

    MOD master cards live in Builds/Intermediates/Packs/MODMasters as JPEG cards named from the
    user-visible MOD name.  The DLC/model JSON that drives each card is written
    to Builds/Intermediates/MODS for inspection, along with a manifest.json.

    In setup/default modes, existing rendered JPEGs are preserved so a local
    asset-prime pass cannot destroy artwork created by a previous automation
    run. In app-finalize, the browser has already rendered/replaced these JPEGs;
    preserve_rendered_mods keeps generate_build_assets from copying the PSD base
    face back over that artwork while force_reembed refreshes payload metadata.
    """
    _load_cinter_build_helpers()
    dlc_manifest = repo_root / "CinterForgeServer" / "cinter" / "build_cinterforge" / "dlc" / "cinterforge_dlcs.json"
    if not dlc_manifest.exists():
        dlc_manifest = SCRIPT_DIR / "dlc" / "cinterforge_dlcs.json"
    dlc_spreadsheet = _find_dlc_spreadsheet(repo_root)
    mods_root = build_mods_root(repo_root)
    _remove_legacy_dlc_intermediate_root(repo_root, "MODSIntermediates")
    intermediates_root = build_mods_intermediates_root(repo_root)

    json_items: list[dict[str, Any]] = []
    if dlc_manifest.is_file():
        try:
            json_items = _iter_dlc_items(_safe_json_load(dlc_manifest))
        except Exception as exc:
            log(f"WARNING: DLC JSON manifest could not be read; continuing with spreadsheet if present. Detail: {exc}")
    else:
        log(f"DLC JSON manifest not found; continuing with spreadsheet if present: {dlc_manifest}")
    spreadsheet_items = _iter_dlc_spreadsheet_items(dlc_spreadsheet) if dlc_spreadsheet else []
    if dlc_spreadsheet:
        log(f"DLC spreadsheet source found: {dlc_spreadsheet}")
    items = _merge_dlc_items(json_items, spreadsheet_items)
    if dlc_spreadsheet and json_items:
        log("MODS card generation restricted to enabled spreadsheet-backed DLC rows; stale JSON-only entries are ignored.")

    result: dict[str, Any] = {"cards": [], "jsons": [], "manifest": ""}
    if not dlc_spreadsheet:
        log("No DLC spreadsheet found; skipped MODS card generation because MOD/DLC cards must be spreadsheet-backed.")
        _prune_generated_files(mods_root, [], (".jpg",))
        _prune_generated_files(intermediates_root, [], (".jpg", ".json"))
        return result
    if not items:
        log("No enabled spreadsheet-backed DLC/mod entries found; skipped MODS card generation.")
        _prune_generated_files(mods_root, [], (".jpg",))
        _prune_generated_files(intermediates_root, [], (".jpg", ".json"))
        return result

    pack_spreadsheet = _find_pack_spreadsheet(repo_root)
    assignment_index = _build_mod_template_assignment_index(repo_root, pack_spreadsheet)
    assigned_items: list[tuple[dict[str, Any], Path]] = []
    skipped_items: list[str] = []
    for item in items:
        psds = _mod_template_psds_for_item(repo_root, item, assignment_index)
        if not psds:
            skipped_items.append(str(item.get("name") or item.get("id") or "unnamed"))
            continue
        for psd in psds:
            assigned_item = dict(item)
            if len(psds) > 1:
                assigned_item["_mod_template_variant_count"] = len(psds)
                assigned_item["_mod_template_output_suffix"] = _template_id_from_template_path(psd)
            assigned_items.append((assigned_item, psd))
    if skipped_items:
        log(f"MODS card generation skipped {len(skipped_items)} external download row(s) with no Pack DLC Mappings/template_path assignment: {', '.join(skipped_items)}")
    if not assigned_items:
        log("No external download rows are assigned to MOD cards by Pack DLC Mappings; skipped MODS card generation.")
        _prune_generated_files(mods_root, [], (".jpg",))
        _prune_generated_files(intermediates_root, [], (".jpg", ".json"))
        return result

    template_assets: dict[str, dict[str, Path]] = {}
    intermediates_root.mkdir(parents=True, exist_ok=True)

    def _prepare_mod_template_assets(psd: Path) -> dict[str, Path]:
        if not psd.is_file():
            fail(f"MOD template_path does not exist: {psd}")
        template_id = _template_id_from_template_path(psd)
        log(f"MOD template PSD resolved from Pack data: {template_id} -> {psd}")

        base_image, base_json = _template_sidecar_output(intermediates_root, template_id)
        _render_psd_flat_image(psd, base_image, base_json)

        # MOD/DLC product cards are template-backed cards, but the card payload
        # should not contain a private copy of the template bundle. Keep one
        # authoritative generated template card in Builds/Templates and record
        # its ref in metadata so automation can fetch it on demand.
        template_card_path = builds_root(repo_root) / "Templates" / "Output" / f"{template_id}.jpg"

        return {"template_id": template_id, "psd": psd, "base_image": base_image, "base_json": base_json, "template_card": template_card_path}

    for _item, psd in assigned_items:
        template_id = _template_id_from_template_path(psd)
        if template_id not in template_assets:
            template_assets[template_id] = _prepare_mod_template_assets(psd)

    source_mtime_paths = [p for p in (dlc_manifest, dlc_spreadsheet) if p and p.is_file()]
    for assets in template_assets.values():
        source_mtime_paths.extend([assets["psd"], assets["base_image"], assets["template_card"]])
    source_mtime_paths = [p for p in source_mtime_paths if p and p.is_file()]
    mods_root.mkdir(parents=True, exist_ok=True)
    written_cards: list[Path] = []
    written_jsons: list[Path] = []
    manifest_entries: list[dict[str, Any]] = []
    used_card_names: set[str] = set()

    for index, (item, item_template_psd) in enumerate(assigned_items, start=1):
        display_name = str(item.get("name") or item.get("id") or f"MOD {index}").strip()
        template_output_suffix = str(item.get("_mod_template_output_suffix") or "").strip()
        item_id = str(item.get("id") or display_name).strip()
        if template_output_suffix:
            item_id = f"{item_id}-{template_output_suffix}"
        card_stem = f"{display_name} - {template_output_suffix}" if template_output_suffix else display_name
        card_path = _unique_output_path(mods_root, card_stem, ".jpg", used_card_names)
        if selected_card_stems is not None and card_path.stem not in selected_card_stems:
            continue
        json_path = intermediates_root / f"{card_path.stem}.json"
        clean_item = {k: v for k, v in item.items() if not k.startswith("_")}
        existing_payload = _safe_json_load_or_none(json_path)
        existing_uci = existing_payload.get("uci") if isinstance(existing_payload, dict) else None
        if existing_uci:
            uci_string = str(existing_uci)
        else:
            now = datetime.now()
            uci = UCI("")
            uci.initialize_from_generated_card("CINTER", "MODS", now.strftime("%Y%m%d"), cinterforge_safe_uci_identifier(item_id, 8), str(index), "en")
            uci_string = uci.getCardUCIString()
        template_id = _template_id_from_template_path(item_template_psd)
        assets = template_assets.get(template_id)
        if not assets:
            fail(f"MOD template assets were not prepared for {template_id}")
        clean_item["template_id"] = template_id
        clean_item["template_path"] = _display_path(repo_root, item_template_psd)
        clean_item["template_card_ref"] = f"repo:Builds/Templates/Output/{template_id}.jpg"
        clean_item["template_source_ref"] = f"repo:Builds/Templates/Output/{template_id}.jpg"
        clean_item["template_card_path"] = _display_path(repo_root, assets["template_card"])
        clean_item["template_family"] = template_id
        mod_download_size = _apply_download_size_aliases(clean_item, clean_item.get("size"))
        payload = {
            "uci": uci_string,
            "card_type": "CINTER-MODS",
            "template_id": template_id,
            "template_family": clean_item["template_family"],
            "template_card_ref": f"repo:Builds/Templates/Output/{template_id}.jpg",
            "template_source_ref": f"repo:Builds/Templates/Output/{template_id}.jpg",
            "template_card_path": _display_path(repo_root, assets["template_card"]),
            "name": display_name,
            "id": item_id,
            "dlc_params": clean_item,
            "mod": clean_item,
        }
        if mod_download_size:
            _apply_download_size_aliases(payload, mod_download_size)
        json_changed = _write_if_changed(json_path, json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"))
        item_source_paths = [p for p in source_mtime_paths + [assets["psd"], assets["psd"].with_suffix(".svg"), assets["base_image"], assets["template_card"]] if p and p.is_file()]
        needs_write = json_changed or not card_path.exists() or any(_safe_mtime(str(src)) > _safe_mtime(str(card_path)) for src in item_source_paths)
        # Python SVG rendering owns the MOD face in every build mode.
        if needs_write or force_reembed:
            svg_path = _render_product_svg(item_template_psd, assets["base_json"], card_path)
            _embed_product_svg(card_path, svg_path, payload)
            log(f"rendered SVG MOD master {card_path.name} template={template_id}")
        written_cards.append(card_path)
        written_jsons.append(json_path)
        manifest_entries.append({
            "name": display_name,
            "id": item_id,
            "template_id": template_id,
            "template_family": clean_item.get("template_family", ""),
            "template_card_ref": f"repo:Builds/Templates/Output/{template_id}.jpg",
            "sheet": str(item.get("sheet") or ""),
            "download_size": clean_item.get("download_size", ""),
            "Download Size (text)": clean_item.get("Download Size (text)", ""),
            "card": _display_path(repo_root, card_path),
            "json": _display_path(repo_root, json_path),
        })

    manifest_path = intermediates_root / "manifest.json"
    if selected_card_stems is not None and manifest_path.is_file():
        previous_manifest = _safe_json_load(manifest_path)
        previous_entries = previous_manifest.get("mods") if isinstance(previous_manifest, dict) and isinstance(previous_manifest.get("mods"), list) else []
        merged_entries = {str(entry.get("card") or entry.get("id") or entry.get("name")): entry for entry in previous_entries if isinstance(entry, dict)}
        for entry in manifest_entries:
            merged_entries[str(entry.get("card") or entry.get("id") or entry.get("name"))] = entry
        manifest_entries = list(merged_entries.values())
    mods_manifest_payload = _stable_generated_at_payload(manifest_path, {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "count": len(manifest_entries),
        "templates": {tid: _display_path(repo_root, assets["psd"]) for tid, assets in sorted(template_assets.items())},
        "cards_folder": _display_path(repo_root, mods_root),
        "intermediates_folder": _display_path(repo_root, intermediates_root),
        "sources": {
            "json_manifest": _display_path(repo_root, dlc_manifest) if dlc_manifest.is_file() else None,
            "spreadsheet": _display_path(repo_root, dlc_spreadsheet) if dlc_spreadsheet else None,
        },
        "mods": manifest_entries,
    })
    _write_if_changed(manifest_path, json.dumps(mods_manifest_payload, indent=2, ensure_ascii=False).encode("utf-8"))

    if selected_card_stems is None:
        _prune_generated_files(mods_root, written_cards, (".jpg",))
    generated_template_files: list[Path] = []
    generated_sidecar_dirs: list[Path] = []
    for assets in template_assets.values():
        generated_template_files.extend([assets["base_image"], assets["base_json"]])
        generated_sidecar_dirs.append(Path(assets["base_json"]).parent)
    if selected_card_stems is None:
        _prune_generated_files(intermediates_root, written_jsons + [manifest_path], (".jpg", ".json", ".zip"))
        _remove_shared_layers_folder(intermediates_root, "MOD")
        _prune_generated_sidecar_folders(intermediates_root, generated_sidecar_dirs, "MOD")
    log(f"MODS cards ready: {len(written_cards)}")
    result["cards"] = written_cards
    result["jsons"] = written_jsons
    result["manifest"] = manifest_path
    result["entries"] = manifest_entries
    return result



# -----------------------------------------------------------------------------
# Build asset manifest/report
# -----------------------------------------------------------------------------

def _all_source_psds(repo_root: Path) -> dict[str, list[Path]]:
    """Return declared Assistant PSDs keyed by stem."""
    result: dict[str, list[Path]] = {}
    for psd, _companion in _assistant_template_generation_sources(repo_root):
        result.setdefault(psd.stem.upper(), []).append(psd)
    return result


def _display_path(repo_root: Path, p: Path) -> str:
    try:
        return p.relative_to(repo_root).as_posix()
    except Exception:
        return p.as_posix()



def _format_download_size(size_value: Any) -> str:
    """Return a stable human-readable download size string for card metadata.

    Spreadsheet rows may already contain display text (for example "2.7 GB").
    Generated Pack cards use a byte count from the actual intermediate zip.
    """
    text = str(size_value or "").strip()
    if not text:
        return ""
    try:
        raw = float(text)
        if raw > 0 and text.replace(".", "", 1).isdigit():
            return _format_bytes_display(int(raw))
    except Exception:
        pass
    return text


def _format_bytes_display(size_bytes: int) -> str:
    """Format bytes as Finder-style download text for Pack/MOD cards."""
    try:
        value = float(size_bytes or 0)
    except Exception:
        value = 0.0
    if value <= 0:
        return ""
    units = ["bytes", "KB", "MB", "GB", "TB"]
    unit_index = 0
    while value >= 1024.0 and unit_index < len(units) - 1:
        value /= 1024.0
        unit_index += 1
    if unit_index == 0:
        return f"{int(value)} bytes"
    if value >= 10 or value.is_integer():
        return f"{int(round(value))} {units[unit_index]}"
    return f"{value:.1f} {units[unit_index]}"


def _apply_download_size_aliases(target: dict[str, Any], value: Any, *, size_bytes: int | None = None) -> str:
    """Mirror download-size metadata under every PSD/plugin alias we support."""
    display = _format_download_size(value)
    if not display and size_bytes:
        display = _format_bytes_display(size_bytes)
    if not display:
        return ""
    for key in (
        "Download Size", "Download Size (text)", "Download Size (display)",
        "Size", "Size (text)", "Size (display)",
        "download_size", "download_size_text", "download_size_display", "size",
    ):
        target[key] = display
    if size_bytes is not None:
        try:
            target["size_bytes"] = int(size_bytes)
            target["download_size_bytes"] = int(size_bytes)
        except Exception:
            pass
    return display



def _production_psd_type_and_description(psd: Path, templates_root: Path) -> tuple[str, str]:
    """Classify a production PSD for Kevin's root art worklist."""
    stem = psd.stem
    folder = psd.parent.name
    upper = stem.upper()
    if upper.startswith("AICTRL"):
        return "Control", "AI Control card art used by Forge to drive image generation and related AI workflows."
    if upper.startswith("CONV-"):
        return "Conversation", "Conversation assistant card art for Cinter, CraftMaster, or a TCG-specific assistant."
    if upper.startswith("CRAFTMASTER-SKIN"):
        return "CraftMaster", "CraftMaster skin card art for Minecraft character creation and AR placement."
    if upper.startswith("CRAFTMASTER-WORLD"):
        return "CraftMaster", "CraftMaster world card art for Minecraft world/map conversion and AR placement."
    if upper.startswith("EXPERIENCE"):
        return "Experience", "Experience card art for custom card creation using user or generated artwork."
    if upper.startswith("INSTALL-MOD"):
        return "Installer", "Installer pack/card art for external model, runtime, or module download cards."
    if upper.startswith("MAKER-"):
        return "Maker", "Maker utility card art for printing, sharing, workshop publishing, or local Bonjour setup."
    if upper.startswith("PACK-"):
        return "Pack", "Pack container card art used to ship a grouped product module or DLC payload."
    if upper.startswith("RAG-"):
        return "RAG", "RAG data card art for packaged knowledge/search data used by assistant cards."
    if upper.startswith("SOURCE-"):
        return "Source", "Source/timestamp card art used to wrap imported files by source file type."
    if upper.startswith("UCREG-"):
        return "Registry", "Registry card art that carries local registry data for card recognition and lookup."
    if folder.upper().startswith("PACK"):
        return "Pack", "Pack container card art used to ship a grouped product module or DLC payload."
    return "Template", "General CinterForge production card template art."


def write_production_psd_csv(repo_root: Path) -> Path:
    """Write production_psds.csv from the authoritative Assistant source manifest."""
    plugins_root = repo_root / "CinterForgePlugins"
    csv_path = plugins_root / "production_psds.csv"
    rows: list[tuple[str, str, str]] = []
    for source in _assistant_template_source_records(repo_root):
        psd = Path(source["source_path_resolved"])
        template_type = str(source.get("template_kind") or source.get("kind") or "Template")
        assistant_id = str(source.get("assistant_id") or "")
        template_id = str(source.get("template_id") or psd.stem)
        pack_id = str(source.get("pack_id") or "").strip()
        owner = f"{assistant_id}/{template_id}" if assistant_id else template_id
        pack_note = f" Pack: {pack_id}." if pack_id else ""
        rows.append((psd.name, template_type, f"Assistant/Pack template owned by {owner}.{pack_note}"))
    if not rows:
        fail("Cannot write production_psds.csv: Assistant source manifest contains no PSDs")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    import io
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["psd", "template_type", "description"])
    for row in sorted(set(rows), key=lambda r: r[0].casefold()):
        writer.writerow(row)
    _write_if_changed(csv_path, buffer.getvalue().encode("utf-8"))
    log(f"wrote Production Card Art List from Assistant manifest: {_display_path(repo_root, csv_path)} ({len(set(rows))} PSDs)")
    return csv_path


def validate_declared_production_templates(repo_root: Path, production_csv: Path) -> Path:
    """Validate production PSD/output parity against the authoritative source manifest.

    The Assistant project wrapper historically treated only ``Templates.json`` rows
    from conventional Assistant projects as declarations.  Interactive Fiction is
    authored by its Pack producer and is registered in
    ``assistant_template_sources.json`` as Agatha-owned source.  Production validation
    must therefore use that same authoritative declaration manifest, otherwise a
    valid Pack-owned template is generated and then incorrectly reported as
    undeclared.

    This remains fail-loud: every CSV PSD must be declared, every declared PSD must
    appear in the CSV, and every root template JPG in Builds/Templates/Output must
    have a declared output stem.
    """
    records = _assistant_template_source_records(repo_root)
    declared_by_name: dict[str, dict[str, object]] = {}
    declared_stems: set[str] = set()
    for row in records:
        psd = Path(row["source_path_resolved"])
        key = psd.name.casefold()
        if key in declared_by_name:
            fail(f"Duplicate production PSD declaration: {psd.name}")
        declared_by_name[key] = row
        declared_stems.add(str(row.get("output_stem") or psd.stem).casefold())

    if not production_csv.is_file():
        fail(f"Production PSD list was not written: {production_csv}")
    with production_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        csv_names = {str(row.get("psd") or "").strip().casefold() for row in reader if str(row.get("psd") or "").strip()}

    declared_names = set(declared_by_name)
    undeclared_csv = sorted(csv_names - declared_names)
    missing_csv = sorted(declared_names - csv_names)
    if undeclared_csv:
        fail("production_psds.csv contains undeclared PSDs: " + ", ".join(undeclared_csv))
    if missing_csv:
        fail("Declared production PSDs are missing from production_psds.csv: " + ", ".join(missing_csv))

    output_root = builds_root(repo_root) / "Templates" / "Output"
    output_stems = {path.stem.casefold() for path in output_root.glob("*.jpg") if path.is_file()} if output_root.is_dir() else set()
    undeclared_outputs = sorted(output_stems - declared_stems)
    missing_outputs = sorted(declared_stems - output_stems)
    if undeclared_outputs:
        fail(
            "generated outputs not declared by the authoritative Assistant/Pack source manifest: "
            + ", ".join(undeclared_outputs)
        )
    if missing_outputs:
        fail(
            "declared Assistant/Pack templates are missing generated outputs: "
            + ", ".join(missing_outputs)
        )

    report_path = builds_root(repo_root) / "Manifest" / "assistant_templates_report.json"
    report = {
        "schema": "cinterforge.assistant-template-validation.v2",
        "status": "valid",
        "declaration_source": _display_path(repo_root, builds_root(repo_root) / "Manifest" / "assistant_template_sources.json"),
        "production_psds_csv": _display_path(repo_root, production_csv),
        "declared_psds": len(declared_names),
        "production_psds": len(csv_names),
        "generated_outputs": len(output_stems),
        "assistant_ids": sorted({str(row.get("assistant_id") or "") for row in records if str(row.get("assistant_id") or "")}),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _write_if_changed(report_path, (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    log(
        "Assistant/Pack template declaration validation valid: "
        f"psds={len(declared_names)} outputs={len(output_stems)} report={_display_path(repo_root, report_path)}"
    )
    return report_path


def validate_canonical_svg_templates(repo_root: Path) -> Path:
    """Validate SVG-to-JPEG coverage without consulting legacy PSD manifests.

    Outputs are producer-owned under the sibling Builds tree. Extra historical
    JPEGs are reported but never treated as authored template declarations.
    """
    root = builds_root(repo_root) / "Templates"
    svg_root = root / "SVG"
    output_root = root / "Output"
    report_path = root / "Manifest" / "template_validation_report.json"
    if not svg_root.is_dir():
        fail(f"Canonical SVG template root missing: {svg_root}")
    sources: dict[str, Path] = {}
    for source in sorted(svg_root.rglob("*.svg")):
        if source.name.startswith("._") or not source.is_file():
            continue
        key = source.stem.casefold()
        if key in sources:
            fail(f"Duplicate canonical SVG template: {source} and {sources[key]}")
        sources[key] = source
    if not sources:
        fail(f"No canonical SVG templates found: {svg_root}")
    outputs = {p.stem.casefold(): p for p in output_root.glob("*.jpg") if p.is_file()}
    missing = [str(path) for key, path in sources.items() if key not in outputs]
    extras = [str(path) for key, path in outputs.items() if key not in sources]
    records = [{"template": source.stem, "source": str(source),
                "output": str(outputs[key]) if key in outputs else "",
                "status": "present" if key in outputs else "missing"}
               for key, source in sources.items()]
    report = {"schema": "cinterforge.svg-template-validation.v1",
              "status": "failed" if missing else "valid",
              "source_root": str(svg_root), "output_root": str(output_root),
              "declared_svgs": len(sources), "generated_outputs": len(outputs),
              "missing_outputs": missing, "unmatched_historical_outputs": extras,
              "templates": records}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _write_if_changed(report_path, (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    log(f"canonical SVG validation: status={report['status']} svgs={len(sources)} "
        f"outputs={len(outputs)} missing={len(missing)} unmatched={len(extras)} report={report_path}")
    if missing:
        fail(f"Missing generated JPEGs for {len(missing)} canonical SVG templates; see {report_path}")
    return report_path


def update_external_dlc_downloads(repo_root: Path) -> None:
    """Refresh Builds/Models before template/MOD/Pack generation.

    Repacking uses installer payloads staged under Builds/Models.  Running
    the downloader first keeps those folders current while the downloader's own
    skip/unchanged logic prevents unnecessary redownloads.  Set
    CINTERFORGE_SKIP_DLC_UPDATE=1 or pass --skip-dlc-update for offline/art-only
    runs.
    """
    if os.environ.get("CINTERFORGE_SKIP_DLC_UPDATE") == "1":
        log("external DLC/model update skipped because CINTERFORGE_SKIP_DLC_UPDATE=1")
        return
    script = repo_root / "CinterForgePlugins" / "pipeline" / "setup" / "models" / "download_cinterforge_models_v4.py"
    xlsx = _find_dlc_spreadsheet(repo_root)
    if not script.is_file():
        fail(f"external DLC/model update script missing: {script}")
    if not xlsx:
        fail("external DLC/model update requires CinterForge DLCs CSV inputs")
    cmd = [
        sys.executable,
        str(script),
        "--xlsx", str(xlsx),
        "--root", str(build_models_root(repo_root)),
        "--skip-bake-plan",
    ]
    log("updating external DLC/model downloads before asset generation...")
    log("exec: " + " ".join(cmd))
    completed = subprocess.run(cmd, cwd=str(repo_root))
    if completed.returncode != 0:
        fail(f"external DLC/model update failed with exit code {completed.returncode}")

def _template_requirement_report(repo_root: Path) -> dict[str, Any]:
    """Inventory build inputs from the current data files, not hard-coded lists."""
    psds = _all_source_psds(repo_root)
    source_root = repo_root / "CinterForgePlugins" / "Templates"
    pack_spreadsheet = _find_pack_spreadsheet(repo_root)
    pack_specs = _iter_pack_spreadsheet_specs(pack_spreadsheet, repo_root) if pack_spreadsheet else []
    exact_results: list[dict[str, Any]] = []
    missing_psds: list[str] = []
    template_root = build_templates_root(repo_root)
    for spec in pack_specs:
        template_path = Path(str(spec.get("template_path") or ""))
        entries: list[dict[str, Any]] = []
        found = template_path.is_file()
        if not found:
            missing_psds.append(str(template_path))
        entries.append({"name": template_path.stem, "found": found, "paths": [_display_path(repo_root, template_path)] if found else [str(template_path)]})
        if spec.get("expand_variants") and found:
            for stem in _expand_pack_variant_cards_from_template_path(template_root, template_path) if template_root.is_dir() else []:
                psd_paths = psds.get(stem.upper(), [])
                if not psd_paths:
                    missing_psds.append(f"{stem}.psd")
                entries.append({"name": stem, "found": bool(psd_paths), "paths": [_display_path(repo_root, p) for p in psd_paths]})
        for card in spec.get("cards") or []:
            psd_paths = psds.get(str(card).upper(), [])
            entries.append({"name": str(card), "found": bool(psd_paths), "paths": [_display_path(repo_root, p) for p in psd_paths]})
        exact_results.append({"group": str(spec.get("name") or spec.get("title") or spec.get("artifact_name")), "templates": entries, "aliases": {}})

    dlc_manifest = repo_root / "CinterForgeServer" / "cinter" / "build_cinterforge" / "dlc" / "cinterforge_dlcs.json"
    dlc_spreadsheet = _find_dlc_spreadsheet(repo_root)
    mods_report: dict[str, Any] = {
        "manifest": _display_path(repo_root, dlc_manifest),
        "spreadsheet": _display_path(repo_root, dlc_spreadsheet) if dlc_spreadsheet else None,
        "found": [],
        "missing": [],
    }
    try:
        json_items = _iter_dlc_items(_safe_json_load(dlc_manifest)) if dlc_manifest.is_file() else []
        spreadsheet_items = _iter_dlc_spreadsheet_items(dlc_spreadsheet) if dlc_spreadsheet else []
        found_names = []
        for item in _merge_dlc_items(json_items, spreadsheet_items):
            for candidate in (item.get("name"), item.get("sheet"), item.get("id")):
                candidate = str(candidate or "").strip()
                if candidate and candidate not in found_names:
                    found_names.append(candidate)
        mods_report["found"] = found_names
    except Exception as exc:
        mods_report["error"] = str(exc)

    return {
        "source_root": source_root.as_posix(),
        "exact": exact_results,
        "counted": [],
        "mods": mods_report,
        "missing_psds": missing_psds,
        "found_psd_count": sum(len(v) for v in psds.values()),
        "pack_spreadsheet": _display_path(repo_root, pack_spreadsheet) if pack_spreadsheet else None,
    }


def write_build_asset_report(
    repo_root: Path,
    build_outputs: dict[str, Any] | None = None,
    *,
    include_requirements: bool = True,
) -> Path:
    """Write a human-readable and machine-readable build asset manifest/report.

    App-finalize already consumed the authoritative Pack/DLC spreadsheets while
    rebuilding the selected rendered assets. Re-reading and re-resolving the
    entire source graph after writing large Pack payload cards is redundant and
    can stall finalization. In that mode, emit an outputs-only report from the
    data already produced by this run. Setup generation still emits the full
    requirements audit.
    """
    if include_requirements:
        report = _template_requirement_report(repo_root)
    else:
        report = {
            "source_root": "Assistant template source manifest",
            "exact": [],
            "counted": [],
            "mods": {},
            "missing_psds": [],
            "found_psd_count": 0,
            "pack_spreadsheet": None,
            "requirements_audit_skipped": True,
        }
        log("app-finalize report using completed run outputs; skipped redundant full requirements rescan")
    build_outputs = build_outputs or {}
    report_root = build_manifests_root(repo_root)
    report_root.mkdir(parents=True, exist_ok=True)
    json_path = report_root / "build_asset_manifest.json"
    md_path = report_root / "build_asset_report.md"
    json_payload = dict(report)
    json_payload["generated_at"] = datetime.now().isoformat(timespec="seconds")
    json_payload["outputs"] = build_outputs
    json_payload = _stable_generated_at_payload(json_path, json_payload)
    _write_if_changed(json_path, json.dumps(json_payload, indent=2, ensure_ascii=False).encode("utf-8"))

    lines: list[str] = []
    lines.append("# CinterForge Build Asset Report")
    lines.append("")
    lines.append(f"Generated: {json_payload['generated_at']}")
    lines.append(f"PSD source root: `{report['source_root']}`")
    lines.append(f"Found PSD files: {report['found_psd_count']}")
    lines.append("")
    mods_report = report.get("mods") or {}
    if mods_report:
        lines.append("## MODS Manifest Coverage")
        lines.append("")
        lines.append(f"Manifest: `{mods_report.get('manifest', '')}`")
        lines.append(f"Found MODS entries: {len(mods_report.get('found') or [])}")
        if mods_report.get("missing"):
            lines.append("Missing MODS entries from data report:")
            for name in mods_report.get("missing") or []:
                lines.append(f"- [ ] `{name}`")
        if mods_report.get("error"):
            lines.append(f"DLC manifest read error: `{mods_report.get('error')}`")
        lines.append("")
    lines.append("## Missing PSD Worklist")
    lines.append("")
    if report["missing_psds"]:
        for name in report["missing_psds"]:
            lines.append(f"- [ ] `{name}`")
    else:
        lines.append("No missing PSDs for the currently defined build pack/card requirements.")
    lines.append("")

    if build_outputs:
        lines.append("## Generated Output Summary")
        lines.append("")
        for key, value in build_outputs.items():
            # Large structured detail blocks are rendered in their own sections
            # below so the summary stays readable while the JSON manifest still
            # carries the full machine-readable payload.
            if key in {"pack_details", "mod_details"}:
                continue
            if isinstance(value, list):
                lines.append(f"- `{key}`: {len(value)}")
            elif value:
                lines.append(f"- `{key}`: `{value}`")
            else:
                lines.append(f"- `{key}`: none")
        lines.append("")

    pack_details = build_outputs.get("pack_details") or []
    if pack_details:
        lines.append("## Pack Assembly")
        lines.append("")
        for pack in pack_details:
            pack_name = pack.get("pack_name", "")
            pack_kind = pack.get("pack_kind", "")
            pack_template = pack.get("pack_card_template", "")
            archive = pack.get("pack_archive", "")
            card_image = pack.get("pack_card_image", "")
            cards = pack.get("cards", []) or []
            missing_cards = pack.get("missing_cards", []) or []
            title = f"{pack_kind} - {pack_name}" if pack_kind else str(pack_name)
            lines.append(f"### {title}")
            if pack_template:
                lines.append(f"- Pack template: `{pack_template}.psd`")
            if card_image:
                lines.append(f"- Pack card: `{card_image}`")
            if archive:
                lines.append(f"- Inspectable archive: `{archive}`")
            lines.append(f"- Assembled cards: {len(cards)}")
            for card_path in cards:
                stem = Path(str(card_path)).stem
                lines.append(f"  - `{stem}` - `{card_path}`")
            if missing_cards:
                lines.append("- Missing requested cards:")
                for card in missing_cards:
                    lines.append(f"  - [ ] `{card}`")
            lines.append("")

    lines.append("## Exact Template Requirements")
    lines.append("")
    for group in report["exact"]:
        lines.append(f"### {group['group']}")
        aliases = group.get("aliases") or {}
        if aliases:
            for wrong, right in aliases.items():
                lines.append(f"Note: `{wrong}` is treated as a naming alias/typo for `{right}` in the requirement list.")
        for item in group["templates"]:
            status = "FOUND" if item["found"] else "MISSING"
            if item["paths"]:
                lines.append(f"- {status}: `{item['name']}.psd` - {', '.join('`' + p + '`' for p in item['paths'])}")
            else:
                lines.append(f"- {status}: `{item['name']}.psd`")
        lines.append("")
    lines.append("## Count-Based Pack Requirements")
    lines.append("")
    for group in report["counted"]:
        lines.append(f"### {group['group']}")
        lines.append(f"Found {group['found_count']} of {group['required_count']} PSDs.")
        if group["matched_psds"]:
            lines.append("Existing PSDs:")
            for item in group["matched_psds"]:
                lines.append(f"- `{item['name']}.psd` - {', '.join('`' + p + '`' for p in item['paths'])}")
        if group["suggested_missing_psds"]:
            lines.append("Suggested missing PSD names:")
            for name in group["suggested_missing_psds"]:
                lines.append(f"- `{name}`")
        lines.append("")
    _write_if_changed(md_path, ("\n".join(lines) + "\n").encode("utf-8"))
    log(f"build asset manifest/report written: {md_path}")
    if report["missing_psds"]:
        log(f"WARNING: build asset report lists {len(report['missing_psds'])} missing PSD entries/slots")
    return md_path

def write_universal_payload_report(repo_root: Path, outputs: dict[str, Any]) -> Path:
    """Inventory and verify every generated card in the asset producer's output trees.

    Includes unchanged cards, not just files touched during this invocation.
    Reports both native v3 assets and older opaque payload blocks explicitly;
    never describes an opaque block as a verified named asset.
    """
    from cf.io.CinterUCI import (
        _read_embedded_payload_blocks_from_card,
        _v3_asset_manifest_from_blocks,
    )

    root = builds_root(repo_root)
    report_path = root / "Manifest" / "asset_payload_report.json"
    card_roots = [
        ("template", build_templates_root(repo_root)),
        ("mod", build_mods_root(repo_root)),
        ("pack_master", build_pack_masters_root(repo_root)),
        ("pack_payload", build_models_root(repo_root)),
    ]
    template_status = {}
    template_report = root / "Templates" / "Manifest" / "template_generation_report.json"
    if template_report.is_file():
        for entry in _safe_json_load(template_report).get("templates", []):
            if isinstance(entry, dict) and entry.get("output"):
                template_status[str(Path(entry["output"]).resolve())] = entry.get("status", "unknown")

    # PackMasters are intermediate smart-thumbnail faces. The installable
    # assets live in the separately staged DLC/Models/<pack>/Cards card.
    # Resolve that relationship by the generated card filename, not by
    # assuming the intermediate face contains the installable payload.
    payload_card_index: dict[str, list[Path]] = {}
    models_root = build_models_root(repo_root)
    if models_root.is_dir():
        for candidate in models_root.rglob("*.jpg"):
            if candidate.parent.name == "Cards" and candidate.is_file():
                payload_card_index.setdefault(candidate.name.casefold(), []).append(candidate)

    cards = []
    seen = set()
    for category, folder in card_roots:
        if not folder.is_dir():
            continue
        for card in sorted(folder.rglob("*.jpg"), key=lambda path: path.as_posix().casefold()):
            if not card.is_file() or card.name.startswith("._"):
                continue
            # Model DLCs can contain third-party reference images. Only the
            # generated Pack payload Cards directory is an output authority.
            if category == "pack_payload" and card.parent.name != "Cards":
                continue
            resolved = str(card.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            record = {
                "category": category,
                "card": str(card),
                "generation": template_status.get(resolved, "existing"),
                "card_bytes": card.stat().st_size,
                "assets": [],
                "ok": False,
            }
            cards.append(record)
            try:
                metadata = _read_card_json(card)
                record["uci"] = metadata.get("uci") or metadata.get("UCI")
                record["template_id"] = metadata.get("template_id") or metadata.get("templateId")
                record["owner"] = metadata.get("assistant") or metadata.get("steam_app_name")
                blocks, version = _read_embedded_payload_blocks_from_card(str(card))
                record["payload_version"] = version
                record["block_count"] = len(blocks)
                manifest = _v3_asset_manifest_from_blocks(blocks) if version == 3 else None
                if manifest is not None:
                    assets = manifest.get("assets")
                    if not isinstance(assets, list):
                        raise ValueError("Native payload manifest assets must be a list")
                    used_blocks = set()
                    for entry in assets:
                        if not isinstance(entry, dict):
                            raise ValueError("Invalid asset manifest entry")
                        index = int(entry["block"])
                        if index < 0 or index >= len(blocks) or index in used_blocks:
                            raise ValueError(f"Invalid or duplicate asset block index: {index}")
                        used_blocks.add(index)
                        payload = blocks[index]
                        asset = {
                            "path": entry.get("path"),
                            "role": entry.get("role"),
                            "mime": entry.get("mime"),
                            "block": index,
                            "embedded_bytes": len(payload),
                            "embedded_sha256": hashlib.sha256(payload).hexdigest(),
                            "verified": True,
                        }
                        if not asset["path"]:
                            raise ValueError(f"Unnamed payload asset at block {index}")
                        record["assets"].append(asset)
                    record["verification"] = "native-blocks-read-and-hashed"
                    record["ok"] = True
                elif blocks:
                    record["verification"] = "opaque-legacy-blocks-not-asset-verified"
                    for index, payload in enumerate(blocks):
                        record["assets"].append({
                            "path": None,
                            "block": index,
                            "embedded_bytes": len(payload),
                            "embedded_sha256": hashlib.sha256(payload).hexdigest(),
                            "verified": False,
                        })
                    record["error"] = "Legacy payload has no native asset manifest; named assets cannot be verified"
                elif category == "pack_master":
                    # A PackMaster is an intermediate face, not the authoritative
                    # installable payload. Verify its JPEG and require exactly one
                    # corresponding, independently verified payload card. Never
                    # claim that assets from the linked card are embedded here.
                    from PIL import Image

                    with Image.open(card) as face:
                        if face.format != "JPEG":
                            raise ValueError("PackMaster face is not a JPEG")
                        face.verify()

                    counterparts = payload_card_index.get(card.name.casefold(), [])
                    if len(counterparts) != 1:
                        raise ValueError(
                            f"PackMaster requires one installable payload card; "
                            f"found {len(counterparts)} for {card.name}"
                        )
                    record["linked_payload_card"] = str(counterparts[0])
                    record["verification"] = "face-jpeg-validated-payload-link-pending"
                else:
                    record["verification"] = "no-readable-payload"
                    record["error"] = "No readable embedded payload blocks"
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"

    # Only accept face-only masters when their linked installable payload
    # passed the same native block verification as every other card.
    payload_results = {
        entry["card"]: entry
        for entry in cards
        if entry["category"] == "pack_payload"
    }
    for record in cards:
        if record.get("verification") != "face-jpeg-validated-payload-link-pending":
            continue
        linked = payload_results.get(record["linked_payload_card"])
        if linked is None or not linked["ok"]:
            record["verification"] = "linked-pack-payload-unverified"
            record["error"] = "Linked installable Pack payload card is not verified"
            continue
        record["ok"] = True
        record["verification"] = "face-only-jpeg-and-linked-payload-verified"
        record["payload_policy"] = "reference_payload_card"
        record["linked_payload_assets"] = len(linked["assets"])

    report = {
        "schema": "cinterforge.asset-payload-report.v2",
        "scope": "generated-template-mod-pack-and-pack-payload-card-output-trees",
        "cards_total": len(cards),
        "cards_verified": sum(bool(card["ok"]) for card in cards),
        "cards_unverified": sum(not card["ok"] for card in cards),
        "face_only_masters_verified": sum(
            card.get("verification") == "face-only-jpeg-and-linked-payload-verified"
            for card in cards
        ),
        "assets_verified": sum(sum(bool(asset["verified"]) for asset in card["assets"]) for card in cards),
        "ok": all(card["ok"] for card in cards),
        "cards": cards,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"universal payload report: cards={report['cards_total']} verified={report['cards_verified']} "
        f"unverified={report['cards_unverified']} report={report_path}")
    return report_path


def stage_assistant_game_catalogs(repo_root: Path) -> Path:
    """Project-owned game manifests -> Builds and the existing WebApp static surface.

    Only published, verified media references may appear in consumer manifests.
    No game files, Apple ROMs, OS disks, or unpublished IF stories are copied.
    """
    games: list[dict[str, Any]] = []
    ids: set[str] = set()
    for entry in assistant_project_entries(repo_root):
        project = Path(entry["path"])
        catalog_path = project / "Games.json"
        if not catalog_path.is_file():
            continue
        catalog = _safe_json_load(catalog_path)
        if not isinstance(catalog, dict) or catalog.get("schema") != "cinterforge.game-catalog.v1":
            fail(f"Invalid Assistant game catalog schema: {catalog_path}")
        assistant_id = str(catalog.get("assistant_id") or "").strip()
        if not assistant_id or not isinstance(catalog.get("games"), list):
            fail(f"Invalid Assistant game catalog identity/games: {catalog_path}")
        for game in catalog["games"]:
            if not isinstance(game, dict):
                fail(f"Game entry is not an object: {catalog_path}")
            game_id = str(game.get("id") or "").strip()
            kind = str(game.get("kind") or "").strip()
            if not game_id or game_id in ids or kind not in {"classic-mac-embed", "interactive-fiction"}:
                fail(f"Ambiguous or unsupported game entry: {catalog_path} id={game_id!r}")
            ids.add(game_id)
            publishable = game.get("publishable") is True
            available = game.get("available_on_web") is True
            if available != publishable:
                fail(f"Game publication/readiness mismatch: {catalog_path} id={game_id}")
            if publishable:
                if game.get("status") != "verified":
                    fail(f"Cannot publish unverified game: {catalog_path} id={game_id}")
                media = (game.get("game_disk_url") if kind == "classic-mac-embed" else game.get("story_file"))
                if not isinstance(media, str) or not media.strip():
                    fail(f"Cannot publish game without a validated playable asset: {catalog_path} id={game_id}")
                if kind == "classic-mac-embed" and not str(game.get("game_disk_sha256") or ""):
                    fail(f"Cannot publish classic Mac disk without an asset digest: {catalog_path} id={game_id}")
            # The consumer receives a display/launch contract, not authoring
            # or filesystem paths. A source-only game must never expose media.
            public_fields = (
                "id", "title", "kind", "status", "runtime", "summary",
                "os_presets", "default_os", "machine", "ram", "screen",
                "infinite_hd", "story_id", "needs",
            )
            item = {key: game[key] for key in public_fields if key in game}
            item.update({"assistant_id": assistant_id, "available_on_web": available})
            if publishable:
                item["media_url"] = media
                if kind == "classic-mac-embed":
                    item["media_sha256"] = game["game_disk_sha256"]
            games.append(item)
    payload = {"schema": "cinterforge.game-catalog.public.v1", "games": sorted(games, key=lambda item: item["id"])}
    data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    from cf.io.CinterIO import cinterforgeBuildsRootPath
    destinations = (
        cinterforgeBuildsRootPath(repo_root) / "InteractiveFiction" / "Assets" / "AssistantGames" / "catalog.json",
        repo_root / "CinterForgeWebApp" / "static" / "Code" / "Workspaces" / "Collection" / "assistant_games.json",
    )
    for destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.is_file() or destination.read_text(encoding="utf-8") != data:
            pending = destination.with_name(destination.name + ".pending")
            pending.write_text(data, encoding="utf-8")
            pending.replace(destination)
    log(f"staged Assistant game catalog: games={len(games)} output={destinations[0]}")
    return destinations[0]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Generate CinterForge build-time content.")
    ap.add_argument("--repo-root", default=str(REPO_ROOT_DEFAULT), help="CinterForge repo root")
    ap.add_argument("--cinter-root", default="", help="Parent Cinter repo root; used for Research/Examples")
    ap.add_argument("--only-game-catalogs", action="store_true", help="Stage and validate authored game manifests without running other producers")
    ap.add_argument("--skip-templates", action="store_true")
    ap.add_argument("--skip-packs", action="store_true")
    ap.add_argument("--skip-mods", action="store_true")
    ap.add_argument("--skip-examples", action="store_true")
    ap.add_argument("--skip-rags", action="store_true", help="RAG acquisition/build/staging was already run by the caller")
    ap.add_argument("--preserve-rendered-packs", action="store_true", help="Update pack payloads/manifests without overwriting existing rendered Pack card JPGs")
    ap.add_argument("--preserve-rendered-mods", action="store_true", help="Update MOD manifests without overwriting existing rendered MOD card JPGs")
    ap.add_argument("--mode", choices=("default", "setup", "app-finalize"), default="default", help="default/setup builds installable baseline Packs; app-finalize preserves browser-rendered MOD and Pack faces while refreshing lightweight metadata and staged payload cards")
    ap.add_argument("--skip-dlc-update", action="store_true", help="Do not refresh Builds/Models before generating templates/MODs/Packs")
    ap.add_argument("--write-pack-archives", dest="write_pack_archives", action="store_true", default=None, help="Force writing Pack archive zips even outside app-finalize")
    ap.add_argument("--skip-pack-archives", dest="write_pack_archives", action="store_false", help="Do not write Pack archive zips")
    ap.add_argument("--stage-pack-payload-cards", dest="stage_pack_payload_cards", action="store_true", default=None, help="Force staging Pack payload cards into Builds/Models")
    ap.add_argument("--skip-pack-payload-cards", dest="stage_pack_payload_cards", action="store_false", help="Do not stage Pack payload cards into Builds/Models")
    ap.add_argument("--dirty-items-file", type=Path, help="Pending Update Artwork file; in app-finalize, process only its dirty MOD/Pack targets")
    ap.add_argument("--only-template", action="append", default=[], help="Generate only the named template card; may be repeated")
    ap.add_argument("--force-template", action="append", default=[], help="Force reconstruction of the named template card; may be repeated")
    args = ap.parse_args(argv)

    # Build-time SVG rendering owns generated card faces. The browser does not
    # finalize artwork, and setup must stage complete installable payload cards.
    args.preserve_rendered_mods = False
    args.preserve_rendered_packs = False
    if args.write_pack_archives is None:
        args.write_pack_archives = True
    if args.stage_pack_payload_cards is None:
        args.stage_pack_payload_cards = True
    repo_root = Path(args.repo_root).expanduser().resolve()
    cinter_root = Path(args.cinter_root).expanduser().resolve() if args.cinter_root else repo_root.parent.resolve()
    if not repo_root.is_dir():
        fail(f"repo root not found: {repo_root}")
    log(f"repo root: {repo_root}")
    game_catalog = stage_assistant_game_catalogs(repo_root)
    if args.only_game_catalogs:
        return 0
    selected_mod_stems: set[str] | None = None
    selected_pack_stems: set[str] | None = None
    if args.dirty_items_file:
        selection_path = args.dirty_items_file.expanduser().resolve()
        if not selection_path.is_file():
            fail(f"Dirty asset selection file does not exist: {selection_path}")
        selection = _safe_json_load(selection_path)
        if not isinstance(selection, dict):
            fail(f"Dirty asset selection must be a JSON object: {selection_path}")
        records = selection.get("items") if isinstance(selection, dict) and isinstance(selection.get("items"), dict) else {}
        selected_mod_stems, selected_pack_stems = set(), set()
        if args.mode == "setup" and not args.skip_templates and not args.only_template:
            # The dirty-target selector tracks authored artwork products as well
            # as canonical SVGs. Only canonical SVG identities belong in the
            # template renderer; leave the remaining targets pending for Artwork.
            dirty_template_ids = selection.get("dirty_templates", [])
            if not isinstance(dirty_template_ids, list) or not all(
                isinstance(template_id, str) and template_id.strip()
                for template_id in dirty_template_ids
            ):
                fail(f"Invalid dirty_templates in asset selection: {selection_path}")
            canonical_svg_root = builds_root(repo_root) / "Templates" / "SVG"
            if not canonical_svg_root.is_dir():
                fail(f"Canonical SVG template directory is missing: {canonical_svg_root}")
            canonical_ids: dict[str, str] = {}
            for svg_file in canonical_svg_root.rglob("*.svg"):
                if not svg_file.is_file() or svg_file.name.startswith("._"):
                    continue
                key = svg_file.stem.casefold()
                if key in canonical_ids:
                    fail(f"Ambiguous canonical SVG template ID: {svg_file.stem}")
                canonical_ids[key] = svg_file.stem
            selected_ids = {
                canonical_ids[template_id.casefold()]
                for template_id in dirty_template_ids
                if template_id.casefold() in canonical_ids
            }
            args.only_template = sorted(selected_ids, key=str.casefold)
            # A full artwork repack can name products without SVG sources.
            # Force only the canonical SVG subset; artwork remains pending.
            args.force_template = [
                canonical_ids[name.casefold()]
                for name in args.force_template
                if name.casefold() in canonical_ids
            ]
            if not selected_ids:
                args.skip_templates = True
            log(
                f"dirty template routing: artwork_targets={len(dirty_template_ids)} "
                f"canonical_svg_targets={len(selected_ids)} "
                f"artwork_only={len(dirty_template_ids) - len(selected_ids)}"
            )
        for record in records.values():
            item = record.get("item") if isinstance(record, dict) and isinstance(record.get("item"), dict) else {}
            target = str(item.get("target_card_path") or item.get("target_card_ref") or "").replace("\\", "/")
            stem = Path(target.removeprefix("repo:")).stem if target else ""
            if not stem:
                continue
            lower = target.lower()
            if "/modmasters/" in lower:
                selected_mod_stems.add(stem)
            elif "/packmasters/" in lower:
                selected_pack_stems.add(stem)
        if args.mode == "app-finalize":
            args.skip_templates = True
            # Update Artwork already established the exact dirty MOD/Pack set.
            # A selective finalize must not launch the global DLC/model downloader,
            # which scans every model row even when no artwork targets are dirty.
            # Finalize is limited to packaging the selected rendered masters.
            args.skip_dlc_update = True
        log(f"selective dirty targets mods={len(selected_mod_stems)} packs={len(selected_pack_stems)} source={selection_path}")
    outputs: dict[str, Any] = {}

    # RAGs are template inputs, not a separate post-build artifact. Before
    # template freshness is evaluated, update each dirty/missing configured
    # source, normalize it under Builds/Intermediates/RAG, and stage only the
    # runtime artifacts into the owning CONV template. Template dirtiness then
    # rolls those changes into the normal Update Artwork packaging flow.
    if not args.skip_rags and (not args.skip_templates or not args.skip_packs):
        rag_builder = SCRIPT_DIR.parent.parent.parent / "CinterForgePlugins" / "RAG" / "build_all_rags.py"
        rag_output = builds_root(repo_root) / "Intermediates" / "RAG"
        command = [
            sys.executable, str(rag_builder),
            "--repo-root", str(repo_root),
            "--output-root", str(rag_output),
        ]
        completed = subprocess.run(command, cwd=rag_builder.parent, text=True, capture_output=True)
        if completed.returncode != 0:
            fail(
                "RAG build/stage failed before template generation. "
                f"command={command}\nstdout={completed.stdout[-4000:]}\nstderr={completed.stderr[-4000:]}"
            )
        outputs["rags"] = _display_path(repo_root, rag_output / "build_all_report.json")
        log("RAG sources normalized and staged into template runtime folders")

    if not args.skip_examples:
        examples_zip = package_examples(repo_root, cinter_root)
        outputs["examples_zip"] = _display_path(repo_root, examples_zip) if examples_zip else ""
    if not args.skip_dlc_update and (not args.skip_templates or not args.skip_mods or not args.skip_packs):
        # --update-assets consumes prepared data; it does not acquire models.
        # In particular it must not write Steam/BuiltIn or download Pleias.
        log("external model acquisition belongs to --update-data; skipping")
        outputs["external_dlc_update"] = "skipped_update_assets"
    if not args.skip_templates:
        templates = generate_template_cards(repo_root, only_templates=set(args.only_template), force_templates=set(args.force_template))
        outputs["template_cards"] = [_display_path(repo_root, p) for p in templates]
    if not args.skip_mods and selected_mod_stems != set():
        mods = generate_mod_cards(
            repo_root,
            preserve_rendered_mods=args.preserve_rendered_mods,
            force_reembed=(args.mode == "app-finalize"),
            require_rendered_mod_masters=(args.mode == "app-finalize"),
            selected_card_stems=selected_mod_stems,
        )
        outputs["mods_cards"] = [_display_path(repo_root, p) for p in mods.get("cards", [])]
        outputs["mods_intermediates"] = [_display_path(repo_root, p) for p in mods.get("jsons", [])]
        if mods.get("manifest"):
            outputs["mods_manifest"] = _display_path(repo_root, mods["manifest"])
    if not args.skip_packs and selected_pack_stems != set():
        packs = generate_packs(
            repo_root,
            preserve_rendered_packs=args.preserve_rendered_packs,
            force_reembed=(args.mode == "app-finalize"),
            write_pack_archives=bool(args.write_pack_archives),
            stage_payload_cards=bool(args.stage_pack_payload_cards),
            require_rendered_pack_masters=(args.mode == "app-finalize"),
            selected_card_stems=selected_pack_stems,
        )
        outputs["pack_cards"] = [_display_path(repo_root, p) for p in packs.get("cards", [])]
        outputs["pack_payload_cards"] = [_display_path(repo_root, p) for p in packs.get("payload_cards", [])]
        outputs["packs"] = [_display_path(repo_root, p) for p in packs.get("zips", [])]
        outputs["pack_intermediates"] = [_display_path(repo_root, p) for p in packs.get("jsons", [])]
        if packs.get("manifest"):
            outputs["pack_manifest"] = _display_path(repo_root, packs["manifest"])
        outputs["pack_details"] = list(packs.get("entries") or [])
    report_path = write_build_asset_report(
        repo_root,
        outputs,
        include_requirements=(args.mode != "app-finalize"),
    )
    outputs["build_asset_report"] = _display_path(repo_root, report_path)
    payload_report = write_universal_payload_report(repo_root, outputs)
    outputs["asset_payload_report"] = _display_path(repo_root, payload_report)
    # SVG-only production validation. Legacy production_psds.csv is an authored
    # source-tree artifact and must not be generated or required by Update Assets.
    if not args.skip_templates:
        validation_report = validate_canonical_svg_templates(repo_root)
        outputs["assistant_template_validation"] = _display_path(repo_root, validation_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
