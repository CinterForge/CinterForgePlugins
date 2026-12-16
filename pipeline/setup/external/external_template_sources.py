#!/usr/bin/env python3
"""Resolve and stage externally-authored Assistant PSD sources.

Assistant ``Templates.json`` files may declare a template source whose authored
location is outside the repository.  Setup mirrors those declared files into
``Builds/Templates/Input/AssistantTemplates`` before dirty evaluation.  Every
later generator continues to consume the same build-mirror contract regardless
of where the authored PSDs live.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Import the shared filesystem authority when this file is run directly.
_SERVER_ROOT = Path(__file__).resolve().parents[3]
if str(_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVER_ROOT))
from cf.io.CinterFileIO import cinterforgeBuildsRootPath

# Allow this script to be executed directly while importing shared build_cinterforge modules.
_BUILD_CINTERFORGE_ROOT = Path(__file__).resolve().parent.parent
if str(_BUILD_CINTERFORGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BUILD_CINTERFORGE_ROOT))

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unicodedata

from common.unicode_paths import assistant_project_entries, resolve_existing_path


def _external_builds_root(repo_root: Path) -> Path:
    """Resolve the external build workspace through CinterFileIO."""
    repo_root = repo_root.resolve()
    if repo_root.name == "Cinter":
        repo_root = repo_root / "CinterForge"
    return cinterforgeBuildsRootPath(repo_root)


def _resolve_build_mirror(repo_root: Path, declared: str) -> Path:
    """Resolve declared Builds/... mirrors without creating in-repo Builds."""
    relative = Path(declared.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError(f"Invalid build mirror path: {declared!r}")
    parts = relative.parts
    if parts[:2] == ("CinterForge", "Builds"):
        parts = parts[2:]
    elif parts[:1] == ("Builds",):
        parts = parts[1:]
    else:
        raise RuntimeError(f"Build mirror must be under Builds: {declared!r}")
    if not parts:
        raise RuntimeError(f"Build mirror cannot be the Builds root: {declared!r}")
    return _external_builds_root(repo_root).joinpath(*parts)


def _log(message: str) -> None:
    print(f"[external_template_sources] {message}", flush=True)


def _nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value)


def _assistant_projects(repo_root: Path) -> list[Path]:
    projects: list[Path] = []
    for entry in assistant_project_entries(repo_root):
        if not bool(entry["available"]):
            _log(
                "Skipping unavailable optional Assistant project "
                f"requested={entry['requested']} resolved={entry['path']}"
            )
            continue
        projects.append(Path(entry["path"]))
    return projects


def _google_drive_tail(logical_root: str) -> Path:
    normalized = logical_root.replace("\\", "/").strip("/")
    marker = "My Drive/"
    if normalized == "My Drive":
        return Path()
    if normalized.startswith(marker):
        return Path(*normalized[len(marker):].split("/"))
    embedded = "/My Drive/"
    if embedded in "/" + normalized:
        return Path(*normalized.split(embedded, 1)[1].split("/"))
    raise RuntimeError(
        "Google Drive template logical_root must identify a path under 'My Drive': "
        f"{logical_root!r}"
    )


def _google_drive_roots() -> list[Path]:
    home = Path.home()
    roots: list[Path] = []

    configured = os.environ.get("CINTERFORGE_GOOGLE_DRIVE_ROOT", "").strip()
    if configured:
        configured_root = Path(os.path.expandvars(os.path.expanduser(configured)))
        if configured_root.name.casefold() == "my drive":
            roots.append(configured_root)
        else:
            roots.extend([configured_root / "My Drive", configured_root])

    cloud_storage = home / "Library" / "CloudStorage"
    if cloud_storage.is_dir():
        for account_root in sorted(cloud_storage.glob("GoogleDrive-*")):
            roots.extend([account_root / "My Drive", account_root])

    # Google Drive Desktop and third-party mount helpers may expose Drive as a
    # mounted volume instead of under ~/Library/CloudStorage.  Discover those
    # mounts generically; do not assume an account name or Lagomorph-specific
    # folder.
    volumes_root = Path("/Volumes")
    if volumes_root.is_dir():
        try:
            for volume in sorted(volumes_root.iterdir(), key=lambda value: value.name.casefold()):
                if not volume.is_dir():
                    continue
                name = volume.name.casefold()
                has_my_drive = (volume / "My Drive").is_dir()
                if "google" in name or "drive" in name or has_my_drive:
                    roots.extend([volume / "My Drive", volume])
        except OSError as exc:
            _log(f"WARNING: unable to enumerate mounted volumes under {volumes_root}: {exc}")

    roots.extend([
        home / "My Drive",
        home / "Google Drive" / "My Drive",
        home / "GoogleDrive" / "My Drive",
    ])

    if os.name == "nt":
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            drive = Path(f"{letter}:/")
            roots.extend([drive / "My Drive", drive])

    result: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = os.path.normcase(str(root))
        if key not in seen:
            seen.add(key)
            result.append(root)
    return result


def _resolve_google_drive_root(logical_root: str) -> tuple[Path, list[Path]]:
    tail = _google_drive_tail(logical_root)
    candidates = [root / tail for root in _google_drive_roots()]
    for candidate in candidates:
        resolved = resolve_existing_path(candidate)
        if resolved.is_dir():
            return resolved, candidates
    return (candidates[0] if candidates else Path(logical_root)), candidates


def _discover_google_drive_root_by_declared_psds(declared: list[Path]) -> tuple[Path | None, list[Path]]:
    """Find the unique mounted Drive directory containing the declared PSD tree.

    The logical Google Drive folder may be moved or renamed by the content owner.
    We therefore use the declared relative PSD paths as the authoritative shape.
    A unique complete match is accepted; multiple complete matches fail loudly.
    """
    if not declared:
        return None, []

    anchor = min(declared, key=lambda value: (len(value.parts), value.as_posix().casefold()))
    matches: list[Path] = []
    checked_roots: list[Path] = []
    seen_roots: set[str] = set()
    seen_matches: set[str] = set()

    for drive_root in _google_drive_roots():
        resolved_drive_root = resolve_existing_path(drive_root)
        if not resolved_drive_root.is_dir():
            continue
        key = os.path.normcase(str(resolved_drive_root.resolve()))
        if key in seen_roots:
            continue
        seen_roots.add(key)
        checked_roots.append(resolved_drive_root)

        try:
            anchor_candidates = resolved_drive_root.rglob(anchor.name)
            for anchor_file in anchor_candidates:
                if not anchor_file.is_file():
                    continue
                candidate_root = anchor_file
                for _ in anchor.parts:
                    candidate_root = candidate_root.parent
                if not candidate_root.is_dir():
                    continue
                if any(not resolve_existing_path(candidate_root / relative).is_file() for relative in declared):
                    continue
                match_key = os.path.normcase(str(candidate_root.resolve()))
                if match_key not in seen_matches:
                    seen_matches.add(match_key)
                    matches.append(candidate_root)
        except OSError as exc:
            _log(f"WARNING: unable to scan Google Drive root={resolved_drive_root}: {exc}")

    if len(matches) > 1:
        details = "\n  - ".join(str(path) for path in sorted(matches, key=lambda value: str(value).casefold()))
        raise RuntimeError(
            "Multiple Google Drive directories contain the complete declared template set; "
            f"set CINTERFORGE_GOOGLE_DRIVE_ROOT or correct logical_root:\n  - {details}"
        )
    return (matches[0] if matches else None), checked_roots


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    if not root.is_dir():
        return ""
    for path in sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix().casefold()):
        rel = _nfc(path.relative_to(root).as_posix())
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _replace_directory_transactionally(source_dir: Path, destination_dir: Path) -> None:
    destination_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = destination_dir.with_name(destination_dir.name + ".installing")
    backup_dir = destination_dir.with_name(destination_dir.name + ".old")
    shutil.rmtree(staging_dir, ignore_errors=True)
    shutil.rmtree(backup_dir, ignore_errors=True)

    try:
        shutil.copytree(source_dir, staging_dir)
        if destination_dir.exists():
            destination_dir.replace(backup_dir)
        try:
            staging_dir.replace(destination_dir)
        except Exception:
            shutil.rmtree(destination_dir, ignore_errors=True)
            if backup_dir.exists():
                backup_dir.replace(destination_dir)
            raise
        shutil.rmtree(backup_dir, ignore_errors=True)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _declared_psds(template_manifest: dict[str, object]) -> list[Path]:
    templates = template_manifest.get("templates")
    if not isinstance(templates, list):
        raise RuntimeError("Templates.json has no templates list")
    declared: list[Path] = []
    for template in templates:
        if not isinstance(template, dict):
            continue
        source_root = Path(str(template.get("source_root") or "").strip())
        source_files = template.get("source_files")
        if not isinstance(source_files, list):
            continue
        for source_file in source_files:
            name = str(source_file or "").strip()
            if name:
                declared.append(source_root / name)
    return declared


def _stage_google_drive_source(repo_root: Path, project: Path, manifest: dict[str, object]) -> tuple[bool, dict[str, object]]:
    assistant_id = str(manifest.get("assistant_id") or "").strip()
    source = manifest.get("template_source")
    if not isinstance(source, dict):
        raise RuntimeError(f"Assistant template source is missing: {project / 'Templates.json'}")

    logical_root = str(source.get("logical_root") or "").strip()
    build_mirror_text = str(source.get("build_mirror") or "").strip()
    if not logical_root or not build_mirror_text:
        raise RuntimeError(
            f"Google Drive template source requires logical_root and build_mirror: {project / 'Templates.json'}"
        )

    declared = _declared_psds(manifest)
    if not declared:
        raise RuntimeError(f"Assistant {assistant_id!r} declares no source PSDs: {project / 'Templates.json'}")

    authored_root, candidates = _resolve_google_drive_root(logical_root)
    _log(
        f"Resolving external templates assistant={assistant_id} kind=google_drive "
        f"logical_root={logical_root!r} roots={len(_google_drive_roots())}"
    )
    if not authored_root.is_dir():
        discovered_root, scanned_roots = _discover_google_drive_root_by_declared_psds(declared)
        candidates.extend(scanned_roots)
        if discovered_root is not None:
            authored_root = discovered_root
            _log(
                f"Resolved moved Google Drive template source assistant={assistant_id} "
                f"declared={logical_root!r} discovered={authored_root}"
            )

    mirror_requested = _resolve_build_mirror(repo_root, build_mirror_text)
    mirror = resolve_existing_path(mirror_requested)

    if not authored_root.is_dir():
        mirror_missing = [
            relative.as_posix()
            for relative in declared
            if not resolve_existing_path(mirror / relative).is_file()
        ]
        candidate_text = "; ".join(str(path) for path in candidates)
        if mirror_missing:
            _log(
                f"WARNING: optional external templates unavailable assistant={assistant_id} "
                f"mirror_complete=false missing={len(mirror_missing)} checked={candidate_text}"
            )
            return False, {
                "assistant_id": assistant_id,
                "kind": "google_drive",
                "source_available": False,
                "mirror_available": False,
                "available": False,
                "logical_root": logical_root,
                "build_mirror": build_mirror_text,
                "missing_psds": mirror_missing,
                "checked": [str(path) for path in candidates],
            }
        _log(
            f"Optional external source not mounted; using existing mirror assistant={assistant_id} mirror={mirror}"
        )
        return False, {
            "assistant_id": assistant_id,
            "kind": "google_drive",
            "source_available": False,
            "mirror_available": True,
            "available": True,
            "logical_root": logical_root,
            "build_mirror": build_mirror_text,
            "missing_psds": [],
            "checked": [str(path) for path in candidates],
        }

    with tempfile.TemporaryDirectory(prefix=f"cinterforge_{assistant_id}_templates_") as td:
        staged_root = Path(td) / mirror_requested.name
        missing: list[str] = []
        for relative in declared:
            source_file = resolve_existing_path(authored_root / relative)
            if not source_file.is_file():
                missing.append(relative.as_posix())
                continue
            destination = staged_root / Path(*(_nfc(part) for part in relative.parts))
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_file, destination)

        if missing:
            details = "\n  - ".join(missing)
            raise RuntimeError(
                f"Google Drive template source is incomplete for Assistant {assistant_id!r}: {authored_root}\n"
                f"Missing declared PSDs:\n  - {details}"
            )

        source_digest = _tree_digest(staged_root)
        mirror_digest = _tree_digest(mirror)
        if source_digest == mirror_digest and mirror.is_dir():
            _log(f"External templates already current assistant={assistant_id} source={authored_root} mirror={mirror}")
            return False, {
                "assistant_id": assistant_id, "kind": "google_drive", "source_available": True,
                "mirror_available": True, "available": True, "logical_root": logical_root,
                "build_mirror": build_mirror_text, "missing_psds": [], "checked": [str(path) for path in candidates],
            }
        _replace_directory_transactionally(staged_root, mirror_requested)

    _log(
        f"Staged external templates assistant={assistant_id} files={len(declared)} "
        f"source={authored_root} mirror={mirror_requested}"
    )
    return True, {
        "assistant_id": assistant_id, "kind": "google_drive", "source_available": True,
        "mirror_available": True, "available": True, "logical_root": logical_root,
        "build_mirror": build_mirror_text, "missing_psds": [], "checked": [str(path) for path in candidates],
    }


def sync_external_template_sources(repo_root: Path) -> int:
    """Stage every externally-authored Assistant template source.

    Returns the number of Assistant mirrors whose content changed.
    """
    changed = 0
    external_count = 0
    statuses: list[dict[str, object]] = []
    for project in _assistant_projects(repo_root):
        manifest_path = project / "Templates.json"
        if not manifest_path.is_file():
            # This helper exists only to stage *externally-authored template*
            # sources. Some catalogued Assistant roots (notably Cinter's local
            # template owner) are validated/staged elsewhere and intentionally
            # do not carry a Templates.json external-source declaration. Such a
            # project has nothing for this helper to synchronize, so skip it
            # rather than turning an unrelated local Assistant shape into a
            # publish blocker. Projects that do declare Templates.json remain
            # strict below.
            _log(f"Assistant has no external template manifest; skipping sync project={project}")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source = manifest.get("template_source")
        kind = str(source.get("kind") if isinstance(source, dict) else "").strip().casefold()
        assistant_id = str(manifest.get("assistant_id") or project.name).strip()
        _log(f"Assistant template source assistant={assistant_id} kind={kind or 'unspecified'} project={project}")
        if kind in {"", "builds", "build_mirror", "assistant_local"}:
            continue
        if kind != "google_drive":
            raise RuntimeError(f"Unsupported external template source kind {kind!r}: {manifest_path}")
        external_count += 1
        source_changed, status = _stage_google_drive_source(repo_root, project, manifest)
        statuses.append(status)
        if source_changed:
            changed += 1

    status_path = _external_builds_root(repo_root) / "Intermediates" / "Plugins" / "ExternalSources" / "external_template_sources_status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(
        json.dumps({"schema": 1, "sources": statuses}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if external_count:
        unavailable = sum(1 for status in statuses if not bool(status.get("available")))
        _log(
            f"External template sync complete assistants={external_count} changed={changed} unavailable={unavailable}"
        )
    return changed


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Stage externally-authored Assistant template sources."
    )
    parser.add_argument("--repo-root", required=True)
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    _log(f"External template sync begin repo_root={repo_root}")
    changed = sync_external_template_sources(repo_root)
    _log(f"External template sync finished changed={changed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
