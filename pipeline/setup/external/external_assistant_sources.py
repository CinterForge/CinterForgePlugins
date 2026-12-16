#!/usr/bin/env python3
"""Mirror externally-authored Assistant projects into the repository build workspace."""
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
import argparse, hashlib, json, os, shutil, tempfile, unicodedata
from pathlib import Path
from common.unicode_paths import resolve_existing_path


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


def _log(msg: str) -> None:
    print(f"[external_assistant_sources] {msg}", flush=True)


def _nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value)


def _drive_tail(logical_root: str) -> Path:
    normalized = logical_root.replace("\\", "/").strip("/")
    if normalized == "My Drive":
        return Path()
    marker = "My Drive/"
    if normalized.startswith(marker):
        return Path(*normalized[len(marker):].split("/"))
    embedded = "/My Drive/"
    if embedded in "/" + normalized:
        return Path(*normalized.split(embedded, 1)[1].split("/"))
    raise RuntimeError(f"Google Drive logical_root must be under 'My Drive': {logical_root!r}")


def _drive_roots() -> list[Path]:
    home = Path.home()
    roots: list[Path] = []
    configured = os.environ.get("CINTERFORGE_GOOGLE_DRIVE_ROOT", "").strip()
    if configured:
        root = Path(os.path.expandvars(os.path.expanduser(configured)))
        roots.extend([root, root / "My Drive"] if root.name.casefold() != "my drive" else [root])
    cloud = home / "Library" / "CloudStorage"
    if cloud.is_dir():
        for account in sorted(cloud.glob("GoogleDrive-*")):
            roots.extend([account / "My Drive", account])
    volumes = Path("/Volumes")
    if volumes.is_dir():
        try:
            for volume in sorted(volumes.iterdir(), key=lambda p: p.name.casefold()):
                if volume.is_dir() and ("google" in volume.name.casefold() or "drive" in volume.name.casefold() or (volume / "My Drive").is_dir()):
                    roots.extend([volume / "My Drive", volume])
        except OSError as exc:
            _log(f"WARNING: unable to enumerate {volumes}: {exc}")
    roots.extend([home / "My Drive", home / "Google Drive" / "My Drive", home / "GoogleDrive" / "My Drive"])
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


def _valid_project(path: Path, assistant_id: str) -> bool:
    required = ["Assistant.json", "AssistantManifest.json", "Templates.json"]
    if any(not resolve_existing_path(path / name).is_file() for name in required):
        return False
    try:
        data = json.loads(resolve_existing_path(path / "Assistant.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    return str(data.get("assistant_id") or "").strip().casefold() == assistant_id.casefold()


def _resolve_source(logical_root: str, assistant_id: str) -> tuple[Path | None, list[Path]]:
    tail = _drive_tail(logical_root)
    checked: list[Path] = []
    for root in _drive_roots():
        candidate = resolve_existing_path(root / tail)
        checked.append(candidate)
        if candidate.is_dir() and _valid_project(candidate, assistant_id):
            return candidate, checked
    matches: list[Path] = []
    seen: set[str] = set()
    for root in _drive_roots():
        resolved = resolve_existing_path(root)
        if not resolved.is_dir():
            continue
        try:
            for assistant_json in resolved.rglob("Assistant.json"):
                candidate = assistant_json.parent
                if not _valid_project(candidate, assistant_id):
                    continue
                key = os.path.normcase(str(candidate.resolve()))
                if key not in seen:
                    seen.add(key)
                    matches.append(candidate)
        except OSError as exc:
            _log(f"WARNING: unable to scan root={resolved}: {exc}")
    if len(matches) > 1:
        details = "\n  - ".join(str(p) for p in sorted(matches, key=lambda p: str(p).casefold()))
        raise RuntimeError(f"Multiple Google Drive Assistant projects match {assistant_id!r}:\n  - {details}")
    return (matches[0] if matches else None), checked


def _digest(root: Path) -> str:
    h = hashlib.sha256()
    if not root.is_dir():
        return ""
    for path in sorted((p for p in root.rglob("*") if p.is_file() and p.name != ".DS_Store"), key=lambda p: p.relative_to(root).as_posix().casefold()):
        rel = _nfc(path.relative_to(root).as_posix())
        h.update(rel.encode("utf-8")); h.update(b"\0")
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()


def _copy_project(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    installing = destination.with_name(destination.name + ".installing")
    old = destination.with_name(destination.name + ".old")
    shutil.rmtree(installing, ignore_errors=True); shutil.rmtree(old, ignore_errors=True)
    def ignore(_dir: str, names: list[str]) -> set[str]:
        return {name for name in names if name in {".DS_Store", "__pycache__"}}
    shutil.copytree(source, installing, ignore=ignore)
    if destination.exists(): destination.replace(old)
    try:
        installing.replace(destination)
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        if old.exists(): old.replace(destination)
        raise
    shutil.rmtree(old, ignore_errors=True)



def _validate_authored_rag(rag_root: Path, assistant_id: str) -> tuple[int, int]:
    required = (rag_root / "manifest.json", rag_root / "records.jsonl", rag_root / "sources.json")
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(
            f"Externally-authored RAG is incomplete assistant={assistant_id} "
            f"root={rag_root} missing={','.join(missing)}"
        )
    records = rag_root / "records.jsonl"
    record_count = sum(1 for line in records.read_text(encoding="utf-8").splitlines() if line.strip())
    if record_count <= 0:
        raise RuntimeError(f"Externally-authored RAG has no records assistant={assistant_id} root={rag_root}")
    byte_count = sum(path.stat().st_size for path in rag_root.rglob("*") if path.is_file())
    return record_count, byte_count


def _stage_authored_rag(repo_root: Path, assistant_root: Path, assistant_id: str) -> dict[str, object] | None:
    source = resolve_existing_path(assistant_root / "Data" / "RAG")
    if not source.is_dir():
        return None
    record_count, byte_count = _validate_authored_rag(source, assistant_id)
    destination = _external_builds_root(repo_root) / "RAG" / assistant_id
    if destination.is_dir() and _digest(source) == _digest(destination):
        _log(
            f"Assistant RAG already current assistant={assistant_id} records={record_count} "
            f"bytes={byte_count} source={source} destination={destination}"
        )
        changed = False
    else:
        _copy_project(source, destination)
        _log(
            f"Staged Assistant RAG assistant={assistant_id} records={record_count} "
            f"bytes={byte_count} source={source} destination={destination}"
        )
        changed = True
    return {
        "source": str(source),
        "destination": str(destination),
        "record_count": record_count,
        "byte_count": byte_count,
        "changed": changed,
    }

def sync_external_assistant_sources(repo_root: Path) -> int:
    config_path = repo_root / "CinterForgePlugins" / "Assistants" / "ExternalAssistantProjects.json"
    if not config_path.is_file():
        _log(f"No external Assistant project catalog: {config_path}")
        return 0
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    projects = payload.get("projects") if isinstance(payload, dict) else None
    if not isinstance(projects, list):
        raise RuntimeError(f"External Assistant project catalog has no projects list: {config_path}")
    changed = 0; statuses: list[dict[str, object]] = []
    for entry in projects:
        if not isinstance(entry, dict):
            raise RuntimeError(f"Invalid external Assistant project entry: {entry!r}")
        assistant_id = str(entry.get("assistant_id") or "").strip()
        kind = str(entry.get("kind") or "").strip().casefold()
        logical_root = str(entry.get("logical_root") or "").strip()
        mirror_text = str(entry.get("build_mirror") or "").strip()
        optional = bool(entry.get("optional", False))
        if not assistant_id or not logical_root or not mirror_text:
            raise RuntimeError(f"External Assistant entry is incomplete: {entry!r}")
        if kind != "google_drive":
            raise RuntimeError(f"Unsupported external Assistant source kind {kind!r} for {assistant_id}")
        _log(f"Resolving Assistant project assistant={assistant_id} kind={kind} logical_root={logical_root!r}")
        source, checked = _resolve_source(logical_root, assistant_id)
        mirror = _resolve_build_mirror(repo_root, mirror_text)
        if source is None:
            mirror_valid = mirror.is_dir() and _valid_project(mirror, assistant_id)
            if optional:
                rag_status = _stage_authored_rag(repo_root, mirror, assistant_id) if mirror_valid else None
                if rag_status and bool(rag_status.get("changed")):
                    changed += 1
                _log(
                    f"WARNING: optional Assistant source unavailable assistant={assistant_id} "
                    f"mirror_available={str(mirror_valid).lower()} rag_available={str(bool(rag_status)).lower()}"
                )
                statuses.append({
                    "assistant_id": assistant_id,
                    "available": mirror_valid,
                    "source_available": False,
                    "mirror_available": mirror_valid,
                    "checked": [str(p) for p in checked],
                    "rag": rag_status,
                })
                continue
            raise RuntimeError(f"External Assistant source is unavailable for {assistant_id}: checked={'; '.join(str(p) for p in checked)}")
        if not _valid_project(source, assistant_id):
            raise RuntimeError(f"Mounted external Assistant project is incomplete: {source}")
        project_changed = False
        if mirror.is_dir() and _digest(source) == _digest(mirror):
            _log(f"Assistant project already current assistant={assistant_id} source={source} mirror={mirror}")
        else:
            _copy_project(source, mirror)
            changed += 1
            project_changed = True
            _log(f"Staged Assistant project assistant={assistant_id} source={source} mirror={mirror}")
        rag_status = _stage_authored_rag(repo_root, mirror, assistant_id)
        if rag_status and bool(rag_status.get("changed")):
            changed += 1
        statuses.append({
            "assistant_id": assistant_id,
            "available": True,
            "source_available": True,
            "mirror_available": True,
            "source": str(source),
            "mirror": str(mirror),
            "project_changed": project_changed,
            "rag": rag_status,
        })
    status_path = _external_builds_root(repo_root) / "Intermediates" / "Plugins" / "ExternalSources" / "external_assistant_sources_status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps({"schema": 1, "sources": statuses}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _log(f"External Assistant sync complete assistants={len(projects)} changed={changed}")
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage externally-authored Assistant projects.")
    parser.add_argument("--repo-root", required=True)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    _log(f"External Assistant sync begin repo_root={repo_root}")
    sync_external_assistant_sources(repo_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
