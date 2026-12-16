#!/usr/bin/env python3
"""Validate/package the CinterForge Interactive Fiction Starter Pack product data.

This is product packaging, not runtime generation.  The bundle contains the four
curated Z-machine binaries plus the frozen graph/map/presentation artifacts emitted
by --update-data.  Ordinary setup installs this bundle; IFPlayer itself never runs
maintainer acquisition or canonical-world generation on a customer machine.
"""
from __future__ import annotations

import sys
from pathlib import Path


import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

SCHEMA = "cinterforge.if.starter-pack.v1"
ARCHIVE_STATE_SCHEMA = "cinterforge.if.starter-pack.archive-state.v1"
def _story_ids(root: Path) -> tuple[str, ...]:
    """Return the registered first-class IF stories present in this product.

    The download catalog may contain many additional source/runnable titles, but
    the story registry is the product contract for titles that have canonical
    World/Map/agent integration.  Adding a registered title therefore extends
    packaging without another hard-coded story list.
    """
    from cf.ifserver.data.story_registry import REGISTRY_PATH
    registry_path = REGISTRY_PATH
    if not registry_path.is_file():
        raise RuntimeError(f"Interactive Fiction story registry is missing: {registry_path}")
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    rows = payload.get("stories") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise RuntimeError(f"Interactive Fiction story registry has invalid stories list: {registry_path}")
    ids = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        story_id = str(row.get("story_id") or "").strip()
        if story_id:
            ids.append(story_id)
    return tuple(ids)
Z_SUFFIXES = {".z1", ".z2", ".z3", ".z4", ".z5", ".z6", ".z7", ".z8", ".zblorb", ".zlb"}


def _stage_verified_replays(root: Path) -> None:
    """Copy Project-owned verified replay proofs into a distributable bundle.

    Deterministic solution proofs belong to each Project at
    ``Projects/<story>/Validation/Solution``.  The bundle receives a copy of the
    verified replay as runtime input; no legacy top-level SolutionValidation
    tree is an authority.
    """
    from cf.ifserver.data.project_paths import story_root
    projects_root = story_root()
    if not projects_root.is_dir():
        return
    destination_root = root / "SolutionValidation"
    for project in sorted(projects_root.glob("STORY-*"), key=lambda path: path.name.casefold()):
        from cf.ifserver.data.project_paths import project_validation_root
        source = project_validation_root(project) / "Solution" / "verified_replay.jsonl"
        if not source.is_file():
            continue
        destination = destination_root / project.name / "verified_replay.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)


def stage_shared_browser_runtime(root: Path) -> None:
    """Validate the organized Runtime closure already staged by update-data.

    Third-party browser runtimes are consolidated into Runtime/Libs by the normal
    IF client-library producer.  The Starter Pack must not recreate the retired
    Engine/Code/ThirdParty layout.
    """
    libs = root / "Runtime" / "Libs"
    if not libs.is_dir() or not any(libs.rglob("*.js")):
        raise RuntimeError(f"Organized IFPlayer Runtime/Libs is incomplete: {libs}; run maintainer --update-data")
    print(f"[if-product-bundle] Organized browser runtime ready: {libs}")

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(root: Path) -> dict:
    """Validate the generic organized IFPlayer Starter Pack template."""
    required = [root / "ifplayer.html", root / "ifeditor.html"] + [
        root / name for name in ("Runtime", "Style", "Media", "Authoring")
    ]
    required += [
        root / "Runtime" / "Engine" / "settings" / "ifplayer_settings.json",
        root / "Runtime" / "Engine" / "settings" / "viewer.json",
    ]
    missing=[p.relative_to(root).as_posix() for p in required if not p.exists()]
    if missing: raise RuntimeError("Interactive Fiction Starter Pack is incomplete:\n  - " + "\n  - ".join(missing))
    if list(root.rglob("__pycache__")) or list(root.rglob("*.pyc")):
        raise RuntimeError("Interactive Fiction Starter Pack contains generated Python cache files")
    return {"schema": SCHEMA, "bundle_version": 3, "kind": "organized-ifplayer-template", "default_installed": True}

def _archive_input_state(root: Path, state_path: Path) -> dict:
    """Return a cached content digest for every file that enters the archive.

    Unchanged files reuse their prior SHA-256 when size and nanosecond mtime are
    unchanged.  This makes the normal no-op check metadata-only while a changed
    file is still content-hashed before deciding whether to rebuild the bundle.
    """
    previous = {}
    if state_path.is_file():
        try:
            old = json.loads(state_path.read_text(encoding="utf-8"))
            if old.get("schema") == ARCHIVE_STATE_SCHEMA:
                previous = old.get("files") or {}
        except (OSError, ValueError, TypeError):
            previous = {}
    files = {}
    digest = hashlib.sha256()
    for path in sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix().casefold()):
        rel = path.relative_to(root).as_posix()
        # The archive state is external, but keep transient/macOS metadata out
        # of the product identity just as the resource publisher does.
        parts = path.relative_to(root).parts
        if any(part in {"__pycache__", ".DS_Store"} or part.startswith("._") for part in parts):
            continue
        stat = path.stat()
        prior = previous.get(rel) if isinstance(previous, dict) else None
        if (isinstance(prior, dict) and prior.get("size") == stat.st_size
                and prior.get("mtime_ns") == stat.st_mtime_ns and prior.get("sha256")):
            file_hash = str(prior["sha256"])
        else:
            file_hash = _sha256(path)
        files[rel] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": file_hash}
        digest.update(rel.encode("utf-8")); digest.update(b"\0")
        digest.update(str(stat.st_size).encode("ascii")); digest.update(b"\0")
        digest.update(file_hash.encode("ascii")); digest.update(b"\n")
    return {"schema": ARCHIVE_STATE_SCHEMA, "digest": digest.hexdigest(), "files": files}


def archive_if_changed(root: Path, archive: Path) -> bool:
    """Create *archive* only when its product inputs differ. Return True if rebuilt."""
    state_path = archive.with_name(archive.name + ".state.json")
    current = _archive_input_state(root, state_path)
    old_digest = ""
    if state_path.is_file():
        try:
            old_digest = str(json.loads(state_path.read_text(encoding="utf-8")).get("digest") or "")
        except (OSError, ValueError, TypeError):
            pass
    if archive.is_file() and old_digest == current["digest"]:
        # Refresh the metadata/hash cache even on a no-op (normally identical).
        state_path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[if-product-bundle] Archive unchanged; reused: {archive}")
        return False
    archive.parent.mkdir(parents=True, exist_ok=True)
    temp = archive.with_suffix(archive.suffix + ".tmp")
    temp.unlink(missing_ok=True)
    with tarfile.open(temp, "w:gz") as tf:
        tf.add(root, arcname=root.name)
    temp.replace(archive)
    state_path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[if-product-bundle] Archive rebuilt: {archive}")
    return True

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--archive-if-changed", action="store_true")
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--stage-shared-runtime", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="Validate the staged product without mutating it")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage_shared_runtime:
        stage_shared_browser_runtime(root)
    payload = validate(root)
    if args.validate_only:
        print(f"[if-product-bundle] Starter Pack validation passed: {root}")
        return 0
    manifest = root / "product_manifest.json"
    if args.write_manifest or args.archive:
        manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.archive:
        archive = args.archive.resolve()
        if args.archive_if_changed:
            archive_if_changed(root, archive)
        else:
            archive.parent.mkdir(parents=True, exist_ok=True)
            temp = archive.with_suffix(archive.suffix + ".tmp")
            temp.unlink(missing_ok=True)
            with tarfile.open(temp, "w:gz") as tf:
                tf.add(root, arcname=root.name)
            temp.replace(archive)
            print(f"[if-product-bundle] Archive: {archive}")
    print(f"[if-product-bundle] Starter Pack ready: {root}")
    print("[if-product-bundle] Contents: organized IFPlayer template")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
