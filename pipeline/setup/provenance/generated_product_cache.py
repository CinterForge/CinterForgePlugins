#!/usr/bin/env python3
"""Deterministic generated-product cache backed by Cloudflare R2.

Only source/configuration is expected in Git. Generated products are stored under
Builds/Intermediates/Cache and may be restored/published by exact fingerprint.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow this script to be executed directly while importing shared build_cinterforge modules.
_BUILD_CINTERFORGE_ROOT = Path(__file__).resolve().parent.parent
if str(_BUILD_CINTERFORGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BUILD_CINTERFORGE_ROOT))

# The server root is required for the shared cinter.io filesystem authority.
_SERVER_ROOT = Path(__file__).resolve().parents[3]
if str(_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVER_ROOT))

from cf.io.CinterFileIO import cinterforgeBuildsRootPath

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

SCHEMA = "cinterforge.generated_product_cache.v1"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _entries(root: Path) -> list[Path]:
    return [p for p in sorted(root.rglob("*"), key=lambda x: x.relative_to(root).as_posix()) if p.is_file()]


def _manifest(product: str, fingerprint: str, source_dir: Path) -> dict:
    files = []
    for path in _entries(source_dir):
        rel = path.relative_to(source_dir).as_posix()
        files.append({"path": rel, "size": path.stat().st_size, "sha256": _sha256(path)})
    return {"schema": SCHEMA, "product": product, "fingerprint": fingerprint, "files": files}


def create_archive(*, product: str, fingerprint: str, source_dir: Path, archive: Path) -> dict:
    if not source_dir.is_dir():
        raise RuntimeError(f"generated product source missing: {source_dir}")
    manifest = _manifest(product, fingerprint, source_dir)
    archive.parent.mkdir(parents=True, exist_ok=True)
    tmp = archive.with_suffix(archive.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        info = zipfile.ZipInfo("cache_manifest.json", date_time=(2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(info, json.dumps(manifest, sort_keys=True, separators=(",", ":")))
        for path in _entries(source_dir):
            rel = path.relative_to(source_dir).as_posix()
            info = zipfile.ZipInfo("payload/" + rel, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, path.read_bytes())
    tmp.replace(archive)
    return manifest


def restore_archive(*, product: str, fingerprint: str, archive: Path, target_dir: Path) -> dict:
    if not archive.is_file():
        raise RuntimeError(f"generated product cache archive missing: {archive}")
    with zipfile.ZipFile(archive, "r") as zf:
        manifest = json.loads(zf.read("cache_manifest.json"))
        if manifest.get("schema") != SCHEMA or manifest.get("product") != product or manifest.get("fingerprint") != fingerprint:
            raise RuntimeError(f"generated product cache identity mismatch: {archive}")
        staging = target_dir.parent / f".{target_dir.name}.cache-restore"
        if staging.exists(): shutil.rmtree(staging)
        staging.mkdir(parents=True)
        for entry in manifest.get("files", []):
            rel = str(entry.get("path") or "")
            if not rel or rel.startswith("/") or ".." in Path(rel).parts:
                raise RuntimeError(f"unsafe cached path: {rel!r}")
            data = zf.read("payload/" + rel)
            if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
                raise RuntimeError(f"cached file hash mismatch: {rel}")
            out = staging / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
        if target_dir.exists(): shutil.rmtree(target_dir)
        staging.replace(target_dir)
    return manifest


def _sync_script(repo_root: Path) -> Path:
    return Path(__file__).resolve().parent.parent / "publishing/cloudflare_r2_sync.py"


def _remote_prefix(product: str, fingerprint: str) -> str:
    base = os.environ.get("CINTERFORGE_GENERATED_CACHE_PREFIX", "generated-products").strip("/")
    return f"{base}/{product}/{fingerprint}"


def _run_sync(*, repo_root: Path, mode: str, local: Path, product: str, fingerprint: str, allow_upload: bool = False) -> bool:
    provider = os.environ.get("CINTERFORGE_GENERATED_CACHE_PROVIDER", "cloudflare_r2_registry")
    config = Path(os.environ.get("CINTERFORGE_CONFIG", str(Path.home() / "cfdev" / "config.json"))).expanduser()
    command = [sys.executable, str(_sync_script(repo_root)), mode, "--config", str(config), "--provider", provider,
               "--local", str(local), "--prefix", _remote_prefix(product, fingerprint), "--extension", ".zip", "--no-delete"]
    if allow_upload:
        command.append("--allow-upload")
    completed = subprocess.run(command, cwd=repo_root)
    return completed.returncode == 0


def cache_archive_path(repo_root: Path, product: str, fingerprint: str) -> Path:
    return cinterforgeBuildsRootPath(repo_root) / "Intermediates" / "Cache" / "Generated" / product / fingerprint / "artifact.zip"


def try_restore(*, repo_root: Path, product: str, fingerprint: str, target_dir: Path, local_only: bool = False) -> dict | None:
    archive = cache_archive_path(repo_root, product, fingerprint)
    if not archive.is_file() and not local_only and os.environ.get("CINTERFORGE_DISABLE_GENERATED_CACHE_DOWNLOAD") != "1":
        archive.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cf-cache-download-") as td:
            remote = Path(td)
            if _run_sync(repo_root=repo_root, mode="download-sync", local=remote, product=product, fingerprint=fingerprint):
                fetched = remote / "artifact.zip"
                if fetched.is_file(): shutil.copy2(fetched, archive)
    if not archive.is_file(): return None
    manifest = restore_archive(product=product, fingerprint=fingerprint, archive=archive, target_dir=target_dir)
    return {"restored": True, "archive": str(archive), "files": len(manifest.get("files", []))}


def store_and_maybe_publish(*, repo_root: Path, product: str, fingerprint: str, source_dir: Path, publish: bool) -> dict:
    archive = cache_archive_path(repo_root, product, fingerprint)
    manifest = create_archive(product=product, fingerprint=fingerprint, source_dir=source_dir, archive=archive)
    published = False
    if publish and os.environ.get("CINTERFORGE_DISABLE_GENERATED_CACHE_UPLOAD") != "1":
        with tempfile.TemporaryDirectory(prefix="cf-cache-upload-") as td:
            stage = Path(td)
            shutil.copy2(archive, stage / "artifact.zip")
            published = _run_sync(repo_root=repo_root, mode="upload-sync", local=stage, product=product, fingerprint=fingerprint, allow_upload=True)
    return {"archive": str(archive), "files": len(manifest.get("files", [])), "published": published}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("restore", "store"))
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--product", required=True)
    parser.add_argument("--fingerprint", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "restore":
        result = try_restore(repo_root=args.repo_root.resolve(), product=args.product, fingerprint=args.fingerprint, target_dir=args.directory.resolve())
        print(json.dumps(result or {"restored": False}, indent=2)); return 0 if result else 2
    result = store_and_maybe_publish(repo_root=args.repo_root.resolve(), product=args.product, fingerprint=args.fingerprint, source_dir=args.directory.resolve(), publish=args.publish)
    print(json.dumps(result, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
