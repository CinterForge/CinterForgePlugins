#!/usr/bin/env python3
"""Populate canonical Cloudflare R2 from the local expanded asset tree.

Scans ``Builds/InteractiveFiction/Assets`` recursively.  Each local file maps to
exactly the same relative path below the configured Cloudflare asset prefix.
Existing objects are left untouched. Missing objects are uploaded. The scrape is
intentionally existence-only: it is a population pass, not an overwrite/sync pass.

This is a maintainer migration/scrape tool.  It does not unpack, delete, or
modify the historical distribution ZIPs; retire those only after every
maintainer has run this successfully and the expanded namespace is verified.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow this script to be executed directly while importing shared build_cinterforge modules.
_BUILD_CINTERFORGE_ROOT = Path(__file__).resolve().parent.parent
if str(_BUILD_CINTERFORGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BUILD_CINTERFORGE_ROOT))

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import zipfile

# The source checkout and generated Builds tree have separate owners.
_CINTERFORGE_SOURCE_ROOT = Path(__file__).resolve().parents[4]
_SERVER_ROOT = _CINTERFORGE_SOURCE_ROOT / "CinterForgeServer"
if str(_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVER_ROOT))
from cf.io.CinterFileIO import cinterforgeBuildsRootPath

from publishing import cloudflare_r2_sync as r2
def _log(message: str) -> None:
    print(f"[scrap_local_assets] {message}", flush=True)


def _directory_files(root: Path) -> dict[str, Path]:
    """Return every regular file below root, including files behind directory symlinks.

    Asset-node trees may be linked into the expanded Assets namespace. pathlib.rglob
    does not recurse through directory symlinks on all supported Python versions, so
    the migration scraper performs a literal directory walk with followlinks=True.
    """
    root = root.expanduser().resolve()
    out: dict[str, Path] = {}
    seen_dirs: set[tuple[int, int]] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        here = Path(dirpath)
        try:
            stat = here.stat()
            identity = (int(stat.st_dev), int(stat.st_ino))
        except OSError:
            dirnames[:] = []
            continue
        if identity in seen_dirs:
            dirnames[:] = []
            continue
        seen_dirs.add(identity)
        dirnames[:] = [d for d in dirnames if d not in {"__pycache__", ".git"}]
        for name in filenames:
            if name == ".DS_Store":
                continue
            path = here / name
            try:
                if not path.is_file():
                    continue
                rel = path.relative_to(root).as_posix()
            except (OSError, ValueError):
                continue
            out[rel] = path
    return out


def _exact_remote_state(cfg: dict, key: str) -> dict | None:
    """HEAD one exact canonical R2 key; return None only for a real 404."""
    import urllib.error
    try:
        status, headers, _body = r2._request(cfg, "HEAD", key=key)
    except RuntimeError as exc:
        if "HTTP 404" in str(exc):
            return None
        raise
    if status != 200:
        raise RuntimeError(f"Unexpected HEAD status for {key}: {status}")
    lowered = {str(k).lower(): str(v) for k, v in headers.items()}
    return {
        "size": int(lowered.get("content-length", "-1")),
        "etag": lowered.get("etag", "").strip('"'),
    }


def _remote_matches_local(path: Path, state: dict) -> tuple[bool, str]:
    size = path.stat().st_size
    remote_size = int(state.get("size", -1))
    if remote_size != size:
        return False, f"size local={size} remote={remote_size}"
    etag = str(state.get("etag") or "").strip('"').lower()
    # A normal S3/R2 ETag is the byte MD5.  Verify bytes when that exact digest is
    # available; multipart ETags cannot be compared to a whole-file MD5.
    if len(etag) == 32 and all(c in "0123456789abcdef" for c in etag):
        local_md5 = r2._md5_file(path).lower()
        if local_md5 != etag:
            return False, f"md5 local={local_md5} remote={etag}"
        return True, "size+md5"
    return True, "exact-key+size (multipart/non-MD5 ETag)"


def scrape(*, cfg: dict, local_root: Path, prefix: str, dry_run: bool = False) -> dict[str, int]:
    local_root = local_root.expanduser().resolve()
    if not local_root.is_dir():
        raise FileNotFoundError(f"Asset root does not exist: {local_root}")

    prefix = r2._trim_slashes(prefix or cfg.get("object_prefix") or "assets")
    local = _directory_files(local_root)
    _log(f"scan local={local_root} files={len(local)} remote={cfg['bucket']}/{prefix}")

    # List the canonical prefix once, then perform every exact-key comparison
    # locally.  Do not issue one HEAD request per local asset: on a real asset
    # tree that turns a 1,500-file migration into many minutes of serialized
    # network latency and makes the scraper appear hung.
    _log(f"list remote start canonical_prefix={cfg['bucket']}/{prefix}")
    remote = r2._list_remote(cfg, prefix)
    _log(f"list remote complete objects={len(remote)}")

    # The bucket listing is useful for the bulk inventory, but it is not the
    # authority for 3D model existence.  Verify every local 3D model against its
    # exact runtime key with bounded parallel HEAD requests.  This catches any
    # listing/key-space discrepancy without returning to the old serialized-HEAD
    # behavior that took many minutes on Kevin's tree.
    model_exts = {".glb", ".gltf", ".fbx", ".obj", ".usdz"}
    model_rels = [rel for rel, path in sorted(local.items()) if path.suffix.lower() in model_exts]
    exact_model_states: dict[str, dict | None] = {}
    if model_rels:
        workers = min(16, len(model_rels))
        _log(f"verify 3d exact keys start models={len(model_rels)} workers={workers}")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {}
            for rel in model_rels:
                key = f"{prefix}/{rel}" if prefix else rel
                futures[pool.submit(_exact_remote_state, cfg, key)] = rel
            completed = 0
            for future in as_completed(futures):
                rel = futures[future]
                exact_model_states[rel] = future.result()
                completed += 1
                if completed == len(model_rels) or completed % 100 == 0:
                    _log(f"verify 3d exact keys progress={completed}/{len(model_rels)}")
        _log(f"verify 3d exact keys complete models={len(model_rels)}")

    upload: list[tuple[str, Path, str]] = []
    existing = 0
    for rel, path in sorted(local.items()):
        key = f"{prefix}/{rel}" if prefix else rel
        # 3D models use the exact HEAD result. Other asset classes use the one
        # exact-prefix listing. Neither path performs fuzzy/basename matching.
        state = exact_model_states.get(rel) if rel in exact_model_states else remote.get(rel)
        if state is None:
            upload.append((rel, path, "missing exact key"))
            _log(f"MISSING local={path} canonical_key={key}")
            continue
        matches, reason = _remote_matches_local(path, state)
        if matches:
            existing += 1
        else:
            upload.append((rel, path, reason))
            _log(f"STALE local={path} canonical_key={key} reason={reason}")

    _log(f"plan exact_existing={existing} upload={len(upload)} models_exact_verified={len(model_rels)}")

    if dry_run:
        for rel, path, reason in upload:
            key = f"{prefix}/{rel}" if prefix else rel
            _log(f"would-upload {rel} size={r2._fmt_bytes(path.stat().st_size)} -> {key} reason={reason}")
        return {"local": len(local), "existing": existing, "uploaded": 0, "missing": len(upload)}

    uploaded = 0
    uploaded_bytes = 0
    total_bytes = sum(path.stat().st_size for _, path, _ in upload)
    for index, (rel, path, reason) in enumerate(upload, start=1):
        key = f"{prefix}/{rel}" if prefix else rel
        size = path.stat().st_size
        _log(f"upload start {rel} ({index}/{len(upload)}) size={r2._fmt_bytes(size)} -> {key} reason={reason}")
        r2._put_file(cfg, key, path, uploaded_before=uploaded_bytes, upload_total=total_bytes)
        uploaded += 1
        uploaded_bytes += size
        state = _exact_remote_state(cfg, key)
        if state is None:
            raise RuntimeError(f"Upload verification failed; exact key missing after PUT: {key}")
        matches, verify_reason = _remote_matches_local(path, state)
        if not matches:
            raise RuntimeError(f"Upload verification failed for exact key {key}: {verify_reason}")
        _log(f"upload done {rel} ({index}/{len(upload)}) verified={verify_reason}")

    _log(
        f"complete local={len(local)} exact_existing={existing} uploaded={uploaded} "
        f"uploaded_bytes={r2._fmt_bytes(uploaded_bytes)} verified={len(local)}"
    )
    return {"local": len(local), "existing": existing, "uploaded": uploaded, "missing": 0}


SEARCH_INDEXES = (
    ("Objaverse", "ObjaverseSearch", "objaverse_index.db"),
    ("PD12M", "PD12MSearch", "pd12m_index.db"),
    ("Mixamo", "MixamoSearch", "mixamo_index.db"),
)

def scrape_search_indexes(*, cfg: dict, repo_root: Path, dry_run: bool) -> None:
    """Publish finished search DBs independently; never archive/rebuild them here."""
    for label, folder, filename in SEARCH_INDEXES:
        local_dir = cinterforgeBuildsRootPath(repo_root) / "Databases" / folder
        db = local_dir / filename
        if not db.is_file() or db.stat().st_size < 4096:
            _log(f"search-index {label}: missing locally, skipped (update-data owns construction): {db}")
            continue
        _log(f"search-index {label}: staging={db} -> search-indexes/{folder}/{filename}")
        scrape(cfg=cfg, local_root=local_dir, prefix=f"search-indexes/{folder}", dry_run=dry_run)


DISTRIBUTION_ZIPS = {
    "developer-runtime": "CinterForgeDeveloperRuntime.zip",
    "generated-templates": "CinterForgeGeneratedTemplates.zip",
    "source-templates": "CinterForgeSourceTemplates.zip",
    "template-rags": "CinterForgeTemplateRAG.zip",
}

def _safe_extract_zip(archive: Path, destination: Path) -> None:
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            rel = PurePosixPath(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"Unsafe archive path in {archive}: {info.filename}")
            target = (destination / Path(*rel.parts)).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Unsafe archive path in {archive}: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            mode = (info.external_attr >> 16) & 0xFFFF
            if mode:
                target.chmod(mode)

def _compact_mac_bootstrap(staged_server: Path) -> None:
    """Replace only CraftMaster/Server/MacBootstrap with one deterministic ZIP."""
    bootstrap = staged_server / "MacBootstrap"
    if not bootstrap.is_dir():
        return
    archive = staged_server / "MacBootstrap.zip"
    tmp = archive.with_suffix(archive.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        files = sorted(
            (p for p in bootstrap.rglob("*") if p.is_file() and ".DS_Store" not in p.parts and "__pycache__" not in p.parts),
            key=lambda p: p.relative_to(bootstrap).as_posix().casefold(),
        )
        for src in files:
            info = zipfile.ZipInfo(src.relative_to(bootstrap).as_posix())
            info.date_time = (2026, 1, 1, 0, 0, 0)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (src.stat().st_mode & 0xFFFF) << 16
            zf.writestr(info, src.read_bytes())
    tmp.replace(archive)
    shutil.rmtree(bootstrap)
    _log(f"distribution developer-runtime: compacted MacBootstrap -> {archive.name}")


def _find_distribution_zip(repo_root: Path, filename: str) -> Path:
    matches = sorted((p for p in cinterforgeBuildsRootPath(repo_root).rglob(filename) if p.is_file()), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"Staged distribution archive not found under Builds: {filename}")
    if len(matches) > 1:
        newest_size = matches[0].stat().st_size
        differing = [p for p in matches[1:] if p.stat().st_size != newest_size]
        if differing:
            _log(f"multiple staged copies of {filename}; using newest {matches[0]}")
    return matches[0]

def expand_distribution_zips(*, cfg: dict, repo_root: Path, dry_run: bool) -> None:
    for prefix, filename in DISTRIBUTION_ZIPS.items():
        archive = _find_distribution_zip(repo_root, filename)
        with tempfile.TemporaryDirectory(prefix=f"cinterforge_expand_{prefix}_") as td:
            expanded = Path(td) / prefix
            _safe_extract_zip(archive, expanded)
            if prefix == "developer-runtime":
                # The complete Mac bootstrap (including LinuxKit source) is one versioned
                # component. Do not synchronize its thousands of files individually.
                # Consumer setup expands MacBootstrap.zip back into MacBootstrap/.
                _compact_mac_bootstrap(expanded / "CraftMaster" / "Server")
                linux = expanded / "CraftMaster" / "Server" / "Linux"
                exploded_server = linux / "Server"
                if exploded_server.exists():
                    shutil.rmtree(exploded_server)
                    _log("distribution developer-runtime: excluded exploded CraftMaster/Server/Linux/Server; setup reconstructs it from bedrock-server.zip")
                if linux.exists():
                    for item in list(linux.iterdir()):
                        if item.name not in {"bedrock-server.zip", "source.json"}:
                            if item.is_dir(): shutil.rmtree(item)
                            else: item.unlink()
            _log(f"distribution {prefix}: archive={archive} expanded_files={len(r2._local_files(expanded, ''))}")
            scrape(cfg=cfg, local_root=expanded, prefix=prefix, dry_run=dry_run)


def main(argv: list[str]) -> int:
    default_config = Path.home() / "dev" / "config.json"
    if not default_config.exists() and (Path.home() / "cfdev" / "config.json").exists():
        default_config = Path.home() / "cfdev" / "config.json"

    ap = argparse.ArgumentParser(description="Upload missing local expanded assets to canonical Cloudflare R2 paths.")
    ap.add_argument("--repo-root", type=Path, required=True, help="CinterForge repository root")
    ap.add_argument("--config", type=Path, default=default_config)
    ap.add_argument("--provider", default=os.environ.get("CINTERFORGE_ASSETS_CLOUDFLARE_PROVIDER", "cloudflare_r2_usdz"))
    ap.add_argument("--prefix", default=os.environ.get("CINTERFORGE_ASSETS_CLOUDFLARE_PREFIX", "assets"))
    ap.add_argument("--dry-run", action="store_true", help="List missing objects without uploading")
    ap.add_argument("--allow-upload", action="store_true", help="Required for a real upload")
    ap.add_argument("--expand-distribution-zips", action="store_true", help="Also expand and publish the four legacy monolithic distribution ZIPs as individual objects")
    ap.add_argument("--assets-only", action="store_true", help="Verify/upload Builds/InteractiveFiction/Assets only; skip search indexes")
    args = ap.parse_args(argv)

    if not args.dry_run and not args.allow_upload:
        ap.error("real upload requires --allow-upload (or use --dry-run)")
    if os.environ.get("CINTERFORGE_SETUP_DISABLE_UPLOADS") == "1" and not args.dry_run:
        raise RuntimeError("Refusing upload because CINTERFORGE_SETUP_DISABLE_UPLOADS=1")

    repo_root = args.repo_root.expanduser().resolve()
    local_root = cinterforgeBuildsRootPath(repo_root) / "InteractiveFiction" / "Assets"
    cfg = r2._load_config(args.config.expanduser(), args.provider)
    scrape(cfg=cfg, local_root=local_root, prefix=args.prefix, dry_run=args.dry_run)
    if not args.assets_only:
        scrape_search_indexes(cfg=cfg, repo_root=repo_root, dry_run=args.dry_run)
    if args.expand_distribution_zips:
        expand_distribution_zips(cfg=cfg, repo_root=repo_root, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:
        _log(f"ERROR: {exc}")
        raise SystemExit(1)
