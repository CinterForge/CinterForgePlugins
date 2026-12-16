#!/usr/bin/env python3
"""Build/install the file-addressed Interactive Fiction Starter Pack manifest.

The Starter Pack remains one product, but synchronization is per immutable file.
A changed world, graph, card, artwork file, etc. therefore transfers only that file
plus the small manifest. Existing monolithic v2 bundles remain a bootstrap fallback.
"""
from __future__ import annotations

import sys
from pathlib import Path


import argparse
import contextlib
import io, hashlib, json, os, shutil, tempfile, urllib.request
from pathlib import Path, PurePosixPath

SCHEMA = "cinterforge.if.starter-pack.resources.v1"
MANIFEST = "resource_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_rel(value: str) -> Path:
    p = PurePosixPath(value)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError(f"unsafe Starter Pack resource path: {value!r}")
    return Path(*p.parts)


def _is_packaging_metadata_path(value: str) -> bool:
    """Return True only for known macOS/Finder packaging metadata.

    In particular Finder's custom-folder-icon file is literally named
    ``Icon\r``.  It is legal on POSIX but cannot be installed on Windows and
    must never become a cross-platform Starter Pack resource.
    """
    parts = PurePosixPath(value).parts
    for part in parts:
        if part in {"__MACOSX", "__pycache__", ".DS_Store"} or part.startswith("._"):
            return True
        if part.rstrip("\r\n") == "Icon" and part != "Icon":
            return True
    return False


def iter_payload_files(root: Path):
    # product_manifest.json is part of the consumer contract and MUST travel in
    # the incremental resource set.  A fresh machine starts with no monolithic
    # Starter Pack installed; excluding the product manifest made an otherwise
    # complete resource sync fail Test-InteractiveFictionStarterPack and fall
    # back to an older/possibly absent 500+ MB bootstrap archive.  Exclude only
    # the resource manifest itself to avoid recursively packaging it.
    excluded = {MANIFEST}
    for p in sorted(root.rglob("*"), key=lambda x: x.relative_to(root).as_posix().casefold()):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if p.name in excluded or _is_packaging_metadata_path(rel):
            continue
        yield rel, p


def _iter_canonical_assets(root: Path):
    root = root.resolve()
    for p in sorted(root.rglob("*"), key=lambda x: x.relative_to(root).as_posix().casefold()):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if _is_packaging_metadata_path(rel):
            continue
        yield rel, p

def build(root: Path, publish_root: Path, asset_root: Path | None = None, asset_prefix: str = "assets") -> dict:
    root = root.resolve(); publish_root = publish_root.resolve()
    resources = []
    objects = publish_root / "objects"
    objects.mkdir(parents=True, exist_ok=True)

    # Canonical shared Assets already live under one stable Cloudflare namespace.
    # Reuse those exact objects by content instead of copying the same GLB/image/etc.
    # into interactive-fiction/resources/objects a second time.
    canonical_by_digest: dict[str, str] = {}
    if asset_root is not None and asset_root.is_dir():
        for asset_rel, asset_path in _iter_canonical_assets(asset_root):
            canonical_by_digest.setdefault(sha256(asset_path), f"{asset_prefix.strip('/')}/{asset_rel}")

    referenced_local_objects: set[str] = set()
    reused_canonical = 0
    for rel, src in iter_payload_files(root):
        digest = sha256(src)
        canonical_key = canonical_by_digest.get(digest)
        if canonical_key:
            resources.append({"path": rel, "sha256": digest, "size": src.stat().st_size, "r2_key": canonical_key})
            reused_canonical += 1
            continue
        suffix = "".join(src.suffixes)[-32:]
        object_name = digest + suffix
        object_rel = f"objects/{object_name}"
        dst = publish_root / object_rel
        if not dst.is_file() or sha256(dst) != digest:
            shutil.copy2(src, dst)
        referenced_local_objects.add(object_name)
        resources.append({"path": rel, "sha256": digest, "size": src.stat().st_size, "object": object_rel})

    # Do not let a previous build's duplicated objects leak into upload-sync.
    for stale in objects.iterdir():
        if stale.is_file() and stale.name not in referenced_local_objects:
            stale.unlink()
    payload = {"schema": SCHEMA, "version": 2, "canonical_assets_reused": reused_canonical, "resources": resources}
    manifest = publish_root / MANIFEST
    manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _r2_client(config: Path, provider: str, required_bucket: str = ""):
    # Use the exact authenticated Cloudflare transport used by Publish.  This is
    # the internal/setup path when the public custom domain does not expose the
    # collaboration resource prefix.
    try:
        from cf.build_cinterforge.publishing import cloudflare_r2_sync as r2
    except ModuleNotFoundError:
        from publishing import cloudflare_r2_sync as r2
    cache_key = (str(Path(config).expanduser()), str(provider), required_bucket)
    cached = getattr(_r2_client, "_cache", {}).get(cache_key)
    if cached is not None:
        return cached
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = r2._load_config(config, provider, required_bucket=required_bucket)
    result = (r2, cfg)
    cache = getattr(_r2_client, "_cache", {})
    cache[cache_key] = result
    _r2_client._cache = cache
    return result


def _r2_get(config: Path, provider: str, key: str, required_bucket: str = "") -> bytes:
    r2, cfg = _r2_client(config, provider, required_bucket)
    _status, _headers, body = r2._request(cfg, "GET", key=key.strip("/"))
    return body


def load_r2_manifest(config: Path, provider: str, prefix: str, required_bucket: str = "") -> dict:
    data = json.loads(_r2_get(config, provider, f"{prefix.strip('/')}/{MANIFEST}", required_bucket).decode("utf-8"))
    if data.get("schema") != SCHEMA or not isinstance(data.get("resources"), list):
        raise RuntimeError(f"unsupported IF Starter resource manifest: {data.get('schema')!r}")
    return data


def load_manifest(path_or_url: str) -> dict:
    if "://" in path_or_url:
        with urllib.request.urlopen(path_or_url, timeout=60) as r:
            data = json.loads(r.read().decode("utf-8"))
    else:
        data = json.loads(Path(path_or_url).read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA or not isinstance(data.get("resources"), list):
        raise RuntimeError(f"unsupported IF Starter resource manifest: {data.get('schema')!r}")
    return data


def install(root: Path, manifest_ref: str, base_url: str | None, *, r2_config: Path | None = None, r2_provider: str = "cloudflare_r2_usdz", r2_prefix: str = "interactive-fiction/resources", r2_bucket: str = "") -> dict:
    root = root.resolve(); root.mkdir(parents=True, exist_ok=True)
    manifest = load_r2_manifest(r2_config, r2_provider, r2_prefix, r2_bucket) if r2_config else load_manifest(manifest_ref)
    if base_url is None and "://" in manifest_ref:
        base_url = manifest_ref.rsplit("/", 1)[0]
    # Older manifests may contain Finder metadata (notably ``Icon\r``) that
    # POSIX publishers could enumerate but Windows cannot create.  Ignore only
    # those known non-content entries so already-published manifests remain
    # installable; the builder above prevents them from being published again.
    wanted = {
        row["path"]: row
        for row in manifest["resources"]
        if not _is_packaging_metadata_path(str(row.get("path") or ""))
    }
    installed_manifest = root / MANIFEST
    previous = {}
    if installed_manifest.is_file():
        try:
            old_payload = json.loads(installed_manifest.read_text(encoding="utf-8"))
            previous = {row["path"]: row for row in old_payload.get("resources", []) if isinstance(row, dict) and row.get("path")}
        except Exception:
            previous = {}
    changed = 0; unchanged = 0; conflicts = []
    with tempfile.TemporaryDirectory(prefix=".cinterforge-if-resources-", dir=str(root)) as td:
        stage = Path(td)
        for rel, row in wanted.items():
            target = root / safe_rel(rel)
            digest = str(row["sha256"])
            local_digest = sha256(target) if target.is_file() else None
            if local_digest == digest:
                unchanged += 1; continue
            prior = previous.get(rel)
            prior_digest = str(prior.get("sha256")) if prior else None
            if local_digest is not None and prior_digest and local_digest != prior_digest:
                conflicts.append(rel)
                continue
            staged = stage / digest
            obj = str(row.get("object") or "")
            canonical_key = str(row.get("r2_key") or "").strip("/")
            if r2_config:
                key = canonical_key or f"{r2_prefix.strip('/')}/{obj.lstrip('/')}"
                staged.write_bytes(_r2_get(r2_config, r2_provider, key, r2_bucket))
            elif base_url:
                url = base_url.rstrip("/") + "/" + obj
                with urllib.request.urlopen(url, timeout=120) as r, staged.open("wb") as f:
                    shutil.copyfileobj(r, f)
            else:
                source = Path(manifest_ref).resolve().parent / safe_rel(obj)
                shutil.copy2(source, staged)
            if sha256(staged) != digest:
                raise RuntimeError(f"hash mismatch downloading IF Starter resource {rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, target)
            changed += 1
            print(f"[if-resources] downloaded {rel}")
    # Delete only files previously owned by the resource manifest and removed remotely.
    if installed_manifest.is_file():
        try:
            old = json.loads(installed_manifest.read_text(encoding="utf-8"))
            for row in old.get("resources", []):
                rel = row.get("path")
                if rel and rel not in wanted:
                    target = root / safe_rel(rel)
                    prior_digest = str(row.get("sha256") or "")
                    if target.is_file() and sha256(target) == prior_digest:
                        target.unlink(missing_ok=True)
                    elif target.exists():
                        conflicts.append(rel)
        except Exception:
            pass
    installed_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"changed": changed, "unchanged": unchanged, "conflicts": sorted(set(conflicts)), "total": len(wanted)}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--root", type=Path, required=True); b.add_argument("--publish-root", type=Path, required=True); b.add_argument("--asset-root", type=Path); b.add_argument("--asset-prefix", default="assets")
    i = sub.add_parser("install"); i.add_argument("--root", type=Path, required=True); i.add_argument("--manifest", required=True); i.add_argument("--base-url"); i.add_argument("--r2-config", type=Path); i.add_argument("--r2-provider", default="cloudflare_r2_usdz"); i.add_argument("--r2-prefix", default="interactive-fiction/resources")
    args = ap.parse_args()
    if args.cmd == "build":
        p = build(args.root, args.publish_root, args.asset_root, args.asset_prefix); print(f"[if-resources] built {len(p['resources'])} resources, reused_canonical_assets={p.get('canonical_assets_reused', 0)} at {args.publish_root}")
    else:
        r = install(args.root, args.manifest, args.base_url, r2_config=args.r2_config, r2_provider=args.r2_provider, r2_prefix=args.r2_prefix)
        if r["changed"]:
            print(f"[if-resources] sync complete: {r['changed']} downloaded, {r['unchanged']} unchanged")
        else:
            print("[if-resources] sync complete: up to date")
        for rel in r["conflicts"]:
            print(f"[if-resources] preserve locally modified resource: {rel}")
    return 0

if __name__ == "__main__": raise SystemExit(main())
