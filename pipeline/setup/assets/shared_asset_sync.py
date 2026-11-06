#!/usr/bin/env python3
"""Publish/download the shared ``Builds/InteractiveFiction/Assets`` library.

The local Assets tree is a working set/cache, not a complete mirror of Cloudflare.
``publish`` therefore uploads new/changed local assets additively and never deletes
remote assets merely because they are absent locally. ``pull`` and ``download`` are
separate retrieval operations.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow this script to be executed directly while importing shared build_cinterforge modules.
_BUILD_CINTERFORGE_ROOT = Path(__file__).resolve().parent.parent
if str(_BUILD_CINTERFORGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BUILD_CINTERFORGE_ROOT))

import argparse
import os
import sys
from pathlib import Path


def _log(message: str) -> None:
    print(f"[shared_asset_sync] {message}", flush=True)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["download", "pull", "publish"])
    ap.add_argument("--repo-root", required=True, type=Path, help="CinterForge repository root")
    ap.add_argument("--config", type=Path, help="Internal config; optional for Linux local Cloudflare simulation")
    ap.add_argument("--provider", default=os.environ.get("CINTERFORGE_ASSETS_CLOUDFLARE_PROVIDER", "cloudflare_r2_usdz"))
    ap.add_argument("--prefix", default=os.environ.get("CINTERFORGE_ASSETS_CLOUDFLARE_PREFIX", "assets"))
    args = ap.parse_args(argv)

    repo_root = args.repo_root.expanduser().resolve()
    server_root = repo_root / "CinterForgeServer"
    if str(server_root) not in sys.path:
        sys.path.insert(0, str(server_root))
    if args.config is not None:
        os.environ["CINTERFORGE_CONFIG_JSON"] = str(args.config.expanduser().resolve())
    elif not sys.platform.startswith("linux"):
        ap.error("--config is required outside the Linux local Cloudflare simulation")
    os.environ["CINTERFORGE_ASSETS_CLOUDFLARE_PROVIDER"] = str(args.provider)
    os.environ["CINTERFORGE_ASSETS_CLOUDFLARE_PREFIX"] = str(args.prefix).strip("/")
    from cf.io.CinterFileIO import cinterforgeBuildsRootPath

    assets_root = cinterforgeBuildsRootPath(repo_root) / "InteractiveFiction" / "Assets"
    os.environ["CINTERFORGE_ASSETS_ROOT"] = str(assets_root)

    from cf.ifserver.assets.asset_management import download_official, pull_official, publish_official

    _log(f"command={args.command} repo_root={repo_root} provider={args.provider} prefix={args.prefix} local={assets_root} platform={sys.platform}")
    if args.command == "download":
        result = download_official(destination_root=assets_root)
    elif args.command == "pull":
        result = pull_official(destination_root=assets_root)
    else:
        # Push the local working set directly into the canonical Cloudflare
        # assets/ namespace. publish_official() uses upload-sync --no-delete for
        # global Assets, so a machine with only part of the library cannot erase
        # remote UCIs it does not currently have.
        result = publish_official()
    _log(f"complete result={result}")
    summary = str(result.get("summary") or "").strip() if isinstance(result, dict) else ""
    if summary:
        _log(summary)
    elif args.command == "publish" and isinstance(result, dict):
        upload = result.get("upload") or {}
        _log(f"Push complete: {int(upload.get('added') or 0)} file(s) added, {int(upload.get('changed') or 0)} file(s) changed in Cloudflare.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
