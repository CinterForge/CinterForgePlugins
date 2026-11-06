#!/usr/bin/env python3
"""Materialize a deterministic subset of a Hugging Face repository.

CinterForge's DLC/model acquisition already uses huggingface_hub snapshots rather
than git/LFS checkouts.  This helper gives large maintainer datasets the same
acquisition path while allowing only the files needed by downstream builders to
be materialized into Builds/MaintainerTools.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

SCHEMA = "cinterforge.huggingface-subset.v1"


def token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--repo-type", default="dataset")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--allow", action="append", default=[])
    parser.add_argument("--min-files", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--marker", default=".cinterforge_source.json")
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi, snapshot_download
    except Exception as exc:
        raise SystemExit(
            "[huggingface-snapshot] ERROR: huggingface_hub is unavailable in Builds/cinterenv; "
            "run normal CinterForge dependency setup first."
        ) from exc

    destination = Path(args.local_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    auth = token()

    resolved = args.revision
    # Resolve a moving branch exactly once. Pinned commits never need this API call.
    if len(args.revision) != 40 or any(c not in "0123456789abcdefABCDEF" for c in args.revision):
        api = HfApi(token=auth)
        info = api.repo_info(repo_id=args.repo_id, repo_type=args.repo_type, revision=args.revision)
        resolved = str(info.sha or "").strip()
        if not resolved:
            raise SystemExit(f"[huggingface-snapshot] ERROR: could not resolve revision for {args.repo_id}")

    print(f"[huggingface-snapshot] repo={args.repo_id} revision={resolved}", flush=True)
    print(f"[huggingface-snapshot] destination={destination}", flush=True)
    if args.allow:
        print(f"[huggingface-snapshot] allow={','.join(args.allow)}", flush=True)

    last_exc: Exception | None = None
    for attempt in range(1, 6):
        try:
            snapshot_download(
                repo_id=args.repo_id,
                repo_type=args.repo_type,
                revision=resolved,
                local_dir=str(destination),
                allow_patterns=args.allow or None,
                token=auth,
                max_workers=max(1, args.max_workers),
            )
            materialized_now = []
            for pattern in args.allow or ["**/*"]:
                materialized_now.extend(p for p in destination.glob(pattern) if p.is_file())
            materialized_now = sorted(set(materialized_now))
            if len(materialized_now) < args.min_files:
                raise RuntimeError(
                    f"partial snapshot: {len(materialized_now)} matching files materialized; "
                    f"expected at least {args.min_files}"
                )
            last_exc = None
            break
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt == 5:
                break
            delay = min(60, 5 * (2 ** (attempt - 1)))
            print(
                f"[huggingface-snapshot] acquisition retry in {delay}s ({attempt}/5): {exc}",
                flush=True,
            )
            time.sleep(delay)
    if last_exc is not None:
        raise SystemExit(f"[huggingface-snapshot] ERROR: snapshot acquisition failed: {last_exc}")

    materialized = []
    for pattern in args.allow or ["**/*"]:
        materialized.extend(p for p in destination.glob(pattern) if p.is_file())
    # De-duplicate paths because overlapping allow patterns are legitimate.
    materialized = sorted(set(materialized))
    if len(materialized) < args.min_files:
        raise SystemExit(
            f"[huggingface-snapshot] ERROR: only {len(materialized)} matching files materialized; "
            f"expected at least {args.min_files}"
        )

    marker = destination / args.marker
    marker.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "repo_id": args.repo_id,
                "repo_type": args.repo_type,
                "requested_revision": args.revision,
                "resolved_revision": resolved,
                "allow_patterns": args.allow,
                "materialized_file_count": len(materialized),
                "acquisition": "huggingface_snapshot",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[huggingface-snapshot] ready files={len(materialized)} marker={marker}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
