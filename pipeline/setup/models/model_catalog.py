#!/usr/bin/env python3
"""Shared Hugging Face catalog and safe, dirty-checked model downloads."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import sys

# Resolve generated model storage through the shared Python filesystem authority.
_CINTERFORGE_SERVER_ROOT = Path(__file__).resolve().parents[4] / "CinterForgeServer"
if str(_CINTERFORGE_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(_CINTERFORGE_SERVER_ROOT))

from cf.io.CinterIO import cinterforgeBuildsRootPath
from urllib.parse import urlparse
from urllib.request import Request, urlopen

CATALOG = Path(__file__).resolve().parents[2] / "build" / "models" / "input" / "HuggingFace.csv"

def read_catalog(path: Path = CATALOG) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        entries = list(csv.DictReader(stream))
    if not entries or any(not row.get("ID") or not row.get("Name") for row in entries):
        raise ValueError(f"Invalid model catalog: {path}")
    ids = [row["ID"] for row in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate model IDs")
    return entries

def model_url(entry: dict[str, str]) -> str:
    url = entry.get("HuggingFace Download URL", "").strip()
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "huggingface.co" or "/resolve/" not in parsed.path:
        raise ValueError(f"{entry['ID']}: missing direct Hugging Face file URL")
    return url

def model_destination(root: Path, entry: dict[str, str]) -> Path:
    identifier = entry["ID"]
    filename = entry.get("File Name", "")
    if not identifier or identifier in (".", "..") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in identifier):
        raise ValueError(f"Unsafe model ID: {identifier}")
    if not filename or Path(filename).name != filename or filename in (".", ".."):
        raise ValueError(f"Unsafe model filename: {filename}")
    return root / identifier / filename

def download_model(entry: dict[str, str], root: Path, offline: bool = False) -> dict:
    target = model_destination(root, entry)
    url = model_url(entry)
    metadata = target.parent / "download.json"
    if target.is_file() and target.stat().st_size > 0 and metadata.is_file():
        previous = json.loads(metadata.read_text(encoding="utf-8"))
        if previous.get("url") == url and previous.get("bytes") == target.stat().st_size:
            return {"id": entry["ID"], "status": "unchanged", "bytes": target.stat().st_size}
    if offline:
        raise RuntimeError(f"{entry['ID']}: model missing or changed while offline")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    try:
        request = Request(url, headers={"User-Agent": "CinterForge/1.0"})
        with urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            if "text/html" in response.headers.get("Content-Type", "").lower():
                raise RuntimeError("Hugging Face returned HTML, not a model file")
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                output.write(block)
        if temporary.stat().st_size == 0:
            raise RuntimeError("Empty download")
        os.replace(temporary, target)
        metadata.write_text(json.dumps({"url": url, "bytes": target.stat().st_size}, indent=2) + "\n", encoding="utf-8")
    finally:
        temporary.unlink(missing_ok=True)
    return {"id": entry["ID"], "status": "downloaded", "bytes": target.stat().st_size}

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    args = parser.parse_args()
    root = cinterforgeBuildsRootPath(args.repo_root.resolve()) / "Packs" / "Built"
    failures = []
    for entry in read_catalog(args.catalog):
        try:
            result = download_model(entry, root, offline=args.offline)
            print(f"[models] {result['id']}: {result['status']}", flush=True)
        except Exception as error:
            failures.append(f"{entry['ID']}: {error}")
            print(f"[models] ERROR {failures[-1]}", flush=True)
    if failures:
        print(f"[models] {len(failures)} model(s) failed", flush=True)
    return 1 if failures else 0

if __name__ == "__main__":
    raise SystemExit(main())
