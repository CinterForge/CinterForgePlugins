#!/usr/bin/env python3
"""Package bounded maintenance diagnostics beside their corresponding build output."""

import argparse
import json
import os
from pathlib import Path
import zipfile


REPORT_NAMES = {
    "current_inputs.json", "applied_inputs.json", "dirty_targets.json",
    "artwork_required.json", "manifest.json", "report.json", "summary.json",
    "status.json", "validation.json", "metadata.json", "catalog.json",
    "asset_verification_report.json",
}
REPORT_SUFFIXES = ("_manifest.json", "_report.json", "_summary.json", "_status.json")
MAX_REPORT_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 30 * 1024 * 1024


def eligible_report(path):
    name = path.name.lower()
    return (name in REPORT_NAMES or name.endswith(REPORT_SUFFIXES)) and path.stat().st_size <= MAX_REPORT_BYTES


def create_archive(builds_root, log_path, exit_code, mode="data"):
    if mode not in ("data", "assets"):
        raise ValueError("Unknown maintenance diagnostics mode: " + mode)
    label = "UpdateData" if mode == "data" else "UpdateAssets"
    destination = builds_root / "Intermediates" / label
    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / (label + "_Diagnostics.zip")
    temporary_path = destination / (label + "_Diagnostics.tmp.zip")
    selected = []
    skipped = []
    total_bytes = 0
    # Only explicit generated diagnostic areas are eligible. Never traverse
    # model weights, registry databases, card payloads, or authored sources.
    directories = [
        builds_root / "Intermediates" / "Dirty",
        builds_root / "Packs" / "Built" / "Catalog",
        builds_root / "Registry",
        builds_root / "RAG",
        builds_root / "Manifest",
        builds_root / "Assistants",
    ]
    if mode == "assets":
        # Generated asset reports live beside their corresponding outputs.
        directories.extend([
            builds_root / "Intermediates" / "Assets",
            builds_root / "Intermediates" / "UpdateAssets",
            builds_root / "Templates",
            builds_root / "MODS",
            builds_root / "Packs",
        ])
    for directory in directories:
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.json")):
            if not path.is_file() or path.is_symlink() or not eligible_report(path):
                continue
            size = path.stat().st_size
            if total_bytes + size > MAX_TOTAL_BYTES:
                skipped.append(str(path.relative_to(builds_root)))
                continue
            selected.append(path)
            total_bytes += size

    with zipfile.ZipFile(temporary_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("run_status.json", json.dumps({
            "command": "setup --update-" + mode,
            "exit_code": exit_code,
            "result": "success" if exit_code == 0 else "failure",
            "reports_included": len(selected),
            "reports_omitted_due_to_size": skipped,
        }, indent=2))
        if log_path.is_file():
            archive.write(log_path, label + ".log")
        for path in selected:
            archive.write(path, "Builds/" + path.relative_to(builds_root).as_posix())
    os.replace(temporary_path, archive_path)
    return archive_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--builds-root", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--exit-code", type=int, required=True)
    parser.add_argument("--mode", choices=("data", "assets"), default="data")
    args = parser.parse_args()
    print(create_archive(args.builds_root, args.log, args.exit_code, args.mode))


if __name__ == "__main__":
    main()
