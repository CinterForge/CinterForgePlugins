#!/usr/bin/env python3
"""
generate_onnx_bake_plan.py

Builds a clean ONNX bake plan from Builds/Packs/Built/_download_report.json.

Output paths are DLC-shaped:

    Builds/Packs/Built/<Spreadsheet ONNX DLC Name>/<model_id>/

Each job also carries full source spreadsheet/report data for the base model and LoRA.
That lets bake_onnx_from_plan.py write a rich cinterforge_dlcs.json manifest.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


# Allow this build utility to run directly without relying on the working directory.
CINTERFORGE_SOURCE_ROOT = Path(__file__).resolve().parents[4]
SERVER_ROOT = CINTERFORGE_SOURCE_ROOT / "CinterForgeServer"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from cf.io.CinterFileIO import cinterforgeBuildsRootPath

DEFAULT_ROOT = cinterforgeBuildsRootPath(CINTERFORGE_SOURCE_ROOT) / "Packs" / "Built"
DEFAULT_REPORT = DEFAULT_ROOT / "_download_report.json"
DEFAULT_PLAN = DEFAULT_ROOT / "_onnx_bake_plan.json"

VALID_MODEL_STATUSES = {
    "downloaded",
    "skipped_existing",
    "skipped_existing_folder",
    "cloned_repo",
    "cloned_repo_after_download_failed",
    "planned_download",
    "planned_clone_repo",
}


def fail(message: str) -> None:
    raise SystemExit(f"\nERROR: {message}\n")


def clean_folder_name(value: object, fallback: str = "model") -> str:
    text = str(value or "").strip() or fallback
    text = text.replace("/", "_").replace("\\", "_")
    text = re.sub(r"[^A-Za-z0-9._()\- +]", "_", text)
    text = re.sub(r"\s+", " ", text).strip(" ._")
    return text or fallback


def clean_id(value: object, fallback: str = "model") -> str:
    text = str(value or "").strip() or fallback
    text = text.replace("/", "_").replace("\\", "_")
    text = re.sub(r"[^A-Za-z0-9._()\- +]", "_", text)
    text = re.sub(r"\s+", "_", text).strip("._-")
    return text or fallback


def normalize_dlc_name(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).lower()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        fail(f"Missing file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def is_good_model(entry: dict[str, Any]) -> bool:
    status = str(entry.get("status") or "").strip()

    if status not in VALID_MODEL_STATUSES:
        return False

    model_id = str(entry.get("model_id") or "").lower()
    name = str(entry.get("name") or "").lower()
    file_name = str(entry.get("file_name") or "").lower()

    if model_id in {"model", "item"}:
        return False

    haystack = " ".join([model_id, name, file_name])

    note_words = [
        "need to add",
        "start here",
        "does not have loras",
        "whole_repo_required",
        "main official repo",
    ]

    if any(word in haystack for word in note_words):
        return False

    output_file = entry.get("output_file")
    output_folder = entry.get("output_folder")

    return bool(output_file or output_folder)


def is_lora(entry: dict[str, Any]) -> bool:
    row = entry.get("row") or {}

    haystack = " ".join([
        str(entry.get("model_id") or ""),
        str(entry.get("name") or ""),
        str(entry.get("file_name") or ""),
        str(entry.get("description") or ""),
        str(entry.get("model_card") or ""),
        str(entry.get("download_url") or ""),
        str(entry.get("repo") or ""),
        str(row.get("LoRA Key") or ""),
        str(row.get("Model Card") or ""),
        str(row.get("Download URL") or ""),
        str(row.get("repo") or ""),
    ]).lower()

    if "base" in haystack and "lora" not in haystack:
        return False

    return (
        "lora" in haystack
        or "lora-" in haystack
        or "-lora" in haystack
        or bool(row.get("LoRA Key"))
    )


def is_safetensors(entry: dict[str, Any]) -> bool:
    output_file = str(entry.get("output_file") or "").lower()
    output_folder = str(entry.get("output_folder") or "").lower()

    return (
        output_file.endswith(".safetensors")
        or ".safetensors" in output_file
        or ".safetensors" in output_folder
    )


def model_path(entry: dict[str, Any]) -> str:
    return str(entry.get("output_file") or entry.get("output_folder") or "")


def find_base(entries: list[dict[str, Any]], sheet_name: str, base_id_contains: str) -> dict[str, Any] | None:
    for entry in entries:
        if not is_good_model(entry):
            continue

        if str(entry.get("sheet") or "").lower() != sheet_name.lower():
            continue

        model_id = str(entry.get("model_id") or "").lower()

        if base_id_contains.lower() in model_id:
            return entry

    return None


def onnx_dlc_name(kind: str, lora: dict[str, Any]) -> str:
    display_name = clean_folder_name(lora.get("name") or lora.get("model_id"), "Model")
    prefix = "SDXL ONNX" if kind == "sdxl" else "SD 1.5 ONNX"

    if display_name.lower().startswith(prefix.lower()):
        return display_name

    return clean_folder_name(f"{prefix} {display_name}")


def make_output_dir(root: Path, kind: str, lora: dict[str, Any]) -> Path:
    dlc_folder = onnx_dlc_name(kind, lora)
    model_id_folder = clean_folder_name(lora.get("model_id"), "model")
    # Generated model DLCs live directly under the canonical Models root.
    # Example: Builds/Packs/Built/SDXL ONNX Photorealistic/<model_id>/
    return root / dlc_folder / model_id_folder


def make_job(
    *,
    idx: int,
    kind: str,
    base: dict[str, Any],
    lora: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    family = "sdxl" if kind == "sdxl" else "sd15"

    return {
        "id": f"{family}_style_{idx}_{clean_id(lora.get('model_id'))}",
        "kind": kind,
        "base_name": base.get("name"),
        "base_model_id": base.get("model_id"),
        "base_path": model_path(base),
        "lora_name": lora.get("name"),
        "lora_model_id": lora.get("model_id"),
        "lora_path": model_path(lora),
        "output_dir": str(make_output_dir(root, kind, lora)),
        "status": "planned",

        # Full source report/spreadsheet data.
        # This is intentionally verbose so cinterforge_dlcs.json can be a single manifest
        # with everything needed to describe provenance and packaging.
        "source": {
            "base": base,
            "lora": lora,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--out", default=str(DEFAULT_PLAN))
    parser.add_argument("--limit-sd15", type=int, default=2)
    parser.add_argument("--limit-sdxl", type=int, default=2)
    parser.add_argument("--only-dlc", default="", help="Only plan jobs for one exact generated ONNX DLC folder.")
    parser.add_argument("--force-dlc", default="", help="Alias for --only-dlc for wrapper parity.")
    args = parser.parse_args()

    root = Path(args.root)
    report_path = Path(args.report)
    out_path = Path(args.out)

    report = load_json(report_path)
    entries = report.get("models") or []

    sd15_base = find_base(entries, "SD 1.5", "stable-diffusion-1-5")
    sdxl_base = find_base(entries, "SDXL Base", "sdxl-1-0-base")
    selected_dlc = args.force_dlc or args.only_dlc
    selected_norm = normalize_dlc_name(selected_dlc)
    wants_sd15 = (not selected_norm) or selected_norm.startswith("sd 1.5 onnx")
    wants_sdxl = (not selected_norm) or selected_norm.startswith("sdxl onnx")

    if wants_sd15 and not sd15_base:
        fail("Could not find SD1.5 base model in report.")

    if wants_sdxl and not sdxl_base:
        fail("Could not find SDXL base model in report.")

    sd15_loras = []
    for entry in entries:
        if not is_good_model(entry):
            continue
        if str(entry.get("sheet") or "").lower() != "sd 1.5":
            continue
        if entry is sd15_base:
            continue
        if is_lora(entry) and is_safetensors(entry):
            if selected_norm and normalize_dlc_name(onnx_dlc_name("sd15", entry)) != selected_norm:
                continue
            sd15_loras.append(entry)

    sdxl_loras = []
    for entry in entries:
        if not is_good_model(entry):
            continue
        if str(entry.get("sheet") or "").lower() != "sdxl base":
            continue
        if entry is sdxl_base:
            continue
        if is_lora(entry) and is_safetensors(entry):
            if selected_norm and normalize_dlc_name(onnx_dlc_name("sdxl", entry)) != selected_norm:
                continue
            sdxl_loras.append(entry)

    sd15_loras = sd15_loras[: args.limit_sd15]
    sdxl_loras = sdxl_loras[: args.limit_sdxl]

    if not selected_norm and len(sd15_loras) < args.limit_sd15:
        print(f"WARNING: only found {len(sd15_loras)} SD1.5 LoRAs.")

    if not selected_norm and len(sdxl_loras) < args.limit_sdxl:
        print(f"WARNING: only found {len(sdxl_loras)} SDXL LoRAs.")

    jobs = []

    if sd15_base:
        for idx, lora in enumerate(sd15_loras, start=1):
            jobs.append(make_job(
                idx=idx,
                kind="sd15",
                base=sd15_base,
                lora=lora,
                root=root,
            ))

    if sdxl_base:
        for idx, lora in enumerate(sdxl_loras, start=1):
            jobs.append(make_job(
                idx=idx,
                kind="sdxl",
                base=sdxl_base,
                lora=lora,
                root=root,
            ))

    if selected_norm and (selected_norm.startswith("sd 1.5 onnx") or selected_norm.startswith("sdxl onnx")) and not jobs:
        fail(f"No ONNX bake jobs matched selected DLC exactly: {selected_dlc}")

    payload = {
        "generated_by": "CinterForge",
        "root": str(root),
        "report": str(report_path),
        "selected_dlc": selected_dlc,
        "output_layout": "Builds/Packs/Built/<Spreadsheet ONNX DLC Name>/<model_id>/",
        "summary": {
            "sd15_base": sd15_base.get("model_id") if sd15_base else None,
            "sd15_loras": [x.get("model_id") for x in sd15_loras],
            "sdxl_base": sdxl_base.get("model_id") if sdxl_base else None,
            "sdxl_loras": [x.get("model_id") for x in sdxl_loras],
            "jobs": len(jobs),
        },
        "jobs": jobs,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Wrote bake plan: {out_path}")
    print(json.dumps(payload["summary"], indent=2))
    print("\nOutput folders:")
    for job in jobs:
        print(f"  {job['id']}: {job['output_dir']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
