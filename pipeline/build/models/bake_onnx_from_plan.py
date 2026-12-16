#!/usr/bin/env python3
"""
bake_onnx_from_plan.py

Reads Builds/Packs/Built/_onnx_bake_plan.json and bakes LoRA + base into Diffusers,
then exports ONNX.

Writes:
    Builds/Packs/Built/_onnx_bake_results.json
    Builds/Packs/Built/cinterforge_dlcs.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any


# Allow this build utility to run directly without relying on the working directory.
CINTERFORGE_SOURCE_ROOT = Path(__file__).resolve().parents[4]
SERVER_ROOT = CINTERFORGE_SOURCE_ROOT / "CinterForgeServer"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from cf.io.CinterFileIO import cinterforgeBuildsRootPath

DEFAULT_PLAN = cinterforgeBuildsRootPath(CINTERFORGE_SOURCE_ROOT) / "Packs" / "Built" / "_onnx_bake_plan.json"
DEFAULT_RESULTS = cinterforgeBuildsRootPath(CINTERFORGE_SOURCE_ROOT) / "Packs" / "Built" / "_onnx_bake_results.json"
DEFAULT_DLC_ROOT = cinterforgeBuildsRootPath(CINTERFORGE_SOURCE_ROOT) / "Packs" / "Built"

SD15_DIFFUSERS_REPO_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD15_DIFFUSERS_DLC_RELATIVE_PATH = Path("SD 1.5/stable-diffusion-1-5")
SD15_LEGACY_ROOT_FILES = (
    "v1-5-pruned-emaonly.ckpt",
    "v1-5-pruned-emaonly.safetensors",
    "v1-5-pruned.ckpt",
    "v1-5-pruned.safetensors",
    "v1-inference.yaml",
    "sd-v1-5-inference.yaml",
    "inference.yaml",
)


def _required_sd15_diffusers_files(model_dir: Path) -> tuple[Path, ...]:
    model_dir = Path(model_dir)
    return (
        model_dir / "model_index.json",
        model_dir / "scheduler" / "scheduler_config.json",
        model_dir / "tokenizer" / "vocab.json",
        model_dir / "tokenizer" / "merges.txt",
        model_dir / "text_encoder" / "config.json",
        model_dir / "text_encoder" / "model.safetensors",
        model_dir / "unet" / "config.json",
        model_dir / "unet" / "diffusion_pytorch_model.safetensors",
        model_dir / "vae" / "config.json",
        model_dir / "vae" / "diffusion_pytorch_model.safetensors",
    )


def has_complete_sd15_diffusers_snapshot(model_dir: Path) -> bool:
    return all(path.is_file() for path in _required_sd15_diffusers_files(model_dir))


def ensure_sd15_diffusers_snapshot(dlc_root: Path = DEFAULT_DLC_ROOT) -> Path:
    """Install SD 1.5 as a normal offline Diffusers folder.

    Downloads only the component-layout files needed by StableDiffusionPipeline.
    Root monolithic checkpoints are never requested from the Hub.  Any legacy
    checkpoint already downloaded by the spreadsheet acquisition step is removed
    only after the complete Diffusers snapshot has been validated.
    """
    root = Path(dlc_root)
    model_dir = root / SD15_DIFFUSERS_DLC_RELATIVE_PATH
    model_dir.mkdir(parents=True, exist_ok=True)

    if not has_complete_sd15_diffusers_snapshot(model_dir):
        print(f"Downloading SD 1.5 Diffusers snapshot -> {model_dir}")
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=SD15_DIFFUSERS_REPO_ID,
            local_dir=str(model_dir),
            local_dir_use_symlinks=False,
            allow_patterns=[
                "model_index.json",
                "feature_extractor/*.json",
                "scheduler/*.json",
                "tokenizer/*.json",
                "tokenizer/*.txt",
                "text_encoder/config.json",
                "text_encoder/model.safetensors",
                "unet/config.json",
                "unet/diffusion_pytorch_model.safetensors",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
            ],
            ignore_patterns=[
                "*.ckpt",
                "v1-5-pruned*.safetensors",
                "**/*.bin",
                "**/*.msgpack",
                "**/*.onnx",
                "**/*.onnx_data",
                "**/*fp16*",
            ],
        )

    missing = [str(path) for path in _required_sd15_diffusers_files(model_dir) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "SD 1.5 Diffusers snapshot is incomplete. Missing:\n  " + "\n  ".join(missing)
        )

    patch_sd15_vae_config(model_dir / "vae" / "config.json")

    removed: list[str] = []
    for name in SD15_LEGACY_ROOT_FILES:
        legacy_path = model_dir / name
        if legacy_path.is_file():
            legacy_path.unlink()
            removed.append(name)

    stale_config_dir = model_dir / "diffusers_config"
    if stale_config_dir.is_dir():
        shutil.rmtree(stale_config_dir)
        removed.append("diffusers_config/")

    stale_baked_dir = model_dir / "baked_diffusers"
    if stale_baked_dir.is_dir():
        shutil.rmtree(stale_baked_dir)
        removed.append("baked_diffusers/")

    print(
        f"SD 1.5 Diffusers folder ready: {model_dir} "
        f"removed_legacy={len(removed)}"
    )
    return model_dir


PANO_DLC_NAME = "SDXL Base"
PANO_WORKFLOW_FOLDER = "cinterforge-cubemap-panorama"
PANO_GENERATE_JSON_NAME = "GeneratePano.json"


def copy_pano_generate_json_to_dlc(dlc_root: Path = DEFAULT_DLC_ROOT) -> Path | None:
    """Copy GeneratePano.json beside this script into the pano DLC folder.

    The pano generator config is source-controlled next to this build script, but
    the runtime/backend loads it from the panorama workflow DLC.  Always overwrite
    the DLC copy so Steam/UCReg installs and card packing use the current config.
    """
    script_dir = Path(__file__).resolve().parent
    source_path = script_dir / PANO_GENERATE_JSON_NAME

    if not source_path.exists():
        print(f"WARNING: pano config not found; skipped DLC copy: {source_path}")
        return None

    # Only supported pano DLC destination:
    # Builds/Packs/Built/SDXL Base/cinterforge-cubemap-panorama/GeneratePano.json
    target_dir = Path(dlc_root) / PANO_DLC_NAME / PANO_WORKFLOW_FOLDER
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / PANO_GENERATE_JSON_NAME
    shutil.copy2(source_path, target_path)
    print(f"Copied pano config into DLC: {source_path} -> {target_path}")
    return target_path


def fail(message: str) -> None:
    raise SystemExit(f"\nERROR: {message}\n")


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        fail(f"Missing file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def host_label() -> str:
    return f"{platform.system()} {platform.machine()} / Python {platform.python_version()}"


def normalize_device(requested_device: str) -> str:
    requested = (requested_device or "auto").strip().lower()

    if requested not in {"auto", "cpu", "cuda", "mps"}:
        fail(f"Unsupported --device value: {requested_device}. Use auto, cpu, cuda, or mps.")

    if requested != "auto":
        return requested

    import torch

    if torch.cuda.is_available():
        return "cuda"

    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"

    return "cpu"


def validate_device(device: str) -> None:
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        fail("CUDA was requested, but torch.cuda.is_available() is false.")

    if device == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            fail("MPS was requested, but this PyTorch build does not report MPS as available.")


def preferred_dtype(device: str):
    import torch

    if device in {"cuda", "mps"}:
        return torch.float16

    return torch.float32


def import_check() -> None:
    modules = [
        "torch",
        "diffusers",
        "transformers",
        "accelerate",
        "safetensors",
        "optimum",
        "onnx",
        "onnxruntime",
    ]

    failed = []

    for module in modules:
        try:
            __import__(module)
            print(f"OK: {module}")
        except Exception as exc:
            failed.append((module, repr(exc)))

    if failed:
        print("\nIMPORT FAILURES:\n")
        for module, error in failed:
            print(f"{module}:")
            print(f"    {error}\n")
        fail("One or more imports failed. The real import errors are listed above.")


def save_results(path: Path, results: list[dict[str, Any]]) -> None:
    summary: dict[str, int] = {}

    for result in results:
        status = str(result.get("status"))
        summary[status] = summary.get(status, 0) + 1

    payload = {
        "generated_by": "bake_onnx_from_plan.py",
        "host": host_label(),
        "summary": summary,
        "results": results,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def dir_has_content(path: Path) -> bool:
    return path.exists() and path.is_dir() and any(path.iterdir())


def has_baked_diffusers_output(path: Path) -> bool:
    """
    A usable baked Diffusers output should have model_index.json and at least one
    serialized weight file somewhere below it. Folder existence alone is not enough,
    because interrupted saves can leave partial directories.
    """
    if not path.exists() or not path.is_dir():
        return False

    if not (path / "model_index.json").exists():
        return False

    for child in path.rglob("*"):
        if child.is_file() and child.suffix.lower() in {".safetensors", ".bin"}:
            return True

    return False


def has_onnx_output(path: Path) -> bool:
    """
    A usable Optimum ONNX output must be a complete pipeline, not merely a
    directory with .onnx files. Runtime loading requires component config.json
    files under text_encoder, unet, and vae/vae_decoder.
    """
    if not path.exists() or not path.is_dir():
        return False

    required = [
        path / "model_index.json",
        path / "scheduler" / "scheduler_config.json",
        path / "tokenizer" / "tokenizer_config.json",
        path / "text_encoder" / "config.json",
        path / "unet" / "config.json",
    ]
    if any(not p.exists() for p in required):
        return False

    if not ((path / "vae_decoder" / "config.json").exists() or (path / "vae" / "config.json").exists()):
        return False

    for child in path.rglob("*.onnx"):
        if child.is_file() and child.stat().st_size > 0:
            return True

    return False


def folder_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for child in path.rglob("*"):
        try:
            if child.is_file():
                total += child.stat().st_size
        except OSError:
            pass

    return total


def normalize_path_key(path_value: object) -> str:
    if not path_value:
        return ""

    try:
        return str(Path(str(path_value)).resolve()).lower()
    except Exception:
        return str(path_value).replace("\\", "/").rstrip("/").lower()


def load_optional_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"WARNING: could not read JSON {path}: {exc}")
        return {}



def clean_manifest_value(value: object) -> str:
    text = str(value or "").strip()
    if text.lower() in {"", "n/a", "na", "none", "null", "gh scrape unavailable"}:
        return ""
    return text


def split_manifest_tags(value: object) -> list[str]:
    text = clean_manifest_value(value)
    if not text:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def metadata_file_payload(model_dir: Path) -> dict[str, Any]:
    return load_optional_json(model_dir / "metadata" / "metadata.json")

def ensure_sd15_config_repo(models_root: Path, dry_run: bool = False) -> Path:
    """Download only small SD1.5 Diffusers config/tokenizer files, never weights."""
    config_repo_dir = models_root / "Cache" / "hf_configs" / "stable-diffusion-v1-5"
    required = [
        config_repo_dir / "text_encoder" / "config.json",
        config_repo_dir / "unet" / "config.json",
        config_repo_dir / "vae" / "config.json",
    ]
    if all(path.exists() for path in required):
        return config_repo_dir
    if dry_run:
        return config_repo_dir

    print(f"Downloading SD1.5 config-only repo metadata -> {config_repo_dir}")
    config_repo_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        local_dir=str(config_repo_dir),
        local_dir_use_symlinks=False,
        allow_patterns=[
            "model_index.json",
            "scheduler/*.json",
            "tokenizer/*.json",
            "tokenizer/*.txt",
            "tokenizer/*.model",
            "feature_extractor/*.json",
            "text_encoder/config.json",
            "unet/config.json",
            "vae/config.json",
            "safety_checker/config.json",
        ],
        ignore_patterns=[
            "*.safetensors",
            "*.bin",
            "*.ckpt",
            "*.onnx",
            "*.onnx_data",
            "*.msgpack",
            "*.h5",
            "*.pt",
            "*.pth",
            "*/diffusion_pytorch_model*",
            "*/pytorch_model*",
            "*/model.onnx*",
        ],
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("SD1.5 config-only snapshot is incomplete. Missing:\n  " + "\n  ".join(missing))
    return config_repo_dir


def patch_sd15_vae_config(path: Path) -> None:
    if not path.exists() or not path.is_file():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "scaling_factor" not in payload:
            payload["scaling_factor"] = 0.18215
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Patched VAE scaling_factor -> {path}")
    except Exception as exc:
        print(f"WARNING: could not patch VAE config {path}: {exc}")


def hydrate_sd15_onnx_configs_from_config_repo(onnx_dir: Path, models_root: Path) -> None:
    """Copy SD1.5 configs into an ONNX folder when export/package omitted them."""
    config_repo = ensure_sd15_config_repo(models_root, dry_run=False)
    copies = [
        (config_repo / "text_encoder" / "config.json", onnx_dir / "text_encoder" / "config.json"),
        (config_repo / "unet" / "config.json", onnx_dir / "unet" / "config.json"),
        (config_repo / "vae" / "config.json", onnx_dir / "vae_decoder" / "config.json"),
    ]
    optional = [
        (config_repo / "vae" / "config.json", onnx_dir / "vae_encoder" / "config.json"),
        (config_repo / "safety_checker" / "config.json", onnx_dir / "safety_checker" / "config.json"),
    ]
    copied = 0
    for src, dst in copies:
        if not dst.exists():
            if not src.exists():
                raise FileNotFoundError(f"Required config source missing: {src}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
    for src, dst in optional:
        if dst.parent.exists() and not dst.exists() and src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
    for vae_config in (
        onnx_dir / "vae_decoder" / "config.json",
        onnx_dir / "vae_encoder" / "config.json",
        onnx_dir / "vae" / "config.json",
    ):
        patch_sd15_vae_config(vae_config)

    if copied:
        print(f"Hydrated ONNX component configs: copied {copied} file(s) into {onnx_dir}")



def build_download_report_indexes(download_report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """
    Index the downloader report by output folder and output file so cinterforge_dlcs.json
    can include the full spreadsheet/report row for normal downloaded DLC folders.
    """
    index: dict[str, dict[str, Any]] = {}

    for entry in download_report.get("models") or []:
        for key_name in ("output_folder", "output_file"):
            key = normalize_path_key(entry.get(key_name))
            if key:
                index[key] = entry

    return index


def report_entry_is_disabled(entry: dict[str, Any] | None) -> bool:
    """Return True when a downloader report entry is intentionally disabled.

    Category=DISABLED is the spreadsheet-level switch for keeping old rows around
    without emitting or refreshing their DLC payloads.  Honor it even when stale
    folders are still present under Builds/Packs/Built.
    """
    if not entry:
        return False
    row = entry.get("row") or {}
    metadata = entry.get("metadata") or {}
    category = first_non_empty(metadata.get("category"), row.get("Category"))
    return (
        str(entry.get("status") or "").strip().lower() == "disabled"
        or str(entry.get("method") or "").strip().lower() == "disabled"
        or str(category or "").strip().lower() == "disabled"
    )


def disabled_model_ids_from_report(download_report: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for entry in download_report.get("models") or []:
        if report_entry_is_disabled(entry):
            model_id = str(entry.get("model_id") or "").strip()
            if model_id:
                ids.add(model_id)
    return ids


def get_job_dlc_name(job: dict[str, Any]) -> str:
    output_dir = Path(job.get("output_dir") or "")
    try:
        return output_dir.parent.name
    except Exception:
        return ""


def build_bake_plan_indexes(bake_plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """
    Index bake jobs by final model output folder. Those jobs now carry full source
    spreadsheet data for both the base model and the LoRA.
    """
    index: dict[str, dict[str, Any]] = {}

    for job in bake_plan.get("jobs") or []:
        key = normalize_path_key(job.get("output_dir"))
        if key:
            index[key] = job

    return index


def spreadsheet_payload_from_report_entry(entry: dict[str, Any] | None) -> dict[str, Any] | None:
    if not entry:
        return None

    return {
        "row_number": entry.get("row_number"),
        "sheet_raw": entry.get("sheet_raw"),
        "sheet": entry.get("sheet"),
        "bucket": entry.get("bucket"),
        "model_id": entry.get("model_id"),
        "name": entry.get("name"),
        "file_name": entry.get("file_name"),
        "description": entry.get("description"),
        "model_card": entry.get("model_card"),
        "download_url": entry.get("download_url"),
        "repo": entry.get("repo"),
        "output_folder": entry.get("output_folder"),
        "output_file": entry.get("output_file"),
        "status": entry.get("status"),
        "method": entry.get("method"),
        "copied_to": entry.get("copied_to"),
        "error": entry.get("error"),
        "row": entry.get("row") or {},
        "metadata": entry.get("metadata") or {},
    }


def source_payload_from_bake_job(job: dict[str, Any] | None) -> dict[str, Any] | None:
    if not job:
        return None

    source = job.get("source") or {}

    return {
        "job_id": job.get("id"),
        "kind": job.get("kind"),
        "base_name": job.get("base_name"),
        "base_model_id": job.get("base_model_id"),
        "base_path": job.get("base_path"),
        "lora_name": job.get("lora_name"),
        "lora_model_id": job.get("lora_model_id"),
        "lora_path": job.get("lora_path"),
        "output_dir": job.get("output_dir"),
        "base": spreadsheet_payload_from_report_entry(source.get("base")),
        "lora": spreadsheet_payload_from_report_entry(source.get("lora")),
    }


def dlc_payload_root(dlc_dir: Path) -> Path:
    """Return the canonical folder that contains model folders for one DLC.

    Model DLCs are generated directly under Builds/Packs/Built/<DLC>/<model_id>.
    Nested DLC folders are intentionally not supported here.
    """
    return dlc_dir


def generate_dlc_manifest(
    dlc_root: Path = DEFAULT_DLC_ROOT,
    download_report_path: Path | None = None,
    bake_plan_path: Path | None = None,
) -> dict[str, Any]:
    """
    Generate a single manifest for every folder in the root DLC folder.

    Includes:
      - filesystem status and sizes
      - full spreadsheet/download report row for normal model folders
      - full base + LoRA spreadsheet/download report rows for generated ONNX DLCs
    """
    download_report_path = download_report_path or (dlc_root / "_download_report.json")
    bake_plan_path = bake_plan_path or (dlc_root.parent / "_onnx_bake_plan.json")

    download_report = load_optional_json(download_report_path)
    bake_plan = load_optional_json(bake_plan_path)

    download_index = build_download_report_indexes(download_report)
    bake_job_index = build_bake_plan_indexes(bake_plan)
    disabled_model_ids = disabled_model_ids_from_report(download_report)

    dlcs: list[dict[str, Any]] = []

    if dlc_root.exists():
        for dlc_dir in sorted(dlc_root.iterdir(), key=lambda p: p.name.lower()):
            if not dlc_dir.is_dir():
                continue

            dlc_source_rows: list[dict[str, Any]] = []
            model_folders: list[dict[str, Any]] = []
            model_parent = dlc_payload_root(dlc_dir)

            # Direct spreadsheet row for DLC folder itself, if any.
            dlc_report_entry = download_index.get(normalize_path_key(dlc_dir))
            if dlc_report_entry:
                dlc_source_rows.append(spreadsheet_payload_from_report_entry(dlc_report_entry))

            for model_dir in sorted(model_parent.iterdir(), key=lambda p: p.name.lower()):
                if not model_dir.is_dir():
                    continue

                baked_diffusers_dir = model_dir / "baked_diffusers"
                onnx_dir = model_dir / "onnx"

                model_report_entry = download_index.get(normalize_path_key(model_dir))
                if model_dir.name in disabled_model_ids or report_entry_is_disabled(model_report_entry):
                    continue

                bake_job = bake_job_index.get(normalize_path_key(model_dir))

                spreadsheet_source = spreadsheet_payload_from_report_entry(model_report_entry)
                bake_source = source_payload_from_bake_job(bake_job)

                if spreadsheet_source:
                    dlc_source_rows.append(spreadsheet_source)

                if bake_source:
                    for source_key in ("base", "lora"):
                        source_row = bake_source.get(source_key)
                        if source_row:
                            dlc_source_rows.append(source_row)

                packaged_metadata = metadata_file_payload(model_dir)
                model_folders.append({
                    "id": model_dir.name,
                    "name": model_dir.name,
                    "path": str(model_dir),
                    "has_baked_diffusers": has_baked_diffusers_output(baked_diffusers_dir),
                    "has_onnx": has_onnx_output(onnx_dir),
                    "size_bytes": folder_size_bytes(model_dir),
                    "spreadsheet": spreadsheet_source,
                    "onnx_bake": bake_source,
                    "metadata": packaged_metadata,
                    "license_file": str(model_dir / packaged_metadata.get("license_file")) if packaged_metadata.get("license_file") else "",
                    "showcase_image": str(model_dir / packaged_metadata.get("showcase_image")) if packaged_metadata.get("showcase_image") else "",
                })

            # Deduplicate source rows by sheet + row_number + model_id.
            deduped_source_rows: list[dict[str, Any]] = []
            seen: set[str] = set()

            for row in dlc_source_rows:
                if not row:
                    continue
                key = "|".join([
                    str(row.get("sheet_raw") or row.get("sheet") or ""),
                    str(row.get("row_number") or ""),
                    str(row.get("model_id") or ""),
                    str(row.get("name") or ""),
                ])
                if key in seen:
                    continue
                seen.add(key)
                deduped_source_rows.append(row)

            dlcs.append({
                "name": dlc_dir.name,
                "path": str(dlc_dir),
                "model_count": len(model_folders),
                "size_bytes": folder_size_bytes(dlc_dir),
                "spreadsheet_rows": deduped_source_rows,
                "models": model_folders,
            })

    return {
        "generated_by": "bake_onnx_from_plan.py",
        "generated_at_unix": int(time.time()),
        "root": str(dlc_root),
        "download_report": str(download_report_path),
        "bake_plan": str(bake_plan_path),
        "dlc_count": len(dlcs),
        "dlcs": dlcs,
    }


def format_size_label(size_bytes: object) -> str:
    try:
        value = float(size_bytes or 0)
    except Exception:
        value = 0.0

    if value <= 0:
        return ""

    gb = value / (1024 ** 3)
    if gb >= 1:
        return f"{gb:.1f}GB"

    mb = value / (1024 ** 2)
    if mb >= 1:
        return f"{mb:.0f}MB"

    kb = value / 1024
    if kb >= 1:
        return f"{kb:.0f}KB"

    return f"{int(value)}B"


def humanize_model_name(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return "Model"

    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()

    small_words = {"sd", "sdxl", "onnx", "llm", "gguf", "ai", "3d"}
    words = []
    for word in text.split(" "):
        lower = word.lower()
        if lower in small_words:
            words.append(lower.upper() if lower != "3d" else "3D")
        elif len(word) <= 2:
            words.append(word.upper())
        else:
            words.append(word[:1].upper() + word[1:])
    return " ".join(words)


def first_non_empty(*values: object) -> str:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def file_name_from_path(path_value: object) -> str:
    text = str(path_value or "").strip()
    if not text:
        return ""
    try:
        return Path(text).name
    except Exception:
        return text.replace("\\", "/").rstrip("/").split("/")[-1]


def first_existing_file_under(path_value: object, suffixes: tuple[str, ...]) -> str:
    """Return the first matching file under a model folder without changing menu grouping."""
    text = str(path_value or "").strip()
    if not text:
        return ""
    suffixes = tuple(s.lower() for s in suffixes)
    try:
        path = Path(text)
        if path.is_file() and path.name.lower().endswith(suffixes):
            return str(path)
        if path.is_dir():
            for child in sorted(path.rglob("*"), key=lambda c: str(c).lower()):
                if child.is_file() and child.name.lower().endswith(suffixes):
                    return str(child)
    except Exception:
        pass
    return ""


def has_file_under(path_value: object, suffixes: tuple[str, ...]) -> bool:
    return bool(first_existing_file_under(path_value, suffixes))


def _has_spreadsheet_source(model: dict[str, Any]) -> bool:
    spreadsheet = model.get("spreadsheet") or {}
    return bool(
        spreadsheet.get("row_number")
        or spreadsheet.get("model_id")
        or spreadsheet.get("output_file")
        or spreadsheet.get("file_name")
        or spreadsheet.get("row")
    )


def _folder_contains_single_file_lora(model: dict[str, Any]) -> bool:
    """Detect copied LoRA folders that were placed under SDXL Turbo/Lightning.

    These folders often have no spreadsheet row because they are physical copies
    of the canonical SDXL Base LoRA folders.  They must be emitted as style_lora,
    not as sd_model, even though the parent DLC folder contains "SDXL".
    """
    if _has_spreadsheet_source(model):
        return False

    if bool(model.get("has_onnx")) or bool(model.get("has_baked_diffusers")):
        return False

    try:
        path = Path(str(model.get("path") or ""))
    except Exception:
        return False

    if not path.exists() or not path.is_dir():
        return False

    if (path / "model_index.json").exists() or (path / "baked_diffusers" / "model_index.json").exists():
        return False

    model_id = str(model.get("id") or "").strip().lower()
    explicit_base_ids = {
        "stable-diffusion-1-5",
        "stable-diffusion-1-5-amd",
        "stable-diffusion-1-5-ryzen",
        "sdxl-1-0-base",
        "sdxl-turbo",
        "sdxl-turbo-amd",
        "sdxl-lightning-4step",
    }
    if model_id in explicit_base_ids:
        return False

    # A copied LoRA folder should contain a LoRA/checkpoint-looking file, but not
    # a Diffusers repo.  This deliberately ignores the parent DLC name.
    return has_file_under(path, (".safetensors", ".ckpt"))


def model_text_blob(dlc: dict[str, Any], model: dict[str, Any]) -> str:
    spreadsheet = model.get("spreadsheet") or {}
    onnx_bake = model.get("onnx_bake") or {}
    row = spreadsheet.get("row") or {}
    return " ".join([
        str(dlc.get("name") or ""),
        str(model.get("id") or ""),
        str(model.get("name") or ""),
        str(model.get("path") or ""),
        str(spreadsheet.get("model_id") or ""),
        str(spreadsheet.get("name") or ""),
        str(spreadsheet.get("description") or ""),
        str(spreadsheet.get("output_file") or ""),
        str(spreadsheet.get("file_name") or ""),
        str(onnx_bake.get("kind") or ""),
        str(onnx_bake.get("base_model_id") or ""),
        str(onnx_bake.get("base_path") or ""),
        str(row),
    ]).lower()


def base_model_marker_in_text(text: str) -> bool:
    markers = {
        "stable-diffusion-1-5", "v1-5-pruned", "sd_xl_base", "sdxl-1-0-base",
        "sd_xl_turbo", "sdxl-turbo", "sdxl_lightning", "sdxl-lightning", "lightning_4step",
        "sd 1.5 base", "sd15 base", "base model"
    }
    return any(marker in text for marker in markers)


def base_model_marker_in_model(dlc: dict[str, Any], model: dict[str, Any]) -> bool:
    """True only for real base/checkpoint model folders, not LoRA copies inside a base DLC.

    A DLC folder name like "SDXL Turbo" is not enough to classify a child
    safetensors file as an SD model.  The copied SDXL LoRA folders live under
    those DLC folders too, and must remain style_lora rows.
    """
    spreadsheet = model.get("spreadsheet") or {}
    row = spreadsheet.get("row") or {}
    model_id = str(model.get("id") or spreadsheet.get("model_id") or "").strip().lower()
    model_name = str(model.get("name") or spreadsheet.get("name") or "").strip().lower()
    model_path = str(model.get("path") or "").strip().lower()
    output_file = str(spreadsheet.get("output_file") or "").strip().lower()
    file_name = str(spreadsheet.get("file_name") or "").strip().lower()
    description = str(spreadsheet.get("description") or row.get("Description") or "").strip().lower()

    explicit_base_ids = {
        "stable-diffusion-1-5",
        "stable-diffusion-1-5-amd",
        "stable-diffusion-1-5-ryzen",
        "sdxl-1-0-base",
        "sdxl-turbo",
        "sdxl-turbo-amd",
        "sdxl-lightning-4step",
    }
    if model_id in explicit_base_ids:
        return True

    explicit_base_names = (
        "stable diffusion v1.5",
        "sdxl 1.0 base",
        "sdxl turbo",
        "sdxl lightning",
    )
    if any(name in model_name for name in explicit_base_names):
        return True

    base_file_markers = (
        "v1-5-pruned",
        "sd_xl_base",
        "sd_xl_turbo",
        "sdxl_lightning",
        "stable-diffusion-xl-base",
    )
    # Only explicit source filenames may prove this is a base model.  The parent
    # folder/DLC path is intentionally excluded because copied LoRA folders live
    # under names like "SDXL Turbo" and "SDXL Lightning".
    path_blob = " ".join([output_file, file_name])
    if any(marker in path_blob for marker in base_file_markers):
        return True

    if "whole_repo_required" in file_name and any(token in model_id for token in ("stable-diffusion", "sdxl-turbo", "sdxl-lightning")):
        return True

    # Treat a folder as a base only if it looks like a Diffusers repo/checkpoint
    # root, not merely because it contains a LoRA safetensors file.
    try:
        path = Path(str(model.get("path") or ""))
        if (path / "model_index.json").exists() or (path / "baked_diffusers" / "model_index.json").exists():
            return True
    except Exception:
        pass

    if "base model" in description:
        return True

    return False


def entry_load_path(entry: dict[str, Any]) -> str:
    return first_non_empty(
        entry.get("baked_diffusers_dir"),
        entry.get("model_file_path"),
        entry.get("base_path"),
        entry.get("onnx_dir"),
        entry.get("model_path"),
        entry.get("model_output_path"),
    )


def _lora_self_ids(entry: dict[str, Any]) -> set[str]:
    return {
        str(value or "").strip().lower()
        for value in (
            entry.get("id"),
            entry.get("lora_model_id"),
            entry.get("style_lora_id"),
        )
        if str(value or "").strip()
    }


def _path_leaf(value: object) -> str:
    text = str(value or "").replace("\\", "/").strip().lower()
    if not text:
        return ""
    return text.rsplit("/", 1)[-1]


def _base_metadata_points_at_lora(entry: dict[str, Any], base_model_id: object = None, base_path: object = None) -> bool:
    base_id = str(entry.get("base_model_id") if base_model_id is None else base_model_id).strip().lower()
    if base_id and base_id in _lora_self_ids(entry):
        return True

    base_leaf = _path_leaf(entry.get("base_path") if base_path is None else base_path)
    lora_leafs = {
        _path_leaf(entry.get("lora_path")),
        _path_leaf(entry.get("model_file_path")),
        _path_leaf(entry.get("file_name")),
    }
    lora_leafs.discard("")
    if base_leaf and base_leaf in lora_leafs and base_leaf.endswith((".safetensors", ".ckpt")):
        return True

    return False


def _default_base_for_lora_family(family: str) -> dict[str, str]:
    family = str(family or "").strip().lower()
    if family == "sd15":
        return {
            "base_model_id": "stable-diffusion-1-5",
            "base_path": "SD 1.5/stable-diffusion-1-5/v1-5-pruned-emaonly.safetensors",
        }
    if family == "sdxl":
        return {
            "base_model_id": "sdxl-1-0-base",
            "base_path": "SDXL Base/sdxl-1-0-base/sd_xl_base_1.0.safetensors",
        }
    return {"base_model_id": "", "base_path": ""}


def preferred_base_for_lora(entry: dict[str, Any], sd_models: list[dict[str, Any]], target_menu_key: str = "") -> dict[str, str]:
    """Resolve the base model a LoRA should ride on without changing menu buckets."""
    family = str(entry.get("compatible_base_family") or "").lower()
    blob = " ".join([
        str(target_menu_key or ""),
        str(entry.get("dlc_name") or ""),
        str(entry.get("model_bucket") or ""),
        str(entry.get("dlc_path") or ""),
        str(entry.get("model_path") or ""),
        str(entry.get("repo_id") or ""),
    ]).lower()

    if family not in {"sd15", "sdxl"}:
        if "sd 1.5" in blob or "sd1.5" in blob or "sd15" in blob or "stable-diffusion-1-5" in blob:
            family = "sd15"
        elif "sdxl" in blob or "sd_xl" in blob or " xl" in blob:
            family = "sdxl"

    def is_real_base_candidate(model: dict[str, Any]) -> bool:
        text = " ".join([
            str(model.get("id") or ""),
            str(model.get("name") or ""),
            str(model.get("model_path") or ""),
            str(model.get("model_file_path") or ""),
        ]).lower()
        explicit_base_ids = {
            "stable-diffusion-1-5",
            "stable-diffusion-1-5-amd",
            "stable-diffusion-1-5-ryzen",
            "sdxl-1-0-base",
            "sdxl-turbo",
            "sdxl-turbo-amd",
            "sdxl-lightning-4step",
        }
        if str(model.get("id") or "").lower() in explicit_base_ids:
            return True
        if any(marker in text for marker in ("v1-5-pruned", "sd_xl_base", "sd_xl_turbo", "sdxl_lightning", "stable-diffusion-xl-base")):
            return True
        return False

    candidates = [m for m in sd_models if str(m.get("model_family") or "").lower() == family and is_real_base_candidate(m)]
    if not candidates and family == "sdxl":
        candidates = [m for m in sd_models if is_real_base_candidate(m) and "sdxl" in " ".join([str(m.get("id") or ""), str(m.get("name") or ""), str(m.get("model_path") or "")]).lower()]
    if not candidates and family == "sd15":
        candidates = [m for m in sd_models if is_real_base_candidate(m) and ("stable-diffusion-1-5" in str(m.get("id") or "").lower() or "sd15" in " ".join([str(m.get("id") or ""), str(m.get("name") or ""), str(m.get("model_path") or "")]).lower())]
    if not candidates:
        candidates = [m for m in sd_models if is_real_base_candidate(m)]

    def score(model: dict[str, Any]) -> int:
        text = " ".join([str(model.get("id") or ""), str(model.get("name") or ""), str(model.get("dlc_name") or ""), str(model.get("model_path") or ""), str(model.get("model_file_path") or "")]).lower()
        value = 0
        if family == "sd15" and ("stable-diffusion-1-5" in text or "sd15" in text or "sd 1.5" in text):
            value += 1000
        if family == "sdxl" and ("sdxl" in text or "sd_xl" in text):
            value += 500
        if "lightning" in blob or "lightening" in blob:
            if "sdxl-lightning-4step" in text or "sdxl_lightning" in text or "lightning" in text or "lightening" in text:
                value += 2000
            if "turbo" in text:
                value -= 500
        elif "turbo" in blob:
            if "sdxl-turbo" in text or "sd_xl_turbo" in text or "turbo" in text:
                value += 2000
            if "lightning" in text or "lightening" in text:
                value -= 500
        elif "base" in blob:
            if "sdxl-1-0-base" in text or "sd_xl_base" in text or "base" in text:
                value += 2000
            if "turbo" in text or "lightning" in text or "lightening" in text:
                value -= 500
        if model.get("has_baked_diffusers"):
            value += 40
        if model.get("has_onnx"):
            value += 30
        if model.get("model_runtime") == "diffusers-single-file":
            value += 20
        return value

    if not candidates:
        # Do not preserve spreadsheet/plan base metadata for LoRA rows when we
        # cannot match a concrete sd_model row.  Several bake-plan rows use the
        # LoRA id as their own base id, which causes Forge to load the adapter
        # as the image pipeline.  Fall back to the declared family default.
        return _default_base_for_lora_family(family)

    selected = sorted(candidates, key=score, reverse=True)[0]
    selected_base = {
        "base_model_id": str(selected.get("id") or ""),
        "base_path": entry_load_path(selected),
    }
    if _base_metadata_points_at_lora(entry, selected_base.get("base_model_id"), selected_base.get("base_path")):
        return _default_base_for_lora_family(family)
    return selected_base


def apply_lora_base(entry: dict[str, Any], sd_models: list[dict[str, Any]], target_menu_key: str = "") -> dict[str, Any]:
    # For style_lora rows, base_model_id/base_path are runtime routing hints for
    # the real SD/SDXL pipeline.  They must never point back at the LoRA adapter.
    if _base_metadata_points_at_lora(entry):
        entry["base_model_id"] = ""
        entry["base_path"] = ""
        entry["model_base_model_id"] = ""
        entry["model_base_path"] = ""

    base = preferred_base_for_lora(entry, sd_models, target_menu_key)
    if base.get("base_model_id") and not _base_metadata_points_at_lora(entry, base.get("base_model_id"), base.get("base_path")):
        entry["base_model_id"] = base["base_model_id"]
        entry["base_path"] = base.get("base_path", "")
        entry["model_base_model_id"] = base["base_model_id"]
        entry["model_base_path"] = base.get("base_path", "")
    else:
        entry["base_model_id"] = ""
        entry["base_path"] = ""
        entry["model_base_model_id"] = ""
        entry["model_base_path"] = ""
    return entry


def clean_lora_file_name(value: object) -> str:
    text = str(value or "").strip()
    if "|" in text:
        text = text.split("|")[-1].strip()
    return file_name_from_path(text)


def classify_model_runtime(model: dict[str, Any]) -> str:
    if model.get("has_onnx"):
        return "onnx"
    if model.get("has_baked_diffusers"):
        return "diffusers"

    spreadsheet = model.get("spreadsheet") or {}
    file_name = str(spreadsheet.get("file_name") or "").lower()
    path_text = str(model.get("path") or "").lower()

    if file_name.endswith(".gguf") or path_text.endswith(".gguf"):
        return "llm-gguf"
    if file_name.endswith(".onnx") or path_text.endswith(".onnx"):
        return "onnx-file"
    if file_name.endswith((".safetensors", ".ckpt")) or path_text.endswith((".safetensors", ".ckpt")):
        return "diffusers-single-file"

    return "asset"


def classify_model_family(dlc_name: str, model: dict[str, Any]) -> str:
    text = " ".join([
        dlc_name,
        str(model.get("id") or ""),
        str(model.get("name") or ""),
        str((model.get("spreadsheet") or {}).get("description") or ""),
        str((model.get("onnx_bake") or {}).get("kind") or ""),
    ]).lower()

    if "sdxl" in text:
        return "sdxl"
    if "sd 1.5" in text or "sd1.5" in text or "sd15" in text or "stable-diffusion-1-5" in text:
        return "sd15"
    if "llm" in text or "gguf" in text or "smollm" in text:
        return "llm"
    if "upscal" in text or "rembg" in text or "background" in text:
        return "imaging"
    return "model"


def prompt_metadata_from_sources(model: dict[str, Any]) -> dict[str, str]:
    spreadsheet = model.get("spreadsheet") or {}
    onnx_bake = model.get("onnx_bake") or {}
    lora = onnx_bake.get("lora") or spreadsheet or {}
    row = lora.get("row") or spreadsheet.get("row") or {}

    prompt_key = first_non_empty(
        row.get("LoRA Key"),
        row.get("Prompt Key"),
        row.get("Trigger"),
        row.get("Trigger Word"),
        lora.get("prompt_key"),
    )

    file_name = clean_lora_file_name(first_non_empty(
        lora.get("file_name"),
        spreadsheet.get("file_name"),
        file_name_from_path(onnx_bake.get("lora_path")),
        file_name_from_path(spreadsheet.get("output_file")),
    ))

    prompt_injection = first_non_empty(row.get("Prompt Injection"), row.get("prompt_injection"))
    if prompt_injection not in {"+", "-"}:
        prompt_injection = "+" if prompt_key else ""

    descriptor_token = ""
    if prompt_key and file_name:
        descriptor_token = f"{prompt_key}|{file_name}"

    return {
        "prompt_key": prompt_key,
        "prompt_injection": prompt_injection,
        "file_name": file_name,
        "descriptor_token": descriptor_token,
    }



APP_GENERATIVE_MODELS_TEMPLATE_RELATIVE_PATH = Path("Builds/Steam/SteamPipe/PlugIns/generative_models.json")
APP_GENERATIVE_MODELS_WEBAPP_DATA_RELATIVE_PATH = Path("CinterForgeWebApp/data/generative_models.json")
APP_GENERATIVE_MODELS_WEBAPP_COLLECTION_RELATIVE_PATH = Path("CinterForgeWebApp/static/Code/Workspaces/Collection/generative_models.json")



def explicit_model_kind(dlc: dict[str, Any], model: dict[str, Any]) -> str:
    """Return model selection kind using declared spreadsheet/manifest data only."""
    spreadsheet = model.get("spreadsheet") or {}
    row = spreadsheet.get("row") or {}

    candidates = [
        model.get("selection_kind"), model.get("model_kind"), model.get("kind"),
        spreadsheet.get("selection_kind"), spreadsheet.get("model_kind"), spreadsheet.get("kind"),
        row.get("Selection Kind"), row.get("Model Kind"), row.get("Kind"),
    ]
    for value in candidates:
        text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
        if text in {"sd_model", "sd", "image_model", "stable_diffusion"}:
            return "sd_model"
        if text in {"imaging_model", "imaging", "image_operation", "image_editing"}:
            return "imaging_model"
        if text in {"llm", "text_model", "language_model"}:
            return "llm"
        if text in {"style_lora", "lora"}:
            return "style_lora"

    runtime_text = str(model.get("model_runtime") or spreadsheet.get("model_runtime") or row.get("Model Runtime") or "").strip().lower()
    sheet_text = str(spreadsheet.get("sheet") or spreadsheet.get("sheet_raw") or row.get("Sheet") or "").strip().lower()
    if sheet_text == "imaging":
        return "imaging_model"
    if runtime_text in {"gguf", "chatgpt"}:
        return "llm"
    if runtime_text in {"lora", "workflow"}:
        return "style_lora"
    if runtime_text in {"onnx", "diffusers", "diffusers-single-file"}:
        return "sd_model"

    text = declared_model_text(model) if "declared_model_text" in globals() else model_text_blob(dlc, model)
    file_name = clean_lora_file_name(first_non_empty(spreadsheet.get("file_name"), file_name_from_path(spreadsheet.get("output_file")))).lower()
    has_lora_key = bool(first_non_empty(row.get("LoRA Key"), row.get("Prompt Key"), row.get("Trigger"), row.get("Trigger Word")))

    if file_name.endswith(".gguf") or "gguf" in text or "smollm" in text:
        return "llm"

    if has_lora_key or "lora" in text:
        if not base_model_marker_in_model(dlc, model):
            return "style_lora"

    if declared_is_onnx_text(text) if "declared_is_onnx_text" in globals() else ("onnx" in text):
        return "sd_model"

    if file_name.endswith((".safetensors", ".ckpt")):
        return "sd_model" if base_model_marker_in_model(dlc, model) else "style_lora"

    family = declared_family_from_text(text) if "declared_family_from_text" in globals() else ""
    if family in {"sd15", "sdxl"}:
        return "sd_model" if base_model_marker_in_model(dlc, model) else "style_lora"

    return ""


# Declared-data runtime rules.  Do not scan model folders to classify runtime.
def declared_model_text(model: dict[str, Any]) -> str:
    spreadsheet = model.get("spreadsheet") or {}
    row = spreadsheet.get("row") or {}
    return " ".join([
        str(model.get("id") or ""),
        str(model.get("name") or ""),
        str(model.get("path") or ""),
        str(spreadsheet.get("sheet") or ""),
        str(spreadsheet.get("sheet_raw") or ""),
        str(spreadsheet.get("bucket") or ""),
        str(spreadsheet.get("model_id") or ""),
        str(spreadsheet.get("name") or ""),
        str(spreadsheet.get("description") or ""),
        str(spreadsheet.get("model_card") or ""),
        str(spreadsheet.get("download_url") or ""),
        str(spreadsheet.get("repo") or ""),
        str(spreadsheet.get("output_file") or ""),
        str(spreadsheet.get("file_name") or ""),
        str(row.get("Sheet") or ""),
        str(row.get("Model Runtime") or ""),
        str(row.get("Model Family") or ""),
    ]).lower()


def declared_family_from_text(text: str) -> str:
    if "sdxl" in text or "sd xl" in text or "sd_xl" in text or "stable-diffusion-xl" in text:
        return "sdxl"
    if "sd 1.5" in text or "sd1.5" in text or "sd15" in text or "stable-diffusion-1-5" in text or "stable-diffusion-1.5" in text:
        return "sd15"
    return ""


def declared_is_ryzenai_text(text: str) -> bool:
    return "ryzen" in text or "amdnpu" in text


def declared_is_onnx_text(text: str) -> bool:
    return "onnx" in text or "amdgpu" in text or "directml" in text


def declared_is_workflow_model(model: dict[str, Any]) -> bool:
    spreadsheet = model.get("spreadsheet") or {}
    row = spreadsheet.get("row") or {}
    values = [
        model.get("workflow"),
        model.get("model_runtime"),
        model.get("model_family"),
        spreadsheet.get("workflow"),
        spreadsheet.get("model_runtime"),
        spreadsheet.get("model_family"),
        spreadsheet.get("file_name"),
        spreadsheet.get("output_file"),
        row.get("Workflow"),
        row.get("Model Runtime"),
        row.get("Model Family"),
        row.get("File Name"),
        row.get("Output File"),
        row.get("Model URI"),
    ]
    joined = " ".join(str(v or "") for v in values).strip().lower()
    text = (declared_model_text(model) + " " + joined).lower()
    return (
        "workflow.json" in joined
        or "cubemap-panorama" in text
        or ("workflow" in text and "panorama" in text)
    )


def declared_file_name(model: dict[str, Any]) -> str:
    spreadsheet = model.get("spreadsheet") or {}
    value = first_non_empty(spreadsheet.get("file_name"), file_name_from_path(spreadsheet.get("output_file")))
    if "|" in value:
        value = value.split("|")[-1].strip()
    if value.lower() in {"", "na", "n/a", "none", "whole_repo_required"}:
        return ""
    return value


def declared_model_file_path(model_path: str, file_name: str) -> str:
    model_path = str(model_path or "").strip()
    file_name = str(file_name or "").strip()
    if not model_path or not file_name:
        return ""
    if model_path.lower().endswith((".safetensors", ".ckpt", ".onnx", ".gguf")):
        return model_path
    return str(Path(model_path) / file_name)


def dlc_models_relative_path(path_value: str) -> str:
    """Return the canonical path beneath Models used by runtime manifests.

    Producer-side paths may be rooted at Builds/Packs/Built, while runtime
    manifests must remain independent of the source checkout and active Steam
    library location.
    """
    value = str(path_value or "").strip().replace("\\", "/")
    if not value:
        return ""

    marker = "Builds/Packs/Built/"
    marker_index = value.find(marker)
    if marker_index >= 0:
        return value[marker_index + len(marker):]

    marker = "Models/"
    marker_index = value.find(marker)
    if marker_index >= 0:
        return value[marker_index + len(marker):]

    return value.lstrip("/")

def explicit_model_runtime(model: dict[str, Any], model_kind: str) -> str:
    spreadsheet = model.get("spreadsheet") or {}
    row = spreadsheet.get("row") or {}

    explicit_values = [model.get("model_runtime"), spreadsheet.get("model_runtime"), row.get("Model Runtime")]
    text = declared_model_text(model)
    output_file = str(spreadsheet.get("output_file") or "").strip().lower()
    file_name = declared_file_name(model).lower()
    family = declared_family_from_text(text)

    if model_kind == "imaging_model":
        return "imaging"

    # Metadata-only workflow rows show in the LoRA/style menu but do not load as LoRA weights.
    if declared_is_workflow_model(model):
        return "workflow"

    # RyzenAI / AMD NPU repos are component-layout models, not Optimum ONNX
    # folders. Keep them separate so generic ORT never asks for model_index.json.
    if model_kind == "sd_model" and declared_is_ryzenai_text(text):
        return "ryzenai"

    # SD 1.5 is packaged as a complete Diffusers directory.  The spreadsheet
    # may still name the historical root checkpoint, but that file is deliberately
    # removed after the filtered snapshot is installed.
    model_id = str(model.get("id") or spreadsheet.get("model_id") or "").strip().lower()
    model_path = str(model.get("path") or "").replace("\\", "/").rstrip("/").lower()
    if model_kind == "sd_model" and family == "sd15" and (
        model_id in {"stable-diffusion-1-5", "stable-diffusion-v1-5"}
        or model_path.endswith("sd 1.5/stable-diffusion-1-5")
        or model_path.endswith("sd 1.5/stable-diffusion-v1-5")
    ):
        return "diffusers"

    # ONNX is a stronger tab/data declaration than any stale single-file flag.
    # Example: "SDXL ONNX Turbo" is a whole-folder ONNX row even when a copied
    # source row has a safetensors name.
    if model_kind == "sd_model" and (declared_is_onnx_text(text) or output_file.endswith(".onnx") or file_name.endswith(".onnx") or bool(model.get("has_onnx"))):
        return "onnx"

    for value in explicit_values:
        runtime = str(value or "").strip().lower()
        if runtime in {"gguf", "chatgpt", "onnx", "ryzenai", "diffusers", "diffusers-single-file", "lora", "workflow", "none"}:
            return runtime

    if model_kind == "llm":
        if output_file.endswith(".gguf") or file_name.endswith(".gguf"):
            return "gguf"
        return ""

    if model_kind == "style_lora":
        return "lora"

    if model_kind == "sd_model":
        if family in {"sd15", "sdxl"} and (output_file.endswith((".safetensors", ".ckpt")) or file_name.endswith((".safetensors", ".ckpt"))):
            return "diffusers-single-file"
        if bool(model.get("has_baked_diffusers")):
            return "diffusers"
        return "diffusers"

    return ""


def explicit_model_family(model: dict[str, Any], model_kind: str) -> str:
    spreadsheet = model.get("spreadsheet") or {}
    row = spreadsheet.get("row") or {}

    if declared_is_workflow_model(model):
        return "cubemap-panorama"

    for value in [model.get("model_family"), spreadsheet.get("model_family"), row.get("Model Family")]:
        text = str(value or "").strip().lower().replace("-", "").replace("_", "")
        if text in {"llm", "lora", "sd15", "sdxl", "cubemappanorama"}:
            return "cubemap-panorama" if text == "cubemappanorama" else text

    if model_kind == "llm":
        return "llm"
    if model_kind == "imaging_model":
        return "imaging"
    if model_kind == "style_lora":
        return "lora"

    return declared_family_from_text(declared_model_text(model))


def explicit_model_file_path(model: dict[str, Any], runtime: str) -> str:
    spreadsheet = model.get("spreadsheet") or {}
    output_file = str(spreadsheet.get("output_file") or "").strip()
    file_name = declared_file_name(model)
    model_path = str(model.get("path") or "").strip()

    if runtime == "imaging":
        if output_file:
            return output_file
        if file_name:
            return declared_model_file_path(model_path, file_name)
        return model_path

    if runtime == "workflow":
        if output_file and output_file.lower().endswith("workflow.json"):
            return output_file
        return declared_model_file_path(model_path, file_name or "workflow.json")

    if runtime == "gguf":
        if output_file and output_file.lower().endswith(".gguf"):
            return output_file
        if file_name.lower().endswith(".gguf"):
            return declared_model_file_path(model_path, file_name)
        return ""

    if runtime in {"diffusers-single-file", "lora"}:
        if output_file and output_file.lower().endswith((".safetensors", ".ckpt")):
            return output_file
        if file_name.lower().endswith((".safetensors", ".ckpt")):
            return declared_model_file_path(model_path, file_name)
        return ""

    # ONNX and Diffusers folder runtimes load directories, not component files.
    return ""


def project_root_from_path(start: Path | None = None) -> Path:
    """Find the Cinter project root using stable directory markers.

    This is path resolution only. It does not infer model data.
    Expected CinterForge repo layout contains:
      CinterForgeWebApp/static
      CinterForgeServer/cf
    """
    start = (start or Path.cwd()).resolve()

    candidates = [start]
    if start.is_file():
        candidates = [start.parent]
    candidates.extend(candidates[0].parents)

    for candidate in candidates:
        if (candidate / "CinterForgeWebApp" / "static").exists():
            return candidate
        if (candidate / "CinterForgeServer" / "cinter").exists():
            return candidate

    return Path.cwd().resolve()


def template_manifest_output_paths(project_root: Path | None = None) -> list[Path]:
    """Return app-owned generative_models.json output paths.

    generative_models.json is app inventory, not a plugin/template payload.
    Build tooling writes the runtime copy beside generated template cards and
    the source web-app data copy consumed by Hugo/build-time tools.  It must
    not write plugin-local copies or derived Builds/websites/dev data files.
    """
    root = project_root_from_path(project_root)
    return [
        (root / APP_GENERATIVE_MODELS_TEMPLATE_RELATIVE_PATH).resolve(),
        (root / APP_GENERATIVE_MODELS_WEBAPP_DATA_RELATIVE_PATH).resolve(),
        (root / APP_GENERATIVE_MODELS_WEBAPP_COLLECTION_RELATIVE_PATH).resolve(),
    ]





# Keys in generative_models.json that are runtime/local filesystem paths.
# Remote URLs such as Hugging Face model/card URLs are intentionally left alone.
GENERATIVE_MODEL_PATH_KEYS = {
    "dlc_path",
    "model_path",
    "model_output_path",
    "model_file_path",
    "onnx_dir",
    "baked_diffusers_dir",
    "base_path",
    "lora_path",
    "model_base_path",
}

# model_uri can be either a remote URL or a local model folder.  Only local
# model_uri values are rewritten.
GENERATIVE_MODEL_OPTIONAL_PATH_KEYS = {"model_uri"}


def is_remote_uri(value: object) -> bool:
    text = str(value or "").strip().lower()
    return text.startswith(("http://", "https://", "steam://"))


def runtime_model_path(value: object) -> str:
    """Convert build-machine paths to Models-root-relative runtime paths.

    Canonical layout is:
        Builds/Packs/Built/<DLC>/<model>/...

    This intentionally does not support old nested DLC layouts.
    """
    text = str(value or "").strip()
    if not text or is_remote_uri(text):
        return text

    normalized = text.replace("\\", "/")
    while "//" in normalized and not normalized.lower().startswith(("http://", "https://")):
        normalized = normalized.replace("//", "/")

    lower = normalized.lower()
    for marker in ("/builds/models/", "builds/models/", "/models/", "models/"):
        idx = lower.find(marker)
        if idx >= 0:
            normalized = normalized[idx + len(marker):].lstrip("/")
            break

    return "/".join(part for part in normalized.split("/") if part)



def relativize_generative_model_paths(value: Any) -> Any:
    """Recursively rewrite local model paths inside generative_models.json."""
    if isinstance(value, list):
        return [relativize_generative_model_paths(item) for item in value]

    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, child in value.items():
            if isinstance(child, str) and key in GENERATIVE_MODEL_PATH_KEYS:
                out[key] = runtime_model_path(child)
            elif isinstance(child, str) and key in GENERATIVE_MODEL_OPTIONAL_PATH_KEYS and not is_remote_uri(child):
                out[key] = runtime_model_path(child)
            else:
                out[key] = relativize_generative_model_paths(child)
        return out

    return value


def build_generative_model_entry(dlc: dict[str, Any], model: dict[str, Any], selection_kind: str) -> dict[str, Any]:
    dlc_name = str(dlc.get("name") or "").strip()
    spreadsheet = model.get("spreadsheet") or {}
    onnx_bake = model.get("onnx_bake") or {}
    source_lora = onnx_bake.get("lora") or {}
    prompt_meta = prompt_metadata_from_sources(model)
    packaged_metadata = model.get("metadata") or {}
    spreadsheet_row = (spreadsheet.get("row") or {}) if isinstance(spreadsheet, dict) else {}

    model_path = str(model.get("path") or "")
    onnx_dir = str(Path(model_path) / "onnx") if model.get("has_onnx") else ""
    baked_dir = str(Path(model_path) / "baked_diffusers") if model.get("has_baked_diffusers") else ""

    display_name = first_non_empty(
        spreadsheet.get("name"),
        onnx_bake.get("lora_name"),
        source_lora.get("name"),
        model.get("name"),
        model.get("id"),
    )

    family = explicit_model_family(model, selection_kind)
    runtime = explicit_model_runtime(model, selection_kind)
    model_file_path = explicit_model_file_path(model, runtime)
    repo_id = first_non_empty(
        spreadsheet.get("repo"),
        spreadsheet.get("model_card"),
        source_lora.get("repo"),
        source_lora.get("model_card"),
    )
    card_uri = first_non_empty(
        spreadsheet.get("model_card"),
        source_lora.get("model_card"),
        spreadsheet.get("repo"),
        source_lora.get("repo"),
    )
    model_uri = first_non_empty(
        spreadsheet.get("download_url"),
        source_lora.get("download_url"),
        spreadsheet.get("output_file"),
        onnx_bake.get("output_dir"),
        model_path,
    )

    # Runtime contract normalization.  These values are derived from declared
    # spreadsheet/manifest data only.  No folder scanning.
    output_model_path = str(onnx_bake.get("output_dir") or model_path)
    file_name = clean_lora_file_name(prompt_meta["file_name"])

    if runtime == "imaging":
        single_file = bool(model_file_path and Path(model_file_path).suffix)
        onnx_dir = ""
        baked_dir = ""
    elif runtime == "workflow":
        single_file = False
        if not file_name:
            file_name = "workflow.json"
        if not model_file_path:
            model_file_path = declared_model_file_path(model_path, file_name)
        onnx_dir = ""
        baked_dir = ""
    elif runtime == "ryzenai":
        # RyzenAI repos use the AMD NPU component layout. They are not Optimum
        # ONNX folders and should not be loaded by ORTStableDiffusionPipeline.
        single_file = False
        model_file_path = ""
        onnx_dir = ""
        baked_dir = ""
    elif runtime == "onnx":
        # ONNX rows are folder models.  Baked DLCs have an explicit onnx/ subfolder;
        # whole-repo ONNX rows such as AMD GPU/DirectML use the model folder itself.
        single_file = False
        model_file_path = ""
        onnx_dir = str(Path(model_path) / "onnx") if model.get("has_onnx") else output_model_path
        baked_dir = str(Path(model_path) / "baked_diffusers") if model.get("has_baked_diffusers") else ""
    elif runtime == "diffusers-single-file":
        single_file = True
        onnx_dir = ""
        baked_dir = ""
    elif runtime == "lora":
        # Copied LoRA rows are physical copies.  If the source report lacks
        # output_file for the copy, the declared path is model_path/file_name.
        if not model_file_path and file_name.lower().endswith((".safetensors", ".ckpt")):
            model_file_path = declared_model_file_path(model_path, file_name)
        single_file = bool(model_file_path)
        onnx_dir = ""
        baked_dir = ""
    elif runtime == "diffusers":
        single_file = False
        model_file_path = ""
        onnx_dir = ""
        baked_dir = baked_dir or model_path
    else:
        single_file = bool(model_file_path and str(model_file_path).lower().endswith((".safetensors", ".ckpt", ".gguf")))

    entry = {
        "id": str(model.get("id") or ""),
        "name": humanize_model_name(display_name),
        "repo_id": repo_id,
        "file_name": file_name,
        "model_uri": model_uri,
        "card_uri": card_uri,
        "prompt_key": prompt_meta["prompt_key"],
        "prompt_injection": prompt_meta["prompt_injection"],
        "descriptor_token": prompt_meta["descriptor_token"],
        "single_file": single_file,
        "image_size": 1024 if family == "sdxl" else (512 if family == "sd15" else ""),
        "token_count": 77 if family in {"sdxl", "sd15"} else "",
        "available": True,
        "tested": False,
        "size": format_size_label(model.get("size_bytes")),
        "updatable": True,
        "dlc_name": dlc_name,
        "dlc_path": str(dlc.get("path") or ""),
        "model_path": model_path,
        "model_output_path": output_model_path,
        "selection_kind": selection_kind,
        "model_runtime": runtime,
        "model_family": family,
        "model_file_path": model_file_path,
        "model_original_config_path": "",
        "model_source": "generated-dlc-manifest",
        "imaging_operation": str(model.get("id") or "") if selection_kind == "imaging_model" else "",
        "requires_source_image": selection_kind == "imaging_model",
        "category": clean_manifest_value(packaged_metadata.get("category") or spreadsheet_row.get("Category")),
        "description": clean_manifest_value(packaged_metadata.get("display_description") or packaged_metadata.get("description") or spreadsheet_row.get("Enriched Description") or spreadsheet_row.get("Description")),
        "display_description": clean_manifest_value(packaged_metadata.get("display_description") or spreadsheet_row.get("Enriched Description") or spreadsheet_row.get("Description")),
        "tags": packaged_metadata.get("tags") or split_manifest_tags(spreadsheet_row.get("Tags")),
        "license": clean_manifest_value(packaged_metadata.get("license") or spreadsheet_row.get("License")),
        "license_uri": clean_manifest_value(packaged_metadata.get("license_uri") or spreadsheet_row.get("License URI")),
        "license_file": clean_manifest_value(model.get("license_file") or packaged_metadata.get("license_file")),
        "readme_uri": clean_manifest_value(packaged_metadata.get("readme_uri") or spreadsheet_row.get("Readme URI")),
        "showcase_image": clean_manifest_value(model.get("showcase_image") or packaged_metadata.get("showcase_image")),
        "showcase_image_uri": clean_manifest_value(packaged_metadata.get("showcase_image_uri") or spreadsheet_row.get("Showcase Image URI")),
        "source": clean_manifest_value(packaged_metadata.get("source") or spreadsheet_row.get("Source")),
        "last_modified": clean_manifest_value(packaged_metadata.get("last_modified") or spreadsheet_row.get("Last Modified")),
        "engagement": clean_manifest_value(packaged_metadata.get("engagement") or spreadsheet_row.get("Engagement")),
        "has_onnx": bool(model.get("has_onnx")),
        "has_baked_diffusers": bool(model.get("has_baked_diffusers")),
        "onnx_dir": onnx_dir,
        "baked_diffusers_dir": baked_dir,
        "base_model_id": str(onnx_bake.get("base_model_id") or ""),
        "base_path": str(onnx_bake.get("base_path") or ""),
        "lora_model_id": str(onnx_bake.get("lora_model_id") or spreadsheet.get("model_id") or ""),
        "lora_path": str(onnx_bake.get("lora_path") or spreadsheet.get("output_file") or ""),
    }

    if runtime == "workflow":
        workflow_name = first_non_empty(spreadsheet.get("workflow"), (spreadsheet.get("row") or {}).get("Workflow"), "cubemap-panorama")
        backend_model_id = first_non_empty(
            spreadsheet.get("backend_model_id"),
            (spreadsheet.get("row") or {}).get("Backend Model Id"),
            entry.get("base_model_id"),
            "sdxl-1-0-base",
        )
        entry.update({
            "repo_id": "",
            "card_uri": "",
            "model_uri": "",
            "model_runtime": "workflow",
            "model_family": "cubemap-panorama",
            "workflow": workflow_name or "cubemap-panorama",
            "requires_source_image": False,
            "can_generate_source_image": True,
            "backend_model_id": backend_model_id,
            "backend_inpaint_model_id": first_non_empty(spreadsheet.get("backend_inpaint_model_id"), (spreadsheet.get("row") or {}).get("Backend Inpaint Model Id")),
            "output_width": 2048,
            "output_height": 1024,
            "face_size": 1024,
            "compatible_base_family": "sdxl",
            "base_model_id": first_non_empty(entry.get("base_model_id"), backend_model_id),
            "lora_path": "",
            "model_file_path": first_non_empty(entry.get("model_file_path"), declared_model_file_path(model_path, "workflow.json")),
            "single_file": False,
        })

    if selection_kind == "style_lora":
        entry["lora_model_id"] = first_non_empty(entry.get("lora_model_id"), entry.get("id"))
        if _base_metadata_points_at_lora(entry):
            entry["base_model_id"] = ""
            entry["base_path"] = ""
            entry["model_base_model_id"] = ""
            entry["model_base_path"] = ""
        if runtime == "workflow":
            # This row appears in the LoRA menu, but it is not adapter weights.
            # Never let generated JSON point lora_path at workflow.json.
            entry["lora_path"] = ""
            entry["single_file"] = False
            entry["model_runtime"] = "workflow"
            entry["model_family"] = "cubemap-panorama"
            entry["file_name"] = "workflow.json"
            entry["model_file_path"] = first_non_empty(entry.get("model_file_path"), declared_model_file_path(model_path, "workflow.json"))
        else:
            entry["lora_path"] = first_non_empty(entry.get("lora_path"), entry.get("model_file_path"))
            entry["model_file_path"] = first_non_empty(entry.get("model_file_path"), entry.get("lora_path"))
            entry["single_file"] = bool(entry.get("model_file_path") or entry.get("lora_path"))
    else:
        # Base/image/text model rows must not masquerade as LoRA rows.
        entry["lora_model_id"] = ""
        entry["lora_path"] = ""

    return entry



def _none_lora_entry() -> dict[str, Any]:
    return {
        "id": "none",
        "name": "No LoRA",
        "selection_kind": "style_lora",
        "model_runtime": "none",
        "model_family": "lora",
        "available": True,
        "tested": True,
        "size": "0B",
        "updatable": False,
        "model_source": "generated-default",
        "lora_path": "",
        "model_file_path": "",
        "default": True,
    }


def _bucket_key_label_from_dlc(dlc_name: str, kind: str, family_hint: str = "") -> tuple[str, str, int]:
    """Map the on-disk DLC organization into stable menu buckets.

    The UI parser already renders one heading per bucket.  Keeping buckets close
    to the DLC folder names makes the generated menu usable again without
    hard-coding the final JSON.
    """
    raw = str(dlc_name or "").strip()
    text = raw.lower()
    family = str(family_hint or "").lower()

    if kind == "llm":
        return "llms", "LLMs", 900

    prefix = "Style LoRAs" if kind == "style_lora" else "SD Models"

    if "sd 1.5" in text or "sd1.5" in text or "sd15" in text or family == "sd15":
        return ("sd15_loras" if kind == "style_lora" else "sd15_models"), f"{prefix} / SD 1.5", 100

    if "sdxl" in text or family == "sdxl":
        if "lightning" in text or "lightening" in text:
            return ("sdxl_lightning_loras" if kind == "style_lora" else "sdxl_lightning_models"), f"{prefix} / SDXL Lightning", 320
        if "turbo" in text:
            return ("sdxl_turbo_loras" if kind == "style_lora" else "sdxl_turbo_models"), f"{prefix} / SDXL Turbo", 300
        if "base" in text:
            return ("sdxl_base_loras" if kind == "style_lora" else "sdxl_base_models"), f"{prefix} / SDXL Base", 280
        return ("sdxl_other_loras" if kind == "style_lora" else "sdxl_other_models"), f"{prefix} / SDXL Other", 340

    safe = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_") or "other"
    order = 800 if kind == "style_lora" else 700
    return f"{kind}_{safe}", f"{prefix} / {raw or 'Other'}", order


def _entry_source_family(dlc_name: str, model: dict[str, Any], entry: dict[str, Any]) -> str:
    family = str(entry.get("model_family") or "").strip().lower()
    if family in {"sd15", "sdxl"}:
        return family
    try:
        guessed = classify_model_family(dlc_name, model)
        if guessed in {"sd15", "sdxl"}:
            return guessed
    except Exception:
        pass
    joined = " ".join([
        str(dlc_name or ""),
        str(entry.get("base_model_id") or ""),
        str(entry.get("base_path") or ""),
        str(entry.get("lora_path") or ""),
        str(entry.get("model_path") or ""),
        str(entry.get("repo_id") or ""),
    ]).lower()
    if "stable-diffusion-1-5" in joined or "sd 1.5" in joined or "sd1.5" in joined or "sd15" in joined:
        return "sd15"
    if "sdxl" in joined or "sd_xl" in joined or "xl" in joined:
        return "sdxl"
    return family


def _bucket_sort_tuple(bucket: dict[str, Any]) -> tuple[int, str]:
    try:
        order = int(bucket.get("order", 999))
    except Exception:
        order = 999
    return order, str(bucket.get("name") or bucket.get("key") or "")


def _lora_identity(entry: dict[str, Any]) -> str:
    """Stable key used to merge copied LoRA folders with canonical metadata."""
    for value in (
        entry.get("id"),
        entry.get("lora_model_id"),
        entry.get("file_name"),
        file_name_from_path(entry.get("lora_path")),
        file_name_from_path(entry.get("model_file_path")),
    ):
        text = str(value or "").strip().lower()
        if text:
            return text
    return ""


def _lora_metadata_score(entry: dict[str, Any]) -> int:
    score = 0
    for key in ("repo_id", "card_uri", "model_uri", "prompt_key", "descriptor_token", "file_name"):
        if str(entry.get(key) or "").strip():
            score += 10
    if str(entry.get("lora_path") or "").strip():
        score += 5
    if str(entry.get("dlc_name") or "").strip().lower() == "sdxl base":
        score += 20
    if str(entry.get("dlc_name") or "").strip().lower() == "sd 1.5":
        score += 20
    return score


def _build_canonical_lora_index(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for entry in entries:
        keys = {
            _lora_identity(entry),
            str(entry.get("id") or "").strip().lower(),
            clean_lora_file_name(first_non_empty(entry.get("file_name"), entry.get("lora_path"), entry.get("model_file_path"))).lower(),
        }
        for key in {k for k in keys if k}:
            current = index.get(key)
            if current is None or _lora_metadata_score(entry) > _lora_metadata_score(current):
                index[key] = entry
    return index


def _enrich_lora_from_canonical(entry: dict[str, Any], canonical_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Fill copied LoRA rows from the canonical downloaded row, preserving grouping."""
    if str(entry.get("model_runtime") or "").strip().lower() == "workflow" or str(entry.get("model_family") or "").strip().lower() == "cubemap-panorama":
        entry["model_runtime"] = "workflow"
        entry["model_family"] = "cubemap-panorama"
        entry["file_name"] = "workflow.json"
        entry["lora_path"] = ""
        entry["single_file"] = False
        entry["workflow"] = first_non_empty(entry.get("workflow"), "cubemap-panorama")
        entry["requires_source_image"] = bool(entry.get("requires_source_image", False))
        entry["can_generate_source_image"] = bool(entry.get("can_generate_source_image", True))
        entry["output_width"] = int(entry.get("output_width") or 2048)
        entry["output_height"] = int(entry.get("output_height") or 1024)
        entry["face_size"] = int(entry.get("face_size") or 1024)
        return entry

    physical_lora_path = first_non_empty(entry.get("lora_path"), entry.get("model_file_path"))
    keys = [
        _lora_identity(entry),
        str(entry.get("id") or "").strip().lower(),
        clean_lora_file_name(first_non_empty(entry.get("file_name"), entry.get("lora_path"), entry.get("model_file_path"))).lower(),
    ]
    canonical = None
    for key in keys:
        if key and key in canonical_index:
            canonical = canonical_index[key]
            break

    if canonical and canonical is not entry:
        for key in (
            "name", "repo_id", "card_uri", "model_uri", "prompt_key",
            "prompt_injection", "descriptor_token", "file_name", "lora_model_id",
        ):
            if not str(entry.get(key) or "").strip() and str(canonical.get(key) or "").strip():
                entry[key] = canonical.get(key)

    entry["lora_model_id"] = first_non_empty(entry.get("lora_model_id"), entry.get("id"))

    declared_copy_path = ""
    file_name = clean_lora_file_name(entry.get("file_name"))
    model_path = str(entry.get("model_path") or "").strip()
    if file_name.lower().endswith((".safetensors", ".ckpt")) and model_path:
        declared_copy_path = str(Path(model_path) / file_name)

    entry["lora_path"] = first_non_empty(physical_lora_path, entry.get("lora_path"), entry.get("model_file_path"), declared_copy_path)
    entry["model_file_path"] = first_non_empty(entry.get("model_file_path"), entry.get("lora_path"))

    if not str(entry.get("file_name") or "").strip():
        entry["file_name"] = clean_lora_file_name(first_non_empty(entry.get("lora_path"), entry.get("model_file_path")))

    if not str(entry.get("descriptor_token") or "").strip() and str(entry.get("prompt_key") or "").strip() and str(entry.get("file_name") or "").strip():
        entry["descriptor_token"] = f"{entry['prompt_key']}|{entry['file_name']}"
        if not str(entry.get("prompt_injection") or "").strip():
            entry["prompt_injection"] = "+"

    if entry.get("model_runtime") == "workflow":
        entry["model_family"] = "cubemap-panorama"
        entry["file_name"] = "workflow.json"
        entry["lora_path"] = ""
        entry["single_file"] = False
    else:
        entry["single_file"] = bool(str(entry.get("file_name") or "").strip())
    return entry



def validate_generative_models_payload(payload: dict[str, Any]) -> list[str]:
    """Validate the generated Forge AI manifest using the frontend contract.

    This is intentionally strict.  It does not infer missing paths or repair
    malformed rows.  Invalid rows should either be skipped with diagnostics
    before this point, or fixed in the source spreadsheet/DLC manifest.
    """
    errors: list[str] = []
    defaults = payload.get("defaults") or {}
    buckets = payload.get("buckets") or []

    seen: dict[str, dict[str, Any]] = {}
    sd_ids: set[str] = set()
    llm_ids: set[str] = set()
    imaging_ids: set[str] = set()

    for bucket in buckets:
        bucket_name = str(bucket.get("name") or bucket.get("key") or "<unnamed>").strip()
        for row in bucket.get("models") or []:
            row_id = str(row.get("id") or "").strip()
            label = f"bucket {bucket_name!r} row {row_id or row.get('name') or '<missing id>'!r}"
            kind = str(row.get("selection_kind") or "").strip()
            runtime = str(row.get("model_runtime") or "").strip()

            if not row_id:
                errors.append(f"{label} missing required field 'id'.")
                continue
            if not kind:
                errors.append(f"{label} missing required field 'selection_kind'.")
                continue
            if not runtime:
                errors.append(f"{label} missing required field 'model_runtime'.")
                continue

            key = f"{kind}:{row_id}"
            if key in seen:
                errors.append(f"{label} duplicates {key!r}.")
            seen[key] = row

            if kind == "sd_model":
                sd_ids.add(row_id)
                if runtime == "diffusers-single-file" and not str(row.get("model_file_path") or "").strip():
                    errors.append(f"{label} runtime diffusers-single-file missing 'model_file_path'.")
                if runtime == "onnx" and not str(row.get("onnx_dir") or "").strip():
                    errors.append(f"{label} runtime onnx missing 'onnx_dir'.")
                if runtime == "ryzenai" and not str(row.get("model_path") or "").strip():
                    errors.append(f"{label} runtime ryzenai missing 'model_path'.")

            elif kind == "imaging_model":
                imaging_ids.add(row_id)
                if runtime != "imaging":
                    errors.append(f"{label} imaging_model has unsupported runtime {runtime!r}.")
                if not str(row.get("imaging_operation") or "").strip():
                    errors.append(f"{label} missing required field 'imaging_operation'.")
                if not str(row.get("model_path") or row.get("model_file_path") or "").strip():
                    errors.append(f"{label} missing required model path.")

            elif kind == "llm":
                llm_ids.add(row_id)
                if runtime == "gguf" and not str(row.get("model_file_path") or "").strip():
                    errors.append(f"{label} runtime gguf missing 'model_file_path'.")

            elif kind == "style_lora":
                if row_id == "none" or runtime == "none":
                    continue
                if runtime == "workflow":
                    if not str(row.get("model_file_path") or "").strip():
                        errors.append(f"{label} workflow row missing 'model_file_path'.")
                    continue
                if runtime != "lora":
                    errors.append(f"{label} style_lora has unsupported runtime {runtime!r}.")
                    continue
                if not str(row.get("lora_path") or row.get("model_file_path") or "").strip():
                    errors.append(f"{label} missing required field 'lora_path' or 'model_file_path'.")
                base_id = str(row.get("base_model_id") or row.get("model_base_model_id") or "").strip()
                base_path = str(row.get("base_path") or row.get("model_base_path") or "").strip()
                if not base_id:
                    errors.append(f"{label} missing required field 'base_model_id'.")
                if not base_path:
                    errors.append(f"{label} missing required field 'base_path'.")
            else:
                errors.append(f"{label} has unsupported selection_kind {kind!r}.")

    default_sd = str(defaults.get("sd_model_id") or "").strip()
    default_llm = str(defaults.get("llm_model_id") or "").strip()
    if default_sd and default_sd not in sd_ids:
        errors.append(f"defaults.sd_model_id {default_sd!r} does not reference an emitted sd_model row.")
    if default_llm and default_llm not in llm_ids:
        errors.append(f"defaults.llm_model_id {default_llm!r} does not reference an emitted llm row.")

    return errors


def generate_generative_models_manifest(dlc_manifest: dict[str, Any]) -> dict[str, Any]:
    sd_models: list[dict[str, Any]] = []
    llms: list[dict[str, Any]] = []
    imaging_models: list[dict[str, Any]] = []
    loras: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    bucket_map: dict[str, dict[str, Any]] = {}

    def dlc_bucket_key(name: str) -> str:
        safe = re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_") or "other"
        return f"dlc_{safe}"

    def dlc_bucket_order(name: str) -> int:
        text = str(name or "").lower()
        if "imaging" in text:
            return 80
        if "sd 1.5" in text or "sd1.5" in text or "sd15" in text:
            return 100
        if "sdxl" in text and "base" in text:
            return 200
        if "sdxl" in text and "turbo" in text:
            return 220
        if "sdxl" in text and ("lightning" in text or "lightening" in text):
            return 240
        if "smollm" in text or "llm" in text:
            return 900
        return 500

    def add_to_bucket(entry: dict[str, Any], bucket_key: str, bucket_name: str, kind: str, order: int) -> None:
        bucket = bucket_map.get(bucket_key)
        if bucket is None:
            bucket = {"name": bucket_name, "key": bucket_key, "kind": kind, "order": order, "models": []}
            bucket_map[bucket_key] = bucket
        elif bucket.get("kind") != kind:
            bucket["kind"] = "mixed"
        bucket["models"].append(entry)

    # Always expose No LoRA first as its own stable section.
    add_to_bucket(_none_lora_entry(), "style_lora_none", "No LoRA", "style_lora", 50)

    # First pass: classify and normalize every DLC model. Do not add style
    # LoRAs to buckets yet; they need the SD base lookup that is built from all
    # sd_model entries.
    pending_loras: list[tuple[dict[str, Any], str, str]] = []
    emitted_sd_ids: set[str] = set()

    for dlc in dlc_manifest.get("dlcs") or []:
        dlc_name = str(dlc.get("name") or "")
        for model in dlc.get("models") or []:
            model_id = str(model.get("id") or "").strip()
            if not model_id or model_id.lower() in {"model", "item"}:
                continue

            kind = explicit_model_kind(dlc, model)
            if not kind:
                skipped.append({"id": model_id, "dlc": dlc_name, "reason": "could not classify model after explicit fields and DLC path fallback"})
                continue

            entry = build_generative_model_entry(dlc, model, kind)
            source_family = _entry_source_family(dlc_name, model, entry)

            entry["menu_group"] = dlc_name

            if kind == "imaging_model":
                if entry.get("model_runtime") != "imaging":
                    raise ValueError(f"Imaging model {model_id!r} must declare runtime 'imaging'.")
                if not entry.get("model_path") and not entry.get("model_file_path"):
                    raise ValueError(f"Imaging model {model_id!r} has no generated model path.")
                entry["model_family"] = "imaging"
                entry["imaging_operation"] = model_id
                entry["requires_source_image"] = True
                imaging_models.append(entry)
                add_to_bucket(entry, dlc_bucket_key(dlc_name), dlc_name or "AI Image Editing", "imaging_model", dlc_bucket_order(dlc_name))

            elif kind == "llm":
                # CinterForge production LLM menu is local-only again. Cloud ChatGPT
                # rows are intentionally not emitted by this bake path.
                if entry.get("model_runtime") != "gguf":
                    skipped.append({"id": model_id, "dlc": dlc_name, "reason": "non-local llm runtime omitted"})
                    continue
                if not entry.get("model_file_path"):
                    skipped.append({"id": model_id, "dlc": dlc_name, "reason": "local llm missing .gguf path"})
                    continue
                entry["model_family"] = "llm"
                llms.append(entry)
                add_to_bucket(entry, dlc_bucket_key(dlc_name), dlc_name or "LLMs", "llm", dlc_bucket_order(dlc_name))

            elif kind == "sd_model":
                if not entry.get("model_runtime"):
                    skipped.append({"id": model_id, "dlc": dlc_name, "reason": "sd_model missing runtime after fallback classification"})
                    continue
                if source_family in {"sd15", "sdxl"}:
                    entry["model_family"] = source_family
                elif entry.get("model_family") not in {"sd15", "sdxl"}:
                    entry["model_family"] = classify_model_family(dlc_name, model)

                # A logical SD model id is a single selectable runtime model.
                # Some DLCs physically copy the same auxiliary/base model into
                # multiple product folders (for example Turbo + Lightning).
                # Those copies must not become duplicate menu rows.  Keep the
                # first manifest-declared row as the authoritative runtime row
                # and record subsequent physical copies in diagnostics.  The
                # final validator remains strict and will still reject any
                # ambiguity that reaches the emitted payload.
                sd_key = model_id.lower()
                if sd_key in emitted_sd_ids:
                    skipped.append({
                        "id": model_id,
                        "dlc": dlc_name,
                        "reason": "duplicate sd_model id; omitted copied/shared row from Forge model menu",
                    })
                    continue
                emitted_sd_ids.add(sd_key)

                sd_models.append(entry)
                add_to_bucket(entry, dlc_bucket_key(dlc_name), dlc_name or "Models", "sd_model", dlc_bucket_order(dlc_name))

            elif kind == "style_lora":
                if entry.get("model_runtime") != "lora":
                    entry["model_runtime"] = "lora"
                entry["model_family"] = "lora"
                entry["compatible_base_family"] = source_family
                entry["model_file_path"] = entry.get("lora_path", "") or entry.get("model_file_path", "")
                pending_loras.append((entry, dlc_name, source_family))

            else:
                raise ValueError(f"Unsupported selection kind {kind!r} for model {model_id!r}.")

    # Second pass: resolve base model metadata for each LoRA while keeping it in
    # the same DLC group as its physical DLC folder.
    canonical_lora_index = _build_canonical_lora_index([entry for entry, _dlc_name, _source_family in pending_loras])
    emitted_lora_ids: set[str] = set()

    for entry, dlc_name, source_family in pending_loras:
        _enrich_lora_from_canonical(entry, canonical_lora_index)
        apply_lora_base(entry, sd_models, dlc_bucket_key(dlc_name))

        runtime = str(entry.get("model_runtime") or "").strip().lower()
        lora_path = str(entry.get("lora_path") or entry.get("model_file_path") or "").strip()
        model_id = str(entry.get("id") or "").strip()

        # Strict menu contract:
        #   - workflow rows are allowed to carry workflow.json in model_file_path
        #   - real LoRA rows must carry an explicit adapter path
        # Do not emit placeholder/copied DLC folders as selectable LoRAs.  They
        # will fail frontend validation and later runtime loading.  Keep them in
        # diagnostics so the spreadsheet/bake source can be corrected.
        if runtime == "lora" and not lora_path:
            skipped.append({
                "id": model_id,
                "dlc": dlc_name,
                "reason": "style_lora missing lora_path/model_file_path; omitted from Forge model menu",
            })
            continue

        if runtime == "lora":
            base_model_id = str(entry.get("base_model_id") or entry.get("model_base_model_id") or "").strip()
            base_path = str(entry.get("base_path") or entry.get("model_base_path") or "").strip()
            if not base_model_id or not base_path:
                skipped.append({
                    "id": model_id,
                    "dlc": dlc_name,
                    "reason": "style_lora missing base_model_id/base_path; omitted from Forge model menu",
                })
                continue

        # One model id must resolve to exactly one manifest row.  Copied SDXL
        # style folders in Turbo/Lightning currently reuse the same ids as the
        # canonical SDXL Base rows, which makes strict frontend lookup ambiguous.
        # Keep the first valid row and report later duplicates for bake/data
        # cleanup instead of emitting ambiguous choices.
        lora_key = model_id.lower()
        if lora_key in emitted_lora_ids:
            skipped.append({
                "id": model_id,
                "dlc": dlc_name,
                "reason": "duplicate style_lora id; omitted duplicate copied row from Forge model menu",
            })
            continue
        emitted_lora_ids.add(lora_key)

        loras.append(entry)
        add_to_bucket(entry, dlc_bucket_key(dlc_name), dlc_name or "LoRAs", "style_lora", dlc_bucket_order(dlc_name))

    buckets = []
    for bucket in sorted(bucket_map.values(), key=_bucket_sort_tuple):
        if not bucket.get("models"):
            continue
        clean = dict(bucket)
        clean.pop("order", None)
        buckets.append(clean)

    payload = {
        "schema_version": "3.2",
        "generated_by": "bake_onnx_from_plan.py",
        "generated_at_unix": int(time.time()),
        "source_manifest": "cinterforge_dlcs.json",
        "defaults": {
            "sd_model_id": ("stable-diffusion-1-5" if any(m.get("id") == "stable-diffusion-1-5" for m in sd_models) else (sd_models[0]["id"] if sd_models else "")),
            "llm_model_id": llms[0]["id"] if llms else "",
            "style_lora_id": "none",
        },
        "buckets": buckets,
        "diagnostics": {
            "counts": {
                "sd_models": len(sd_models),
                "llms": len(llms),
                "imaging_models": len(imaging_models),
                "style_loras": len(loras),
                "sdxl_lora_menu_copies": 0,
                "buckets": len(buckets),
                "skipped": len(skipped),
            },
            "skipped": skipped,
        },
    }

    if not llms:
        print("WARNING: no local LLMs were emitted into generative_models.json.")

    # Final runtime JSON must be portable: no developer-machine absolute paths,
    # no Builds/ prefix, and no generated hand-edits.
    payload = relativize_generative_model_paths(payload)

    validation_errors = validate_generative_models_payload(payload)
    if validation_errors:
        message = "generated generative_models.json validation failed:\n" + "\n".join(
            f"  {idx + 1}. {err}" for idx, err in enumerate(validation_errors)
        )
        raise ValueError(message)

    return payload


def write_generative_models_manifest(dlc_manifest: dict[str, Any], output_path: Path | None = None) -> Path:
    payload = generate_generative_models_manifest(dlc_manifest)

    project_root = project_root_from_path(output_path or DEFAULT_DLC_ROOT)
    paths = template_manifest_output_paths(project_root)
    if output_path is not None:
        requested = (project_root / output_path).resolve() if not output_path.is_absolute() else output_path.resolve()
        if requested not in paths:
            print(f"Ignoring unsupported generative_models.json output path: {requested}")

    print(f"generative_models.json project_root: {project_root}")
    print(f"generative_models.json primary_runtime_path: {paths[0]}")
    if len(paths) > 1:
        print(f"generative_models.json webapp_data_path: {paths[1]}")

    written: list[Path] = []
    seen: set[str] = set()
    data = json.dumps(payload, indent=2)

    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf-8")
        written.append(path)
        print(f"Wrote generative model manifest: {path}")

    counts = payload.get("diagnostics", {}).get("counts", {})
    print(
        "generative_models.json counts: "
        f"sd_models={counts.get('sd_models', 0)}, "
        f"llms={counts.get('llms', 0)}, "
        f"style_loras={counts.get('style_loras', 0)}, "
        f"skipped={counts.get('skipped', 0)}"
    )

    return written[0]

def write_dlc_manifest(
    dlc_root: Path = DEFAULT_DLC_ROOT,
    download_report_path: Path | None = None,
    bake_plan_path: Path | None = None,
) -> Path:
    dlc_root.mkdir(parents=True, exist_ok=True)
    download_report_path = download_report_path or (dlc_root / "_download_report.json")
    download_report = load_optional_json(download_report_path)
    if PANO_WORKFLOW_FOLDER in disabled_model_ids_from_report(download_report):
        print("Skipped pano config copy: cinterforge-cubemap-panorama is Category=DISABLED")
    else:
        copy_pano_generate_json_to_dlc(dlc_root)
    ensure_sd15_diffusers_snapshot(dlc_root)
    manifest_path = dlc_root / "cinterforge_dlcs.json"
    manifest = generate_dlc_manifest(
        dlc_root=dlc_root,
        download_report_path=download_report_path,
        bake_plan_path=bake_plan_path,
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote DLC manifest: {manifest_path}")
    write_generative_models_manifest(manifest)
    return manifest_path


def get_job_dlc_name(job: dict[str, Any]) -> str:
    output_dir = Path(job.get("output_dir") or "")
    # output_dir is Builds/Packs/Built/<DLC Name>/<model_id> in current builds
    try:
        return output_dir.parent.name
    except Exception:
        return ""


def filter_jobs_by_dlc(jobs: list[dict[str, Any]], dlc_name: str) -> list[dict[str, Any]]:
    requested = (dlc_name or "").strip().lower()
    if not requested:
        return jobs

    if not jobs:
        return []

    filtered = [
        job for job in jobs
        if get_job_dlc_name(job).lower() == requested
    ]

    if not filtered:
        # Non-ONNX DLC selections legitimately have no bake jobs.
        if not (requested.startswith("sd 1.5 onnx") or requested.startswith("sdxl onnx")):
            return []

        available = sorted({get_job_dlc_name(job) for job in jobs if get_job_dlc_name(job)})
        print("\nAvailable ONNX DLC names:")
        for name in available:
            print(f"  {name}")
        fail(f"No bake jobs matched --only-dlc/--force-dlc exactly: {dlc_name}")

    return filtered


def force_delete_dlc_outputs(jobs: list[dict[str, Any]], dlc_root: Path, dlc_name: str, dry_run: bool) -> None:
    requested = (dlc_name or "").strip()
    if not requested:
        return

    matching_dlc_dirs = sorted({
        Path(job["output_dir"]).parent
        for job in jobs
        if get_job_dlc_name(job).lower() == requested.lower()
    })

    if not matching_dlc_dirs:
        fail(f"No matching DLC folders found for force update: {dlc_name}")

    for dlc_dir in matching_dlc_dirs:
        try:
            dlc_dir.relative_to(dlc_root)
        except ValueError:
            fail(f"Refusing to delete folder outside DLC root: {dlc_dir}")

        if dry_run:
            print(f"DRY RUN: would delete DLC output folder: {dlc_dir}")
        else:
            if dlc_dir.exists():
                print(f"FORCE DLC: deleting existing DLC output folder: {dlc_dir}")
                shutil.rmtree(dlc_dir)


def get_optimum_command(
    baked_diffusers_dir: Path,
    onnx_dir: Path,
    optimum_task: str,
) -> list[str]:
    optimum_cli = shutil.which("optimum-cli")

    if optimum_cli:
        return [
            optimum_cli,
            "export",
            "onnx",
            "--library",
            "diffusers",
            "--model",
            str(baked_diffusers_dir),
            "--task",
            optimum_task,
            str(onnx_dir),
        ]

    return [
        sys.executable,
        "-m",
        "optimum.commands.optimum_cli",
        "export",
        "onnx",
        "--library",
        "diffusers",
        "--model",
        str(baked_diffusers_dir),
        "--task",
        optimum_task,
        str(onnx_dir),
    ]


def run_optimum_export(cmd: list[str]) -> None:
    env = os.environ.copy()
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    subprocess.run(cmd, check=True, env=env)


def load_pipeline(kind: str, base_path: Path, dtype):
    if kind == "sdxl":
        from diffusers import StableDiffusionXLPipeline
        pipe_cls = StableDiffusionXLPipeline
    else:
        from diffusers import StableDiffusionPipeline
        pipe_cls = StableDiffusionPipeline

    common_kwargs = {
        "torch_dtype": dtype,
        "local_files_only": True,
    }

    if kind == "sd15":
        common_kwargs["safety_checker"] = None

    if base_path.is_file():
        if kind == "sd15":
            raise RuntimeError(
                "SD 1.5 ONNX baking requires the packaged Diffusers directory, "
                "not a single checkpoint file."
            )
        return pipe_cls.from_single_file(str(base_path), **common_kwargs)

    return pipe_cls.from_pretrained(str(base_path), **common_kwargs)


def planned_action_for_job(job: dict[str, Any], overwrite: bool) -> tuple[str, bool, bool]:
    output_dir = Path(job.get("output_dir") or "")
    baked_diffusers_dir = output_dir / "baked_diffusers"
    onnx_dir = output_dir / "onnx"

    baked_exists = has_baked_diffusers_output(baked_diffusers_dir)
    onnx_exists = has_onnx_output(onnx_dir)

    if output_dir.exists() and overwrite:
        return "overwrite existing model output folder; bake Diffusers, export ONNX", baked_exists, onnx_exists

    if onnx_exists:
        return "skip existing ONNX model output folder", baked_exists, onnx_exists

    if baked_exists:
        return "reuse baked Diffusers, export ONNX", baked_exists, onnx_exists

    return "bake Diffusers, export ONNX", baked_exists, onnx_exists


def bake_one(job: dict[str, Any], device: str, lora_scale: float, overwrite: bool) -> dict[str, Any]:
    import torch

    kind = job["kind"]
    base_path = Path(job["base_path"])
    lora_path = Path(job["lora_path"])
    output_dir = Path(job["output_dir"])

    baked_diffusers_dir = output_dir / "baked_diffusers"
    onnx_dir = output_dir / "onnx"

    if not base_path.exists():
        raise FileNotFoundError(f"Base model does not exist: {base_path}")

    if not lora_path.exists():
        raise FileNotFoundError(f"LoRA does not exist: {lora_path}")

    if output_dir.exists() and overwrite:
        print(f"OVERWRITE existing model output folder: {output_dir}")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if has_onnx_output(onnx_dir) and not overwrite:
        print(f"SKIP existing ONNX model output folder: {output_dir}")
        return {
            "job_id": job["id"],
            "kind": kind,
            "device": device,
            "base_path": str(base_path),
            "lora_path": str(lora_path),
            "output_dir": str(output_dir),
            "baked_diffusers_dir": str(baked_diffusers_dir),
            "onnx_dir": str(onnx_dir),
            "status": "skipped_existing_onnx",
            "error": None,
        }

    optimum_task = "stable-diffusion-xl" if kind == "sdxl" else "stable-diffusion"

    if not has_baked_diffusers_output(baked_diffusers_dir):
        if baked_diffusers_dir.exists():
            print(f"Existing baked Diffusers folder is incomplete; rebuilding: {baked_diffusers_dir}")
            shutil.rmtree(baked_diffusers_dir)
        dtype = preferred_dtype(device)

        print(f"Loading base: {base_path}")
        pipe = load_pipeline(kind, base_path, dtype)

        if device != "cpu":
            pipe = pipe.to(device)

        print(f"Loading LoRA: {lora_path}")
        pipe.load_lora_weights(str(lora_path))

        print("Fusing LoRA into base...")
        pipe.fuse_lora(lora_scale=lora_scale)
        pipe.unload_lora_weights()

        print(f"Saving baked Diffusers model: {baked_diffusers_dir}")
        pipe.save_pretrained(str(baked_diffusers_dir), safe_serialization=True)

        del pipe

        if device == "mps":
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
        elif device == "cuda":
            torch.cuda.empty_cache()
    else:
        print(f"Reusing existing baked Diffusers model: {baked_diffusers_dir}")

    if onnx_dir.exists() and not has_onnx_output(onnx_dir):
        print(f"Existing ONNX folder is incomplete; rebuilding: {onnx_dir}")
        shutil.rmtree(onnx_dir)

    print(f"Exporting ONNX: {onnx_dir}")
    cmd = get_optimum_command(
        baked_diffusers_dir=baked_diffusers_dir,
        onnx_dir=onnx_dir,
        optimum_task=optimum_task,
    )

    print("$ " + " ".join(f'"{x}"' if " " in x else x for x in cmd))
    run_optimum_export(cmd)

    if kind == "sd15" and not has_onnx_output(onnx_dir):
        # Some exporter/package paths can leave ONNX weights but omit component
        # configs. Pull only the tiny SD1.5 config snapshot and hydrate them.
        models_root = DEFAULT_DLC_ROOT
        hydrate_sd15_onnx_configs_from_config_repo(onnx_dir, models_root)

    if not has_onnx_output(onnx_dir):
        raise RuntimeError(f"ONNX export completed, but output is not a complete Optimum pipeline: {onnx_dir}")

    return {
        "job_id": job["id"],
        "kind": kind,
        "device": device,
        "base_path": str(base_path),
        "lora_path": str(lora_path),
        "output_dir": str(output_dir),
        "baked_diffusers_dir": str(baked_diffusers_dir),
        "onnx_dir": str(onnx_dir),
        "status": "baked",
        "error": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default=str(DEFAULT_PLAN))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0, help="Optional max jobs to run.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild jobs even when the output folder already exists.")
    parser.add_argument("--only-dlc", default="", help="Only bake jobs whose DLC folder exactly matches this name.")
    parser.add_argument("--force-dlc", default="", help="Delete and rebuild one exact DLC folder before baking it.")
    parser.add_argument("--dlc-root", default=str(DEFAULT_DLC_ROOT), help="DLC root used for cinterforge_dlcs.json.")
    parser.add_argument("--download-report", default="", help="Downloader report used to enrich cinterforge_dlcs.json. Default: <dlc-root>/_download_report.json.")
    parser.add_argument("--manifest-only", action="store_true", help="Write cinterforge_dlcs.json and Builds/Steam/SteamPipe/PlugIns/generative_models.json without baking ONNX jobs.")
    args = parser.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    plan_path = Path(args.plan)
    results_path = Path(args.results)
    dlc_root = Path(args.dlc_root)
    if dlc_root.name.lower() == "dlc":
        fail(f"DLC root must be the Models folder, not a nested DLC folder: {dlc_root}")
    download_report_path = Path(args.download_report) if args.download_report else dlc_root / "_download_report.json"

    if args.manifest_only:
        write_dlc_manifest(
            dlc_root=dlc_root,
            download_report_path=download_report_path,
            bake_plan_path=plan_path if plan_path.is_file() else None,
        )
        print("Manifest-only model inventory generation complete.")
        return 0

    plan = load_json(plan_path)
    jobs = list(plan.get("jobs") or [])

    selected_dlc = args.force_dlc or args.only_dlc
    jobs = filter_jobs_by_dlc(jobs, selected_dlc)

    if args.limit > 0:
        jobs = jobs[: args.limit]

    if not jobs:
        if selected_dlc:
            print(f"No ONNX bake jobs matched selected DLC: {selected_dlc}")
            print("This is expected for non-ONNX DLCs; download/update is complete.")
            write_dlc_manifest(
                dlc_root=dlc_root,
                download_report_path=download_report_path,
                bake_plan_path=plan_path,
            )
            return 0
        fail("No jobs found in bake plan. Run generate_onnx_bake_plan.py first.")

    print(f"Host: {host_label()}")
    print(f"Plan: {plan_path}")
    print(f"Jobs: {len(jobs)}")
    print(f"Requested device: {args.device}")

    if selected_dlc:
        print(f"Selected DLC: {selected_dlc}")

    if args.force_dlc:
        force_delete_dlc_outputs(jobs, dlc_root, args.force_dlc, args.dry_run)

    if not args.dry_run:
        sd15_model_dir = ensure_sd15_diffusers_snapshot(dlc_root)
        for job in jobs:
            if str(job.get("kind") or "").strip().lower() == "sd15":
                job["base_path"] = str(sd15_model_dir)

    if args.dry_run:
        for job in jobs:
            action, baked_exists, onnx_exists = planned_action_for_job(job, args.overwrite)

            print("\nDRY RUN JOB")
            print(f"  id:        {job.get('id')}")
            print(f"  dlc:       {get_job_dlc_name(job)}")
            print(f"  kind:      {job.get('kind')}")
            print(f"  base:      {job.get('base_path')}")
            print(f"  lora:      {job.get('lora_path')}")
            print(f"  output:    {job.get('output_dir')}")
            print(f"  baked:     {'yes' if baked_exists else 'no'}")
            print(f"  onnx:      {'yes' if onnx_exists else 'no'}")
            print(f"  action:    {action}")

        write_dlc_manifest(
            dlc_root=dlc_root,
            download_report_path=download_report_path,
            bake_plan_path=plan_path,
        )
        print("\nDry run complete. No ONNX models were baked.")
        return 0

    import_check()

    device = normalize_device(args.device)
    validate_device(device)
    print(f"Device: {device}")

    results: list[dict[str, Any]] = []
    failures = 0

    for idx, job in enumerate(jobs, start=1):
        print("\n" + "=" * 100)
        print(f"BAKE JOB {idx}/{len(jobs)}: {job.get('id')}")

        try:
            result = bake_one(job, device, args.lora_scale, args.overwrite)
            results.append(result)
            print(f"DONE: {result['onnx_dir']}")

        except Exception as exc:
            failures += 1
            error_text = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            print(f"FAILED: {error_text}")

            results.append({
                "job_id": job.get("id"),
                "kind": job.get("kind"),
                "device": device,
                "base_path": job.get("base_path"),
                "lora_path": job.get("lora_path"),
                "output_dir": job.get("output_dir"),
                "status": "failed",
                "error": error_text,
            })

        save_results(results_path, results)

    print(f"\nWrote results: {results_path}")
    print(f"Failures: {failures}")

    write_dlc_manifest(
            dlc_root=dlc_root,
            download_report_path=download_report_path,
            bake_plan_path=plan_path,
        )

    return 1 if failures else 0

if __name__ == "__main__":
    raise SystemExit(main())
