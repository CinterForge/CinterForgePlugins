#!/usr/bin/env python3
"""
CinterForge model builder/downloader.

Default usage from the REPO ROOT:
  python cf/build_cinterforge/download_cinterforge_models_v4.py --dry-run
  python cf/build_cinterforge/download_cinterforge_models_v4.py

Installs needed once:
  python -m pip install openpyxl requests

Rules implemented:
  - Reads the workbook tabs.
  - Outputs everything under Builds/Packs/Built by default.
  - Sheet/tab names with * go under Builds/Packs/Built/Core.
  - Sheet/tab names without * go directly under Builds/Packs/Built/<DLC>.
  - Creates one folder per model row.
  - Downloads direct URLs into that model folder.
  - Clones repo rows when no direct file URL exists.
  - ONNX rows clone the whole repo instead of downloading one file.
  - If a direct download fails and the row has a repo, falls back to cloning the repo.
  - Copies SDXL style models from the SDXL Base sheet into SDXL Lightning and SDXL Turbo.
  - Writes an ONNX bake plan JSON for the requested SD1.5/SDXL baked models.
  - Skips any model row whose output folder already exists unless --overwrite is passed.
  - Writes Builds/Packs/Built/_download_report.json with status for every spreadsheet row.

Important:
  ONNX LoRA baking needs your actual conversion/baking toolchain. This script writes
  Builds/Packs/Built/_onnx_bake_plan.json with the exact base/style pairs to bake, but it
  does not guess a fake converter command.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict, field
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests

BUILD_CINTERFORGE_DIR = Path(__file__).resolve().parents[1]
if str(BUILD_CINTERFORGE_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_CINTERFORGE_DIR))
# Resolve generated products through the shared filesystem authority even when
# this builder is invoked directly rather than as a cinter module.
CINTERFORGE_SERVER_ROOT = Path(__file__).resolve().parents[3]
if str(CINTERFORGE_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(CINTERFORGE_SERVER_ROOT))
from cf.io.CinterFileIO import cinterforgeBuildsRootPath, cinterforgeApplicationRootPath

from common.input_csv import family_exists, load_csv_workbook

MODEL_EXTS = (
    ".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx", ".zip",
    ".json", ".yaml", ".yml", ".txt",
    # Installer/helper payloads are valid DLC artifacts too. Bonjour is a Windows
    # installer, so keep the generic URL detector broad enough for non-model DLCs.
    ".exe", ".msi", ".pkg", ".dmg"
)
DIRECT_URL_HINTS = ("/resolve/", "?download=", "download=true")
WHOLE_REPO_SENTINEL = "WHOLE_REPO_REQUIRED"

# These are persistent runtime models, not DLC build artifacts.
BUILTIN_MODEL_IDS = {
    "pleias-rag-1b": "pleias-rag-1b",
    "mitsua-diffusion-one": "mitsua-diffusion-one",
    "depth-anything-s": "depth-anything-v2-small",
    "depth-anything-v2-small": "depth-anything-v2-small",
    "realesrgan-x4plus": "realesrgan-x4plus",
    "rembg": "rembg",
}
BUILTIN_WEIGHT_EXTENSIONS = (".safetensors", ".pth", ".onnx", ".gguf", ".bin", ".ckpt", ".pt")

def builtin_has_weights(folder: Path) -> bool:
    """An existing directory alone is not evidence of an installed model."""
    if not folder.is_dir():
        return False
    return any(
        file.is_file() and file.stat().st_size > 1024 * 1024
        for file in folder.rglob("*")
        if file.suffix.lower() in BUILTIN_WEIGHT_EXTENSIONS and ".cache" not in file.parts
    )

CONSTRUCTED_RUNTIME_SENTINEL = "CONSTRUCTED_RUNTIME"


METADATA_DIR_NAME = "metadata"
METADATA_TEXT_COLUMNS = (
    "Category",
    "Source",
    "Enriched Description",
    "Tags",
    "License",
    "License URI",
    "Last Modified",
    "Engagement",
    "Showcase Image",
    "Showcase Image URI",
    "Readme URI",
)
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif")
IMAGE_CONTENT_TYPE_EXTS = {
    "image/png": ".png",
    "image/jpeg": ".jpeg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
TEXT_EXTS = (".txt", ".md", ".rst", ".license")


def safe_name(value: object, fallback: str = "model") -> str:
    text = str(value or "").strip() or fallback
    text = text.replace("/", "_").replace("\\", "_")
    text = re.sub(r"[^A-Za-z0-9._()\- +]", "_", text)
    text = re.sub(r"\s+", " ", text).strip(" ._")
    return text or fallback


def clean_sheet_name(sheet_title: str) -> str:
    return sheet_title.replace("*", "").strip()


def sheet_bucket(sheet_title: str) -> str:
    return "Core" if "*" in sheet_title else "DLC"


def normalize_header(value: object) -> str:
    return str(value or "").strip()


def cell(row: dict[str, object], name: str) -> str:
    return str(row.get(name) or "").strip()


def clean_metadata_value(value: object) -> str:
    """Normalize spreadsheet metadata without hiding meaningful values.

    The merged workbook is the build source of truth.  Kevin's temporary scrape
    strings such as N/A and GH scrape unavailable should not become runtime
    values in manifests, cards, or license files.
    """
    text = str(value or "").strip()
    if text.lower() in {"", "n/a", "na", "none", "null", "gh scrape unavailable"}:
        return ""
    return text


def metadata_cell(row: dict[str, object], name: str) -> str:
    return clean_metadata_value(row.get(name))


def is_disabled_row(row: dict[str, object]) -> bool:
    """Return True when the spreadsheet row is intentionally disabled.

    The workbook is the source of truth for DLC rows.  Category=DISABLED keeps
    legacy/runtime rows available for reference without downloading, packaging,
    or emitting them into downstream manifests.
    """
    return metadata_cell(row, "Category").strip().lower() == "disabled"


def is_whole_repo_required_row(row: dict[str, object]) -> bool:
    """Return True when the row requires a complete source-model repository.

    Cinter source models need the complete Transformers/Diffusers repository, not
    a single inference artifact.  The sentinel is explicit workbook metadata so
    acquisition never silently collapses these rows to a convenient file URL.
    """
    return cell(row, "File Name").strip().upper() == WHOLE_REPO_SENTINEL


def is_constructed_runtime_row(row: dict[str, object]) -> bool:
    """Return True for a build-produced runtime rather than a downloaded model.

    Constructed runtimes are declared by the acquisition catalog but are created
    by their dedicated construction stage.  Acquisition must not manufacture an
    empty payload folder that downstream manifest generation could mistake for a
    usable model.
    """
    return cell(row, "File Name").strip().upper() == CONSTRUCTED_RUNTIME_SENTINEL


def requested_repo_revision(row: dict[str, object]) -> str | None:
    """Return an optional pinned source revision if the workbook provides one."""
    for key in ("Revision", "Source Revision", "Commit", "Commit SHA"):
        value = cell(row, key)
        if value and value.lower() not in {"na", "n/a", "none", "tbd"}:
            return value
    return None


def metadata_datetime_cell(row: dict[str, object], name: str) -> str:
    value = row.get(name)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (int, float)) and value > 20000:
        try:
            # Excel's serial date epoch as used by openpyxl for normal workbooks.
            return (datetime(1899, 12, 30) + timedelta(days=float(value))).isoformat()
        except Exception:
            pass
    return metadata_cell(row, name)


def relative_to_model_dir(model_dir: Path, path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return str(path.relative_to(model_dir)).replace("\\", "/")
    except Exception:
        return str(path).replace("\\", "/")


def url_file_extension(url: str, fallback: str = "") -> str:
    parsed = urlparse(str(url or ""))
    suffix = Path(unquote(parsed.path)).suffix.lower()
    if suffix:
        return suffix
    return fallback


def looks_like_direct_file_url(url: str) -> bool:
    u = url.strip().lower()
    if not u.startswith(("http://", "https://")):
        return False
    if any(hint in u for hint in DIRECT_URL_HINTS):
        return True
    parsed = urlparse(u)
    filename = Path(unquote(parsed.path)).name.lower()
    return filename.endswith(MODEL_EXTS)


def find_direct_url(row: dict[str, object]) -> str | None:
    preferred = ["Download URL", "Model Card"]
    candidates: list[str] = []
    for key in preferred:
        value = cell(row, key)
        if value:
            candidates.append(value)
    for value in row.values():
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            candidates.append(value.strip())
    for url in candidates:
        if looks_like_direct_file_url(url):
            return url
    return None


def find_repo(row: dict[str, object]) -> str | None:
    repo = cell(row, "repo") or cell(row, "Repo") or cell(row, "Repository") or cell(row, "Repository URL")
    if repo and repo.lower() not in {"na", "n/a", "none"}:
        return repo
    # Some rows only have a model card. Treat huggingface model cards as cloneable repos.
    model_card = cell(row, "Model Card")
    if model_card.startswith("https://huggingface.co/") and not looks_like_direct_file_url(model_card):
        return model_card
    return None



def is_controlnet_row(row: dict[str, object]) -> bool:
    """Return True for spreadsheet rows that package a Diffusers ControlNet adapter."""
    text = " ".join([
        cell(row, "ID"), cell(row, "Name"), cell(row, "Description"),
        cell(row, "Tags"), cell(row, "repo"), cell(row, "Model Card"),
    ]).lower()
    return "controlnet" in text or "pose-control" in text


def controlnet_config_url(row: dict[str, object]) -> str:
    repo = find_repo(row) or ""
    repo = repo.strip().rstrip("/")
    if repo.startswith("https://huggingface.co/"):
        repo = repo[len("https://huggingface.co/"):]
    if repo and "/" in repo and not repo.startswith(("http://", "https://")):
        return f"https://huggingface.co/{repo}/resolve/main/config.json?download=true"
    return ""


def ensure_controlnet_config(row: dict[str, object], model_dir: Path, token: str | None, dry_run: bool, overwrite: bool) -> None:
    """Stage config.json beside ControlNet weights so runtime is completely offline."""
    if not is_controlnet_row(row):
        return
    url = controlnet_config_url(row)
    if not url:
        raise ValueError(f"ControlNet row {cell(row, 'ID')} is missing a usable Hugging Face repo/model-card URL.")
    dest = model_dir / "config.json"
    if dest.exists() and not overwrite:
        print(f"  ControlNet config present -> {dest}")
        return
    print(f"  ControlNet config -> {dest}")
    if dry_run:
        return
    download_file(url, dest, token, overwrite)


def is_onnx_repo_row(sheet_title: str, row: dict[str, object]) -> bool:
    """
    ONNX model entries should be cloned as a full repo, not downloaded as a single file.
    This catches the ONNX tabs plus rows whose file/name/id says .onnx.
    """
    haystack = " ".join([
        sheet_title,
        cell(row, "ID"),
        cell(row, "Name"),
        cell(row, "File Name"),
        cell(row, "Description"),
        cell(row, "repo"),
        cell(row, "Repo"),
        cell(row, "Model Card"),
    ]).lower()
    return "onnx" in haystack

def filename_from_url(url: str, fallback: str) -> str:
    parsed = urlparse(url)
    path_name = Path(unquote(parsed.path)).name
    if path_name and "." in path_name:
        return safe_name(path_name, fallback)
    return safe_name(fallback, "downloaded_model")


def output_filename(row: dict[str, object], url: str) -> str:
    file_name = cell(row, "File Name")
    if "|" in file_name:
        file_name = file_name.split("|")[-1].strip()
    if file_name and file_name.lower() not in {"na", "n/a", "none"}:
        return safe_name(file_name, filename_from_url(url, "downloaded_model"))
    return filename_from_url(url, safe_name(cell(row, "ID") or cell(row, "Name"), "downloaded_model"))


def model_folder_name(row: dict[str, object]) -> str:
    return safe_name(cell(row, "ID") or cell(row, "Name") or cell(row, "File Name"), "model")


def is_sdxl_base_model(row: dict[str, object]) -> bool:
    haystack = " ".join([cell(row, "ID"), cell(row, "Name"), cell(row, "Description"), cell(row, "File Name")]).lower()
    return "sdxl" in haystack and "base" in haystack and "lora" not in haystack


def is_style_lora(row: dict[str, object]) -> bool:
    haystack = " ".join([cell(row, "ID"), cell(row, "Name"), cell(row, "LoRA Key"), cell(row, "Description"), cell(row, "File Name")]).lower()
    if is_sdxl_base_model(row):
        return False
    return "lora" in haystack or "controlnet" in haystack or is_controlnet_row(row) or bool(cell(row, "LoRA Key"))


def is_workflow_row(row: dict[str, object]) -> bool:
    """Rows with workflow.json are tiny local workflow DLC entries, not downloads."""
    file_name = cell(row, "File Name").strip().lower()
    text = " ".join([
        cell(row, "ID"), cell(row, "Name"), cell(row, "LoRA Key"),
        cell(row, "Description"), cell(row, "repo"), cell(row, "Model Card"),
        cell(row, "Download URL"), file_name,
    ]).lower()
    return file_name == "workflow.json" or ("workflow" in text and "panorama" in text)


def write_workflow_json(dest: Path, sheet_title: str, row: dict[str, object]) -> None:
    """Materialize the metadata-only workflow payload expected by the runtime."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    workflow_id = cell(row, "ID") or "cinterforge-cubemap-panorama"
    payload = {
        "id": workflow_id,
        "name": cell(row, "Name") or "SDXL Cubemap Panorama",
        "workflow": "cubemap-panorama",
        "model_runtime": "workflow",
        "model_family": "cubemap-panorama",
        "selection_kind": "style_lora",
        "base_model_id": "sdxl-1-0-base",
        "backend_model_id": "sdxl-1-0-base",
        "backend_inpaint_model_id": "",
        "supports_text_prompt": True,
        "supports_source_image": True,
        "requires_source_image": False,
        "can_generate_source_image": True,
        "face_size": 1024,
        "output_width": 2048,
        "output_height": 1024,
        "output_format": "equirectangular",
        "description": cell(row, "Description") or cell(row, "repo"),
    }
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def normalize_dlc_name(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).lower()


def onnx_dlc_name_for_row(sheet_title: str, row: dict[str, object]) -> str:
    sheet = clean_sheet_name(sheet_title).lower()
    display_name = safe_name(cell(row, "Name") or cell(row, "ID") or cell(row, "File Name"), "Model")

    if sheet == "sd 1.5":
        return safe_name(f"SD 1.5 ONNX {display_name}")

    if sheet == "sdxl base":
        return safe_name(f"SDXL ONNX {display_name}")

    return ""


def row_matches_requested_dlc(sheet_title: str, row: dict[str, object], requested_dlc: str) -> bool:
    requested = normalize_dlc_name(requested_dlc)
    if not requested:
        return True

    bucket = sheet_bucket(sheet_title)
    sheet = clean_sheet_name(sheet_title)
    sheet_norm = normalize_dlc_name(sheet)

    # Normal DLC folders are exactly the workbook tab name under Builds/Packs/Built/<sheet>/.
    if bucket == "DLC" and sheet_norm == requested:
        return True

    # Generated ONNX DLCs need their source base model plus the one matching LoRA.
    model_id = cell(row, "ID").lower()

    if requested.startswith("sd 1.5 onnx") and sheet_norm == "sd 1.5":
        if "stable-diffusion-1-5" in model_id:
            return True
        return normalize_dlc_name(onnx_dlc_name_for_row(sheet_title, row)) == requested

    if requested.startswith("sdxl onnx") and sheet_norm == "sdxl base":
        if "sdxl-1-0-base" in model_id or ("base" in model_id and "lora" not in model_id):
            return True
        return normalize_dlc_name(onnx_dlc_name_for_row(sheet_title, row)) == requested

    return False


def selected_dlc_folder(root: Path, requested_dlc: str) -> Path | None:
    requested = str(requested_dlc or "").strip()
    if not requested:
        return None
    return root / requested


def dlc_payload_root(root: Path, bucket: str, sheet: str) -> Path:
    """Return the physical folder that contains the actual model folders.

    Model DLCs live directly under the canonical Models root:

        Builds/Packs/Built/<DLC>/<model_id>/

    Core-only support assets still live under Builds/Packs/Built/Core/<sheet>/.
    """
    if bucket == "DLC":
        return root / sheet
    return root / bucket / sheet


def model_output_dir(root: Path, bucket: str, sheet: str, model_id: str) -> Path:
    return dlc_payload_root(root, bucket, sheet) / model_id


def find_existing_file(*paths: Path) -> Path | None:
    for path in paths:
        if path.exists() and path.is_file():
            return path
    return None


def copy_required_file(src: Path, dst: Path, dry_run: bool) -> None:
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Required source file missing: {src}")
    if dry_run:
        print(f"    DRY RUN: copy {src} -> {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"    copied {src.name} -> {dst}")


def patch_sd15_vae_config(path: Path, dry_run: bool) -> None:
    """Ensure copied SD1.5 VAE config has the scaling factor Optimum expects."""
    if dry_run or not path.exists() or not path.is_file():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        changed = False
        if "scaling_factor" not in payload:
            payload["scaling_factor"] = 0.18215
            changed = True
        if changed:
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"    patched VAE scaling_factor -> {path}")
    except Exception as exc:
        print(f"    WARNING: could not patch VAE config {path}: {exc}")


def ensure_sd15_config_repo(root: Path, dry_run: bool = False) -> Path:
    """Ensure the small SD1.5 config-only repo exists locally.

    We need Diffusers component config JSON files for Optimum ONNX loading, but
    we do not need to download the huge model weights.  This clones or refreshes
    only the small metadata/config files from the official Diffusers SD1.5 repo.

    Supported local cache path:
      Builds/Packs/Built/Cache/hf_configs/stable-diffusion-v1-5

    No fallback path searching is performed. This is a declared build cache.
    """
    config_repo_dir = root / "Cache" / "hf_configs" / "stable-diffusion-v1-5"
    required = [
        config_repo_dir / "text_encoder" / "config.json",
        config_repo_dir / "unet" / "config.json",
        config_repo_dir / "vae" / "config.json",
        config_repo_dir / "scheduler" / "scheduler_config.json",
        config_repo_dir / "tokenizer" / "tokenizer_config.json",
    ]

    if all(path.exists() for path in required):
        return config_repo_dir

    if dry_run:
        print(f"    DRY RUN: would download SD1.5 config-only repo into {config_repo_dir}")
        return config_repo_dir

    print(f"    Downloading SD1.5 config-only repo metadata -> {config_repo_dir}")
    config_repo_dir.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        raise RuntimeError(
            "huggingface_hub is required to download SD1.5 config files. "
            "It is already listed in requirements.txt."
        ) from exc

    # Use only JSON/TXT tokenizer/config files. This intentionally avoids
    # *.safetensors, *.bin, *.onnx, and *.ckpt so we do not pull huge weights.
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
        raise FileNotFoundError(
            "Downloaded SD1.5 config-only repo is incomplete. Missing:\n  "
            + "\n  ".join(missing)
        )

    return config_repo_dir


def local_sd15_diffusers_config_sources(root: Path, dry_run: bool = False) -> dict[str, Path]:
    """Return the supported local source paths for SD1.5 component configs.

    First use the declared SD1.5 DLC model folder if it is a full Diffusers repo.
    If that folder is only a single-file safetensors checkpoint, pull the small
    config-only Hugging Face snapshot into Builds/Packs/Built/Cache/hf_configs.
    """
    base_dir = root / "SD 1.5" / "stable-diffusion-1-5"
    base_sources = {
        "model_index": base_dir / "model_index.json",
        "scheduler": base_dir / "scheduler" / "scheduler_config.json",
        "tokenizer": base_dir / "tokenizer" / "tokenizer_config.json",
        "text_encoder": base_dir / "text_encoder" / "config.json",
        "unet": base_dir / "unet" / "config.json",
        "vae_decoder": base_dir / "vae" / "config.json",
        "vae_encoder": base_dir / "vae" / "config.json",
        "safety_checker": base_dir / "safety_checker" / "config.json",
    }

    if all(base_sources[key].exists() for key in ("model_index", "scheduler", "tokenizer", "text_encoder", "unet", "vae_decoder")):
        return base_sources

    config_repo_dir = ensure_sd15_config_repo(root, dry_run=dry_run)
    return {
        "model_index": config_repo_dir / "model_index.json",
        "scheduler": config_repo_dir / "scheduler" / "scheduler_config.json",
        "tokenizer": config_repo_dir / "tokenizer" / "tokenizer_config.json",
        "text_encoder": config_repo_dir / "text_encoder" / "config.json",
        "unet": config_repo_dir / "unet" / "config.json",
        "vae_decoder": config_repo_dir / "vae" / "config.json",
        "vae_encoder": config_repo_dir / "vae" / "config.json",
        "safety_checker": config_repo_dir / "safety_checker" / "config.json",
    }


def ensure_sd15_onnx_component_configs(model_dir: Path, root: Path, dry_run: bool = False) -> None:
    """Hydrate required Optimum ONNX component configs for the SD1.5 AMD repo.

    The AMD/DirectML repo may contain model.onnx files but omit the component
    config.json files that Optimum requires.  Copy them from the declared local
    SD1.5 Diffusers repo.  No fallback path searching is performed.
    """
    if not model_dir.exists() or not model_dir.is_dir():
        raise FileNotFoundError(f"ONNX model folder does not exist: {model_dir}")

    sources = local_sd15_diffusers_config_sources(root, dry_run=dry_run)

    required_destinations = {
        "model_index": model_dir / "model_index.json",
        "scheduler": model_dir / "scheduler" / "scheduler_config.json",
        "tokenizer": model_dir / "tokenizer" / "tokenizer_config.json",
        "text_encoder": model_dir / "text_encoder" / "config.json",
        "unet": model_dir / "unet" / "config.json",
        "vae_decoder": model_dir / "vae_decoder" / "config.json",
    }

    optional_destinations = {
        "vae_encoder": model_dir / "vae_encoder" / "config.json",
        "safety_checker": model_dir / "safety_checker" / "config.json",
    }

    copied = 0
    missing_sources: list[str] = []

    for component, dst in required_destinations.items():
        if dst.exists():
            continue
        src = sources[component]
        if not src.exists():
            missing_sources.append(f"{component}: {src}")
            continue
        copy_required_file(src, dst, dry_run)
        copied += 1

    # Optional but useful for complete Optimum pipeline loading when present.
    for component, dst in optional_destinations.items():
        if dst.exists() or not dst.parent.exists():
            continue
        src = sources[component]
        if src.exists():
            copy_required_file(src, dst, dry_run)
            copied += 1

    # Optimum/diffusers tokenizer loading may need more than tokenizer_config.json.
    # Copy only declared tokenizer sidecars from the same config source folder;
    # do not search arbitrary locations.
    tokenizer_src_dir = sources["tokenizer"].parent
    tokenizer_dst_dir = model_dir / "tokenizer"
    for filename in (
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "tokenizer.json",
    ):
        src = tokenizer_src_dir / filename
        dst = tokenizer_dst_dir / filename
        if dst.exists() or not src.exists():
            continue
        copy_required_file(src, dst, dry_run)
        copied += 1

    if missing_sources:
        raise FileNotFoundError(
            "Cannot hydrate SD 1.5 ONNX pipeline configs because the declared local "
            "SD 1.5 base/config cache is missing Diffusers pipeline metadata. The base "
            "folder is probably a single-file .safetensors checkpoint, not a full "
            "Diffusers repo, and the config-only cache did not hydrate correctly.\n\n"
            "Missing source configs:\n  "
            + "\n  ".join(missing_sources)
            + "\n\n"
            "Fix: rerun this script with network access so the config-only Hugging Face "
            "cache can populate at:\n"
            f"  {root / 'Cache' / 'hf_configs' / 'stable-diffusion-v1-5'}\n"
            "or download/clone a full Diffusers SD 1.5 base repo into:\n"
            f"  {root / 'SD 1.5' / 'stable-diffusion-1-5'}\n"
            "or export ONNX from a full Diffusers pipeline so the configs are emitted."
        )

    for vae_config in (
        model_dir / "vae_decoder" / "config.json",
        model_dir / "vae_encoder" / "config.json",
        model_dir / "vae" / "config.json",
    ):
        patch_sd15_vae_config(vae_config, dry_run)

    validate_optimum_sd_onnx_pipeline(model_dir)
    if copied:
        print(f"    ONNX config hydration complete: copied {copied} config file(s)")
    else:
        print("    ONNX config hydration complete: configs already present")


def validate_optimum_sd_onnx_pipeline(model_dir: Path) -> None:
    """Validate the exact Optimum Stable Diffusion ONNX folder shape."""
    missing: list[str] = []

    required = [
        model_dir / "model_index.json",
        model_dir / "scheduler" / "scheduler_config.json",
        model_dir / "tokenizer" / "tokenizer_config.json",
        model_dir / "text_encoder" / "config.json",
        model_dir / "unet" / "config.json",
    ]

    for path in required:
        if not path.exists():
            missing.append(str(path))

    vae_decoder_config = model_dir / "vae_decoder" / "config.json"
    vae_config = model_dir / "vae" / "config.json"
    if not (vae_decoder_config.exists() or vae_config.exists()):
        missing.append(f"{vae_decoder_config} OR {vae_config}")

    if missing:
        raise FileNotFoundError(
            "Downloaded SD 1.5 ONNX repo is not a complete Optimum ONNX pipeline. Missing:\n  "
            + "\n  ".join(missing)
            + f"\nModel folder: {model_dir}"
        )


def postprocess_onnx_model_if_needed(sheet: str, model_id: str, model_dir: Path, root: Path, dry_run: bool) -> None:
    """Run deterministic model-specific ONNX packaging fixes."""
    sheet_norm = normalize_dlc_name(sheet)
    model_norm = str(model_id or "").strip().lower()

    if sheet_norm == "sd 1.5 onnx" and model_norm == "stable-diffusion-1-5-amd":
        print("  ONNX postprocess: ensure SD 1.5 AMD Optimum component configs")
        ensure_sd15_onnx_component_configs(model_dir, root, dry_run=dry_run)


def load_existing_report_entries(report_path: Path) -> list[ReportEntry]:
    if not report_path.exists():
        return []
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"WARNING: could not read existing report for merge: {report_path}: {exc}")
        return []

    entries: list[ReportEntry] = []
    for raw in payload.get("models") or []:
        try:
            entries.append(ReportEntry(**raw))
        except TypeError:
            # Older/incomplete report rows are ignored instead of blocking single-DLC updates.
            pass
    return entries


def report_entry_identity(entry: ReportEntry) -> tuple[str, str, str]:
    return (
        str(entry.bucket or ""),
        normalize_dlc_name(entry.sheet),
        str(entry.model_id or ""),
    )


def merge_report_entries(existing: list[ReportEntry], updated: list[ReportEntry]) -> list[ReportEntry]:
    # Use the spreadsheet identity instead of output_folder so a layout migration
    # from old nested DLC output to the canonical <DLC>/<model> output replaces stale report rows.
    updated_keys = {report_entry_identity(entry) for entry in updated}
    merged = [entry for entry in existing if report_entry_identity(entry) not in updated_keys]
    merged.extend(updated)
    return merged


@dataclass
class DownloadedItem:
    sheet: str
    bucket: str
    model_id: str
    name: str
    folder: str
    file_path: str | None
    source_type: str
    source: str


@dataclass
class ReportEntry:
    row_number: int
    sheet_raw: str
    sheet: str
    bucket: str
    model_id: str
    name: str
    file_name: str
    description: str
    model_card: str
    download_url: str | None
    repo: str | None
    output_folder: str
    output_file: str | None
    status: str
    method: str | None
    copied_to: list[str]
    error: str | None
    row: dict[str, object]
    metadata: dict[str, object] = field(default_factory=dict)


def download_file(url: str, dest: Path, token: str | None, overwrite: bool) -> None:
    if dest.exists() and not overwrite:
        print(f"    SKIP exists: {dest.name}")
        return

    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    with requests.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0) or 0)
        done = 0
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r    {done / 1e9:.2f}/{total / 1e9:.2f} GB ({done * 100 / total:.1f}%)", end="")
    if total:
        print()
    tmp.replace(dest)



def repo_to_clone_url(repo: str) -> str:
    """
    Converts spreadsheet repo values into valid git clone URLs.

    Fixes:
    - Removes ?utm_source=chatgpt.com and any other query params
    - Supports raw HuggingFace repo IDs
    - Supports full HF URLs
    """

    repo = repo.strip()

    # Remove query params like ?utm_source=chatgpt.com
    repo = repo.split("?")[0]

    # Remove trailing slash
    repo = repo.rstrip("/")

    # Full URL already
    if repo.startswith(("http://", "https://")):
        return repo

    # HuggingFace repo ID
    # Example:
    #   stabilityai/sdxl-turbo
    return f"https://huggingface.co/{repo}"




def clone_repo(repo: str, dest: Path, overwrite: bool) -> None:
    clone_url = repo_to_clone_url(repo)
    if dest.exists() and any(dest.iterdir()) and not overwrite:
        print(f"    SKIP repo exists: {dest}")
        return
    if dest.exists() and overwrite:
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", clone_url, str(dest)], check=True)

    # Hugging Face model repos usually store large model files in Git LFS.
    # If git-lfs is installed, pull the real files after cloning.
    if shutil.which("git-lfs") or shutil.which("git-lfs.exe"):
        subprocess.run(["git", "-C", str(dest), "lfs", "pull"], check=True)
    else:
        print("    WARNING: git-lfs was not found. If this is a Hugging Face repo, large model files may be pointer files.")
        print(f'    Install Git LFS later and run: git -C "{dest}" lfs pull')


def huggingface_repo_id(repo: str) -> str | None:
    """Normalize a Hugging Face URL/repo value to owner/name."""
    value = str(repo or "").strip().split("?", 1)[0].rstrip("/")
    prefix = "https://huggingface.co/"
    if value.startswith(prefix):
        value = value[len(prefix):]
    elif value.startswith("http://huggingface.co/"):
        value = value[len("http://huggingface.co/"):]
    elif value.startswith(("http://", "https://")):
        return None
    parts = [part for part in value.split("/") if part]
    if len(parts) != 2:
        return None
    return f"{parts[0]}/{parts[1]}"


def snapshot_huggingface_repo(
    repo: str,
    dest: Path,
    token: str | None,
    overwrite: bool,
    revision: str | None,
) -> dict[str, str]:
    """Stage a complete Hugging Face repository with real LFS payload bytes.

    huggingface_hub is used instead of git clone for WHOLE_REPO_REQUIRED rows so
    missing git-lfs can never produce a directory full of pointer files while the
    downloader reports success.  The resolved immutable commit is recorded beside
    the staged source for provenance and later compatibility manifests.
    """
    repo_id = huggingface_repo_id(repo)
    if not repo_id:
        raise ValueError(f"WHOLE_REPO_REQUIRED currently requires a Hugging Face repo ID/URL: {repo!r}")

    if dest.exists() and any(dest.iterdir()) and not overwrite:
        manifest_path = dest / "cinterforge_source.json"
        if not manifest_path.exists():
            print(f"    RESUME incomplete repository: {dest}")
        elif builtin_has_weights(dest):
            print(f"    SKIP whole repo exists: {dest}")
            return json.loads(manifest_path.read_text(encoding="utf-8"))

    if dest.exists() and overwrite:
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import HfApi, snapshot_download
    except Exception as exc:
        raise RuntimeError(
            "huggingface_hub is required for WHOLE_REPO_REQUIRED model staging. "
            "Run the normal CinterForge setup so Builds/cinterenv contains the declared dependency."
        ) from exc

    api = HfApi(token=token)
    info = api.model_info(repo_id=repo_id, revision=revision or "main")
    resolved_revision = str(info.sha or "").strip()
    if not resolved_revision:
        raise RuntimeError(f"Could not resolve an immutable Hugging Face commit for {repo_id}")

    print(f"    snapshot -> {dest}")
    print(f"    repo     -> {repo_id}")
    print(f"    revision -> {resolved_revision}")
    snapshot_download(
        repo_id=repo_id,
        revision=resolved_revision,
        local_dir=str(dest),
        token=token,
    )

    source_manifest = {
        "schema": "cinterforge.model-source.v1",
        "repo_id": repo_id,
        "requested_revision": revision or "main",
        "resolved_revision": resolved_revision,
        "acquisition": "huggingface_snapshot",
    }
    (dest / "cinterforge_source.json").write_text(
        json.dumps(source_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return source_manifest


def copy_tree_or_file(src: Path, dest: Path, dry_run: bool, overwrite: bool) -> None:
    if dry_run:
        print(f"    COPY {src} -> {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dest.exists() and overwrite:
            shutil.rmtree(dest)
        if not dest.exists():
            shutil.copytree(src, dest)
        else:
            print(f"    SKIP copy exists: {dest}")
    else:
        if dest.exists() and not overwrite:
            print(f"    SKIP copy exists: {dest.name}")
        else:
            shutil.copy2(src, dest)



def image_suffix_from_content_type(content_type: str | None) -> str:
    """Return the preferred image suffix for a response Content-Type header.

    Hugging Face sometimes serves an image with a different concrete MIME type
    than the extension embedded in the resolve URL.  Browsers handle that, but
    the DLC metadata package should name the cached file from the actual bytes so
    downstream tools do not see a .jpeg file that is really a PNG.
    """
    media_type = str(content_type or "").split(";", 1)[0].strip().lower()
    return IMAGE_CONTENT_TYPE_EXTS.get(media_type, "")


def metadata_dest_for_content_type(dest: Path, content_type: str | None) -> Path:
    """Adjust a metadata asset destination when the server reports a real type."""
    suffix = image_suffix_from_content_type(content_type)
    if suffix and suffix != dest.suffix.lower():
        return dest.with_suffix(suffix)
    return dest


def download_small_file(url: str, dest: Path, token: str | None, overwrite: bool, timeout: int = 60) -> Path:
    """Download a small showcase image and return the actual packaged path.

    Model weights still use download_file().  This helper follows redirects and
    trusts the final response Content-Type for image naming.  If a URL ends in
    .jpeg but Hugging Face returns image/png, the file is cached as showcase.png
    and the returned path is written into metadata.
    """
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    dest.parent.mkdir(parents=True, exist_ok=True)

    # If the URL-derived destination already exists, use a cheap HEAD request to
    # detect servers that return a different concrete image type after redirects.
    # If the server does not support HEAD, keep the previous skip behavior.
    if dest.exists() and not overwrite:
        try:
            with requests.head(url, headers=headers, timeout=timeout, allow_redirects=True) as r:
                r.raise_for_status()
                typed_dest = metadata_dest_for_content_type(dest, r.headers.get("content-type"))
                if typed_dest != dest:
                    print(
                        f"    metadata asset extension adjusted: {dest.name} -> {typed_dest.name} "
                        f"(Content-Type: {r.headers.get('content-type', 'unknown')})"
                    )
                    if typed_dest.exists():
                        print(f"    SKIP metadata asset exists: {typed_dest.name}")
                        return typed_dest
                    # Keep the stale/mismatched file for safety and fetch the
                    # correctly named sibling below.
                else:
                    print(f"    SKIP metadata asset exists: {dest.name}")
                    return dest
        except Exception:
            print(f"    SKIP metadata asset exists: {dest.name}")
            return dest

    with requests.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as r:
        r.raise_for_status()
        final_dest = metadata_dest_for_content_type(dest, r.headers.get("content-type"))
        if final_dest != dest:
            print(
                f"    metadata asset extension adjusted: {dest.name} -> {final_dest.name} "
                f"(Content-Type: {r.headers.get('content-type', 'unknown')})"
            )
        if final_dest.exists() and not overwrite:
            print(f"    SKIP metadata asset exists: {final_dest.name}")
            return final_dest
        if overwrite and final_dest != dest and dest.exists():
            dest.unlink()
        tmp = final_dest.with_suffix(final_dest.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=256 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(final_dest)
    return final_dest


def try_download_text_asset(url: str, dest: Path, token: str | None, overwrite: bool) -> bool:
    """Best-effort fetch for plain-text license/readme sources.

    Many license URIs are landing pages, not raw text.  In that case the build
    keeps the URI in license.json/LICENSE.txt and does not package HTML as a
    fake license body.
    """
    if not url.startswith(("http://", "https://")):
        return False
    if dest.exists() and not overwrite:
        return True

    headers = {"Accept": "text/plain,text/markdown,*/*;q=0.2"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        with requests.get(url, headers=headers, timeout=30, allow_redirects=True) as r:
            r.raise_for_status()
            content_type = str(r.headers.get("content-type") or "").lower()
            text = r.text
            looks_textual = (
                "text/plain" in content_type
                or "text/markdown" in content_type
                or url_file_extension(url).lower() in TEXT_EXTS
            )
            if not looks_textual:
                return False
            if len(text) > 1024 * 1024:
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
            return True
    except Exception as exc:
        print(f"    WARNING: could not download text metadata asset {url}: {exc}")
        return False


def package_model_metadata(row: dict[str, object], model_dir: Path, token: str | None, dry_run: bool, overwrite: bool) -> dict[str, object]:
    """Package product metadata beside one model folder and return manifest fields.

    The merged workbook is the only metadata authority.  Missing presentation or
    legal fields are logged and carried into metadata_warnings, but they do not
    fail the DLC build.  This lets incomplete rows be fixed directly in the
    spreadsheet without blocking model downloads or manifest generation.
    """
    model_id = model_folder_name(row)
    meta_dir = model_dir / METADATA_DIR_NAME
    warnings: list[str] = []

    def warn_missing(field_name: str, detail: str = "") -> None:
        message = f"missing {field_name}" if not detail else f"missing {field_name}: {detail}"
        warnings.append(message)
        print(f"    WARNING: DLC metadata for {model_id}: {message}; continuing")

    def warn_metadata(message: str) -> None:
        warnings.append(message)
        print(f"    WARNING: DLC metadata for {model_id}: {message}; continuing")

    image_url = metadata_cell(row, "Showcase Image URI")
    image_path: Path | None = None
    image_status = "missing"
    if image_url.startswith(("http://", "https://")):
        suffix = url_file_extension(image_url, ".jpg")
        if suffix not in IMAGE_EXTS:
            suffix = ".jpg"
        image_path = meta_dir / f"showcase{suffix}"
        image_status = "planned" if dry_run else "pending"
        if not dry_run:
            try:
                image_path = download_small_file(image_url, image_path, token, overwrite)
                image_status = "packaged" if image_path.exists() else "attempted"
            except Exception as exc:
                image_status = "failed"
                warn_metadata(f"showcase image packaging failed: {exc}")
    elif image_url:
        image_status = "invalid_uri"
        warn_metadata(f"showcase image URI is not http/https: {image_url}")
    else:
        warn_missing("Showcase Image URI")

    license_name = metadata_cell(row, "License")
    if not license_name:
        license_name = "Unknown"
        warn_missing("License")

    license_uri = metadata_cell(row, "License URI")
    if not license_uri:
        warn_missing("License URI")

    category = metadata_cell(row, "Category")
    if not category:
        warn_missing("Category")

    enriched_description = metadata_cell(row, "Enriched Description")
    if not enriched_description:
        warn_missing("Enriched Description", "using Description instead")

    source = metadata_cell(row, "Source")
    if not source:
        warn_missing("Source")

    readme_uri = metadata_cell(row, "Readme URI")
    if not readme_uri:
        warn_missing("Readme URI")

    tags_text = metadata_cell(row, "Tags")
    if not tags_text:
        warn_missing("Tags")

    license_json_path = meta_dir / "license.json"
    license_txt_path = meta_dir / "LICENSE.txt"
    license_source_path = meta_dir / "LICENSE-source.txt"

    license_payload = {
        "id": model_id,
        "name": cell(row, "Name"),
        "license": license_name,
        "license_uri": license_uri,
        "model_card": metadata_cell(row, "Model Card"),
        "readme_uri": readme_uri,
        "repo": metadata_cell(row, "Repo") or metadata_cell(row, "repo"),
        "source": source,
        "metadata_warnings": warnings,
    }

    license_status = "planned" if dry_run else "written"
    license_source_downloaded = False
    if not dry_run:
        meta_dir.mkdir(parents=True, exist_ok=True)
        license_json_path.write_text(json.dumps(license_payload, indent=2), encoding="utf-8")
        generated_license = [
            f"Model: {cell(row, 'Name') or model_id}",
            f"ID: {model_id}",
            f"License: {license_name}",
        ]
        if license_uri:
            generated_license.append(f"License URI: {license_uri}")
        if readme_uri:
            generated_license.append(f"Readme URI: {readme_uri}")
        if warnings:
            generated_license.extend(["", "Metadata warnings:"])
            generated_license.extend([f"- {message}" for message in warnings])
        generated_license.extend([
            "",
            "This file was generated from CinterForge DLCs CSV inputs during DLC packaging.",
            "When a raw license body is available, it is packaged as LICENSE-source.txt.",
        ])
        license_txt_path.write_text("\n".join(generated_license) + "\n", encoding="utf-8")
        if license_uri:
            license_source_downloaded = try_download_text_asset(license_uri, license_source_path, token, overwrite)

    if readme_uri and not dry_run:
        (meta_dir / "README.url").write_text(readme_uri + "\n", encoding="utf-8")

    tags = [part.strip() for part in tags_text.split(",") if part.strip()]
    metadata_payload: dict[str, object] = {
        "id": model_id,
        "name": cell(row, "Name"),
        "category": category,
        "description": cell(row, "Description"),
        "enriched_description": enriched_description,
        "display_description": enriched_description or cell(row, "Description"),
        "source": source,
        "tags": tags,
        "tags_csv": tags_text,
        "license": license_name,
        "license_uri": license_uri,
        "license_file": relative_to_model_dir(model_dir, license_txt_path),
        "license_json": relative_to_model_dir(model_dir, license_json_path),
        "license_source_file": relative_to_model_dir(model_dir, license_source_path) if license_source_downloaded else "",
        "license_status": license_status,
        "readme_uri": readme_uri,
        "readme_url_file": relative_to_model_dir(model_dir, meta_dir / "README.url") if readme_uri else "",
        "last_modified": metadata_datetime_cell(row, "Last Modified"),
        "engagement": metadata_cell(row, "Engagement"),
        "showcase_image_uri": image_url,
        "showcase_image": relative_to_model_dir(model_dir, image_path) if image_path else "",
        "showcase_image_status": image_status,
        "metadata_warnings": warnings,
    }

    if not dry_run:
        meta_dir.mkdir(parents=True, exist_ok=True)
        (meta_dir / "metadata.json").write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
        print(f"    metadata -> {meta_dir}")
    else:
        print(f"    DRY RUN: would package metadata -> {meta_dir}")

    return metadata_payload

def iter_rows(input_family: Path):
    wb = load_csv_workbook(input_family)
    for ws in wb.worksheets:
        headers = [normalize_header(c.value) for c in next(ws.iter_rows(min_row=1, max_row=1))]
        for row_number, values in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
            row = dict(zip(headers, values))
            if not any(v not in (None, "") for v in row.values()):
                continue
            yield ws.title, row_number, row



def write_download_report(root: Path, report_path: Path, report_entries: list[ReportEntry], dry_run: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, int] = {}
    for entry in report_entries:
        summary[entry.status] = summary.get(entry.status, 0) + 1

    payload = {
        "generated_by": "download_cinterforge_models_v4.py",
        "dry_run": dry_run,
        "summary": summary,
        "models": [asdict(entry) for entry in report_entries],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote download report: {report_path}")
    print("Status summary:")
    for status, count in sorted(summary.items()):
        print(f"  {status}: {count}")

def write_bake_plan(root: Path, items: list[DownloadedItem]) -> None:
    def first_base(sheet_contains: str):
        for item in items:
            if sheet_contains.lower() in item.sheet.lower() and item.file_path:
                return item
        return None

    sd15_base = first_base("SD 1.5")
    sdxl_base = next((i for i in items if i.sheet.replace("*", "").strip().lower() == "sdxl base" and "base" in i.model_id.lower()), None)

    sd15_styles = [i for i in items if "sd 1.5" in i.sheet.lower() and i is not sd15_base and i.file_path][:2]
    sdxl_styles = [i for i in items if i.sheet.replace("*", "").strip().lower() == "sdxl base" and "base" not in i.model_id.lower() and i.file_path][:2]

    plan = {
        "note": "This is a bake plan only. Wire these pairs into your ONNX/LoRA baking toolchain.",
        "sd15_baked_onnx_requested": [
            {"base": asdict(sd15_base) if sd15_base else None, "style_lora": asdict(style)} for style in sd15_styles
        ],
        "sdxl_baked_onnx_requested": [
            {"base": asdict(sdxl_base) if sdxl_base else None, "style_lora": asdict(style)} for style in sdxl_styles
        ],
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "_onnx_bake_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"\nWrote ONNX bake plan: {root / '_onnx_bake_plan.json'}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download/clone CinterForge DLCs from CSV inputs.")
    parser.add_argument("--input-family", default="CinterForge DLCs")
    parser.add_argument("--root", default=str(cinterforgeBuildsRootPath() / "Packs" / "Built"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--builtins-only", action="store_true", help="Acquire only the five persistent Steam BuiltIn models.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only-dlc", default="", help="Only download/update rows needed for one exact DLC folder name.")
    parser.add_argument("--force-dlc", default="", help="Delete and rebuild one exact normal DLC folder before downloading it.")
    parser.add_argument("--skip-sdxl-copy", action="store_true")
    parser.add_argument("--skip-bake-plan", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    parser.add_argument("--report", default="", help="Report JSON path. Default: <root>/_download_report.json")
    args = parser.parse_args()

    xlsx = Path(args.input_family)
    root = Path(args.root).resolve()
    if root.name.lower() == "dlc":
        fail(f"Model root must be the Models folder, not a nested DLC folder: {root}")
    report_path = Path(args.report).resolve() if args.report else root / "_download_report.json"
    token = os.environ.get("HF_TOKEN")
    builtin_root = Path(cinterforgeApplicationRootPath()) / "BuiltIn"

    if not family_exists(xlsx):
        print(f"ERROR: CSV input family not found: {xlsx}", file=sys.stderr)
        return 1

    print(f"CSV input family: {xlsx}")
    print(f"Output root: {root}")
    print(f"Report: {report_path}")
    selected_dlc = args.force_dlc or args.only_dlc
    if selected_dlc:
        print(f"Selected DLC: {selected_dlc}")
    if args.dry_run:
        print("DRY RUN: no model files will be changed. Report will still be written.")

    if args.force_dlc:
        dlc_folder = selected_dlc_folder(root, args.force_dlc)
        if dlc_folder and dlc_folder.exists():
            if args.dry_run:
                print(f"DRY RUN: would delete DLC folder before download: {dlc_folder}")
            else:
                print(f"FORCE DLC: deleting existing DLC folder before download: {dlc_folder}")
                shutil.rmtree(dlc_folder)

    items: list[DownloadedItem] = []
    report_entries: list[ReportEntry] = []
    failures = 0

    for sheet_title, row_number, row in iter_rows(xlsx):
        bucket = sheet_bucket(sheet_title)
        sheet = clean_sheet_name(sheet_title)
        model_id = model_folder_name(row)
        builtin_id = BUILTIN_MODEL_IDS.get(model_id.lower())
        if args.builtins_only and not builtin_id:
            continue
        if builtin_id and not args.builtins_only:
            # Persistent Steam models are acquired only by --update-data.
            # Generic DLC/asset passes must never touch these directories.
            continue
        model_dir = (builtin_root / builtin_id) if builtin_id else model_output_dir(root, bucket, sheet, model_id)
        direct_url = find_direct_url(row)
        repo = find_repo(row)
        whole_repo_required = is_whole_repo_required_row(row)
        constructed_runtime = is_constructed_runtime_row(row)
        source_revision = requested_repo_revision(row)
        force_repo = is_onnx_repo_row(sheet_title, row) and bool(repo)

        if not row_matches_requested_dlc(sheet_title, row, selected_dlc):
            continue

        print(f"\n[{bucket}/{sheet}] {model_id}")

        status = "unknown"
        method: str | None = None
        output_file: str | None = None
        error: str | None = None
        item: DownloadedItem | None = None
        metadata_packaging: dict[str, object] = {}

        if is_disabled_row(row):
            status = "disabled"
            method = "disabled"
            print("  SKIP disabled row: Category=DISABLED")
            report_entries.append(ReportEntry(
                row_number=row_number,
                sheet_raw=sheet_title,
                sheet=sheet,
                bucket=bucket,
                model_id=model_id,
                name=cell(row, "Name"),
                file_name=cell(row, "File Name"),
                description=cell(row, "Description"),
                model_card=cell(row, "Model Card"),
                download_url=direct_url,
                repo=repo,
                output_folder=str(model_dir),
                output_file=None,
                status=status,
                method=method,
                copied_to=[],
                error=None,
                row=row,
                metadata={"category": "DISABLED", "disabled": True},
            ))
            continue

        if builtin_id == "depth-anything-v2-small":
            # The Space is a demo, not the commercially licensed Small model.
            repo = "depth-anything/Depth-Anything-V2-Small-hf"
            direct_url = None
            whole_repo_required = True

        if builtin_id and model_dir.exists() and not builtin_has_weights(model_dir):
            print(f"  INCOMPLETE BuiltIn model; resuming acquisition: {model_dir}")

        if model_dir.exists() and any(model_dir.iterdir()) and not args.overwrite and (not builtin_id or builtin_has_weights(model_dir)):
            method = "skipped_existing_folder"
            status = "skipped_existing_folder"
            print(f"  SKIP existing folder: {model_dir}")
            if direct_url:
                guessed_dest = model_dir / output_filename(row, direct_url)
                output_file = str(guessed_dest) if guessed_dest.exists() else None
            elif is_workflow_row(row):
                guessed_dest = model_dir / "workflow.json"
                output_file = str(guessed_dest) if guessed_dest.exists() else None
            item = DownloadedItem(sheet, bucket, model_id, cell(row, "Name"), str(model_dir), output_file, method, direct_url or repo or "")

        elif constructed_runtime:
            method = "constructed_runtime"
            status = "construction_required"
            print(f"  constructed runtime target -> {model_dir}")
            print("  acquisition does not create this folder; the Cinter construction stage must produce it")
            print("  status -> construction_required")

        elif whole_repo_required:
            method = "huggingface_snapshot"
            if not repo:
                failures += 1
                status = "failed"
                error = "WHOLE_REPO_REQUIRED row is missing a repository"
                print(f"    FAILED: {error}", file=sys.stderr)
            elif args.dry_run:
                status = "planned_snapshot_repo"
                print(f"  whole repo snapshot -> {model_dir}")
                print(f"  repo                -> {repo}")
                print(f"  revision            -> {source_revision or 'main (resolved to immutable commit at acquisition)'}")
                item = DownloadedItem(sheet, bucket, model_id, cell(row, "Name"), str(model_dir), None, method, repo)
            else:
                try:
                    source_manifest = snapshot_huggingface_repo(
                        repo, model_dir, token, args.overwrite, source_revision
                    )
                    status = "snapshotted_repo"
                    metadata_packaging["source_manifest"] = source_manifest
                    item = DownloadedItem(sheet, bucket, model_id, cell(row, "Name"), str(model_dir), None, method, repo)
                except Exception as exc:
                    failures += 1
                    status = "failed"
                    error = str(exc)
                    print(f"    FAILED: {exc}", file=sys.stderr)

        elif is_workflow_row(row):
            method = "workflow_metadata"
            dest = model_dir / "workflow.json"
            output_file = str(dest)
            print(f"  workflow -> {dest}")
            if args.dry_run:
                status = "planned_workflow_metadata"
            else:
                try:
                    write_workflow_json(dest, sheet_title, row)
                    status = "generated_workflow_metadata"
                except Exception as exc:
                    failures += 1
                    status = "failed"
                    error = str(exc)
                    print(f"    FAILED: {exc}", file=sys.stderr)
            item = DownloadedItem(sheet, bucket, model_id, cell(row, "Name"), str(model_dir), output_file if status != "failed" else None, method, "")

        elif force_repo:
            method = "git_repo_onnx"
            print("  ONNX row detected: cloning the whole repo instead of downloading one file")
            print(f"  clone -> {model_dir}")
            print(f"  repo  -> {repo_to_clone_url(repo)}")
            if args.dry_run:
                status = "planned_clone_repo"
            else:
                try:
                    clone_repo(repo, model_dir, args.overwrite)
                    status = "cloned_repo" if model_dir.exists() else "clone_attempted"
                except Exception as exc:
                    failures += 1
                    status = "failed"
                    error = str(exc)
                    print(f"    FAILED: {exc}", file=sys.stderr)
            item = DownloadedItem(sheet, bucket, model_id, cell(row, "Name"), str(model_dir), None, method, repo or "")

        elif direct_url:
            method = "direct_url"
            filename = output_filename(row, direct_url)
            dest = model_dir / filename
            output_file = str(dest)
            print(f"  download -> {dest}")

            if args.dry_run:
                status = "planned_download"
                download_ok = True
            else:
                download_ok = False
                if dest.exists() and not args.overwrite:
                    status = "skipped_existing"
                    download_ok = True
                else:
                    for attempt in range(1, 4):
                        try:
                            download_file(direct_url, dest, token, args.overwrite)
                            status = "downloaded" if dest.exists() else "download_attempted"
                            download_ok = True
                            break
                        except Exception as exc:
                            error = str(exc)
                            if attempt == 3:
                                print(f"    DOWNLOAD FAILED: {exc}", file=sys.stderr)
                            else:
                                print(f"    retry {attempt}/3: {exc}")
                                time.sleep(2 * attempt)

                if not download_ok and repo:
                    method = "direct_url_failed_then_git_repo"
                    print("    Falling back to repo clone because the row has a repo value.")
                    print(f"    clone -> {model_dir}")
                    print(f"    repo  -> {repo_to_clone_url(repo)}")
                    try:
                        clone_repo(repo, model_dir, args.overwrite)
                        status = "cloned_repo_after_download_failed"
                        output_file = None
                        download_ok = True
                        error = None
                    except Exception as exc:
                        error = str(exc)
                        print(f"    FALLBACK CLONE FAILED: {exc}", file=sys.stderr)

                if not download_ok:
                    failures += 1
                    status = "failed"

            item = DownloadedItem(sheet, bucket, model_id, cell(row, "Name"), str(model_dir), output_file if download_ok and output_file else None, method, direct_url)

        elif repo:
            method = "git_repo"
            print(f"  clone -> {model_dir}")
            print(f"  repo  -> {repo_to_clone_url(repo)}")
            if args.dry_run:
                status = "planned_clone_repo"
            else:
                try:
                    clone_repo(repo, model_dir, args.overwrite)
                    status = "cloned_repo" if model_dir.exists() else "clone_attempted"
                except Exception as exc:
                    failures += 1
                    status = "failed"
                    error = str(exc)
                    print(f"    FAILED: {exc}", file=sys.stderr)
            item = DownloadedItem(sheet, bucket, model_id, cell(row, "Name"), str(model_dir), None, method, repo)

        else:
            status = "missing_url_or_repo"
            method = None
            print("  SKIP: no direct URL or repo found")

        if item is not None:
            items.append(item)

        if item is not None and status not in {"failed", "missing_url_or_repo"}:
            try:
                ensure_controlnet_config(row, model_dir, token, args.dry_run, args.overwrite)
            except Exception as exc:
                failures += 1
                status = "failed"
                error = str(exc)
                print(f"    CONTROLNET CONFIG FAILED: {exc}", file=sys.stderr)

        if item is not None and status not in {"failed", "missing_url_or_repo"}:
            try:
                packaged_metadata = package_model_metadata(row, model_dir, token, args.dry_run, args.overwrite)
                if metadata_packaging:
                    packaged_metadata = {**packaged_metadata, **metadata_packaging}
                metadata_packaging = packaged_metadata
            except Exception as exc:
                failures += 1
                status = "failed"
                error = str(exc)
                print(f"    METADATA PACKAGING FAILED: {exc}", file=sys.stderr)

        if item is not None and status not in {"failed", "missing_url_or_repo"} and not args.dry_run:
            try:
                postprocess_onnx_model_if_needed(sheet, model_id, model_dir, root, args.dry_run)
            except Exception as exc:
                failures += 1
                status = "failed"
                error = str(exc)
                print(f"    ONNX POSTPROCESS FAILED: {exc}", file=sys.stderr)

        report_entries.append(ReportEntry(
            row_number=row_number,
            sheet_raw=sheet_title,
            sheet=sheet,
            bucket=bucket,
            model_id=model_id,
            name=cell(row, "Name"),
            file_name=cell(row, "File Name"),
            description=cell(row, "Description"),
            model_card=cell(row, "Model Card"),
            download_url=direct_url,
            repo=repo,
            output_folder=str(model_dir),
            output_file=output_file,
            status=status,
            method=method,
            copied_to=[],
            error=error,
            row=row,
            metadata=metadata_packaging,
        ))

    if not args.skip_sdxl_copy and not args.builtins_only:
        copy_targets = ("SDXL Lightning", "SDXL Turbo")
        selected_norm = normalize_dlc_name(selected_dlc)
        should_copy_sdxl = not selected_norm or selected_norm in {normalize_dlc_name("SDXL Base"), normalize_dlc_name("SDXL Lightning"), normalize_dlc_name("SDXL Turbo")}
        if should_copy_sdxl:
            print("\nCopying SDXL style models into SDXL Lightning and SDXL Turbo...")
            for item in list(items):
                if item.sheet.lower() != "sdxl base":
                    continue
                if "base" in item.model_id.lower():
                    continue
                src = Path(item.file_path) if item.file_path else Path(item.folder)
                for target_sheet in copy_targets:
                    if selected_norm and selected_norm != normalize_dlc_name(target_sheet):
                        continue
                    dest_dir = model_output_dir(root, item.bucket, target_sheet, item.model_id)
                    dest = dest_dir / src.name if src.is_file() else dest_dir
                    copy_tree_or_file(src, dest, args.dry_run, args.overwrite)
                    src_metadata = Path(item.folder) / METADATA_DIR_NAME
                    if src_metadata.exists() and src_metadata.is_dir():
                        copy_tree_or_file(src_metadata, dest_dir / METADATA_DIR_NAME, args.dry_run, True)
                    for entry in report_entries:
                        if entry.sheet == item.sheet and entry.model_id == item.model_id and entry.bucket == item.bucket:
                            entry.copied_to.append(str(dest))
                            break

    if not args.skip_report:
        entries_to_write = report_entries
        if selected_dlc:
            entries_to_write = merge_report_entries(load_existing_report_entries(report_path), report_entries)
        write_download_report(root, report_path, entries_to_write, args.dry_run)

    if not args.skip_bake_plan and not args.dry_run and not args.builtins_only:
        write_bake_plan(root, items)

    if args.builtins_only and not args.dry_run:
        # A successful subprocess exit must mean all five runtime models exist.
        # Otherwise an absent catalog row could silently leave BuiltIn empty.
        for builtin_id in sorted(set(BUILTIN_MODEL_IDS.values())):
            folder = builtin_root / builtin_id
            if not builtin_has_weights(folder):
                failures += 1
                print(f"BUILTIN MISSING WEIGHTS: {folder}", file=sys.stderr)
        print(f"BuiltIn destination: {builtin_root}")

    print(f"\nDone. Failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
