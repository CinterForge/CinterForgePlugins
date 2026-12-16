#!/usr/bin/env python3
"""Validate staged Cinter source models and freeze the Pleias -> Mitsua interface.

This is Phase 0 source preparation, deliberately before adapter training. It does
not create Builds/Packs/Built/Cinter/cinter, because that path is reserved for a
successfully constructed runtime. Outputs live under Cinter/_construction until
adapter + LoRA construction completes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

# Standalone DLC scripts must resolve generated products outside Cinter.
SERVER_ROOT = Path(__file__).resolve().parents[3]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from cf.io.CinterFileIO import cinterforgeBuildsRootPath

BUILDS_ROOT = cinterforgeBuildsRootPath(Path(__file__).resolve().parents[4])

SCHEMA = "cinterforge.cinter-conditioning-interface.v1"
SOURCE_SCHEMA = "cinterforge.model-source.v1"
PLEIAS_ID = "PleIAs/Pleias-RAG-1B"
MITSUA_ID = "Mitsua/mitsua-diffusion-one"


def fail(message: str) -> None:
    raise RuntimeError(message)


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        fail(f"Required JSON file is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        fail(f"Invalid JSON in {path}: {exc}")
    if not isinstance(value, dict):
        fail(f"Expected JSON object in {path}")
    return value


def source_manifest(model_dir: Path, expected_repo: str) -> dict[str, Any]:
    manifest = load_json(model_dir / "cinterforge_source.json")
    if manifest.get("schema") != SOURCE_SCHEMA:
        fail(f"Unsupported source manifest schema in {model_dir}: {manifest.get('schema')!r}")
    if manifest.get("repo_id") != expected_repo:
        fail(
            f"Wrong source repository in {model_dir}: expected {expected_repo!r}, "
            f"got {manifest.get('repo_id')!r}"
        )
    revision = str(manifest.get("resolved_revision") or "").strip()
    if len(revision) < 7:
        fail(f"Source manifest has no resolved immutable revision: {model_dir}")
    return manifest


def require_files(root: Path, relative_paths: tuple[str, ...]) -> None:
    missing = [name for name in relative_paths if not (root / name).is_file()]
    if missing:
        fail(f"Incomplete staged source {root}; missing: {', '.join(missing)}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_pleias(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = source_manifest(root, PLEIAS_ID)
    require_files(
        root,
        (
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ),
    )
    cfg = load_json(root / "config.json")
    expected = {
        "model_type": "llama",
        "hidden_size": 2048,
        "num_hidden_layers": 22,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 4096,
        "vocab_size": 65536,
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            fail(f"Unexpected Pleias config {key}: expected {value!r}, got {cfg.get(key)!r}")
    return manifest, cfg


def validate_mitsua(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = source_manifest(root, MITSUA_ID)
    require_files(
        root,
        (
            "model_index.json",
            "mitsua-diffusion-one.yaml",
            "mitsua-diffusion-one-base.yaml",
            "mitsua-diffusion-one-base.ckpt",
            "unet/config.json",
            "unet/diffusion_pytorch_model.bin",
            "vae/config.json",
            "vae/diffusion_pytorch_model.bin",
            "text_encoder/config.json",
        ),
    )
    unet = load_json(root / "unet/config.json")
    cross_attention_dim = unet.get("cross_attention_dim")
    if cross_attention_dim != 1024:
        fail(f"Unexpected Mitsua U-Net cross_attention_dim: expected 1024, got {cross_attention_dim!r}")
    yaml_text = (root / "mitsua-diffusion-one.yaml").read_text(encoding="utf-8", errors="strict")
    if "FrozenOpenCLIPEmbedder" not in yaml_text:
        fail("Mitsua reference YAML no longer declares FrozenOpenCLIPEmbedder; conditioning assumptions changed")
    if "context_dim: 1024" not in yaml_text:
        fail("Mitsua reference YAML no longer declares context_dim: 1024")
    return manifest, unet


def build_contract(
    pleias_manifest: dict[str, Any],
    pleias_cfg: dict[str, Any],
    mitsua_manifest: dict[str, Any],
    mitsua_unet: dict[str, Any],
    pleias_root: Path,
    mitsua_root: Path,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "status": "frozen_for_adapter_training",
        "sources": {
            "pleias": {
                "repo_id": PLEIAS_ID,
                "revision": pleias_manifest["resolved_revision"],
                "config_sha256": sha256(pleias_root / "config.json"),
                "weights_sha256": sha256(pleias_root / "model.safetensors"),
            },
            "mitsua": {
                "repo_id": MITSUA_ID,
                "revision": mitsua_manifest["resolved_revision"],
                "unet_config_sha256": sha256(mitsua_root / "unet/config.json"),
                "base_checkpoint_sha256": sha256(mitsua_root / "mitsua-diffusion-one-base.ckpt"),
            },
        },
        "pleias_output": {
            "representation": "per_token_hidden_state",
            "hidden_state_index": -1,
            "hidden_size": pleias_cfg["hidden_size"],
            "model_context_limit": pleias_cfg["max_position_embeddings"],
            "conditioning_sequence_length": 77,
            "padding": "right_to_77_with_existing_vocab_id_attention_masked",
            "padding_token_policy": "do_not_add_or_require_a_tokenizer_pad_token",
            "truncation": "right_to_77",
            "attention_mask": "required",
            "dtype": "bfloat16",
            "batch_layout": "batch_sequence_hidden",
            "normalization": "model_final_hidden_state",
        },
        "mitsua_input": {
            "conditioning": "cross_attention_encoder_hidden_states",
            "cross_attention_dim": mitsua_unet["cross_attention_dim"],
            "sequence_length": 77,
            "batch_layout": "batch_sequence_hidden",
            "original_text_encoder": "OpenCLIP ViT-H/14 reference only; forbidden in final Cinter conditioning path",
        },
        "adapter_boundary": {
            "input_shape": ["batch", 77, pleias_cfg["hidden_size"]],
            "output_shape": ["batch", 77, mitsua_unet["cross_attention_dim"]],
            "input_dtype": "bfloat16",
            "output_dtype": "bfloat16",
            "architecture": "token_mlp_v1",
            "hidden_size": 2048,
            "activation": "gelu",
            "layer_norm": True,
        },
        "classifier_free_guidance": {
            "unconditional_source": "Pleias encoding of empty text through the same frozen interface and adapter; one existing vocabulary token remains attended if tokenizer emits no tokens",
            "separate_legacy_openclip_path": False,
        },
        "platform_contract": {
            "nvidia": "required",
            "amd": "required",
            "apple": "required",
            "note": "Adapter architecture/export must remain implementable on all three targets.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(BUILDS_ROOT / "Packs" / "Built"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    model_root = Path(args.root).resolve()
    cinter_root = model_root / "Cinter"
    pleias_root = cinter_root / "pleias-rag-1b"
    mitsua_root = cinter_root / "mitsua-diffusion-one"
    out_dir = cinter_root / "_construction"
    out_path = out_dir / "conditioning_interface.json"
    report_path = out_dir / "source_validation.json"

    if args.dry_run:
        print(f"Cinter source validation would read: {pleias_root}")
        print(f"Cinter source validation would read: {mitsua_root}")
        print(f"Conditioning contract would be written: {out_path}")
        return 0

    pleias_manifest, pleias_cfg = validate_pleias(pleias_root)
    mitsua_manifest, mitsua_unet = validate_mitsua(mitsua_root)
    contract = build_contract(
        pleias_manifest, pleias_cfg, mitsua_manifest, mitsua_unet, pleias_root, mitsua_root
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    report = {
        "schema": "cinterforge.cinter-source-validation.v1",
        "status": "passed",
        "pleias_revision": pleias_manifest["resolved_revision"],
        "mitsua_revision": mitsua_manifest["resolved_revision"],
        "conditioning_interface": str(out_path),
        "final_cinter_runtime_created": False,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Cinter Phase 0 source validation: PASS")
    print(f"  Pleias: {pleias_manifest['resolved_revision']}")
    print(f"  Mitsua: {mitsua_manifest['resolved_revision']}")
    print(f"  Contract: {out_path}")
    print("  Final Cinter runtime: NOT CREATED (adapter training is next)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
