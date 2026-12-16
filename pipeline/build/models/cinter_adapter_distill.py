#!/usr/bin/env python3
"""Distill Mitsua's original text-conditioning space into the Cinter adapter.

This is a *training-only* teacher stage.  The original Mitsua/OpenCLIP text
encoder is loaded only while constructing the adapter.  It is never required by
the final Cinter runtime path:

    runtime: Pleias -> Cinter adapter -> Mitsua U-Net

The teacher gives us the exact 77x1024 conditioning representation that the
frozen Mitsua U-Net was trained to consume.  We therefore train the adapter to
map the probe-selected Pleias layer-3 masked-mean representation onto that target through a learned low-rank sequence decoder, rather than
asking a randomly initialized bridge to discover the entire representation
through diffusion-noise loss alone.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# Allow this build utility to run directly without relying on the working directory.
CINTERFORGE_SOURCE_ROOT = Path(__file__).resolve().parents[4]
SERVER_ROOT = CINTERFORGE_SOURCE_ROOT / "CinterForgeServer"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from cf.io.CinterFileIO import cinterforgeBuildsRootPath

from cinter_adapter import (
    AdapterConfig,
    TRAINING_SCHEMA,
    atomic_write_json,
    cache_index,
    cinter_paths,
    load_contract_and_config,
    make_adapter,
    read_manifest,
    runtime_dtype,
    select_device,
    sha256,
    teacher_safe_dir,
    load_semantic_teacher,
    semantic_teacher_conditioning,
    NATIVE_MITSUA_TARGET_SCHEMA,
)

DISTILL_SCHEMA = "cinterforge.cinter-adapter-distillation.v5"
TEACHER_SAFE_REPO = "Mitsua/mitsua-diffusion-one"
TEACHER_SAFE_REVISION = "6743e0024fdd025c5733ddf6b024190a0803b7c7"
TEACHER_SAFE_FILENAME = "text_encoder/model.safetensors"


def fail(message: str) -> None:
    raise RuntimeError(message)


def fmt(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "unknown"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds/60:.1f}m"
    return f"{seconds/3600:.2f}h"




def prepare_teacher(paths: dict[str, Path]) -> Path:
    """Stage Mitsua's official safetensors text encoder for construction only."""
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        fail(f"huggingface_hub is required to stage the safe Mitsua teacher: {exc}")

    staged_config = paths["mitsua"] / "text_encoder" / "config.json"
    if not staged_config.is_file():
        fail(f"Pinned Mitsua text-encoder config is missing: {staged_config}")

    target = teacher_safe_dir(paths)
    target.mkdir(parents=True, exist_ok=True)
    weights = target / "model.safetensors"
    config = target / "config.json"

    if not weights.is_file():
        print("Cinter teacher: downloading official Mitsua safetensors text encoder...", flush=True)
        downloaded = Path(hf_hub_download(
            repo_id=TEACHER_SAFE_REPO,
            filename=TEACHER_SAFE_FILENAME,
            revision=TEACHER_SAFE_REVISION,
        ))
        shutil.copy2(downloaded, weights)
    if not config.is_file():
        shutil.copy2(staged_config, config)

    metadata = {
        "schema": "cinterforge.cinter-teacher-artifact.v2",
        "purpose": "construction_only_native_conditioning_target",
        "repo": TEACHER_SAFE_REPO,
        "safetensors_revision": TEACHER_SAFE_REVISION,
        "filename": TEACHER_SAFE_FILENAME,
        "weights_sha256": sha256(weights),
        "native_conditioning_target_schema": NATIVE_MITSUA_TARGET_SCHEMA,
        "final_runtime_dependency": False,
        "reason": "safe serialization for exact Mitsua native-conditioning construction",
    }
    atomic_write_json(target / "teacher_metadata.json", metadata)
    print("Cinter native-conditioning encoder artifact: CURRENT", flush=True)
    print(f"  weights: {weights}", flush=True)
    print(f"  revision: {TEACHER_SAFE_REVISION}", flush=True)
    return target


def caption_map(path: Path) -> dict[str, str]:
    rows = read_manifest(path)
    result: dict[str, str] = {}
    for row in rows:
        sid = row["id"]
        if sid in result:
            fail(f"Duplicate training sample id in manifest: {sid}")
        result[sid] = row["caption"]
    return result


def cache_batches(
    torch: Any,
    shard_paths: list[Path],
    captions: dict[str, str],
    batch_size: int,
    shuffle: bool,
    seed: int,
):
    shard_order = list(shard_paths)
    if shuffle:
        random.Random(seed).shuffle(shard_order)
    for shard_path in shard_order:
        data = torch.load(shard_path, map_location="cpu", weights_only=False)
        ids = data.get("ids")
        hidden = data.get("hidden")
        mask = data.get("mask")
        if not isinstance(ids, list) or hidden is None or mask is None or len(ids) != int(hidden.shape[0]):
            fail(f"Invalid Pleias cache shard: {shard_path}")
        indices = list(range(len(ids)))
        if shuffle:
            random.Random(seed ^ hash(shard_path.name)).shuffle(indices)
        for start in range(0, len(indices), batch_size):
            picked = indices[start:start + batch_size]
            index = torch.tensor(picked, dtype=torch.long)
            batch_ids = [str(ids[i]) for i in picked]
            try:
                batch_captions = [captions[sid] for sid in batch_ids]
            except KeyError as exc:
                fail(f"Cached sample id is absent from training manifest: {exc}")
            yield hidden.index_select(0, index), mask.index_select(0, index), batch_captions


def validate(
    torch: Any,
    adapter: Any,
    teacher_tokenizer: Any,
    teacher_encoder: Any,
    shard_paths: list[Path],
    captions: dict[str, str],
    device: str,
    batch_size: int,
    max_batches: int,
) -> tuple[float, float]:
    adapter.eval()
    mse_values: list[float] = []
    cos_values: list[float] = []
    with torch.no_grad():
        for n, (hidden_cpu, mask_cpu, texts) in enumerate(
            cache_batches(torch, shard_paths, captions, batch_size, False, 0)
        ):
            if n >= max_batches:
                break
            hidden = hidden_cpu.to(device=device, dtype=torch.float32)
            teacher = semantic_teacher_conditioning(
                torch, teacher_tokenizer, teacher_encoder, texts, device
            )
            mask = mask_cpu.to(device=device)
            predicted = adapter(hidden, mask)
            mse = torch.nn.functional.mse_loss(predicted.float(), teacher.float())
            cosine = torch.nn.functional.cosine_similarity(
                predicted.float(), teacher.float(), dim=-1
            ).mean()
            mse_values.append(float(mse.cpu()))
            cos_values.append(float(cosine.cpu()))
    adapter.train()
    if not mse_values:
        fail("Distillation validation produced no batches")
    return sum(mse_values) / len(mse_values), sum(cos_values) / len(cos_values)




def _stable_cache_identity(metadata_path: Path) -> dict[str, Any]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    shards = metadata.get("shards")
    if not isinstance(shards, list) or not shards:
        fail(f"Invalid cache metadata (no shards): {metadata_path}")
    return {
        "schema": metadata.get("schema"),
        "cache_format_version": metadata.get("cache_format_version"),
        "split": metadata.get("split"),
        "manifest_sha256": metadata.get("manifest_sha256"),
        # Deliberately do not include source_contract_sha256 here.  The contract is
        # regenerated by STEP 2 and may change byte-for-byte when unrelated
        # STEP 6B metadata changes.  The semantic cache dependencies are captured
        # below by the pinned source revisions, extraction invariants, and exact
        # shard hashes.  This keeps STEP 6A reusable across connector-only passes.
        "pleias_revision": metadata.get("pleias_revision"),
        "mitsua_revision": metadata.get("mitsua_revision"),
        "resolution": metadata.get("resolution"),
        "cache_shard_size": metadata.get("cache_shard_size"),
        "hidden_storage_dtype": metadata.get("hidden_storage_dtype"),
        "latent_storage_dtype": metadata.get("latent_storage_dtype"),
        "latent_source": metadata.get("latent_source"),
        "latent_scale": metadata.get("latent_scale"),
        "sample_count": metadata.get("sample_count"),
        "shards": [
            {
                "file": shard.get("file"),
                "samples": shard.get("samples"),
                "sha256": shard.get("sha256"),
            }
            for shard in shards
        ],
    }


def _distilled_v4_architecture_identity(cfg: AdapterConfig) -> dict[str, Any]:
    """Return only fields that change the Step-6 sequence_resampler_v4 graph.

    AdapterConfig is shared with later connector architectures. New fields added
    for Step 6B (for example source_layers in Pass 19) must never invalidate the
    reusable V4 distillation artifact when SequenceResamplerAdapter does not use
    them.
    """
    keys = (
        "architecture", "input_dim", "model_dim", "output_dim",
        "sequence_length", "num_heads", "num_layers",
        "feedforward_dim", "dropout", "activation", "layer_norm",
        "pleias_layer", "pleias_view",
    )
    identity = {key: getattr(cfg, key) for key in keys}
    if identity["architecture"] != "sequence_resampler_v4":
        fail(
            "Step 6 distillation architecture identity requires "
            f"sequence_resampler_v4, got {identity['architecture']!r}"
        )
    return identity


def _stable_contract_identity(contract_path: Path) -> dict[str, Any]:
    """Return only contract fields that can change STEP 6A semantics.

    The full conditioning_interface.json is generated by STEP 2.  Hashing the
    whole file couples reusable V4 distillation to unrelated connector/build
    metadata.  Distillation only depends on the pinned source identities and the
    Pleias/Mitsua tensor boundary.
    """
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    pleias = contract.get("pleias_output") or {}
    mitsua = contract.get("mitsua_input") or {}
    sources = contract.get("sources") or {}
    return {
        "schema": contract.get("schema"),
        "pleias_revision": (sources.get("pleias") or {}).get("revision"),
        "mitsua_revision": (sources.get("mitsua") or {}).get("revision"),
        "pleias_hidden_size": pleias.get("hidden_size"),
        "pleias_sequence_length": pleias.get("conditioning_sequence_length"),
        "pleias_attention_mask": pleias.get("attention_mask"),
        "mitsua_cross_attention_dim": mitsua.get("cross_attention_dim"),
        "mitsua_sequence_length": mitsua.get("sequence_length"),
    }


def _normalize_v3_signature_for_v4(recorded: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    """Normalize a Pass-18 v3 signature for one-time stable-boundary upgrade."""
    normalized = dict(recorded)
    normalized["schema"] = "cinterforge.cinter-adapter-distillation-signature.v4"
    normalized.pop("source_contract_sha256", None)
    normalized["source_contract_identity"] = expected.get("source_contract_identity")
    for key in ("train_cache_identity", "validation_cache_identity"):
        identity = normalized.get(key)
        if isinstance(identity, dict):
            identity = dict(identity)
            identity.pop("source_contract_sha256", None)
            normalized[key] = identity
    return normalized


def distillation_signature(
    model_root: Path,
    cache_root: Path,
    train_manifest: Path,
    validation_manifest: Path,
    output_dir: Path,
    cfg: AdapterConfig,
    args: Any,
) -> dict[str, Any]:
    """Return only the inputs that can change STEP 6A's learned artifact.

    STEP 6A must not be invalidated by STEP 6B implementation changes or by
    non-semantic cache metadata churn such as completion timestamps.  The cache
    identity below includes the actual shard hashes and all feature-extraction
    invariants, so it is both strict and stable.
    """
    paths = cinter_paths(model_root)
    teacher_weights = teacher_safe_dir(paths) / "model.safetensors"
    train_cache_meta = cache_root / "train" / "cache_metadata.json"
    val_cache_meta = cache_root / "validation" / "cache_metadata.json"
    required = (
        paths["contract"], teacher_weights, train_manifest, validation_manifest,
        train_cache_meta, val_cache_meta,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        fail("Cannot compute distillation signature; missing required inputs: " + ", ".join(missing))
    return {
        "schema": "cinterforge.cinter-adapter-distillation-signature.v4",
        "distillation_schema": DISTILL_SCHEMA,
        "native_conditioning_target_schema": NATIVE_MITSUA_TARGET_SCHEMA,
        "native_tokenizer_vocab_sha256": sha256(paths["mitsua"] / "tokenizer" / "vocab.json"),
        "native_tokenizer_merges_sha256": sha256(paths["mitsua"] / "tokenizer" / "merges.txt"),
        "source_contract_identity": _stable_contract_identity(paths["contract"]),
        "teacher_weights_sha256": sha256(teacher_weights),
        "train_manifest_sha256": sha256(train_manifest),
        "validation_manifest_sha256": sha256(validation_manifest),
        "train_cache_identity": _stable_cache_identity(train_cache_meta),
        "validation_cache_identity": _stable_cache_identity(val_cache_meta),
        "adapter_architecture": _distilled_v4_architecture_identity(cfg),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "cosine_weight": args.cosine_weight,
        "sequence_delta_weight": args.sequence_delta_weight,
        "moment_weight": args.moment_weight,
        "max_validation_mse": args.max_validation_mse,
        "min_validation_cosine": args.min_validation_cosine,
        "validation_batches": args.validation_batches,
        "seed": args.seed,
    }


def _legacy_v1_signature_compatible(recorded: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Accept signature-v1 artifacts when all true STEP 6A inputs still match.

    v1 hashed cache_metadata.json byte-for-byte.  That accidentally included
    bookkeeping fields such as completed_utc, so an unchanged frozen-feature
    cache could invalidate a perfectly good distillation.  We intentionally
    ignore only those two metadata-file hashes and compare every remaining
    distillation dependency.
    """
    if expected.get("native_conditioning_target_schema") == NATIVE_MITSUA_TARGET_SCHEMA:
        return False
    if recorded.get("schema") != "cinterforge.cinter-adapter-distillation-signature.v1":
        return False
    keys = (
        "distillation_schema", "source_contract_sha256", "teacher_weights_sha256",
        "train_manifest_sha256", "validation_manifest_sha256", "adapter_architecture",
        "steps", "batch_size", "learning_rate", "weight_decay", "cosine_weight",
        "sequence_delta_weight", "moment_weight", "max_validation_mse",
        "min_validation_cosine", "validation_batches", "seed",
    )
    return all(recorded.get(key) == expected.get(key) for key in keys)


def completed_distillation_is_current(
    output_dir: Path, expected_signature: dict[str, Any], cfg: AdapterConfig, args: Any
) -> tuple[bool, str, dict[str, Any] | None]:
    weights = output_dir / "adapter.pt"
    metadata_path = output_dir / "adapter_metadata.json"
    if not weights.is_file() or not metadata_path.is_file():
        return False, "missing completed adapter.pt/adapter_metadata.json", None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid adapter_metadata.json: {exc}", None
    if metadata.get("status") != "trained":
        return False, f"metadata status is {metadata.get('status')!r}", metadata
    if metadata.get("weights_sha256") != sha256(weights):
        return False, "adapter weights hash mismatch", metadata

    recorded = metadata.get("distillation_signature")
    if isinstance(recorded, dict):
        if recorded == expected_signature:
            return True, "matching distillation signature", metadata
        if recorded.get("schema") == "cinterforge.cinter-adapter-distillation-signature.v3":
            normalized = _normalize_v3_signature_for_v4(recorded, expected_signature)
            if normalized == expected_signature:
                metadata["distillation_signature"] = expected_signature
                atomic_write_json(metadata_path, metadata)
                return True, "Pass 18 v3 artifact validated and upgraded to stable Step-6 signature v4", metadata
        if _legacy_v1_signature_compatible(recorded, expected_signature):
            metadata["distillation_signature"] = expected_signature
            atomic_write_json(metadata_path, metadata)
            return True, "signature-v1 artifact validated and upgraded to stable signature-v2", metadata
        return False, "distillation signature changed", metadata

    # Passes before signatures did not record input hashes.  Accept a completed
    # V4 artifact only when every recorded architecture/training invariant still
    # matches. STEP 2 and STEP 5 validate source/cache integrity immediately
    # before this stage. Upgrade metadata so future invalidation is exact.
    legacy_ok = (
        metadata.get("method") == "mitsua_native_conditioning_distillation_v5_layer3_sequence_resampler"
        and metadata.get("adapter_architecture") == _distilled_v4_architecture_identity(cfg)
        and metadata.get("steps") == args.steps
        and metadata.get("batch_size") == args.batch_size
        and metadata.get("learning_rate") == args.lr
        and bool((metadata.get("final_gate") or {}).get("passed"))
        and (metadata.get("teacher") or {}).get("final_runtime_dependency") is False
    )
    if not legacy_ok:
        return False, "legacy completed distillation does not match current V4 invariants", metadata
    metadata["distillation_signature"] = expected_signature
    atomic_write_json(metadata_path, metadata)
    return True, "legacy V4 artifact validated and upgraded with stable signature-v2", metadata


def migrate_legacy_duplicated_output(
    model_root: Path,
    output_dir: Path,
    expected_signature: dict[str, Any],
    cfg: AdapterConfig,
    args: Any,
) -> bool:
    """Recover the completed STEP 6A artifact written by the Pass 11 path bug.

    Pass 11 briefly appended Builds/Packs/Built to an already-resolved Models
    root.  If that completed artifact exists and validates, migrate only the
    runtime distillation outputs into the corrected directory. This is explicit
    one-time recovery, not a runtime fallback.
    """
    legacy_dir = model_root / "Builds" / "Packs" / "Built" / "Cinter" / "_construction" / "adapter_distilled"
    try:
        if legacy_dir.resolve() == output_dir.resolve():
            return False
    except Exception:
        pass
    current, reason, metadata = completed_distillation_is_current(
        legacy_dir, expected_signature, cfg, args
    )
    if not current:
        return False
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("adapter.pt", "adapter_metadata.json"):
        shutil.copy2(legacy_dir / name, output_dir / name)
    for stale_name in ("distillation_state.pt", "distillation_progress.json"):
        stale = output_dir / stale_name
        if stale.exists():
            stale.unlink()
    print("Cinter adapter distillation: MIGRATED completed artifact from legacy duplicated Pass 11 path")
    print(f"  from: {legacy_dir}")
    print(f"  to:   {output_dir}")
    print(f"  validation: {reason}")
    return True

def main() -> int:
    parser = argparse.ArgumentParser(description="Train Cinter adapter against Mitsua's exact native inference conditioning")
    parser.add_argument("--root", default=str(cinterforgeBuildsRootPath(CINTERFORGE_SOURCE_ROOT) / "Packs" / "Built"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--cache-root", default=str(cinterforgeBuildsRootPath(CINTERFORGE_SOURCE_ROOT) / "CinterTraining" / "AdapterCache"))
    parser.add_argument("--train-manifest", default=str(cinterforgeBuildsRootPath(CINTERFORGE_SOURCE_ROOT) / "CinterTraining" / "Adapter" / "manifests" / "train.jsonl"))
    parser.add_argument("--validation-manifest", default=str(cinterforgeBuildsRootPath(CINTERFORGE_SOURCE_ROOT) / "CinterTraining" / "Adapter" / "manifests" / "validation.jsonl"))
    parser.add_argument("--output", default=str(cinterforgeBuildsRootPath(CINTERFORGE_SOURCE_ROOT) / "Packs" / "Built" / "Cinter" / "_construction" / "adapter"))
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--cosine-weight", type=float, default=0.25)
    parser.add_argument("--sequence-delta-weight", type=float, default=0.10)
    parser.add_argument("--moment-weight", type=float, default=0.05)
    parser.add_argument("--max-validation-mse", type=float, default=0.72)
    parser.add_argument("--min-validation-cosine", type=float, default=0.58)
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--validation-batches", type=int, default=16)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--prepare-teacher", action="store_true", help="Stage the official safe Mitsua teacher serialization and exit")
    args = parser.parse_args()

    model_root = Path(args.root).resolve()
    paths = cinter_paths(model_root)
    if args.prepare_teacher:
        prepare_teacher(paths)
        return 0

    if args.steps < 1 or args.batch_size < 1 or args.lr <= 0:
        fail("Invalid distillation training settings")

    cache_root = Path(args.cache_root).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_manifest = Path(args.train_manifest).resolve()
    validation_manifest = Path(args.validation_manifest).resolve()
    _contract, cfg = load_contract_and_config(model_root)
    expected_signature = distillation_signature(
        model_root, cache_root, train_manifest, validation_manifest, output_dir, cfg, args
    )
    rebuild_reason: str | None = None
    if not args.retrain:
        current, reason, _metadata = completed_distillation_is_current(
            output_dir, expected_signature, cfg, args
        )
        if not current and migrate_legacy_duplicated_output(
            model_root, output_dir, expected_signature, cfg, args
        ):
            current, reason, _metadata = completed_distillation_is_current(
                output_dir, expected_signature, cfg, args
            )
        if current:
            print(f"Cinter adapter distillation: CURRENT — {reason}")
            print(f"  weights: {output_dir / 'adapter.pt'}")
            return 0
        rebuild_reason = reason
        print(f"Cinter adapter distillation: rebuild required — {reason}")

    try:
        import torch
    except Exception as exc:
        fail(f"PyTorch unavailable: {exc}")

    _train_meta, train_shards = cache_index(cache_root, "train")
    _val_meta, val_shards = cache_index(cache_root, "validation")
    train_captions = caption_map(train_manifest)
    val_captions = caption_map(validation_manifest)

    device = select_device(torch, args.device)
    dtype = runtime_dtype(torch, device)
    teacher_tokenizer, teacher_encoder = load_semantic_teacher(paths, device, dtype)
    adapter = make_adapter(torch, cfg).to(device=device, dtype=torch.float32)
    adapter.train()

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    state_path = output_dir / "distillation_state.pt"
    progress_path = output_dir / "distillation_progress.json"
    if args.retrain:
        for stale in (state_path, progress_path):
            if stale.exists():
                stale.unlink()

    step = 0
    best_val: float | None = None
    resumed = False
    if state_path.is_file() and not args.retrain:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        state_schema = state.get("schema")
        if state_schema != DISTILL_SCHEMA:
            if rebuild_reason is not None:
                print(
                    "Cinter adapter distillation: stale checkpoint ignored — "
                    f"schema={state_schema!r} rebuild_reason={rebuild_reason}"
                )
                state_path.unlink()
                if progress_path.exists():
                    progress_path.unlink()
            else:
                fail(f"Unsupported distillation checkpoint schema: {state_schema!r}")
        else:
            adapter.load_state_dict(state["adapter"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            for group_state in optimizer.state.values():
                for key, value in list(group_state.items()):
                    if torch.is_tensor(value):
                        group_state[key] = value.to(device)
            # Optimizer checkpoints contain the old LR.  A continuation pass must
            # explicitly honor the current command/default LR rather than silently
            # restoring the previous value.
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = args.lr
            step = int(state.get("step", 0))
            best_val = state.get("best_validation_mse")
            resumed = True
            print(f"Cinter adapter distillation: RESUME step {step}/{args.steps} lr={args.lr}")
    if not resumed:
        print("Cinter adapter distillation: START")

    print(f"  device: {device}")
    print(f"  native conditioning encoder: {teacher_safe_dir(paths)} (CONSTRUCTION ONLY, safetensors)")
    print("  final runtime native-text-encoder dependency: NONE")
    print(f"  adapter: {cfg.architecture} Pleias layer={cfg.pleias_layer} view={cfg.pleias_view}")
    print(f"  steps: {args.steps} batch={args.batch_size} lr={args.lr}")
    print(
        f"  loss weights: cosine={args.cosine_weight} "
        f"sequence_delta={args.sequence_delta_weight} moment={args.moment_weight}"
    )

    started = time.monotonic()
    start_step = step
    epoch = 0
    recent: list[float] = []
    last_val: float | None = None
    last_cos: float | None = None

    while step < args.steps:
        epoch += 1
        for hidden_cpu, mask_cpu, texts in cache_batches(
            torch, train_shards, train_captions, args.batch_size, True, args.seed + epoch
        ):
            if step >= args.steps:
                break
            hidden = hidden_cpu.to(device=device, dtype=torch.float32)
            teacher = semantic_teacher_conditioning(
                torch, teacher_tokenizer, teacher_encoder, texts, device
            )
            mask = mask_cpu.to(device=device)
            predicted = adapter(hidden, mask)
            predicted_f = predicted.float()
            teacher_f = teacher.float()
            mse = torch.nn.functional.mse_loss(predicted_f, teacher_f)
            cosine = 1.0 - torch.nn.functional.cosine_similarity(
                predicted_f, teacher_f, dim=-1
            ).mean()
            predicted_delta = predicted_f[:, 1:, :] - predicted_f[:, :-1, :]
            teacher_delta = teacher_f[:, 1:, :] - teacher_f[:, :-1, :]
            sequence_delta = torch.nn.functional.mse_loss(predicted_delta, teacher_delta)
            predicted_mean = predicted_f.mean(dim=(1, 2))
            teacher_mean = teacher_f.mean(dim=(1, 2))
            predicted_std = predicted_f.std(dim=(1, 2), unbiased=False)
            teacher_std = teacher_f.std(dim=(1, 2), unbiased=False)
            moment_loss = (
                torch.nn.functional.mse_loss(predicted_mean, teacher_mean)
                + torch.nn.functional.mse_loss(predicted_std, teacher_std)
            )
            loss = (
                mse
                + args.cosine_weight * cosine
                + args.sequence_delta_weight * sequence_delta
                + args.moment_weight * moment_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            step += 1
            value = float(loss.detach().cpu())
            recent.append(value)
            recent = recent[-200:]

            if step % args.validate_every == 0 or step == args.steps:
                last_val, last_cos = validate(
                    torch, adapter, teacher_tokenizer, teacher_encoder,
                    val_shards, val_captions, device,
                    args.batch_size, args.validation_batches,
                )
                if best_val is None or last_val < best_val:
                    best_val = last_val
                    torch.save(
                        {"state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()}, "config": cfg.__dict__, "step": step, "validation_mse": last_val},
                        output_dir / "adapter_best.pt",
                    )
                print(
                    f"  distill validation step={step} mse={last_val:.6f} "
                    f"cos={last_cos:.5f} best_mse={best_val:.6f}",
                    flush=True,
                )

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                elapsed = max(time.monotonic() - started, 1e-9)
                done = step - start_step
                rate = done / elapsed if done else 0.0
                eta = (args.steps - step) / rate if rate > 0 else float("inf")
                mean = sum(recent) / len(recent)
                print(
                    f"Cinter adapter distill: step={step}/{args.steps} "
                    f"loss={value:.6f} mean={mean:.6f} rate={rate:.3f} step/s "
                    f"elapsed={fmt(elapsed)} eta={fmt(eta)}",
                    flush=True,
                )

            if step % args.checkpoint_every == 0 or step == args.steps:
                torch.save(
                    {
                        "schema": DISTILL_SCHEMA,
                        "step": step,
                        "adapter": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                        "optimizer": optimizer.state_dict(),
                        "best_validation_mse": best_val,
                    },
                    state_path,
                )
                atomic_write_json(
                    progress_path,
                    {
                        "schema": DISTILL_SCHEMA,
                        "status": "training" if step < args.steps else "trained",
                        "step": step,
                        "steps": args.steps,
                        "best_validation_mse": best_val,
                        "last_validation_mse": last_val,
                        "last_validation_cosine": last_cos,
                    },
                )

    final_mse, final_cos = validate(
        torch, adapter, teacher_tokenizer, teacher_encoder,
        val_shards, val_captions, device,
        args.batch_size, args.validation_batches,
    )
    print(
        f"Cinter adapter V4 final gate: mse={final_mse:.6f} cosine={final_cos:.5f} "
        f"(required mse<={args.max_validation_mse:.6f}, "
        f"cosine>={args.min_validation_cosine:.5f})",
        flush=True,
    )
    if final_mse > args.max_validation_mse or final_cos < args.min_validation_cosine:
        fail(
            "Cinter adapter V4 rejected: held-out Mitsua conditioning equivalence "
            f"did not meet the acceptance gate (mse={final_mse:.6f}, "
            f"cosine={final_cos:.5f}). adapter.pt was NOT replaced."
        )

    weights = output_dir / "adapter.pt"
    torch.save(
        {"state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()}, "config": cfg.__dict__},
        weights,
    )
    metadata = {
        "schema": TRAINING_SCHEMA,
        "status": "trained",
        "method": "mitsua_native_conditioning_distillation_v5_layer3_sequence_resampler",
        "adapter_architecture": _distilled_v4_architecture_identity(cfg),
        "weights": weights.name,
        "weights_sha256": sha256(weights),
        "best_weights": "adapter_best.pt" if (output_dir / "adapter_best.pt").is_file() else None,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "best_validation_mse": best_val,
        "last_validation_mse": last_val,
        "last_validation_cosine": last_cos,
        "final_gate": {
            "validation_mse": final_mse,
            "validation_cosine": final_cos,
            "max_validation_mse": args.max_validation_mse,
            "min_validation_cosine": args.min_validation_cosine,
            "passed": True,
        },
        "teacher": {
            "purpose": "training_only",
            "source": "Mitsua Diffusion One original text_encoder/tokenizer",
            "final_runtime_dependency": False,
        },
        "frozen": {"pleias": True, "mitsua_text_encoder": True},
        "final_runtime_openclip_dependency": False,
        "distillation_signature": expected_signature,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write_json(output_dir / "adapter_metadata.json", metadata)
    if state_path.exists():
        state_path.unlink()
    print("Cinter adapter distillation: PASS")
    print(f"  weights: {weights}")
    print(f"  best validation MSE: {best_val}")
    print("  final runtime still uses Pleias -> adapter -> Mitsua; teacher is not packaged")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCinter adapter distillation interrupted; checkpoint preserved.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
