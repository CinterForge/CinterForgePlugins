#!/usr/bin/env python3
"""Semantic alignment probe for Cinter Pleias -> ELLA/TSC -> Mitsua checkpoints.

This diagnostic intentionally does not train anything. It compares a fixed set of
semantic pairs at four boundaries:

1. Pleias representation expected by each checkpoint.
2. Pleias representation after a checkpoint's language-side bridge LoRA, if any.
3. ELLA/TSC conditioning at early/mid/late diffusion timesteps.
4. Mitsua's exact native CLIP conditioning teacher.

The report is designed to answer where fine semantic distinctions first collapse.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import cinter_adapter as ca
import cinter_ella_train as et

PROBE_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("vehicle_identity", "blue bicycle", "blue car"),
    ("vehicle_subclass", "school bus", "white van"),
    ("animal_identity", "black cat", "black dog"),
    ("fruit_identity", "apple", "orange"),
    ("numeracy", "one apple", "two apples"),
    ("vessel_identity", "teapot", "vase"),
)

TIMESTEPS: tuple[int, ...] = (999, 500, 0)


def _checkpoint_payload(torch: Any, checkpoint: Path) -> dict[str, Any]:
    if not checkpoint.is_file():
        ca.fail(f"Semantic probe checkpoint not found: {checkpoint}")
    value = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(value, dict):
        ca.fail(f"Semantic probe checkpoint is not a dictionary: {checkpoint}")
    return value


def _checkpoint_signature(payload: dict[str, Any]) -> dict[str, Any]:
    signature = payload.get("signature")
    if not isinstance(signature, dict):
        ca.fail("Semantic probe checkpoint has no training signature")
    return signature


def _checkpoint_ella_state(payload: dict[str, Any]) -> dict[str, Any]:
    for key in ("ella_state", "state_dict"):
        value = payload.get(key)
        if isinstance(value, dict) and value:
            return value
    ca.fail("Semantic probe checkpoint has no ELLA/TSC state")


def _normalize_rows(torch: Any, value: Any) -> Any:
    value = value.float()
    denom = torch.linalg.vector_norm(value, dim=-1, keepdim=True).clamp_min(1e-12)
    return value / denom


def _masked_mean(torch: Any, hidden: Any, mask: Any | None) -> Any:
    hidden = hidden.float()
    if mask is None:
        return hidden.mean(dim=1)
    weights = mask.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(-1)
    denom = weights.sum(dim=1).clamp_min(1.0)
    return (hidden * weights).sum(dim=1) / denom


def _latent_mean(hidden: Any) -> Any:
    return hidden.float().mean(dim=1)


def _cosine_matrix(torch: Any, rows: Any) -> Any:
    rows = _normalize_rows(torch, rows)
    return rows @ rows.transpose(0, 1)


def _cross_cosine_matrix(torch: Any, left: Any, right: Any) -> Any:
    left = _normalize_rows(torch, left)
    right = _normalize_rows(torch, right).to(device=left.device, dtype=left.dtype)
    return left @ right.transpose(0, 1)


def _pair_metrics(torch: Any, prompts: list[str], vectors: Any) -> list[dict[str, Any]]:
    matrix = _cosine_matrix(torch, vectors).detach().cpu()
    index = {prompt: i for i, prompt in enumerate(prompts)}
    rows: list[dict[str, Any]] = []
    for capability, a, b in PROBE_PAIRS:
        sim = float(matrix[index[a], index[b]])
        rows.append({
            "capability": capability,
            "prompt_a": a,
            "prompt_b": b,
            "cosine_similarity": sim,
            "cosine_distance": 1.0 - sim,
        })
    return rows


def _nearest_native(torch: Any, prompts: list[str], vectors: Any, native_vectors: Any) -> list[dict[str, Any]]:
    matrix = _cross_cosine_matrix(torch, vectors, native_vectors).detach().cpu()
    rows: list[dict[str, Any]] = []
    for i, prompt in enumerate(prompts):
        scores = [(float(matrix[i, j]), prompts[j]) for j in range(len(prompts))]
        scores.sort(reverse=True)
        correct_rank = next(rank for rank, (_score, target) in enumerate(scores, start=1) if target == prompt)
        rows.append({
            "prompt": prompt,
            "correct_native_similarity": float(matrix[i, i]),
            "correct_native_rank": correct_rank,
            "nearest_native_prompt": scores[0][1],
            "nearest_native_similarity": scores[0][0],
            "top3": [{"prompt": p, "similarity": s} for s, p in scores[:3]],
        })
    return rows


def _prompt_list() -> list[str]:
    result: list[str] = []
    for _capability, a, b in PROBE_PAIRS:
        for prompt in (a, b):
            if prompt not in result:
                result.append(prompt)
    return result


def _representation_kind(signature: dict[str, Any]) -> str:
    architecture = signature.get("architecture") if isinstance(signature.get("architecture"), dict) else {}
    view = str(signature.get("pleias_representation") or architecture.get("pleias_view") or "")
    if "final" in view.lower():
        return "final_normalized_hidden_state"
    return "historical_conditioning_view"


def _load_pleias_base(torch: Any, paths: dict[str, Path], device: str, dtype: Any) -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        ca.fail(f"Semantic probe Pleias dependencies unavailable: {exc}")

    tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    llm = AutoModelForCausalLM.from_pretrained(str(paths["pleias"]), local_files_only=True, torch_dtype=dtype)
    llm.requires_grad_(False)
    llm.to(device)
    llm.eval()
    return tokenizer, llm


def _apply_checkpoint_pleias_lora(
    torch: Any,
    llm: Any,
    payload: dict[str, Any],
    device: str,
) -> bool:
    signature = _checkpoint_signature(payload)
    lora_enabled = bool(signature.get("language_lora_enabled"))
    if not lora_enabled:
        return False
    rank = int(signature.get("language_lora_rank") or 0)
    alpha = float(signature.get("language_lora_alpha") or 0.0)
    if rank < 1 or alpha <= 0:
        ca.fail("Semantic probe checkpoint declares Pleias LoRA but rank/alpha are invalid")
    et._inject_lavibridge_language_lora(torch, llm, rank, alpha)

    # The base Pleias model is already resident on the requested device, but
    # LoRA injection creates fresh torch.nn.Linear modules. Those new modules
    # are CPU-resident by default, so move the modified model back to the probe
    # device before loading and executing the checkpoint LoRA.
    llm.to(device)

    state = payload.get("pleias_bridge_lora_state")
    if not isinstance(state, dict) or not state:
        ca.fail("Semantic probe checkpoint declares Pleias LoRA but contains no Pleias LoRA state")
    et._load_pleias_lora_state(llm, state)
    llm.to(device)
    llm.eval()

    wrong_device = [
        name for name, parameter in llm.named_parameters()
        if parameter.device.type != device
    ]
    if wrong_device:
        ca.fail(
            "Semantic probe Pleias LoRA device contract failed after checkpoint "
            f"load: requested={device} tensors={wrong_device[:8]}"
        )
    return True

def _encode_checkpoint_pleias(
    torch: Any,
    tokenizer: Any,
    llm: Any,
    prompts: list[str],
    device: str,
    dtype: Any,
    signature: dict[str, Any],
) -> tuple[Any, Any, str]:
    kind = _representation_kind(signature)
    if kind == "final_normalized_hidden_state":
        hidden, mask = et._encode_pleias_live(torch, tokenizer, llm, prompts, device, dtype, grad=False)
    else:
        hidden, mask = ca.encode_pleias(torch, tokenizer, llm, prompts, device, dtype)
    return hidden.float(), mask, kind


def _load_ella(torch: Any, payload: dict[str, Any], device: str) -> Any:
    signature = _checkpoint_signature(payload)
    architecture = signature.get("architecture") if isinstance(signature.get("architecture"), dict) else {}
    output_dim = int(architecture.get("output_dim") or et.ELLA_ARCH["output_dim"])
    ella = et._make_ella(torch, output_dim)
    ella.load_state_dict(_checkpoint_ella_state(payload), strict=True)
    ella.to(device=device, dtype=torch.float32)
    ella.eval()
    return ella


def _run_ella(torch: Any, ella: Any, hidden: Any, timesteps: tuple[int, ...], device: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    batch = hidden.shape[0]
    with torch.no_grad():
        for timestep in timesteps:
            t = torch.full((batch,), int(timestep), device=device, dtype=torch.long)
            out = ella(hidden.float(), t)
            if out.ndim != 3 or out.shape[-1] != 1024:
                ca.fail(f"Semantic probe TSC contract failed at t={timestep}: shape={tuple(out.shape)}")
            if not torch.isfinite(out).all().item():
                ca.fail(f"Semantic probe TSC produced non-finite values at t={timestep}")
            result[str(timestep)] = out
    return result


def _checkpoint_report(
    torch: Any,
    checkpoint: Path,
    prompts: list[str],
    paths: dict[str, Path],
    device: str,
    dtype: Any,
    native_vectors: Any,
) -> dict[str, Any]:
    payload = _checkpoint_payload(torch, checkpoint)
    signature = _checkpoint_signature(payload)
    tokenizer, llm = _load_pleias_base(torch, paths, device, dtype)

    # First measure the exact Pleias representation with all bridge LoRA deltas
    # absent. This is the upstream control: if the noun pairs are already
    # collapsed here, TSC never had a fair input representation.
    base_hidden, base_mask, representation = _encode_checkpoint_pleias(
        torch, tokenizer, llm, prompts, device, dtype, signature
    )
    base_vectors = _masked_mean(torch, base_hidden, base_mask)
    base_metrics = _pair_metrics(torch, prompts, base_vectors)

    lora_enabled = _apply_checkpoint_pleias_lora(torch, llm, payload, device)
    print(
        f"  semantic probe checkpoint step={int(payload.get('step') or 0)} "
        f"representation={representation} pleias_lora={lora_enabled}",
        flush=True,
    )
    if lora_enabled:
        hidden, mask, _representation = _encode_checkpoint_pleias(
            torch, tokenizer, llm, prompts, device, dtype, signature
        )
    else:
        hidden, mask = base_hidden, base_mask
    pleias_vectors = _masked_mean(torch, hidden, mask)

    ella = _load_ella(torch, payload, device)
    tsc = _run_ella(torch, ella, hidden, TIMESTEPS, device)

    stage: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "step": int(payload.get("step") or 0),
        "schema": str(signature.get("schema") or ""),
        "pleias_representation": representation,
        "pleias_lora_enabled": lora_enabled,
        "mitsua_lora_enabled": bool(signature.get("vision_lora_enabled")),
        "pleias_base_pair_metrics": base_metrics,
        "pleias_checkpoint_pair_metrics": _pair_metrics(torch, prompts, pleias_vectors),
        "tsc": {},
    }
    for timestep, tensor in tsc.items():
        vectors = _latent_mean(tensor)
        stage["tsc"][timestep] = {
            "pair_metrics": _pair_metrics(torch, prompts, vectors),
            "native_alignment": _nearest_native(torch, prompts, vectors, native_vectors),
        }

    # release the large language model before loading the next checkpoint
    del ella, llm, tokenizer, hidden, mask, base_hidden, base_mask, base_vectors, pleias_vectors, tsc
    if device == "cuda":
        torch.cuda.empty_cache()
    return stage


def _write_csv(path: Path, report: dict[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    for checkpoint_name in ("adapter_only", "full"):
        stage = report["checkpoints"][checkpoint_name]
        for pair in stage["pleias_base_pair_metrics"]:
            rows.append({
                "checkpoint": checkpoint_name,
                "step": stage["step"],
                "stage": "pleias_base",
                "timestep": "",
                **pair,
                "correct_native_similarity_a": "",
                "correct_native_rank_a": "",
            })
        for pair in stage["pleias_checkpoint_pair_metrics"]:
            rows.append({
                "checkpoint": checkpoint_name,
                "step": stage["step"],
                "stage": "pleias_checkpoint",
                "timestep": "",
                **pair,
                "correct_native_similarity_a": "",
                "correct_native_rank_a": "",
            })
        for timestep, tdata in stage["tsc"].items():
            align = {row["prompt"]: row for row in tdata["native_alignment"]}
            for pair in tdata["pair_metrics"]:
                a = align[pair["prompt_a"]]
                rows.append({
                    "checkpoint": checkpoint_name,
                    "step": stage["step"],
                    "stage": "tsc",
                    "timestep": timestep,
                    **pair,
                    "correct_native_similarity_a": a["correct_native_similarity"],
                    "correct_native_rank_a": a["correct_native_rank"],
                })
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Cinter Semantic Alignment Probe",
        "",
        "Lower pair cosine similarity means the two concepts remain better separated. ",
        "For TSC/native alignment, correct native rank 1 means the Cinter conditioning is closest to Mitsua's native conditioning for the same prompt.",
        "",
    ]
    for checkpoint_name in ("adapter_only", "full"):
        stage = report["checkpoints"][checkpoint_name]
        lines += [
            f"## {checkpoint_name.replace('_', ' ').title()} checkpoint",
            "",
            f"- checkpoint: `{stage['checkpoint']}`",
            f"- step: {stage['step']}",
            f"- Pleias representation: `{stage['pleias_representation']}`",
            f"- Pleias bridge LoRA: {stage['pleias_lora_enabled']}",
            f"- Mitsua bridge LoRA recorded: {stage['mitsua_lora_enabled']}",
            "",
            "### Base Pleias pair separation",
            "",
            "| Capability | Pair | cosine sim | cosine distance |",
            "|---|---|---:|---:|",
        ]
        for row in stage["pleias_base_pair_metrics"]:
            lines.append(
                f"| {row['capability']} | {row['prompt_a']} ↔ {row['prompt_b']} | "
                f"{row['cosine_similarity']:.4f} | {row['cosine_distance']:.4f} |"
            )
        lines += [
            "",
            "### Pleias representation used by checkpoint" + (" (after bridge LoRA)" if stage["pleias_lora_enabled"] else ""),
            "",
            "| Capability | Pair | cosine sim | cosine distance |",
            "|---|---|---:|---:|",
        ]
        for row in stage["pleias_checkpoint_pair_metrics"]:
            lines.append(
                f"| {row['capability']} | {row['prompt_a']} ↔ {row['prompt_b']} | "
                f"{row['cosine_similarity']:.4f} | {row['cosine_distance']:.4f} |"
            )
        for timestep in map(str, TIMESTEPS):
            data = stage["tsc"][timestep]
            lines += [
                "",
                f"### TSC at t={timestep}",
                "",
                "| Capability | Pair | cosine sim | distance | A→native sim/rank | B→native sim/rank |",
                "|---|---|---:|---:|---:|---:|",
            ]
            align = {row["prompt"]: row for row in data["native_alignment"]}
            for row in data["pair_metrics"]:
                a = align[row["prompt_a"]]
                b = align[row["prompt_b"]]
                lines.append(
                    f"| {row['capability']} | {row['prompt_a']} ↔ {row['prompt_b']} | "
                    f"{row['cosine_similarity']:.4f} | {row['cosine_distance']:.4f} | "
                    f"{a['correct_native_similarity']:.4f} / {a['correct_native_rank']} | "
                    f"{b['correct_native_similarity']:.4f} / {b['correct_native_rank']} |"
                )
            lines += ["", "Nearest Mitsua-native concept:", ""]
            for row in data["native_alignment"]:
                lines.append(
                    f"- `{row['prompt']}` → `{row['nearest_native_prompt']}` "
                    f"({row['nearest_native_similarity']:.4f}); correct rank={row['correct_native_rank']}"
                )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: Any) -> None:
    try:
        import torch
    except Exception as exc:
        ca.fail(f"Semantic probe requires PyTorch: {exc}")

    model_root = Path(args.root).resolve()
    adapter_checkpoint = Path(args.adapter_only_checkpoint).resolve()
    full_checkpoint = Path(args.full_checkpoint).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    device = ca.select_device(torch, args.device)
    dtype = ca.runtime_dtype(torch, device)
    paths = ca.cinter_paths(model_root)
    prompts = _prompt_list()

    print("Cinter semantic alignment probe: START", flush=True)
    print(f"  device={device}", flush=True)
    print(f"  adapter-only checkpoint={adapter_checkpoint}", flush=True)
    print(f"  full checkpoint={full_checkpoint}", flush=True)
    print(f"  prompts={len(prompts)} pairs={len(PROBE_PAIRS)}", flush=True)

    print("Semantic probe: loading Mitsua exact native conditioning teacher", flush=True)
    native_tokenizer, native_encoder = ca.load_semantic_teacher(paths, device, dtype)
    native_hidden, native_mask = ca.semantic_teacher_conditioning_and_mask(
        torch, native_tokenizer, native_encoder, prompts, device
    )
    native_vectors = _masked_mean(torch, native_hidden, native_mask)
    del native_hidden, native_mask, native_encoder, native_tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()

    report: dict[str, Any] = {
        "schema": "cinterforge.cinter-semantic-alignment-probe.v1",
        "prompts": prompts,
        "pairs": [
            {"capability": capability, "prompt_a": a, "prompt_b": b}
            for capability, a, b in PROBE_PAIRS
        ],
        "timesteps": list(TIMESTEPS),
        "checkpoints": {},
    }

    print("Semantic probe: adapter-only checkpoint", flush=True)
    report["checkpoints"]["adapter_only"] = _checkpoint_report(
        torch, adapter_checkpoint, prompts, paths, device, dtype, native_vectors
    )
    print("Semantic probe: full checkpoint", flush=True)
    report["checkpoints"]["full"] = _checkpoint_report(
        torch, full_checkpoint, prompts, paths, device, dtype, native_vectors
    )

    json_path = output_dir / "semantic_alignment_probe.json"
    csv_path = output_dir / "semantic_alignment_probe.csv"
    md_path = output_dir / "semantic_alignment_probe.md"
    ca.atomic_write_json(json_path, report)
    _write_csv(csv_path, report)
    _write_markdown(md_path, report)

    print("Cinter semantic alignment probe: PASS", flush=True)
    print(f"  JSON: {json_path}", flush=True)
    print(f"  CSV: {csv_path}", flush=True)
    print(f"  report: {md_path}", flush=True)
