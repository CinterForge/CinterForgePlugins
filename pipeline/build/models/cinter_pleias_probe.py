#!/usr/bin/env python3
"""Probe which Pleias hidden layer best preserves Mitsua-relevant semantic geometry.

This is a diagnostic construction tool.  It does not train or package runtime weights.
It compares each Pleias hidden layer with Mitsua's known-good, construction-only text
encoder using representation-geometry metrics that do not assume token-position or
feature-dimension correspondence.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

# Direct invocation must expose the CinterForgeServer package root.
_SERVER_ROOT = Path(__file__).resolve().parents[3]
if str(_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVER_ROOT))
from cf.io.CinterFileIO import cinterforgeBuildsRootPath

from cinter_adapter import (
    _tokenize_pleias_fixed_length,
    cinter_paths,
    runtime_dtype,
    select_device,
)
from cinter_adapter_distill import load_teacher, prepare_teacher

SCHEMA = "cinterforge.cinter-pleias-representation-probe.v1"


def fail(message: str) -> None:
    raise RuntimeError(message)


def repo_root_from_script() -> Path:
    # .../CinterForgeServer/cf/build_cinterforge/dlc/<this file>
    return Path(__file__).resolve().parents[4]


def load_captions(path: Path, limit: int) -> list[str]:
    if not path.is_file():
        fail(f"Probe manifest does not exist: {path}")
    captions: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            caption = row.get("caption")
            if isinstance(caption, str) and caption.strip():
                captions.append(caption.strip())
                if len(captions) >= limit:
                    break
    if len(captions) < min(64, limit):
        fail(f"Probe needs at least 64 captions; found {len(captions)} in {path}")
    return captions


def centered_gram(torch: Any, features: Any) -> Any:
    x = features.float()
    x = x - x.mean(dim=0, keepdim=True)
    gram = x @ x.transpose(0, 1)
    gram = gram - gram.mean(dim=0, keepdim=True)
    gram = gram - gram.mean(dim=1, keepdim=True)
    gram = gram + gram.mean()
    return gram


def linear_cka_from_grams(torch: Any, a: Any, b: Any) -> float:
    numerator = (a * b).sum()
    denom = torch.sqrt((a * a).sum() * (b * b).sum()).clamp_min(1e-12)
    return float((numerator / denom).item())


def cosine_similarity_matrix(torch: Any, features: Any) -> Any:
    x = features.float()
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return x @ x.transpose(0, 1)


def neighbor_overlap(torch: Any, a: Any, b: Any, k: int) -> float:
    n = a.shape[0]
    k = max(1, min(k, n - 1))
    a = a.clone()
    b = b.clone()
    idx = torch.arange(n, device=a.device)
    a[idx, idx] = -float("inf")
    b[idx, idx] = -float("inf")
    ai = torch.topk(a, k=k, dim=1).indices.cpu()
    bi = torch.topk(b, k=k, dim=1).indices.cpu()
    total = 0.0
    for row in range(n):
        total += len(set(ai[row].tolist()).intersection(bi[row].tolist())) / k
    return total / n


def pooled_views(torch: Any, hidden: Any, mask: Any) -> dict[str, Any]:
    maskf = mask.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(-1)
    denom = maskf.sum(dim=1).clamp_min(1.0)
    masked_mean = (hidden * maskf).sum(dim=1) / denom
    lengths = mask.sum(dim=1).clamp_min(1) - 1
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    last_valid = hidden[rows, lengths]
    full_mean = hidden.mean(dim=1)
    return {
        "masked_mean": masked_mean.float().cpu(),
        "last_valid": last_valid.float().cpu(),
        "full_mean": full_mean.float().cpu(),
    }


def main() -> int:
    repo = repo_root_from_script()
    parser = argparse.ArgumentParser(description="Probe Pleias hidden layers for Mitsua semantic alignment.")
    parser.add_argument("--root", default=str(cinterforgeBuildsRootPath(repo) / "Packs" / "Built"))
    parser.add_argument(
        "--manifest",
        default=str(cinterforgeBuildsRootPath(repo) / "CinterTraining/Adapter/manifests/validation.jsonl"),
    )
    parser.add_argument(
        "--output",
        default=str(cinterforgeBuildsRootPath(repo) / "CinterTraining/Adapter/reports/pleias_layer_probe.json"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--neighbors", type=int, default=10)
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        fail(f"Probe dependencies unavailable: {exc}")

    model_root = Path(args.root).resolve()
    paths = cinter_paths(model_root)
    device = select_device(torch, args.device)
    dtype = runtime_dtype(torch, device)

    print("Cinter Pleias representation probe: START", flush=True)
    print(f"  device: {device}", flush=True)
    print(f"  model root: {model_root}", flush=True)
    print(f"  manifest: {Path(args.manifest).resolve()}", flush=True)
    print(f"  requested captions: {args.samples}", flush=True)
    print(f"  batch size: {args.batch_size}", flush=True)
    print("  metric: linear CKA + semantic neighbor overlap; no adapter training", flush=True)

    print("Cinter Pleias probe: loading validation captions...", flush=True)
    captions = load_captions(Path(args.manifest).resolve(), args.samples)
    print(f"Cinter Pleias probe: captions ready ({len(captions)})", flush=True)

    print("Cinter Pleias probe: ensuring safe Mitsua teacher artifact...", flush=True)
    prepare_teacher(paths)
    print("Cinter Pleias probe: loading Mitsua teacher tokenizer + encoder...", flush=True)
    teacher_started = time.monotonic()
    teacher_tokenizer, teacher = load_teacher(paths, device, dtype)
    print(
        f"Cinter Pleias probe: Mitsua teacher READY in "
        f"{time.monotonic() - teacher_started:.1f}s",
        flush=True,
    )

    print("Cinter Pleias probe: loading Pleias tokenizer...", flush=True)
    pleias_tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    print("Cinter Pleias probe: loading Pleias model weights...", flush=True)
    pleias_started = time.monotonic()
    pleias = AutoModelForCausalLM.from_pretrained(
        str(paths["pleias"]), local_files_only=True, torch_dtype=dtype
    )
    print(
        f"Cinter Pleias probe: Pleias weights loaded in "
        f"{time.monotonic() - pleias_started:.1f}s; moving model to {device}...",
        flush=True,
    )
    pleias.requires_grad_(False)
    pleias.eval()
    pleias.to(device)
    print("Cinter Pleias probe: Pleias READY", flush=True)
    print("Cinter Pleias probe: beginning hidden-layer encoding...", flush=True)

    layer_views: list[dict[str, list[Any]]] | None = None
    teacher_views: dict[str, list[Any]] = {"full_mean": [], "eos": []}
    started = time.monotonic()

    for start in range(0, len(captions), args.batch_size):
        batch = captions[start:start + args.batch_size]
        if start == 0:
            print(
                f"Cinter Pleias probe: first batch START ({len(batch)} captions)",
                flush=True,
            )
        ids, mask = _tokenize_pleias_fixed_length(torch, pleias_tokenizer, batch, 77)
        ids = ids.to(device)
        mask_device = mask.to(device)
        with torch.no_grad():
            out = pleias(
                input_ids=ids,
                attention_mask=mask_device,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
        if start == 0:
            print("Cinter Pleias probe: first Pleias forward PASS", flush=True)
        if layer_views is None:
            layer_views = [
                {"masked_mean": [], "last_valid": [], "full_mean": []}
                for _ in out.hidden_states
            ]
            print(f"  Pleias hidden-state tensors: {len(layer_views)}", flush=True)

        for layer_index, hidden in enumerate(out.hidden_states):
            views = pooled_views(torch, hidden, mask_device)
            for key, value in views.items():
                layer_views[layer_index][key].append(value)

        teacher_tokens = teacher_tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        teacher_kwargs = {"input_ids": teacher_tokens["input_ids"].to(device)}
        if "attention_mask" in teacher_tokens:
            teacher_kwargs["attention_mask"] = teacher_tokens["attention_mask"].to(device)
        with torch.no_grad():
            teacher_hidden = teacher(**teacher_kwargs, return_dict=True).last_hidden_state.float()
        teacher_views["full_mean"].append(teacher_hidden.mean(dim=1).cpu())
        # OpenCLIP uses the EOT representation as its pooled text feature.  Keep this
        # second view so the probe is not dependent on averaging its contextual tail.
        eos_positions = teacher_tokens["input_ids"].argmax(dim=-1).to(device)
        rows = torch.arange(teacher_hidden.shape[0], device=device)
        teacher_views["eos"].append(teacher_hidden[rows, eos_positions].cpu())
        if start == 0:
            print("Cinter Pleias probe: first Mitsua teacher forward PASS", flush=True)

        done = min(start + len(batch), len(captions))
        elapsed = time.monotonic() - started
        rate = done / max(elapsed, 1e-6)
        eta = (len(captions) - done) / max(rate, 1e-6)
        if done == len(captions) or done % 64 == 0:
            print(
                f"  probe encoding: {done}/{len(captions)} "
                f"rate={rate:.1f}/s elapsed={elapsed:.0f}s eta={eta:.0f}s",
                flush=True,
            )

    assert layer_views is not None
    teacher_full = torch.cat(teacher_views["full_mean"], dim=0)
    teacher_eos = torch.cat(teacher_views["eos"], dim=0)
    teacher_targets = {"teacher_full_mean": teacher_full, "teacher_eos": teacher_eos}

    results: list[dict[str, Any]] = []
    for layer_index, pieces in enumerate(layer_views):
        candidate_views = {key: torch.cat(value, dim=0) for key, value in pieces.items()}
        for candidate_name, candidate in candidate_views.items():
            candidate_gram = centered_gram(torch, candidate)
            candidate_cos = cosine_similarity_matrix(torch, candidate)
            for teacher_name, target in teacher_targets.items():
                target_gram = centered_gram(torch, target)
                target_cos = cosine_similarity_matrix(torch, target)
                cka = linear_cka_from_grams(torch, candidate_gram, target_gram)
                overlap = neighbor_overlap(torch, candidate_cos, target_cos, args.neighbors)
                results.append({
                    "layer": layer_index,
                    "pleias_view": candidate_name,
                    "teacher_view": teacher_name,
                    "linear_cka": cka,
                    f"neighbor_overlap_at_{args.neighbors}": overlap,
                    "score": 0.75 * cka + 0.25 * overlap,
                })

    results.sort(key=lambda row: row["score"], reverse=True)
    best = results[0]
    print("\nPleias representation probe: PASS", flush=True)
    print(
        f"  BEST layer={best['layer']} pleias={best['pleias_view']} "
        f"teacher={best['teacher_view']} CKA={best['linear_cka']:.5f} "
        f"overlap@{args.neighbors}={best[f'neighbor_overlap_at_{args.neighbors}']:.5f}",
        flush=True,
    )
    print("  top candidates:", flush=True)
    for row in results[:10]:
        print(
            f"    layer={row['layer']:>2} {row['pleias_view']:<11} -> "
            f"{row['teacher_view']:<17} CKA={row['linear_cka']:.5f} "
            f"overlap={row[f'neighbor_overlap_at_{args.neighbors}']:.5f} "
            f"score={row['score']:.5f}",
            flush=True,
        )

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": SCHEMA,
        "status": "pass",
        "purpose": "select Pleias representation before designing Cinter adapter V3",
        "samples": len(captions),
        "neighbors": args.neighbors,
        "pleias_hidden_state_count": len(layer_views),
        "best": best,
        "ranked_results": results,
        "notes": [
            "No adapter was trained by this probe.",
            "Linear CKA compares sample geometry without assuming matching feature dimensions.",
            "Neighbor overlap measures whether Pleias and Mitsua place similar captions near each other.",
            "The selected layer/view is diagnostic evidence for the next bridge design, not a runtime fallback.",
        ],
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"  report: {output}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCinter Pleias representation probe interrupted.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
