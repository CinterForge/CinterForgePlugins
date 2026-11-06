#!/usr/bin/env python3
"""Pass 20/21/22 training for Pleias -> Mitsua.

Pass 20 is the faithful ELLA TSC path:
- frozen Pleias features
- frozen VAE
- frozen U-Net
- train only the timestep-aware semantic connector

Pass 21 was the continuation experiment using Cinter's historical layer-3 representation.

Pass 22 is the fresh LaVi-Bridge-style experiment:
- keep all original Pleias and Mitsua weights frozen
- use Pleias' proper final normalized hidden-state representation
- inject trainable LoRA into attention projections across the full Pleias transformer
- inject trainable LoRA into Mitsua U-Net ResBlocks plus self/cross-attention
- jointly optimize fresh Pleias LoRA + fresh ELLA/TSC + fresh Mitsua bridge LoRA from step 0

Pass 23 is the semantic-geometry repair pass:
- adopt a stopped Pass 22 TSC + Pleias LoRA + Mitsua LoRA checkpoint wholesale
- reset the optimizer/repair step counter
- retain diffusion MSE while explicitly penalizing semantic contraction through TSC
- apply an additional t=0 geometry guard because the Pass 22 probe measured near-total collapse there

Pass 24 is the direct Mitsua-native conditioning alignment pass:
- adopt a stopped Pass 23 joint checkpoint wholesale
- keep the exact Mitsua text encoder construction-only (never a runtime dependency)
- align TSC output to Mitsua's native conditioning manifold using sequence-length-independent
  pooled direction, cross-prompt relation, and channel-moment objectives
- retain diffusion MSE as a lower-weight secondary objective

Pass 25 is the semantic-separation + CFG-baseline repair pass:
- adopt a stopped Pass 24 checkpoint wholesale under a fresh optimizer
- explicitly prevent prompt-pair cosine-distance contraction relative to native Mitsua
- explicitly align the Cinter empty-prompt conditioning used by CFG to native Mitsua
- gate best-checkpoint selection on the fixed six-prompt native semantic geometry and empty prompt

Pass 26 is the native prompt-identity repair pass:
- adopt the exact probed Pass 25 checkpoint wholesale under a fresh optimizer
- explicitly pull every Cinter prompt toward its own Mitsua-native conditioning target
- contrast each prompt against other non-equivalent native targets in the same batch
- retain the successful Pass 25 empty-prompt/CFG alignment and pairwise separation objectives
- gate checkpoint selection on canonical prompt identity plus the native CFG baseline

Pass 27 is the native conditioning-structure repair pass:
- adopt the exact probed Pass 26 checkpoint wholesale under a fresh optimizer
- compare the full 64-token Cinter conditioning set directly to Mitsua's masked 77-token native conditioning set
- use bidirectional token-set cosine matching so pooled similarity cannot hide wrong token structure
- contrast each full Cinter conditioning set against the other native prompt conditioning sets
- retain the successful empty-prompt repair and lower-weight pooled/native objectives
- gate checkpoint selection on canonical full-structure identity plus the native CFG baseline

Pass 28 is base-Mitsua functional conditioning distillation:
- adopt TSC + Pleias bridge LoRA from the exact probed Pass 27 checkpoint
- deliberately discard/disable the Mitsua vision bridge LoRA
- freeze untouched base Mitsua U-Net weights
- for identical noisy latents/timesteps, match the base U-Net noise prediction under Cinter conditioning to its prediction under exact native Mitsua conditioning
- train TSC + Pleias LoRA only, including the native empty-prompt CFG response
- validate and render only the critical C cell: Cinter conditioning + untouched base Mitsua

The two bridge LoRAs are language/vision compatibility artifacts.  They are intentionally
separate from any later scene-format/style/character LoRA.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import cinter_adapter as ca
from cinter_ella import ELLA

ELLA_SCHEMA = "cinterforge.cinter-ella-tsc.v1"
ELLA_TRAINING_SCHEMA = "cinterforge.cinter-ella-training.v1"
ELLA_BRIDGE_TRAINING_SCHEMA = "cinterforge.cinter-ella-bridge-training.v2"
ELLA_BRIDGE_GEOMETRY_TRAINING_SCHEMA = "cinterforge.cinter-ella-bridge-training.v3"
ELLA_BRIDGE_NATIVE_ALIGNMENT_TRAINING_SCHEMA = "cinterforge.cinter-ella-bridge-training.v4"
ELLA_BRIDGE_NATIVE_SEPARATION_TRAINING_SCHEMA = "cinterforge.cinter-ella-bridge-training.v5"
ELLA_BRIDGE_NATIVE_IDENTITY_TRAINING_SCHEMA = "cinterforge.cinter-ella-bridge-training.v6"
ELLA_BRIDGE_NATIVE_STRUCTURE_TRAINING_SCHEMA = "cinterforge.cinter-ella-bridge-training.v7"
ELLA_BASE_FUNCTIONAL_DISTILL_TRAINING_SCHEMA = "cinterforge.cinter-ella-functional-distill.v8"
ELLA_CFG_DELTA_DISTILL_TRAINING_SCHEMA = "cinterforge.cinter-ella-cfg-delta-distill.v9"
ELLA_NATIVE_BOTTLENECK_ORACLE_SCHEMA = "cinterforge.cinter-ella-native-bottleneck-oracle.v10"
LAVIBRIDGE_TOKEN_ORACLE_SCHEMA = "cinterforge.cinter-lavibridge-token-oracle.v11"
LAVIBRIDGE_DIRECT_TRAINING_SCHEMA = "cinterforge.cinter-lavibridge-direct.v12"
LAVIBRIDGE_ALIGNED_TRAINING_SCHEMA = "cinterforge.cinter-lavibridge-aligned.v13"
LAVIBRIDGE_DIFFUSION_TRAINING_SCHEMA = "cinterforge.cinter-lavibridge-diffusion.v14"
BRIDGE_LORA_SCHEMA = "cinterforge.cinter-mitsua-bridge-lora.v1"
PLEIAS_BRIDGE_LORA_SCHEMA = "cinterforge.cinter-pleias-bridge-lora.v1"
LAVIBRIDGE_TARGET_POLICY = "resblocks_attention_cross_attention_linear_conv"
LAVIBRIDGE_TEXT_TARGET_POLICY = "attention_linear_all_transformer_layers_final_normalized_hidden_state"
ELLA_ARCH = {
    "architecture": "ella_tsc_v1",
    "input_dim": 2048,
    "model_dim": 768,
    "output_dim": 1024,
    "sequence_length": 77,
    "num_heads": 8,
    "num_layers": 6,
    "source_layers": 0,
    "feedforward_dim": 3072,
    "dropout": 0.0,
    "activation": "gelu",
    "layer_norm": True,
    "pleias_layer": ca.PLEIAS_CONDITIONING_LAYER,
    "pleias_view": ca.PLEIAS_CONDITIONING_VIEW,
    "time_channel": 320,
    "time_embed_dim": 768,
    "num_latents": 64,
}


def _sha(path: Path) -> str:
    return ca.sha256(path)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    ca.atomic_write_json(path, value)


def _signature(model_root: Path, train_cache: dict[str, Any], validation_cache: dict[str, Any], args: Any) -> dict[str, Any]:
    contract, _cfg = ca.load_contract_and_config(model_root)
    signature = {
        "schema": ELLA_TRAINING_SCHEMA,
        "architecture": dict(ELLA_ARCH),
        "method": "TencentQQGYLab/ELLA Timestep-Aware Semantic Connector",
        "training_objective": "diffusion_noise_prediction_mse_only",
        "llm_frozen": True,
        "unet_frozen": True,
        "vae_frozen": True,
        "pleias_revision": contract["sources"]["pleias"]["revision"],
        "mitsua_revision": contract["sources"]["mitsua"]["revision"],
        "train_cache_manifest_sha256": train_cache["manifest_sha256"],
        "validation_cache_manifest_sha256": validation_cache["manifest_sha256"],
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "max_grad_norm": float(args.max_grad_norm),
        "seed": int(args.seed),
        "regression_prompts": [
            {"id": pid, "prompt": prompt, "seed": seed}
            for pid, prompt, seed in ca.PASS15_REGRESSION_PROMPTS
        ],
    }
    if float(getattr(args, "lora_lr", 0.0)) > 0.0:
        signature.update({
            "schema": ELLA_BRIDGE_TRAINING_SCHEMA,
            "method": "TencentQQGYLab/ELLA TSC + LaVi-Bridge Pleias/Mitsua LoRA",
            "llm_frozen": False,
            "llm_base_frozen": True,
            "language_lora_enabled": True,
            "language_lora_role": "language_vision_bridge",
            "language_lora_target_policy": LAVIBRIDGE_TEXT_TARGET_POLICY,
            "language_lora_rank": int(args.lora_rank),
            "language_lora_alpha": float(args.lora_alpha),
            "language_lora_learning_rate": float(args.lora_lr),
            "pleias_representation": "final_normalized_hidden_state",
            "joint_initialization": "fresh_from_step_zero_unless_explicit_resume",
            "unet_frozen": False,
            "unet_base_frozen": True,
            "vision_lora_enabled": True,
            "vision_lora_role": "language_vision_bridge",
            "vision_lora_target_policy": LAVIBRIDGE_TARGET_POLICY,
            "vision_lora_rank": int(args.lora_rank),
            "vision_lora_alpha": float(args.lora_alpha),
            "vision_lora_learning_rate": float(args.lora_lr),
        })
        signature["architecture"] = {
            **ELLA_ARCH,
            "pleias_layer": "final",
            "pleias_view": "final_normalized_hidden_state",
        }
        geometry_weight = float(getattr(args, "semantic_geometry_weight", 0.0))
        zero_weight = float(getattr(args, "timestep_zero_geometry_weight", 0.0))
        if geometry_weight > 0.0 or zero_weight > 0.0:
            signature.update({
                "schema": ELLA_BRIDGE_GEOMETRY_TRAINING_SCHEMA,
                "method": "ELLA TSC + LaVi-Bridge Pleias/Mitsua LoRA + semantic-geometry preservation",
                "training_objective": "diffusion_noise_prediction_mse_plus_tsc_semantic_geometry",
                "semantic_geometry_weight": geometry_weight,
                "timestep_zero_geometry_weight": zero_weight,
                "semantic_geometry_min_ratio": float(getattr(args, "semantic_geometry_min_ratio", 0.8)),
                "semantic_geometry_timesteps": [999, 500, 0],
                "adopt_pass22_output": str(getattr(args, "adopt_pass22_output", "") or ""),
            })
        native_weight = float(getattr(args, "native_conditioning_weight", 0.0))
        native_relation_weight = float(getattr(args, "native_relation_weight", 0.0))
        native_moment_weight = float(getattr(args, "native_moment_weight", 0.0))
        if native_weight > 0.0 or native_relation_weight > 0.0 or native_moment_weight > 0.0:
            signature.update({
                "schema": ELLA_BRIDGE_NATIVE_ALIGNMENT_TRAINING_SCHEMA,
                "method": "ELLA TSC + LaVi-Bridge Pleias/Mitsua LoRA + direct Mitsua-native conditioning alignment",
                "training_objective": "mitsua_native_conditioning_alignment_plus_secondary_diffusion_mse",
                "diffusion_weight": float(getattr(args, "diffusion_weight", 0.02)),
                "native_conditioning_weight": native_weight,
                "native_relation_weight": native_relation_weight,
                "native_moment_weight": native_moment_weight,
                "native_alignment_timesteps": "sampled_training_timestep",
                "native_teacher": "exact_mitsua_text_encoder_construction_only",
                "adopt_pass23_output": str(getattr(args, "adopt_pass23_output", "") or ""),
            })
        separation_weight = float(getattr(args, "native_separation_weight", 0.0))
        unconditional_weight = float(getattr(args, "native_unconditional_weight", 0.0))
        if separation_weight > 0.0 or unconditional_weight > 0.0:
            signature.update({
                "schema": ELLA_BRIDGE_NATIVE_SEPARATION_TRAINING_SCHEMA,
                "method": "Pass 25 native semantic-separation + CFG baseline repair",
                "training_objective": "native_pairwise_distance_floor_plus_native_empty_prompt_alignment_plus_secondary_pass24_objectives",
                "native_separation_weight": separation_weight,
                "native_separation_min_ratio": float(getattr(args, "native_separation_min_ratio", 0.8)),
                "native_unconditional_weight": unconditional_weight,
                "native_semantic_guard_min_fraction": float(getattr(args, "native_semantic_guard_min_fraction", 0.9)),
                "native_unconditional_min_cosine": float(getattr(args, "native_unconditional_min_cosine", 0.5)),
                "native_semantic_guard_prompts": [pid for pid, _prompt, _seed in ca.PASS15_REGRESSION_PROMPTS],
                "adopt_pass24_output": str(getattr(args, "adopt_pass24_output", "") or ""),
            })
        identity_weight = float(getattr(args, "native_identity_weight", 0.0))
        if identity_weight > 0.0:
            signature.update({
                "schema": ELLA_BRIDGE_NATIVE_IDENTITY_TRAINING_SCHEMA,
                "method": "Pass 26 native prompt-identity + CFG baseline repair",
                "training_objective": "native_prompt_identity_contrastive_plus_pass25_separation_cfg_plus_secondary_pass24_objectives",
                "native_identity_weight": identity_weight,
                "native_identity_temperature": float(getattr(args, "native_identity_temperature", 0.07)),
                "native_identity_equivalent_cosine": float(getattr(args, "native_identity_equivalent_cosine", 0.995)),
                "native_identity_min_accuracy": float(getattr(args, "native_identity_min_accuracy", 1.0)),
                "native_identity_min_margin": float(getattr(args, "native_identity_min_margin", 0.02)),
                "adopt_pass25_output": str(getattr(args, "adopt_pass25_output", "") or ""),
            })
        structure_weight = float(getattr(args, "native_structure_weight", 0.0))
        if structure_weight > 0.0:
            signature.update({
                "schema": ELLA_BRIDGE_NATIVE_STRUCTURE_TRAINING_SCHEMA,
                "method": "Pass 27 native conditioning-structure + CFG repair",
                "training_objective": "bidirectional_token_set_native_structure_contrastive_plus_cfg_plus_secondary_pass26_pass25_pass24",
                "native_structure_weight": structure_weight,
                "native_structure_temperature": float(getattr(args, "native_structure_temperature", 0.05)),
                "native_structure_equivalent_cosine": float(getattr(args, "native_structure_equivalent_cosine", 0.995)),
                "native_structure_min_accuracy": float(getattr(args, "native_structure_min_accuracy", 1.0)),
                "native_structure_min_margin": float(getattr(args, "native_structure_min_margin", 0.02)),
                "native_structure_min_own_score": float(getattr(args, "native_structure_min_own_score", 0.45)),
                "adopt_pass26_output": str(getattr(args, "adopt_pass26_output", "") or ""),
            })
    return signature


def _is_current(output_dir: Path, signature: dict[str, Any]) -> tuple[bool, str]:
    metadata_path = output_dir / "adapter_metadata.json"
    weights_path = output_dir / "adapter.pt"
    if not metadata_path.is_file() or not weights_path.is_file():
        return False, "ELLA outputs missing"
    try:
        metadata = ca.load_json(metadata_path)
    except Exception as exc:
        return False, f"invalid metadata: {exc}"
    if metadata.get("signature") != signature:
        return False, "ELLA training signature changed"
    if metadata.get("status") != "trained":
        return False, f"status={metadata.get('status')!r}"
    if metadata.get("weights_sha256") != _sha(weights_path):
        return False, "ELLA weights hash mismatch"
    if bool(signature.get("vision_lora_enabled")):
        lora_name = metadata.get("mitsua_bridge_lora")
        if not lora_name:
            return False, "Mitsua bridge LoRA metadata missing"
        lora_path = output_dir / str(lora_name)
        if not lora_path.is_file():
            return False, "Mitsua bridge LoRA weights missing"
        if metadata.get("mitsua_bridge_lora_sha256") != _sha(lora_path):
            return False, "Mitsua bridge LoRA weights hash mismatch"
        text_lora_name = metadata.get("pleias_bridge_lora")
        if not text_lora_name:
            return False, "Pleias bridge LoRA metadata missing"
        text_lora_path = output_dir / str(text_lora_name)
        if not text_lora_path.is_file():
            return False, "Pleias bridge LoRA weights missing"
        if metadata.get("pleias_bridge_lora_sha256") != _sha(text_lora_path):
            return False, "Pleias bridge LoRA weights hash mismatch"
        return True, "ELLA TSC + Pleias/Mitsua bridge LoRA match current sources/cache/training configuration"
    return True, "ELLA TSC matches current sources/cache/training configuration"


def _make_ella(torch: Any, output_dim: int) -> Any:
    return ELLA(
        time_channel=320,
        time_embed_dim=768,
        width=768,
        layers=6,
        heads=8,
        num_latents=64,
        input_dim=2048,
        output_dim=output_dim,
    ).to(dtype=torch.float32)



def _module_parent(root: Any, module_name: str) -> tuple[Any, str]:
    parts = module_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    return parent, parts[-1]


def _replace_child(parent: Any, leaf: str, module: Any) -> None:
    if leaf.isdigit():
        parent[int(leaf)] = module
    else:
        setattr(parent, leaf, module)


def _is_lavibridge_unet_target(module_name: str) -> bool:
    # LaVi-Bridge Sec. 3.3: for U-Net vision models, LoRA is applied to all
    # linear/convolutional layers in ResBlocks, attention and cross-attention.
    name = f".{module_name}."
    return ".resnets." in name or ".attn1." in name or ".attn2." in name


def _inject_lavibridge_vision_lora(torch: Any, unet: Any, rank: int, alpha: float) -> tuple[list[Any], dict[str, int]]:
    if rank < 1 or alpha <= 0:
        ca.fail(f"Invalid LaVi-Bridge vision LoRA configuration rank={rank} alpha={alpha}")
    nn = torch.nn

    class BridgeLoRALinear(nn.Module):
        def __init__(self, base: Any) -> None:
            super().__init__()
            self.base = base
            self.base.requires_grad_(False)
            self.down = nn.Linear(base.in_features, rank, bias=False, dtype=torch.float32)
            self.up = nn.Linear(rank, base.out_features, bias=False, dtype=torch.float32)
            nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
            nn.init.zeros_(self.up.weight)
            self.scale = float(alpha) / float(rank)
            self.cinter_bridge_lora = True
            self.cinter_bridge_lora_kind = "linear"

        def forward(self, x: Any) -> Any:
            base = self.base(x)
            activation_dtype = x.dtype
            low = torch.nn.functional.linear(x, self.down.weight.to(dtype=activation_dtype))
            delta = torch.nn.functional.linear(low, self.up.weight.to(dtype=activation_dtype))
            return base + delta * self.scale

    class BridgeLoRAConv2d(nn.Module):
        def __init__(self, base: Any) -> None:
            super().__init__()
            if int(base.groups) != 1:
                ca.fail(f"LaVi-Bridge Conv2d LoRA does not support grouped convolution: groups={base.groups}")
            self.base = base
            self.base.requires_grad_(False)
            self.down = nn.Conv2d(
                base.in_channels, rank, kernel_size=1, stride=1, padding=0,
                dilation=1, groups=1, bias=False, dtype=torch.float32,
            )
            self.up = nn.Conv2d(
                rank, base.out_channels, kernel_size=base.kernel_size,
                stride=base.stride, padding=base.padding, dilation=base.dilation,
                groups=1, bias=False, padding_mode=base.padding_mode, dtype=torch.float32,
            )
            nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
            nn.init.zeros_(self.up.weight)
            self.scale = float(alpha) / float(rank)
            self.cinter_bridge_lora = True
            self.cinter_bridge_lora_kind = "conv2d"

        def forward(self, x: Any) -> Any:
            base = self.base(x)
            activation_dtype = x.dtype
            low = torch.nn.functional.conv2d(
                x,
                self.down.weight.to(dtype=activation_dtype),
                bias=None,
                stride=1,
                padding=0,
                dilation=1,
                groups=1,
            )
            delta = torch.nn.functional.conv2d(
                low,
                self.up.weight.to(dtype=activation_dtype),
                bias=None,
                stride=self.up.stride,
                padding=self.up.padding,
                dilation=self.up.dilation,
                groups=1,
            )
            return base + delta * self.scale

    trainable: list[Any] = []
    stats = {"linear_modules": 0, "conv2d_modules": 0, "resblock_modules": 0, "self_attention_modules": 0, "cross_attention_modules": 0}
    # Snapshot before replacement so the newly inserted down/up layers are never
    # recursively considered for injection.
    for module_name, module in list(unet.named_modules()):
        if not module_name or not _is_lavibridge_unet_target(module_name):
            continue
        wrapped = None
        if isinstance(module, nn.Linear):
            wrapped = BridgeLoRALinear(module)
            stats["linear_modules"] += 1
        elif isinstance(module, nn.Conv2d):
            wrapped = BridgeLoRAConv2d(module)
            stats["conv2d_modules"] += 1
        if wrapped is None:
            continue
        parent, leaf = _module_parent(unet, module_name)
        _replace_child(parent, leaf, wrapped)
        trainable.extend([wrapped.down.weight, wrapped.up.weight])
        dotted = f".{module_name}."
        if ".resnets." in dotted:
            stats["resblock_modules"] += 1
        elif ".attn1." in dotted:
            stats["self_attention_modules"] += 1
        elif ".attn2." in dotted:
            stats["cross_attention_modules"] += 1
    if not trainable:
        ca.fail("LaVi-Bridge vision LoRA injection found no Mitsua ResBlock/attention targets")
    return trainable, stats


def _bridge_lora_state(unet: Any) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for name, module in unet.named_modules():
        if not getattr(module, "cinter_bridge_lora", False):
            continue
        state[f"{name}.down.weight"] = module.down.weight.detach().cpu()
        state[f"{name}.up.weight"] = module.up.weight.detach().cpu()
    return state


def _load_bridge_lora_state(unet: Any, state: dict[str, Any]) -> None:
    modules = {name: module for name, module in unet.named_modules() if getattr(module, "cinter_bridge_lora", False)}
    expected = {f"{name}.{which}.weight" for name in modules for which in ("down", "up")}
    if set(state) != expected:
        missing = sorted(expected - set(state))[:5]
        unknown = sorted(set(state) - expected)[:5]
        ca.fail(f"Mitsua bridge LoRA tensor mismatch missing={missing} unknown={unknown}")
    with __import__("contextlib").nullcontext():
        for name, module in modules.items():
            module.down.weight.data.copy_(state[f"{name}.down.weight"].to(device=module.down.weight.device, dtype=module.down.weight.dtype))
            module.up.weight.data.copy_(state[f"{name}.up.weight"].to(device=module.up.weight.device, dtype=module.up.weight.dtype))


def _bridge_lora_parameter_count(unet: Any) -> int:
    return sum(
        p.numel()
        for module in unet.modules()
        if getattr(module, "cinter_bridge_lora", False)
        for p in (module.down.weight, module.up.weight)
    )


def _verify_only_bridge_lora_trainable(unet: Any) -> None:
    bad: list[str] = []
    for name, parameter in unet.named_parameters():
        is_lora = ".down.weight" in name or ".up.weight" in name
        if bool(parameter.requires_grad) != bool(is_lora):
            bad.append(name)
            if len(bad) >= 10:
                break
    if bad:
        ca.fail(f"Pass 21 Mitsua freeze verification failed; unexpected requires_grad state: {bad}")


def _prediction_target(torch: Any, scheduler: Any, latents: Any, noise: Any, timesteps: Any) -> Any:
    prediction_type = getattr(scheduler.config, "prediction_type", "epsilon")
    if prediction_type == "epsilon":
        return noise
    if prediction_type == "v_prediction":
        return scheduler.get_velocity(latents, noise, timesteps)
    ca.fail(f"Unsupported Mitsua scheduler prediction_type: {prediction_type!r}")




def _pleias_layer_index(module_name: str) -> int | None:
    parts = module_name.split(".")
    for index, part in enumerate(parts[:-1]):
        if part == "layers" and index + 1 < len(parts):
            try:
                return int(parts[index + 1])
            except ValueError:
                return None
    return None


def _inject_lavibridge_language_lora(torch: Any, llm: Any, rank: int, alpha: float) -> tuple[list[Any], dict[str, int]]:
    """Inject language LoRA into attention linears across all Pleias transformer blocks."""
    if rank < 1 or alpha <= 0:
        ca.fail(f"Invalid LaVi-Bridge language LoRA configuration rank={rank} alpha={alpha}")
    nn = torch.nn
    class PleiasBridgeLoRALinear(nn.Module):
        def __init__(self, base: Any) -> None:
            super().__init__()
            self.base = base
            self.base.requires_grad_(False)
            self.down = nn.Linear(base.in_features, rank, bias=False, dtype=torch.float32)
            self.up = nn.Linear(rank, base.out_features, bias=False, dtype=torch.float32)
            nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
            nn.init.zeros_(self.up.weight)
            self.scale = float(alpha) / float(rank)
            self.cinter_pleias_bridge_lora = True
        def forward(self, x: Any) -> Any:
            base = self.base(x)
            activation_dtype = x.dtype
            low = torch.nn.functional.linear(x, self.down.weight.to(dtype=activation_dtype))
            delta = torch.nn.functional.linear(low, self.up.weight.to(dtype=activation_dtype))
            return base + delta * self.scale
    llm.requires_grad_(False)
    targets = []
    for module_name, module in list(llm.named_modules()):
        if isinstance(module, nn.Linear) and ".self_attn." in f".{module_name}." and _pleias_layer_index(module_name) is not None:
            targets.append((module_name, module))
    if not targets:
        ca.fail("LaVi-Bridge language LoRA injection found no Pleias attention linear targets")
    trainable=[]; layer_ids=set()
    for module_name,module in targets:
        wrapped=PleiasBridgeLoRALinear(module)
        parent,leaf=_module_parent(llm,module_name); _replace_child(parent,leaf,wrapped)
        trainable.extend([wrapped.down.weight,wrapped.up.weight])
        idx=_pleias_layer_index(module_name)
        if idx is not None: layer_ids.add(idx)
    return trainable, {"linear_modules":len(targets),"transformer_layers":len(layer_ids)}

def _pleias_lora_state(llm: Any) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for name, module in llm.named_modules():
        if not getattr(module, "cinter_pleias_bridge_lora", False):
            continue
        state[f"{name}.down.weight"] = module.down.weight.detach().cpu()
        state[f"{name}.up.weight"] = module.up.weight.detach().cpu()
    return state


def _load_pleias_lora_state(llm: Any, state: dict[str, Any]) -> None:
    modules = {name: module for name, module in llm.named_modules() if getattr(module, "cinter_pleias_bridge_lora", False)}
    expected = {f"{name}.{suffix}" for name in modules for suffix in ("down.weight", "up.weight")}
    missing = sorted(expected - set(state))
    unknown = sorted(set(state) - expected)
    if missing or unknown:
        ca.fail(f"Pleias bridge LoRA tensor mismatch missing={missing[:8]} unknown={unknown[:8]}")
    with __import__("torch").no_grad():
        for name, module in modules.items():
            module.down.weight.copy_(state[f"{name}.down.weight"].to(device=module.down.weight.device, dtype=module.down.weight.dtype))
            module.up.weight.copy_(state[f"{name}.up.weight"].to(device=module.up.weight.device, dtype=module.up.weight.dtype))


def _verify_only_pleias_lora_trainable(llm: Any) -> None:
    for name, parameter in llm.named_parameters():
        is_lora = ".down.weight" in name or ".up.weight" in name
        if bool(parameter.requires_grad) != bool(is_lora):
            ca.fail(f"Pleias freeze contract violated at {name}: requires_grad={parameter.requires_grad} expected={is_lora}")


def _encode_pleias_live(torch: Any, tokenizer: Any, llm: Any, texts: list[str], device: str, dtype: Any, *, grad: bool) -> tuple[Any, Any]:
    """Compute Pleias' proper final normalized hidden-state representation with live LoRA."""
    ids, mask = ca._tokenize_pleias_fixed_length(torch, tokenizer, texts, 77)
    ids=ids.to(device); mask=mask.to(device)
    context=torch.enable_grad() if grad else torch.no_grad()
    with context:
        output=llm(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False, return_dict=True)
        hidden_states=getattr(output,"hidden_states",None)
        if not hidden_states:
            ca.fail("Pass 22 requires Pleias output_hidden_states for final representation")
        hidden=hidden_states[-1].to(dtype=dtype)
    if hidden.shape[1:] != (77,2048):
        ca.fail(f"Pleias final tensor contract failed: got {tuple(hidden.shape)}, expected [B,77,2048]")
    return hidden,mask

def _load_caption_index(cache_metadata: dict[str, Any]) -> dict[str, str]:
    manifest_value = str(cache_metadata.get("manifest") or "").strip()
    if not manifest_value:
        ca.fail("Pass 22 language LoRA requires cache metadata to record the source manifest")
    manifest = Path(manifest_value)
    if not manifest.is_file():
        ca.fail(f"Pass 21 language LoRA source manifest missing: {manifest}")
    captions: dict[str, str] = {}
    started = time.monotonic()
    print(f"ELLA startup: indexing captions for live Pleias LoRA from {manifest}", flush=True)
    with manifest.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("id") or row.get("source_id") or f"line-{line_no}").strip()
            caption = str(row.get("caption") or "").strip()
            if not sample_id or not caption:
                ca.fail(f"Pass 21 manifest line {line_no} requires id/source_id and caption")
            if sample_id in captions:
                ca.fail(f"Pass 21 manifest duplicate sample id: {sample_id}")
            captions[sample_id] = caption
            if line_no % 100000 == 0:
                print(
                    f"ELLA startup: caption index {line_no} rows elapsed={ca.format_duration(time.monotonic()-started)}",
                    flush=True,
                )
    print(f"ELLA startup: caption index ready — {len(captions)} rows", flush=True)
    return captions


def _captions_for_ids(sample_ids: list[str], captions: dict[str, str]) -> list[str]:
    missing = [str(sample_id) for sample_id in sample_ids if str(sample_id) not in captions]
    if missing:
        ca.fail(f"Pass 21 caption index missing cached sample ids: {missing[:8]}")
    return [captions[str(sample_id)] for sample_id in sample_ids]

def _make_training_model(torch: Any, ella: Any, unet: Any, unet_dtype: Any) -> Any:
    class ELLAThroughFrozenUNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ella = ella
            self.unet = unet

        def forward(self, noisy: Any, timesteps: Any, hidden: Any) -> Any:
            conditioning = self.ella(hidden.float(), timesteps)
            return self.unet(
                noisy.to(dtype=unet_dtype),
                timesteps,
                encoder_hidden_states=conditioning.to(dtype=unet_dtype),
            ).sample

    return ELLAThroughFrozenUNet()


def _semantic_geometry_loss(
    torch: Any,
    ella: Any,
    hidden: Any,
    mask: Any | None,
    device: str,
    min_ratio: float,
) -> tuple[Any, Any, dict[str, float]]:
    """Penalize contraction of Pleias semantic geometry through the TSC.

    The target is the current Pleias(+LoRA) batch geometry, detached so the
    connector cannot satisfy the objective by moving the target in the same
    backward pass.  We do not force TSC to reproduce exact distances; it only
    has to preserve at least ``min_ratio`` of each off-diagonal cosine distance.

    t=999 and t=500 form the normal semantic-geometry loss. t=0 is returned
    separately so Pass 23 can weight the empirically observed endpoint collapse
    more strongly.
    """
    batch = int(hidden.shape[0])
    zero = hidden.float().sum() * 0.0
    if batch < 2:
        return zero, zero, {"999": 0.0, "500": 0.0, "0": 0.0}

    source = hidden.float()
    if mask is None:
        source_vectors = source.mean(dim=1)
    else:
        weights = mask.to(device=source.device, dtype=source.dtype).unsqueeze(-1)
        source_vectors = (source * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
    source_vectors = torch.nn.functional.normalize(source_vectors, dim=-1, eps=1e-8)
    source_distance = (1.0 - source_vectors @ source_vectors.transpose(0, 1)).detach()
    required_distance = source_distance * float(min_ratio)
    offdiag = ~torch.eye(batch, device=source.device, dtype=torch.bool)

    losses: dict[int, Any] = {}
    diagnostics: dict[str, float] = {}
    for timestep in (999, 500, 0):
        t = torch.full((batch,), timestep, device=device, dtype=torch.long)
        conditioned = ella(source, t).float()
        vectors = torch.nn.functional.normalize(conditioned.mean(dim=1), dim=-1, eps=1e-8)
        output_distance = 1.0 - vectors @ vectors.transpose(0, 1)
        contraction = torch.relu(required_distance - output_distance)
        value = torch.square(contraction[offdiag]).mean()
        losses[timestep] = value
        diagnostics[str(timestep)] = float(value.detach().cpu())

    regular = 0.5 * (losses[999] + losses[500])
    return regular, losses[0], diagnostics


def _masked_moments(torch: Any, hidden: Any, mask: Any) -> tuple[Any, Any]:
    weights = mask.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(-1)
    denom = weights.sum(dim=1).clamp_min(1.0)
    mean = (hidden * weights).sum(dim=1) / denom
    centered = hidden - mean.unsqueeze(1)
    variance = (centered.square() * weights).sum(dim=1) / denom
    return mean, torch.sqrt(variance.clamp_min(1e-8))


def _ella_runtime_conditioning(torch: Any, ella: Any, hidden: Any, mask: Any | None, timesteps: Any) -> Any:
    """Run ELLA exactly like regression/inference: each prompt uses its real token length."""
    if mask is None:
        return ella(hidden.float(), timesteps).float()
    outputs = []
    for i in range(int(hidden.shape[0])):
        length = max(1, int(mask[i].sum().item()))
        outputs.append(ella(hidden[i:i + 1, :length].float(), timesteps[i:i + 1])[0])
    return torch.stack(outputs, dim=0).float()


def _native_conditioning_alignment_loss(
    torch: Any,
    ella: Any,
    hidden: Any,
    timesteps: Any,
    native_hidden: Any,
    native_mask: Any,
    hidden_mask: Any | None = None,
) -> tuple[Any, Any, Any, dict[str, float]]:
    """Align 64-token TSC conditioning to Mitsua's exact 77-token native manifold.

    Token-for-token MSE is deliberately not used because ELLA emits 64 semantic
    latents while Mitsua's native CLIP path emits 77 tokens.  Instead, the loss
    preserves three sequence-length-independent properties that matter to
    cross-attention: pooled semantic direction, prompt-to-prompt geometry, and
    per-channel first/second moments.
    """
    conditioned = _ella_runtime_conditioning(torch, ella, hidden, hidden_mask, timesteps)
    if conditioned.ndim != 3 or conditioned.shape[-1] != 1024:
        ca.fail(f"Pass 24 TSC conditioning contract failed: {tuple(conditioned.shape)}")

    native = native_hidden.float()
    native_mean, native_std = _masked_moments(torch, native, native_mask)
    student_mean = conditioned.mean(dim=1)
    student_std = conditioned.std(dim=1, unbiased=False)

    native_direction = torch.nn.functional.normalize(native_mean.detach(), dim=-1, eps=1e-8)
    student_direction = torch.nn.functional.normalize(student_mean, dim=-1, eps=1e-8)
    direction = (1.0 - (student_direction * native_direction).sum(dim=-1)).mean()

    batch = int(conditioned.shape[0])
    if batch > 1:
        native_relation = (native_direction @ native_direction.transpose(0, 1)).detach()
        student_relation = student_direction @ student_direction.transpose(0, 1)
        offdiag = ~torch.eye(batch, device=conditioned.device, dtype=torch.bool)
        relation = torch.square(student_relation[offdiag] - native_relation[offdiag]).mean()
    else:
        relation = direction * 0.0

    # Preserve cross-attention scale/channel statistics without pretending the
    # 64 semantic latents correspond positionally to the 77 CLIP tokens.
    mean_scale = native_mean.detach().square().mean().clamp_min(1e-6)
    std_scale = native_std.detach().square().mean().clamp_min(1e-6)
    moment = (
        torch.nn.functional.mse_loss(student_mean, native_mean.detach()) / mean_scale
        + 0.5 * torch.nn.functional.mse_loss(student_std, native_std.detach()) / std_scale
    )

    return direction, relation, moment, {
        "native_direction": float(direction.detach().cpu()),
        "native_relation": float(relation.detach().cpu()),
        "native_moment": float(moment.detach().cpu()),
        "native_mean_cosine": float((student_direction * native_direction).sum(dim=-1).mean().detach().cpu()),
    }


def _native_separation_loss(
    torch: Any,
    ella: Any,
    hidden: Any,
    timesteps: Any,
    native_hidden: Any,
    native_mask: Any,
    min_ratio: float,
    hidden_mask: Any | None = None,
) -> tuple[Any, dict[str, float]]:
    if not (0.0 < float(min_ratio) <= 1.0):
        ca.fail(f"Pass 25 native separation min ratio must be in (0,1], got {min_ratio}")
    conditioned = _ella_runtime_conditioning(torch, ella, hidden, hidden_mask, timesteps)
    native_mean, _native_std = _masked_moments(torch, native_hidden.float(), native_mask)
    student_mean = conditioned.mean(dim=1)
    native_direction = torch.nn.functional.normalize(native_mean.detach(), dim=-1, eps=1e-8)
    student_direction = torch.nn.functional.normalize(student_mean, dim=-1, eps=1e-8)
    batch = int(conditioned.shape[0])
    if batch <= 1:
        zero = student_mean.sum() * 0.0
        return zero, {"native_separation_loss": 0.0, "native_separation_fraction": 1.0, "native_separation_mean_ratio": 1.0}
    eye = torch.eye(batch, device=conditioned.device, dtype=torch.bool)
    offdiag = ~eye
    native_distance = (1.0 - native_direction @ native_direction.transpose(0, 1)).detach()
    student_distance = 1.0 - student_direction @ student_direction.transpose(0, 1)
    # Ignore numerically indistinguishable native pairs. They carry no useful separation target.
    valid = offdiag & (native_distance > 1e-4)
    if not bool(valid.any().item()):
        zero = student_mean.sum() * 0.0
        return zero, {"native_separation_loss": 0.0, "native_separation_fraction": 1.0, "native_separation_mean_ratio": 1.0}
    required = float(min_ratio) * native_distance
    contraction = torch.relu(required - student_distance)
    scale = native_distance.clamp_min(1e-3)
    normalized_contraction = contraction / scale
    loss = normalized_contraction[valid].square().mean()
    ratios = (student_distance[valid] / scale[valid]).detach()
    fraction = (ratios >= float(min_ratio)).float().mean()
    return loss, {
        "native_separation_loss": float(loss.detach().cpu()),
        "native_separation_fraction": float(fraction.detach().cpu()),
        "native_separation_mean_ratio": float(ratios.mean().cpu()),
    }



def _native_identity_loss(
    torch: Any,
    ella: Any,
    hidden: Any,
    hidden_mask: Any,
    timesteps: Any,
    native_hidden: Any,
    native_mask: Any,
    temperature: float,
    equivalent_cosine: float,
) -> tuple[Any, dict[str, float]]:
    if temperature <= 0.0:
        ca.fail(f"Pass 26 native identity temperature must be positive, got {temperature}")
    if not (-1.0 <= equivalent_cosine <= 1.0):
        ca.fail(f"Pass 26 equivalent cosine must be in [-1,1], got {equivalent_cosine}")
    conditioned = _ella_runtime_conditioning(torch, ella, hidden, hidden_mask, timesteps)
    student_mean = conditioned.float().mean(dim=1)
    native_mean, _native_std = _masked_moments(torch, native_hidden.float(), native_mask)
    student_dir = torch.nn.functional.normalize(student_mean, dim=-1, eps=1e-8)
    native_dir = torch.nn.functional.normalize(native_mean.detach(), dim=-1, eps=1e-8)
    batch = int(student_dir.shape[0])
    if batch <= 1:
        zero = student_mean.sum() * 0.0
        return zero, {"native_identity_loss": 0.0, "native_identity_accuracy": 1.0, "native_identity_margin": 1.0, "native_identity_own_cosine": float((student_dir * native_dir).sum(dim=-1).mean().detach().cpu())}
    logits = student_dir @ native_dir.transpose(0, 1)
    native_similarity = native_dir @ native_dir.transpose(0, 1)
    eye = torch.eye(batch, device=logits.device, dtype=torch.bool)
    equivalent = (native_similarity.detach() >= float(equivalent_cosine)) & (~eye)
    masked_logits = logits.masked_fill(equivalent, -1e4) / float(temperature)
    labels = torch.arange(batch, device=logits.device, dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(masked_logits, labels)
    own = logits.diagonal()
    negative_logits = logits.masked_fill(eye | equivalent, -1e4)
    hardest_negative = negative_logits.max(dim=1).values
    valid_negative = hardest_negative > -1e3
    if bool(valid_negative.any().item()):
        margin = (own[valid_negative] - hardest_negative[valid_negative]).mean()
    else:
        margin = own.mean() * 0.0 + 1.0
    prediction = masked_logits.argmax(dim=1)
    accuracy = (prediction == labels).float().mean()
    return loss, {
        "native_identity_loss": float(loss.detach().cpu()),
        "native_identity_accuracy": float(accuracy.detach().cpu()),
        "native_identity_margin": float(margin.detach().cpu()),
        "native_identity_own_cosine": float(own.mean().detach().cpu()),
    }

def _token_set_score_matrix(
    torch: Any, student_conditioning: Any, native_hidden: Any, native_mask: Any
) -> Any:
    """Bidirectional cosine-Chamfer score between each Cinter 64-token set and native masked token set.

    Returns [B,B]: row i is Cinter prompt i, column j is native Mitsua prompt j.
    No token-position equivalence is assumed, which is required because ELLA emits 64 semantic latents
    while Mitsua CLIP emits up to 77 masked text tokens.
    """
    student = torch.nn.functional.normalize(student_conditioning.float(), dim=-1, eps=1e-8)
    native = torch.nn.functional.normalize(native_hidden.float(), dim=-1, eps=1e-8)
    # [student_batch, native_batch, 64, 77]
    similarity = torch.einsum("bsd,ntd->bnst", student, native)
    valid_native = native_mask.to(device=similarity.device, dtype=torch.bool)
    similarity = similarity.masked_fill(~valid_native[None, :, None, :], -1e4)
    # Every student semantic latent should find a native token explaining it.
    student_to_native = similarity.max(dim=-1).values.mean(dim=-1)
    # Every valid native token should be represented somewhere in the Cinter semantic latents.
    native_to_student = similarity.max(dim=-2).values
    weights = valid_native.to(dtype=native_to_student.dtype)[None, :, :]
    native_to_student = (native_to_student * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1.0)
    return 0.5 * (student_to_native + native_to_student)


def _native_structure_loss(
    torch: Any,
    ella: Any,
    hidden: Any,
    hidden_mask: Any,
    timesteps: Any,
    native_hidden: Any,
    native_mask: Any,
    temperature: float,
    equivalent_cosine: float,
) -> tuple[Any, dict[str, float]]:
    if temperature <= 0.0:
        ca.fail(f"Pass 27 native structure temperature must be positive, got {temperature}")
    conditioned = _ella_runtime_conditioning(torch, ella, hidden, hidden_mask, timesteps)
    scores = _token_set_score_matrix(torch, conditioned, native_hidden, native_mask)
    native_mean, _ = _masked_moments(torch, native_hidden.float(), native_mask)
    native_dir = torch.nn.functional.normalize(native_mean.detach(), dim=-1, eps=1e-8)
    native_similarity = native_dir @ native_dir.transpose(0, 1)
    batch = int(scores.shape[0])
    if batch <= 1:
        zero = scores.sum() * 0.0
        return zero, {"native_structure_loss": 0.0, "native_structure_accuracy": 1.0, "native_structure_margin": 1.0, "native_structure_own_score": float(scores.diagonal().mean().detach().cpu())}
    eye = torch.eye(batch, device=scores.device, dtype=torch.bool)
    equivalent = (native_similarity.detach() >= float(equivalent_cosine)) & (~eye)
    logits = scores.masked_fill(equivalent, -1e4) / float(temperature)
    labels = torch.arange(batch, device=scores.device, dtype=torch.long)
    contrastive = torch.nn.functional.cross_entropy(logits, labels)
    own = scores.diagonal()
    hardest_negative = scores.masked_fill(eye | equivalent, -1e4).max(dim=1).values
    valid_negative = hardest_negative > -1e3
    margin = (own[valid_negative] - hardest_negative[valid_negative]).mean() if bool(valid_negative.any().item()) else own.mean() * 0.0 + 1.0
    accuracy = (logits.argmax(dim=1) == labels).float().mean()
    # Direct token-structure attraction remains active even when the own target already wins.
    attraction = (1.0 - own).mean()
    loss = contrastive + attraction
    return loss, {
        "native_structure_loss": float(loss.detach().cpu()),
        "native_structure_accuracy": float(accuracy.detach().cpu()),
        "native_structure_margin": float(margin.detach().cpu()),
        "native_structure_own_score": float(own.mean().detach().cpu()),
        "native_structure_attraction": float(attraction.detach().cpu()),
    }


def _native_unconditional_alignment_loss(
    torch: Any,
    ella: Any,
    empty_hidden: Any,
    empty_mask: Any,
    timesteps: Any,
    native_empty_hidden: Any,
    native_empty_mask: Any,
) -> tuple[Any, dict[str, float]]:
    batch = int(timesteps.shape[0])
    if empty_hidden.shape[0] != 1 or native_empty_hidden.shape[0] != 1:
        ca.fail("Pass 25 empty-prompt alignment requires one Pleias empty prompt and one native empty prompt")
    empty_length = max(1, int(empty_mask[0].sum().item()))
    student_hidden = empty_hidden[:, :empty_length].float().expand(batch, -1, -1)
    student = ella(student_hidden, timesteps).float()
    native_mean, native_std = _masked_moments(torch, native_empty_hidden.float(), native_empty_mask)
    native_mean = native_mean.expand(batch, -1).detach()
    native_std = native_std.expand(batch, -1).detach()
    student_mean = student.mean(dim=1)
    student_std = student.std(dim=1, unbiased=False)
    native_direction = torch.nn.functional.normalize(native_mean, dim=-1, eps=1e-8)
    student_direction = torch.nn.functional.normalize(student_mean, dim=-1, eps=1e-8)
    cosine = (student_direction * native_direction).sum(dim=-1)
    direction = (1.0 - cosine).mean()
    mean_scale = native_mean.square().mean().clamp_min(1e-6)
    std_scale = native_std.square().mean().clamp_min(1e-6)
    moment = (
        torch.nn.functional.mse_loss(student_mean, native_mean) / mean_scale
        + 0.5 * torch.nn.functional.mse_loss(student_std, native_std) / std_scale
    )
    loss = direction + 0.25 * moment
    return loss, {
        "native_unconditional_loss": float(loss.detach().cpu()),
        "native_unconditional_cosine": float(cosine.mean().detach().cpu()),
        "native_unconditional_moment": float(moment.detach().cpu()),
    }


def _canonical_native_semantic_guard(
    torch: Any,
    ella: Any,
    pleias: Any | None,
    regression_inputs: dict[str, Any] | None,
    text_runtime: dict[str, Any] | None,
    native_runtime: dict[str, Any] | None,
    device: str,
    dtype: Any,
    min_ratio: float,
    min_fraction: float,
    min_unconditional_cosine: float,
    identity_enabled: bool = False,
    identity_min_accuracy: float = 1.0,
    identity_min_margin: float = 0.02,
    identity_equivalent_cosine: float = 0.995,
    structure_enabled: bool = False,
    structure_min_accuracy: float = 1.0,
    structure_min_margin: float = 0.02,
    structure_min_own_score: float = 0.45,
    structure_equivalent_cosine: float = 0.995,
) -> dict[str, float | bool]:
    if native_runtime is None:
        ca.fail("Pass 25 canonical semantic guard requires the Mitsua native teacher")
    prompts = [prompt for _pid, prompt, _seed in ca.PASS15_REGRESSION_PROMPTS] + [""]
    if text_runtime is not None:
        if pleias is None:
            ca.fail("Pass 25 canonical semantic guard requires live Pleias when bridge LoRA is enabled")
        hidden, mask = _encode_pleias_live(
            torch, text_runtime["tokenizer"], pleias, prompts, device, torch.float32, grad=False
        )
    else:
        if regression_inputs is None:
            ca.fail("Pass 25 canonical semantic guard has no Pleias regression inputs")
        hidden = regression_inputs["hidden"].to(device=device, dtype=torch.float32)
        mask = regression_inputs["mask"].to(device=device)
    native_hidden, native_mask = ca.semantic_teacher_conditioning_and_mask(
        torch, native_runtime["tokenizer"], native_runtime["encoder"], prompts, device
    )
    conditioned_count = len(ca.PASS15_REGRESSION_PROMPTS)
    native_mean, _native_std = _masked_moments(torch, native_hidden.float(), native_mask)
    native_dir = torch.nn.functional.normalize(native_mean, dim=-1, eps=1e-8)
    native_distance = 1.0 - native_dir[:conditioned_count] @ native_dir[:conditioned_count].transpose(0, 1)
    valid = (~torch.eye(conditioned_count, device=device, dtype=torch.bool)) & (native_distance > 1e-4)
    fractions=[]; ratios=[]; empty_cosines=[]; identity_accuracies=[]; identity_margins=[]; structure_accuracies=[]; structure_margins=[]; structure_own_scores=[]
    with torch.no_grad():
        for probe_t in (999, 500, 0):
            t_cond = torch.full((conditioned_count,), probe_t, device=device, dtype=torch.long)
            student_conditioning = _ella_runtime_conditioning(
                torch, ella, hidden[:conditioned_count], mask[:conditioned_count], t_cond
            )
            student = student_conditioning.mean(dim=1)
            student_dir = torch.nn.functional.normalize(student, dim=-1, eps=1e-8)
            student_distance = 1.0 - student_dir @ student_dir.transpose(0, 1)
            ratio = student_distance[valid] / native_distance[valid].clamp_min(1e-3)
            fractions.append(float((ratio >= float(min_ratio)).float().mean().cpu()))
            ratios.append(float(ratio.mean().cpu()))
            empty_t = torch.tensor([probe_t], device=device, dtype=torch.long)
            empty_student = _ella_runtime_conditioning(
                torch, ella, hidden[conditioned_count:conditioned_count+1],
                mask[conditioned_count:conditioned_count+1], empty_t
            ).mean(dim=1)
            empty_native = native_mean[conditioned_count:conditioned_count+1]
            empty_cos = torch.nn.functional.cosine_similarity(empty_student, empty_native, dim=-1, eps=1e-8)
            empty_cosines.append(float(empty_cos.item()))
            if identity_enabled:
                native_cond_dir = native_dir[:conditioned_count]
                logits = student_dir @ native_cond_dir.transpose(0, 1)
                native_similarity = native_cond_dir @ native_cond_dir.transpose(0, 1)
                eye = torch.eye(conditioned_count, device=device, dtype=torch.bool)
                equivalent = (native_similarity >= float(identity_equivalent_cosine)) & (~eye)
                masked_logits = logits.masked_fill(equivalent, -1e4)
                labels = torch.arange(conditioned_count, device=device, dtype=torch.long)
                identity_accuracies.append(float((masked_logits.argmax(dim=1) == labels).float().mean().cpu()))
                own = logits.diagonal()
                hardest_negative = logits.masked_fill(eye | equivalent, -1e4).max(dim=1).values
                valid_negative = hardest_negative > -1e3
                identity_margins.append(float((own[valid_negative] - hardest_negative[valid_negative]).min().cpu()) if bool(valid_negative.any().item()) else 1.0)
            if structure_enabled:
                structure_scores = _token_set_score_matrix(
                    torch, student_conditioning, native_hidden[:conditioned_count], native_mask[:conditioned_count]
                )
                native_cond_dir = native_dir[:conditioned_count]
                native_similarity = native_cond_dir @ native_cond_dir.transpose(0, 1)
                eye = torch.eye(conditioned_count, device=device, dtype=torch.bool)
                equivalent = (native_similarity >= float(structure_equivalent_cosine)) & (~eye)
                masked_scores = structure_scores.masked_fill(equivalent, -1e4)
                labels = torch.arange(conditioned_count, device=device, dtype=torch.long)
                structure_accuracies.append(float((masked_scores.argmax(dim=1) == labels).float().mean().cpu()))
                own = structure_scores.diagonal()
                hardest_negative = structure_scores.masked_fill(eye | equivalent, -1e4).max(dim=1).values
                valid_negative = hardest_negative > -1e3
                structure_margins.append(float((own[valid_negative] - hardest_negative[valid_negative]).min().cpu()) if bool(valid_negative.any().item()) else 1.0)
                structure_own_scores.append(float(own.min().cpu()))
    fraction_min = min(fractions)
    ratio_mean = sum(ratios) / len(ratios)
    empty_cos_min = min(empty_cosines)
    identity_accuracy_min = min(identity_accuracies) if identity_accuracies else 1.0
    identity_margin_min = min(identity_margins) if identity_margins else 1.0
    structure_accuracy_min = min(structure_accuracies) if structure_accuracies else 1.0
    structure_margin_min = min(structure_margins) if structure_margins else 1.0
    structure_own_score_min = min(structure_own_scores) if structure_own_scores else 1.0
    if structure_enabled:
        guard_pass = (
            structure_accuracy_min >= float(structure_min_accuracy)
            and structure_margin_min >= float(structure_min_margin)
            and structure_own_score_min >= float(structure_min_own_score)
            and empty_cos_min >= float(min_unconditional_cosine)
        )
    elif identity_enabled:
        guard_pass = (
            identity_accuracy_min >= float(identity_min_accuracy)
            and identity_margin_min >= float(identity_min_margin)
            and empty_cos_min >= float(min_unconditional_cosine)
        )
    else:
        guard_pass = fraction_min >= float(min_fraction) and empty_cos_min >= float(min_unconditional_cosine)
    return {
        "native_semantic_guard_pass": guard_pass,
        "native_separation_fraction_min": fraction_min,
        "native_separation_mean_ratio": ratio_mean,
        "native_unconditional_cosine_min": empty_cos_min,
        "native_identity_accuracy_min": identity_accuracy_min,
        "native_identity_margin_min": identity_margin_min,
        "native_structure_accuracy_min": structure_accuracy_min,
        "native_structure_margin_min": structure_margin_min,
        "native_structure_own_score_min": structure_own_score_min,
    }


def _validation_metrics(
    torch: Any,
    model: Any,
    scheduler: Any,
    shard_paths: list[Path],
    device: str,
    dtype: Any,
    batch_size: int,
    max_batches: int,
    seed: int,
    text_runtime: dict[str, Any] | None = None,
    semantic_geometry_weight: float = 0.0,
    timestep_zero_geometry_weight: float = 0.0,
    semantic_geometry_min_ratio: float = 0.8,
    native_runtime: dict[str, Any] | None = None,
    diffusion_weight: float = 1.0,
    native_conditioning_weight: float = 0.0,
    native_relation_weight: float = 0.0,
    native_moment_weight: float = 0.0,
    native_separation_weight: float = 0.0,
    native_unconditional_weight: float = 0.0,
    native_separation_min_ratio: float = 0.8,
    native_identity_weight: float = 0.0,
    native_identity_temperature: float = 0.07,
    native_identity_equivalent_cosine: float = 0.995,
    native_structure_weight: float = 0.0,
    native_structure_temperature: float = 0.05,
    native_structure_equivalent_cosine: float = 0.995,
) -> dict[str, float]:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    values: list[float] = []
    geometry_values: list[float] = []
    zero_geometry_values: list[float] = []
    native_direction_values: list[float] = []
    native_relation_values: list[float] = []
    native_moment_values: list[float] = []
    native_separation_values: list[float] = []
    native_unconditional_values: list[float] = []
    native_unconditional_cosines: list[float] = []
    native_identity_values: list[float] = []
    native_identity_accuracies: list[float] = []
    native_identity_margins: list[float] = []
    native_structure_values: list[float] = []
    native_structure_accuracies: list[float] = []
    native_structure_margins: list[float] = []
    native_structure_own_scores: list[float] = []
    was_training = model.training
    text_was_training = False
    model.eval()
    if text_runtime is not None:
        text_was_training = bool(text_runtime["llm"].training)
        text_runtime["llm"].eval()
    with torch.no_grad():
        for batch_index, (hidden_cpu, _mask_cpu, latents_cpu, sample_ids) in enumerate(
            ca.iter_cache_batches(torch, shard_paths, batch_size, False, seed)
        ):
            if batch_index >= max_batches:
                break
            if text_runtime is not None:
                texts = _captions_for_ids(sample_ids, text_runtime["captions"])
                hidden, hidden_mask = _encode_pleias_live(
                    torch, text_runtime["tokenizer"], text_runtime["llm"], texts,
                    device, torch.float32, grad=False,
                )
            else:
                hidden = hidden_cpu.to(device=device, dtype=torch.float32)
                hidden_mask = _mask_cpu.to(device=device)
            latents = latents_cpu.to(device=device, dtype=dtype)
            noise = torch.randn(latents.shape, generator=generator, device=device, dtype=dtype)
            timesteps = torch.randint(
                0,
                scheduler.config.num_train_timesteps,
                (latents.shape[0],),
                generator=generator,
                device=device,
                dtype=torch.long,
            )
            noisy = scheduler.add_noise(latents, noise, timesteps)
            predicted = model(noisy, timesteps, hidden)
            target = _prediction_target(torch, scheduler, latents, noise, timesteps)
            values.append(float(torch.nn.functional.mse_loss(predicted.float(), target.float()).cpu()))
            if semantic_geometry_weight > 0.0 or timestep_zero_geometry_weight > 0.0:
                master = model.module if hasattr(model, "module") else model
                geometry, zero_geometry, _diag = _semantic_geometry_loss(
                    torch, master.ella, hidden, hidden_mask, device, semantic_geometry_min_ratio
                )
                geometry_values.append(float(geometry.detach().cpu()))
                zero_geometry_values.append(float(zero_geometry.detach().cpu()))
            if native_runtime is not None:
                texts = _captions_for_ids(sample_ids, native_runtime["captions"])
                include_empty = native_separation_weight > 0.0 or native_unconditional_weight > 0.0 or native_identity_weight > 0.0 or native_structure_weight > 0.0
                native_texts = texts + ([""] if include_empty else [])
                native_all_hidden, native_all_mask = ca.semantic_teacher_conditioning_and_mask(
                    torch, native_runtime["tokenizer"], native_runtime["encoder"], native_texts, device
                )
                native_hidden = native_all_hidden[:len(texts)]
                native_mask = native_all_mask[:len(texts)]
                master = model.module if hasattr(model, "module") else model
                nd, nr, nm, _native_diag = _native_conditioning_alignment_loss(
                    torch, master.ella, hidden, timesteps, native_hidden, native_mask,
                    hidden_mask if include_empty else None,
                )
                native_direction_values.append(float(nd.detach().cpu()))
                native_relation_values.append(float(nr.detach().cpu()))
                native_moment_values.append(float(nm.detach().cpu()))
                if native_separation_weight > 0.0:
                    ns, _ns_diag = _native_separation_loss(
                        torch, master.ella, hidden, timesteps, native_hidden, native_mask,
                        native_separation_min_ratio, hidden_mask,
                    )
                    native_separation_values.append(float(ns.detach().cpu()))
                if native_identity_weight > 0.0:
                    ni, ni_diag = _native_identity_loss(
                        torch, master.ella, hidden, hidden_mask, timesteps, native_hidden, native_mask,
                        native_identity_temperature, native_identity_equivalent_cosine,
                    )
                    native_identity_values.append(float(ni.detach().cpu()))
                    native_identity_accuracies.append(float(ni_diag["native_identity_accuracy"]))
                    native_identity_margins.append(float(ni_diag["native_identity_margin"]))
                if native_structure_weight > 0.0:
                    nsx, nsx_diag = _native_structure_loss(
                        torch, master.ella, hidden, hidden_mask, timesteps, native_hidden, native_mask,
                        native_structure_temperature, native_structure_equivalent_cosine,
                    )
                    native_structure_values.append(float(nsx.detach().cpu()))
                    native_structure_accuracies.append(float(nsx_diag["native_structure_accuracy"]))
                    native_structure_margins.append(float(nsx_diag["native_structure_margin"]))
                    native_structure_own_scores.append(float(nsx_diag["native_structure_own_score"]))
                if native_unconditional_weight > 0.0:
                    if text_runtime is None:
                        ca.fail("Pass 25 validation empty-prompt alignment requires live Pleias")
                    empty_hidden, empty_mask = _encode_pleias_live(
                        torch, text_runtime["tokenizer"], text_runtime["llm"], [""], device, torch.float32, grad=False
                    )
                    nu, nu_diag = _native_unconditional_alignment_loss(
                        torch, master.ella, empty_hidden, empty_mask, timesteps,
                        native_all_hidden[-1:], native_all_mask[-1:]
                    )
                    native_unconditional_values.append(float(nu.detach().cpu()))
                    native_unconditional_cosines.append(float(nu_diag["native_unconditional_cosine"]))
    if was_training:
        model.train()
    if text_runtime is not None and text_was_training:
        text_runtime["llm"].train()
    if not values:
        ca.fail("ELLA validation cache produced no batches")
    diffusion = sum(values) / len(values)
    geometry = sum(geometry_values) / len(geometry_values) if geometry_values else 0.0
    zero_geometry = sum(zero_geometry_values) / len(zero_geometry_values) if zero_geometry_values else 0.0
    native_direction = sum(native_direction_values) / len(native_direction_values) if native_direction_values else 0.0
    native_relation = sum(native_relation_values) / len(native_relation_values) if native_relation_values else 0.0
    native_moment = sum(native_moment_values) / len(native_moment_values) if native_moment_values else 0.0
    native_separation = sum(native_separation_values) / len(native_separation_values) if native_separation_values else 0.0
    native_unconditional = sum(native_unconditional_values) / len(native_unconditional_values) if native_unconditional_values else 0.0
    native_unconditional_cosine = sum(native_unconditional_cosines) / len(native_unconditional_cosines) if native_unconditional_cosines else 0.0
    native_identity = sum(native_identity_values) / len(native_identity_values) if native_identity_values else 0.0
    native_identity_accuracy = sum(native_identity_accuracies) / len(native_identity_accuracies) if native_identity_accuracies else 0.0
    native_identity_margin = sum(native_identity_margins) / len(native_identity_margins) if native_identity_margins else 0.0
    native_structure = sum(native_structure_values) / len(native_structure_values) if native_structure_values else 0.0
    native_structure_accuracy = sum(native_structure_accuracies) / len(native_structure_accuracies) if native_structure_accuracies else 0.0
    native_structure_margin = sum(native_structure_margins) / len(native_structure_margins) if native_structure_margins else 0.0
    native_structure_own_score = sum(native_structure_own_scores) / len(native_structure_own_scores) if native_structure_own_scores else 0.0
    selection = (
        float(diffusion_weight) * diffusion
        + float(semantic_geometry_weight) * geometry
        + float(timestep_zero_geometry_weight) * zero_geometry
        + float(native_conditioning_weight) * native_direction
        + float(native_relation_weight) * native_relation
        + float(native_moment_weight) * native_moment
        + float(native_separation_weight) * native_separation
        + float(native_unconditional_weight) * native_unconditional
        + float(native_identity_weight) * native_identity
        + float(native_structure_weight) * native_structure
    )
    return {
        "diffusion_mse": diffusion,
        "semantic_geometry": geometry,
        "timestep_zero_geometry": zero_geometry,
        "native_direction": native_direction,
        "native_relation": native_relation,
        "native_moment": native_moment,
        "native_separation": native_separation,
        "native_unconditional": native_unconditional,
        "native_unconditional_cosine": native_unconditional_cosine,
        "native_identity": native_identity,
        "native_identity_accuracy": native_identity_accuracy,
        "native_identity_margin": native_identity_margin,
        "native_structure": native_structure,
        "native_structure_accuracy": native_structure_accuracy,
        "native_structure_margin": native_structure_margin,
        "native_structure_own_score": native_structure_own_score,
        "selection_score": selection,
    }


def _save_state(
    torch: Any,
    path: Path,
    signature: dict[str, Any],
    ella: Any,
    unet: Any,
    pleias: Any | None,
    optimizer: Any,
    step: int,
    recent_losses: list[float],
    best_validation: float | None,
) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "signature": signature,
            "ella_state": {k: v.detach().cpu() for k, v in ella.state_dict().items()},
            "mitsua_bridge_lora_state": _bridge_lora_state(unet),
            "pleias_bridge_lora_state": _pleias_lora_state(pleias) if pleias is not None else {},
            "optimizer_state": optimizer.state_dict(),
            "step": step,
            "recent_losses": recent_losses[-1000:],
            "best_validation": best_validation,
        },
        tmp,
    )
    tmp.replace(path)


def _load_state(torch: Any, path: Path, signature: dict[str, Any], ella: Any, unet: Any, pleias: Any | None, optimizer: Any, device: str) -> tuple[int, list[float], float | None]:
    if not path.is_file():
        return 0, [], None
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("signature") != signature:
        print("Cinter ELLA training: stale checkpoint ignored because training signature changed")
        return 0, [], None
    ella.load_state_dict(state["ella_state"], strict=True)
    lora_state = state.get("mitsua_bridge_lora_state") or {}
    if bool(signature.get("vision_lora_enabled")):
        if not isinstance(lora_state, dict) or not lora_state:
            print("Cinter ELLA training: checkpoint ignored because Pass 21 vision bridge LoRA state is missing")
            return 0, [], None
        _load_bridge_lora_state(unet, lora_state)
    if bool(signature.get("language_lora_enabled")):
        text_lora_state = state.get("pleias_bridge_lora_state") or {}
        if pleias is None or not isinstance(text_lora_state, dict) or not text_lora_state:
            print("Cinter ELLA training: checkpoint ignored because Pass 21 Pleias bridge LoRA state is missing")
            return 0, [], None
        _load_pleias_lora_state(pleias, text_lora_state)
    optimizer.load_state_dict(state["optimizer_state"])
    for optimizer_state in optimizer.state.values():
        for key, value in optimizer_state.items():
            if torch.is_tensor(value):
                optimizer_state[key] = value.to(device=device)
    return int(state.get("step") or 0), list(state.get("recent_losses") or []), state.get("best_validation")


def _adopt_pass20_state(
    torch: Any,
    source_output: Path,
    target_signature: dict[str, Any],
    ella: Any,
) -> tuple[int, list[float], float | None, Path]:
    """Adopt ELLA/TSC learning from Pass 20 while starting fresh Pass 21 Pleias/Mitsua LoRAs and optimizer."""
    source_state_path = source_output / "training_state.pt"
    if not source_state_path.is_file():
        ca.fail(f"Pass 21 adoption source has no training_state.pt: {source_state_path}")
    state = torch.load(source_state_path, map_location="cpu", weights_only=False)
    source_signature = state.get("signature")
    if not isinstance(source_signature, dict):
        ca.fail(f"Pass 21 adoption source has invalid training signature: {source_state_path}")
    if source_signature.get("schema") != ELLA_TRAINING_SCHEMA or bool(source_signature.get("vision_lora_enabled")):
        ca.fail(
            "Pass 21 --adopt-pass20-output must point to a Pass 20 ELLA-only training state "
            f"(found schema={source_signature.get('schema')!r})"
        )

    # The source must be the same experiment up to the deliberate Pass 21 vision-LoRA change.
    shared_keys = (
        "architecture",
        "training_objective",
        "vae_frozen",
        "pleias_revision",
        "mitsua_revision",
        "train_cache_manifest_sha256",
        "validation_cache_manifest_sha256",
        "steps",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "max_grad_norm",
        "seed",
        "regression_prompts",
    )
    mismatches = [
        key for key in shared_keys
        if source_signature.get(key) != target_signature.get(key)
    ]
    if mismatches:
        ca.fail(
            "Pass 21 adoption source does not match the current 840K/cache/training experiment; "
            "mismatched fields: " + ", ".join(mismatches)
        )

    ella_state = state.get("ella_state")
    if not isinstance(ella_state, dict) or not ella_state:
        ella_state = state.get("state_dict")
    if not isinstance(ella_state, dict) or not ella_state:
        ca.fail(f"Pass 21 adoption source has no ELLA state: {source_state_path}")
    ella.load_state_dict(ella_state, strict=True)
    step = int(state.get("step") or 0)
    if step <= 0:
        ca.fail(f"Pass 21 adoption source has no completed training steps: {source_state_path}")
    if step >= int(target_signature["steps"]):
        ca.fail(
            f"Pass 21 adoption source step {step} is already at/after target steps "
            f"{target_signature['steps']}"
        )
    recent_losses = list(state.get("recent_losses") or [])
    best_validation = state.get("best_validation")
    print(
        f"Cinter Pass 21 adoption: loaded Pass 20 ELLA state from {source_state_path} "
        f"at step {step}/{target_signature['steps']}; Pleias/Mitsua bridge LoRAs start fresh and joint optimizer starts fresh",
        flush=True,
    )
    return step, recent_losses, best_validation, source_state_path


def _adopt_pass22_state(
    torch: Any,
    source_output: Path,
    target_signature: dict[str, Any],
    ella: Any,
    unet: Any,
    pleias: Any | None,
) -> tuple[Path, int]:
    """Load a stopped joint bridge checkpoint wholesale under a fresh optimizer clock.

    The adoption source may be a training output directory (training_state.pt),
    a regression checkpoint directory (adapter_checkpoint.pt), or either file
    directly. This lets Pass 25 start from the exact checkpoint that was probed.
    """
    if source_output.is_file():
        source_state_path = source_output
    elif source_output.is_dir():
        training_state = source_output / "training_state.pt"
        regression_state = source_output / "adapter_checkpoint.pt"
        if training_state.is_file():
            source_state_path = training_state
        elif regression_state.is_file():
            source_state_path = regression_state
        else:
            ca.fail(
                "Joint bridge adoption directory must contain training_state.pt or adapter_checkpoint.pt: "
                f"{source_output}"
            )
    else:
        ca.fail(f"Joint bridge adoption source not found: {source_output}")
    state = torch.load(source_state_path, map_location="cpu", weights_only=False)
    source_signature = state.get("signature")
    if not isinstance(source_signature, dict):
        ca.fail(f"Pass 23 adoption source has invalid training signature: {source_state_path}")
    if (
        source_signature.get("schema") not in {ELLA_BRIDGE_TRAINING_SCHEMA, ELLA_BRIDGE_GEOMETRY_TRAINING_SCHEMA, ELLA_BRIDGE_NATIVE_ALIGNMENT_TRAINING_SCHEMA, ELLA_BRIDGE_NATIVE_SEPARATION_TRAINING_SCHEMA, ELLA_BRIDGE_NATIVE_IDENTITY_TRAINING_SCHEMA}
        or not bool(source_signature.get("vision_lora_enabled"))
        or not bool(source_signature.get("language_lora_enabled"))
    ):
        ca.fail(
            "Joint bridge adoption must point to a Pass 22 v2, Pass 23 v3, Pass 24 v4, Pass 25 v5, or Pass 26 v6 training state "
            f"(found schema={source_signature.get('schema')!r})"
        )

    strict_keys = (
        "pleias_revision",
        "mitsua_revision",
        "batch_size",
        "weight_decay",
        "max_grad_norm",
        "seed",
        "language_lora_rank",
        "language_lora_alpha",
        "vision_lora_rank",
        "vision_lora_alpha",
        "pleias_representation",
    )
    strict_mismatches = [
        key for key in strict_keys
        if source_signature.get(key) != target_signature.get(key)
    ]
    if strict_mismatches:
        ca.fail(
            "Joint bridge adoption source is incompatible with the current model/LoRA experiment; "
            "mismatched fields: " + ", ".join(strict_mismatches)
        )

    cache_keys = ("train_cache_manifest_sha256", "validation_cache_manifest_sha256")
    cache_mismatches = [
        key for key in cache_keys
        if source_signature.get(key) != target_signature.get(key)
    ]
    target_schema = target_signature.get("schema")
    target_is_pass25 = target_schema == ELLA_BRIDGE_NATIVE_SEPARATION_TRAINING_SCHEMA
    target_is_pass26 = target_schema == ELLA_BRIDGE_NATIVE_IDENTITY_TRAINING_SCHEMA
    target_is_pass27 = target_schema == ELLA_BRIDGE_NATIVE_STRUCTURE_TRAINING_SCHEMA
    if cache_mismatches and not (target_is_pass25 or target_is_pass26 or target_is_pass27):
        ca.fail(
            "Joint bridge adoption source does not match the current cache manifests; "
            "mismatched fields: " + ", ".join(cache_mismatches)
        )
    if cache_mismatches:
        print(
            f"Cinter {'Pass 27' if target_is_pass27 else ('Pass 26' if target_is_pass26 else 'Pass 25')} adoption: source cache manifest hashes differ from the current cache; "
            "this is allowed only because the repair pass is explicitly adopting pretrained bridge weights "
            "as an initialization seed and will train/validate exclusively against the CURRENT cache. "
            "Model revisions, architecture, LoRA configuration, batch contract, and seed remain exact.",
            flush=True,
        )
        for key in cache_mismatches:
            print(
                f"  provenance drift {key}: source={source_signature.get(key)} current={target_signature.get(key)}",
                flush=True,
            )

    # training_state.pt stores the connector as ``ella_state`` while visual
    # regression adapter_checkpoint.pt stores the exact same ELLA/TSC state as
    # ``state_dict``. Pass 25 deliberately supports adopting the exact visual
    # checkpoint that was semantically probed, so accept either canonical
    # schema but never silently prefer two conflicting payloads.
    ella_training_state = state.get("ella_state")
    ella_regression_state = state.get("state_dict")
    has_training_state = isinstance(ella_training_state, dict) and bool(ella_training_state)
    has_regression_state = isinstance(ella_regression_state, dict) and bool(ella_regression_state)
    if has_training_state and has_regression_state:
        if set(ella_training_state) != set(ella_regression_state):
            ca.fail(
                "Joint bridge adoption source contains conflicting ella_state/state_dict tensor keys: "
                f"{source_state_path}"
            )
        ella_state = ella_training_state
        ella_state_schema = "ella_state"
    elif has_training_state:
        ella_state = ella_training_state
        ella_state_schema = "ella_state"
    elif has_regression_state:
        ella_state = ella_regression_state
        ella_state_schema = "state_dict"
    else:
        ca.fail(
            "Joint bridge adoption source has no ELLA/TSC state under ella_state or state_dict: "
            f"{source_state_path}"
        )

    vision_state = state.get("mitsua_bridge_lora_state")
    language_state = state.get("pleias_bridge_lora_state")
    if not isinstance(vision_state, dict) or not vision_state:
        ca.fail(f"Pass 23 adoption source has no Mitsua bridge LoRA state: {source_state_path}")
    if pleias is None or not isinstance(language_state, dict) or not language_state:
        ca.fail(f"Pass 23 adoption source has no Pleias bridge LoRA state: {source_state_path}")

    ella.load_state_dict(ella_state, strict=True)
    _load_bridge_lora_state(unet, vision_state)
    _load_pleias_lora_state(pleias, language_state)
    source_step = int(state.get("step") or 0)
    if source_step <= 0:
        ca.fail(f"Pass 23 adoption source has no completed training steps: {source_state_path}")
    adoption_label = "Pass 27" if target_is_pass27 else ("Pass 26" if target_is_pass26 else ("Pass 25" if target_is_pass25 else "Pass 23/24"))
    print(
        f"Cinter {adoption_label} adoption: loaded TSC ({ella_state_schema}) + Pleias LoRA + Mitsua LoRA "
        f"from {source_state_path} at source step {source_step}; repair step resets to 0 with a fresh optimizer",
        flush=True,
    )
    return source_state_path, source_step


def _checkpoint_complete(output_dir: Path, step: int) -> Path | None:
    root = output_dir / "regression_checkpoints"
    if not root.is_dir():
        return None
    required = {"adapter_checkpoint.pt", "regression.json"}
    for pid, _prompt, _seed in ca.PASS15_REGRESSION_PROMPTS:
        required.add(f"{pid}.png")
        required.add(f"{pid}.png.json")
    for folder in sorted(root.glob(f"checkpoint_{step:04d}_*"), reverse=True):
        if folder.is_dir() and all((folder / name).is_file() for name in required):
            return folder
    return None


def _render_regression(
    torch: Any,
    model_root: Path,
    output_dir: Path,
    ella: Any,
    unet: Any,
    pleias: Any | None,
    regression_inputs: dict[str, Any] | None,
    runtime: dict[str, Any],
    text_runtime: dict[str, Any] | None,
    device: str,
    dtype: Any,
    step: int,
    validation_loss: float,
    signature: dict[str, Any],
) -> Path:
    from diffusers import AutoencoderKL, DDIMScheduler

    stamp, timestamp_iso = ca._checkpoint_timestamp()
    folder = output_dir / "regression_checkpoints" / f"checkpoint_{step:04d}_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint = folder / "adapter_checkpoint.pt"
    torch.save(
        {
            "schema": ELLA_SCHEMA,
            "signature": signature,
            "state_dict": {k: v.detach().cpu() for k, v in ella.state_dict().items()},
            "mitsua_bridge_lora_state": _bridge_lora_state(unet),
            "pleias_bridge_lora_state": _pleias_lora_state(pleias) if pleias is not None else {},
            "config": dict(signature["architecture"]),
            "step": step,
            "validation_loss": validation_loss,
            "created_at": timestamp_iso,
        },
        checkpoint,
    )
    checkpoint_hash = _sha(checkpoint)

    if runtime.get("vae") is None:
        paths = ca.cinter_paths(model_root)
        vae = AutoencoderKL.from_pretrained(
            str(paths["mitsua"]), subfolder="vae", local_files_only=True,
            torch_dtype=dtype, use_safetensors=False,
        )
        vae.requires_grad_(False)
        vae.eval().to(device)
        runtime["vae"] = vae
        runtime["scheduler"] = DDIMScheduler.from_pretrained(
            str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
        )
    vae = runtime["vae"]
    ddim = runtime["scheduler"]

    if text_runtime is not None:
        prompts = [prompt for _pid, prompt, _seed in ca.PASS15_REGRESSION_PROMPTS] + [""]
        pleias_was_training = pleias.training if pleias is not None else False
        if pleias is None:
            ca.fail("Pass 21 regression requires live Pleias with language LoRA")
        pleias.eval()
        hidden_live, mask_live = _encode_pleias_live(
            torch, text_runtime["tokenizer"], pleias, prompts, device, torch.float32, grad=False
        )
        hidden_cpu = hidden_live.detach().cpu()
        mask_cpu = mask_live.detach().cpu()
        empty_index = len(ca.PASS15_REGRESSION_PROMPTS)
    else:
        if regression_inputs is None:
            ca.fail("Pass 20 regression requires cached fixed Pleias prompt features")
        pleias_was_training = False
        hidden_cpu = regression_inputs["hidden"]
        mask_cpu = regression_inputs["mask"]
        empty_index = int(regression_inputs["empty_index"])
    was_training = ella.training
    unet_was_training = unet.training
    ella.eval()
    unet.eval()
    rendered: list[dict[str, Any]] = []
    suite_started = time.monotonic()

    # ELLA sanity probe: the connector must produce 64x1024 finite conditions
    # at early/middle/late diffusion timesteps. This is not a semantic loss/gate.
    probe_hidden = hidden_cpu[:1].to(device=device, dtype=torch.float32)
    probe = []
    with torch.no_grad():
        for probe_t in (999, 500, 0):
            out = ella(probe_hidden, torch.tensor([probe_t], device=device, dtype=torch.long))
            if tuple(out.shape[1:]) != (64, 1024) or not bool(torch.isfinite(out).all().item()):
                ca.fail(f"ELLA TSC probe failed at timestep {probe_t}: shape={tuple(out.shape)}")
            probe.append({
                "timestep": probe_t,
                "mean": float(out.float().mean().cpu()),
                "std": float(out.float().std(unbiased=False).cpu()),
                "rms": float(out.float().square().mean().sqrt().cpu()),
            })
    print("    ELLA TSC timestep probe: PASS — finite [B,64,1024] at t=999/500/0", flush=True)

    try:
        for prompt_index, (prompt_id, prompt, seed) in enumerate(ca.PASS15_REGRESSION_PROMPTS):
            index_tensor = torch.tensor([prompt_index, empty_index], dtype=torch.long)
            hidden_pair = hidden_cpu.index_select(0, index_tensor).to(device=device, dtype=torch.float32)
            mask_pair = mask_cpu.index_select(0, index_tensor).to(device=device, dtype=torch.long)
            lengths = [max(1, int(mask_pair[i].sum().item())) for i in range(2)]
            latent_side = ca.PASS15_REGRESSION_SIZE // 8
            latents = ca._seeded_regression_noise(
                torch, (1, unet.config.in_channels, latent_side, latent_side), seed, device, dtype
            )
            ddim.set_timesteps(ca.PASS15_REGRESSION_STEPS, device=device)
            latents = latents * ddim.init_noise_sigma
            started = time.monotonic()
            for timestep in ddim.timesteps:
                latent_input = torch.cat([latents, latents], dim=0)
                latent_input = ddim.scale_model_input(latent_input, timestep)
                # Match ELLA's published flexible-length inference workaround:
                # compute each text stream independently, then concatenate the
                # fixed 64 semantic latents for CFG.
                with torch.no_grad():
                    cond = ella(hidden_pair[0:1, : lengths[0]], timestep)
                    uncond = ella(hidden_pair[1:2, : lengths[1]], timestep)
                    encoder_states = torch.cat([uncond, cond], dim=0).to(dtype=dtype)
                    noise = unet(latent_input, timestep, encoder_hidden_states=encoder_states).sample
                noise_uncond, noise_cond = noise.chunk(2)
                guided = noise_uncond + ca.PASS15_REGRESSION_GUIDANCE * (noise_cond - noise_uncond)
                latents = ddim.step(guided, timestep, latents).prev_sample
            image = ca._decode_regression_image(torch, vae, latents)
            image_path = folder / f"{prompt_id}.png"
            image.save(image_path, format="PNG")
            report = {
                "schema": "cinterforge.cinter-ella-regression.v1",
                "checkpoint_step": step,
                "checkpoint_sha256": checkpoint_hash,
                "timestamp": timestamp_iso,
                "prompt_id": prompt_id,
                "prompt": prompt,
                "seed": seed,
                "steps": ca.PASS15_REGRESSION_STEPS,
                "guidance": ca.PASS15_REGRESSION_GUIDANCE,
                "width": ca.PASS15_REGRESSION_SIZE,
                "height": ca.PASS15_REGRESSION_SIZE,
                "elapsed_seconds": time.monotonic() - started,
                "image": image_path.name,
                "image_sha256": _sha(image_path),
                "conditioning": (
                    "Pleias bridge LoRA + ELLA TSC + Mitsua bridge LoRA recomputed at every diffusion timestep"
                    if bool(signature.get("language_lora_enabled")) and bool(signature.get("vision_lora_enabled"))
                    else "Pleias bridge LoRA + ELLA TSC through untouched base Mitsua U-Net, recomputed at every diffusion timestep"
                    if bool(signature.get("language_lora_enabled"))
                    else "ELLA TSC recomputed at every diffusion timestep"
                ),
            }
            _atomic_json(image_path.with_suffix(".png.json"), report)
            rendered.append(report)
            print(f"    ELLA regression {prompt_id}: {image_path}", flush=True)
    finally:
        if was_training:
            ella.train()
        if unet_was_training:
            unet.train()
        if pleias is not None and pleias_was_training:
            pleias.train()

    _atomic_json(
        folder / "regression.json",
        {
            "schema": "cinterforge.cinter-ella-regression-suite.v1",
            "checkpoint_step": step,
            "timestamp": timestamp_iso,
            "checkpoint_sha256": checkpoint_hash,
            **(
                {"validation_functional_mse": validation_loss,
                 "selection_metric": "held-out frozen-base-Mitsua native-vs-Cinter noise-prediction MSE (lower is better)"}
                if signature.get("schema") == ELLA_BASE_FUNCTIONAL_DISTILL_TRAINING_SCHEMA
                else {"validation_diffusion_mse": validation_loss,
                      "selection_metric": "held-out diffusion noise-prediction MSE (lower is better)"}
            ),
            "timestep_probe": probe,
            "generation": {
                "steps": ca.PASS15_REGRESSION_STEPS,
                "guidance": ca.PASS15_REGRESSION_GUIDANCE,
                "size": ca.PASS15_REGRESSION_SIZE,
                "timestep_aware": True,
                "num_semantic_latents": 64,
                "mitsua_bridge_lora": bool(signature.get("vision_lora_enabled")),
                "pleias_bridge_lora": bool(signature.get("language_lora_enabled")),
            },
            "results": rendered,
            "elapsed_seconds": time.monotonic() - suite_started,
        },
    )
    print(f"  ELLA visual regression checkpoint: {folder}", flush=True)
    return folder


def render_native_mitsua_control(args: Any) -> None:
    """Render the semantic regression suite through untouched native Mitsua.

    This is the falsification control for the Cinter bridge experiments.  It uses
    the exact same prompts, seeds, image size, DDIM scheduler, number of denoising
    steps and classifier-free-guidance math as ``_render_regression``.  The only
    intentional difference is conditioning source:

        Mitsua native tokenizer/text encoder -> untouched Mitsua base U-Net

    No ELLA/TSC, Pleias LoRA, or Mitsua bridge LoRA is loaded.  If this control
    does not recover the expected noun semantics, the regression/inference path
    itself is not a valid reference for judging the learned bridge.
    """
    try:
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    except Exception as exc:
        ca.fail(f"Native Mitsua regression dependencies unavailable: {exc}")

    model_root = Path(args.root).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = ca.select_device(torch, args.device)
    paths = ca.cinter_paths(model_root)
    dtype = ca.runtime_dtype(torch, device)

    print("Cinter native Mitsua regression control: START", flush=True)
    print(f"  device={device}", flush=True)
    print(f"  Mitsua={paths['mitsua']}", flush=True)
    print("  Cinter bridge/TSC/LoRAs: DISABLED", flush=True)
    print(
        f"  regression contract: prompts={len(ca.PASS15_REGRESSION_PROMPTS)} "
        f"steps={ca.PASS15_REGRESSION_STEPS} guidance={ca.PASS15_REGRESSION_GUIDANCE:g} "
        f"size={ca.PASS15_REGRESSION_SIZE}",
        flush=True,
    )

    tokenizer, text_encoder = ca.load_semantic_teacher(paths, device, dtype)
    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    unet.requires_grad_(False)
    unet.eval().to(device)
    vae = AutoencoderKL.from_pretrained(
        str(paths["mitsua"]), subfolder="vae", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    vae.requires_grad_(False)
    vae.eval().to(device)
    ddim = DDIMScheduler.from_pretrained(
        str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
    )

    prompts = [prompt for _pid, prompt, _seed in ca.PASS15_REGRESSION_PROMPTS] + [""]
    native_hidden, _native_mask = ca.semantic_teacher_conditioning_and_mask(
        torch, tokenizer, text_encoder, prompts, device
    )
    native_hidden = native_hidden.to(device=device, dtype=dtype)
    empty_index = len(ca.PASS15_REGRESSION_PROMPTS)

    rendered: list[dict[str, Any]] = []
    suite_started = time.monotonic()
    for prompt_index, (prompt_id, prompt, seed) in enumerate(ca.PASS15_REGRESSION_PROMPTS):
        cond = native_hidden[prompt_index:prompt_index + 1]
        uncond = native_hidden[empty_index:empty_index + 1]
        encoder_states = torch.cat([uncond, cond], dim=0)
        latent_side = ca.PASS15_REGRESSION_SIZE // 8
        latents = ca._seeded_regression_noise(
            torch, (1, unet.config.in_channels, latent_side, latent_side), seed, device, dtype
        )
        ddim.set_timesteps(ca.PASS15_REGRESSION_STEPS, device=device)
        latents = latents * ddim.init_noise_sigma
        started = time.monotonic()
        with torch.no_grad():
            for timestep in ddim.timesteps:
                latent_input = torch.cat([latents, latents], dim=0)
                latent_input = ddim.scale_model_input(latent_input, timestep)
                noise = unet(
                    latent_input, timestep, encoder_hidden_states=encoder_states
                ).sample
                noise_uncond, noise_cond = noise.chunk(2)
                guided = noise_uncond + ca.PASS15_REGRESSION_GUIDANCE * (
                    noise_cond - noise_uncond
                )
                latents = ddim.step(guided, timestep, latents).prev_sample

        image = ca._decode_regression_image(torch, vae, latents)
        image_path = output_dir / f"{prompt_id}.png"
        image.save(image_path, format="PNG")
        report = {
            "schema": "cinterforge.mitsua-native-regression-control.v1",
            "prompt_id": prompt_id,
            "prompt": prompt,
            "seed": seed,
            "steps": ca.PASS15_REGRESSION_STEPS,
            "guidance": ca.PASS15_REGRESSION_GUIDANCE,
            "width": ca.PASS15_REGRESSION_SIZE,
            "height": ca.PASS15_REGRESSION_SIZE,
            "scheduler": type(ddim).__name__,
            "conditioning": "exact Mitsua native tokenizer/text encoder",
            "unet": "untouched Mitsua base U-Net; Cinter bridge LoRA disabled/not injected",
            "vae": "Mitsua native VAE",
            "elapsed_seconds": time.monotonic() - started,
            "image": image_path.name,
            "image_sha256": _sha(image_path),
        }
        _atomic_json(image_path.with_suffix(".png.json"), report)
        rendered.append(report)
        print(f"  native Mitsua regression {prompt_id}: {image_path}", flush=True)

    suite = {
        "schema": "cinterforge.mitsua-native-regression-control-suite.v1",
        "purpose": "falsification control for Cinter semantic regression inference path",
        "generation": {
            "steps": ca.PASS15_REGRESSION_STEPS,
            "guidance": ca.PASS15_REGRESSION_GUIDANCE,
            "size": ca.PASS15_REGRESSION_SIZE,
            "scheduler": type(ddim).__name__,
            "same_prompt_seed_scheduler_cfg_size_as_cinter_regression": True,
        },
        "conditioning": {
            "source": "exact Mitsua native tokenizer/text encoder",
            "shape": list(native_hidden.shape[1:]),
            "cinter_tsc": False,
            "pleias_bridge_lora": False,
            "mitsua_bridge_lora": False,
        },
        "results": rendered,
        "elapsed_seconds": time.monotonic() - suite_started,
    }
    _atomic_json(output_dir / "native_mitsua_control.json", suite)
    print("Cinter native Mitsua regression control: PASS", flush=True)
    print(f"  report: {output_dir / 'native_mitsua_control.json'}", flush=True)



def _resolve_regression_checkpoint_path(path: Path) -> Path:
    if path.is_file():
        return path
    if path.is_dir():
        for name in ("adapter_checkpoint.pt", "training_state.pt"):
            candidate = path / name
            if candidate.is_file():
                return candidate
        ca.fail(
            "Regression checkpoint directory must contain adapter_checkpoint.pt or training_state.pt: "
            f"{path}"
        )
    ca.fail(f"Regression checkpoint not found: {path}")



def _load_saved_regression_payload(torch: Any, checkpoint: Path) -> dict[str, Any]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        ca.fail(f"Regression checkpoint is not a dictionary: {checkpoint}")
    signature = payload.get("signature")
    if not isinstance(signature, dict):
        ca.fail(f"Regression checkpoint has no training signature: {checkpoint}")
    return payload



def _saved_ella_state(payload: dict[str, Any]) -> dict[str, Any]:
    for key in ("state_dict", "ella_state"):
        value = payload.get(key)
        if isinstance(value, dict) and value:
            return value
    ca.fail("Regression checkpoint has no ELLA/TSC state")



def _checkpoint_representation_kind(signature: dict[str, Any]) -> str:
    architecture = signature.get("architecture") if isinstance(signature.get("architecture"), dict) else {}
    view = str(signature.get("pleias_representation") or architecture.get("pleias_view") or "")
    if "final" in view.lower():
        return "final_normalized_hidden_state"
    return "historical_conditioning_view"



def _load_checkpoint_pleias_base(paths: dict[str, Path], device: str, dtype: Any) -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        ca.fail(f"Regression checkpoint Pleias dependencies unavailable: {exc}")
    tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    llm = AutoModelForCausalLM.from_pretrained(
        str(paths["pleias"]), local_files_only=True, torch_dtype=dtype
    )
    llm.requires_grad_(False)
    llm.to(device)
    llm.eval()
    return tokenizer, llm



def _checkpoint_regression_inputs(
    torch: Any,
    paths: dict[str, Path],
    payload: dict[str, Any],
    device: str,
    dtype: Any,
) -> tuple[Any, Any, int, dict[str, Any]]:
    signature = payload.get("signature") if isinstance(payload.get("signature"), dict) else {}
    prompts = [prompt for _pid, prompt, _seed in ca.PASS15_REGRESSION_PROMPTS] + [""]
    tokenizer, llm = _load_checkpoint_pleias_base(paths, device, dtype)
    pleias_lora_enabled = bool(signature.get("language_lora_enabled"))
    if pleias_lora_enabled:
        rank = int(signature.get("language_lora_rank") or 0)
        alpha = float(signature.get("language_lora_alpha") or 0.0)
        if rank < 1 or alpha <= 0.0:
            ca.fail(
                f"Regression checkpoint declares Pleias bridge LoRA but rank/alpha are invalid: rank={rank} alpha={alpha}"
            )
        _inject_lavibridge_language_lora(torch, llm, rank, alpha)
        llm.to(device)
        state = payload.get("pleias_bridge_lora_state")
        if not isinstance(state, dict) or not state:
            ca.fail("Regression checkpoint declares Pleias bridge LoRA but contains no Pleias bridge LoRA state")
        _load_pleias_lora_state(llm, state)
        llm.to(device)
        llm.eval()
    representation = _checkpoint_representation_kind(signature)
    if representation == "final_normalized_hidden_state":
        hidden, mask = _encode_pleias_live(torch, tokenizer, llm, prompts, device, torch.float32, grad=False)
    else:
        hidden, mask = ca.encode_pleias(torch, tokenizer, llm, prompts, device, dtype)
        hidden = hidden.float()
    hidden_cpu = hidden.detach().cpu()
    mask_cpu = mask.detach().cpu()
    del hidden, mask, llm, tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()
    return hidden_cpu, mask_cpu, len(ca.PASS15_REGRESSION_PROMPTS), {
        "prompts": prompts,
        "pleias_representation": representation,
        "pleias_bridge_lora_enabled": pleias_lora_enabled,
    }



def _load_checkpoint_ella(torch: Any, payload: dict[str, Any], device: str) -> Any:
    signature = payload.get("signature") if isinstance(payload.get("signature"), dict) else {}
    architecture = signature.get("architecture") if isinstance(signature.get("architecture"), dict) else {}
    output_dim = int(architecture.get("output_dim") or ELLA_ARCH["output_dim"])
    ella = _make_ella(torch, output_dim)
    ella.load_state_dict(_saved_ella_state(payload), strict=True)
    ella.to(device=device, dtype=torch.float32)
    ella.eval()
    return ella



def _load_checkpoint_unet(torch: Any, paths: dict[str, Path], payload: dict[str, Any], device: str, dtype: Any) -> Any:
    from diffusers import UNet2DConditionModel
    signature = payload.get("signature") if isinstance(payload.get("signature"), dict) else {}
    architecture = signature.get("architecture") if isinstance(signature.get("architecture"), dict) else {}
    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    unet.requires_grad_(False)
    unet.eval().to(device)
    if bool(signature.get("vision_lora_enabled")):
        rank = int(signature.get("vision_lora_rank") or architecture.get("vision_lora_rank") or 0)
        alpha = float(signature.get("vision_lora_alpha") or architecture.get("vision_lora_alpha") or 0.0)
        if rank < 1 or alpha <= 0.0:
            ca.fail(
                f"Regression checkpoint declares Mitsua bridge LoRA but rank/alpha are invalid: rank={rank} alpha={alpha}"
            )
        _inject_lavibridge_vision_lora(torch, unet, rank, alpha)
        unet.to(device)
        state = payload.get("mitsua_bridge_lora_state")
        if not isinstance(state, dict) or not state:
            ca.fail("Regression checkpoint declares Mitsua bridge LoRA but contains no Mitsua bridge LoRA state")
        _load_bridge_lora_state(unet, state)
        unet.to(device)
        unet.eval()
    return unet



def _tensor_summary(torch: Any, tensor: Any) -> dict[str, Any]:
    value = tensor.float()
    flat = value.reshape(-1)
    return {
        "shape": list(value.shape),
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "min": float(flat.min().cpu()),
        "max": float(flat.max().cpu()),
        "mean": float(flat.mean().cpu()),
        "std": float(flat.std(unbiased=False).cpu()),
        "rms": float(flat.square().mean().sqrt().cpu()),
        "norm": float(torch.linalg.vector_norm(flat).cpu()),
    }



def _masked_tensor_summary(torch: Any, hidden: Any, mask: Any) -> dict[str, Any]:
    mask_bool = mask.to(dtype=torch.bool)
    tokens = hidden[mask_bool]
    if tokens.ndim == 1:
        tokens = tokens.unsqueeze(0)
    result = _tensor_summary(torch, tokens)
    result["shape"] = [int(mask_bool.sum().item()), int(hidden.shape[-1])]
    result["valid_tokens"] = int(mask_bool.sum().item())
    return result



def _pooled_native(torch: Any, hidden: Any, mask: Any) -> Any:
    weights = mask.to(dtype=hidden.dtype).unsqueeze(-1)
    denom = weights.sum(dim=0).clamp_min(1.0)
    return (hidden.float() * weights).sum(dim=0) / denom



def _pairwise_rows(torch: Any, prompts: list[dict[str, Any]], left: Any, right: Any, left_key: str, right_key: str) -> list[dict[str, Any]]:
    left = torch.nn.functional.normalize(left.float(), dim=-1, eps=1e-8)
    right = torch.nn.functional.normalize(right.float(), dim=-1, eps=1e-8)
    rows: list[dict[str, Any]] = []
    for i in range(len(prompts)):
        for j in range(i + 1, len(prompts)):
            rows.append({
                "prompt_a_id": prompts[i]["prompt_id"],
                "prompt_a": prompts[i]["prompt"],
                "prompt_b_id": prompts[j]["prompt_id"],
                "prompt_b": prompts[j]["prompt"],
                left_key: float((left[i] * left[j]).sum().cpu()),
                right_key: float((right[i] * right[j]).sum().cpu()),
            })
    return rows




def _render_isolation_path(
    torch: Any,
    *,
    label: str,
    conditioning_mode: str,
    unet_mode: str,
    output_dir: Path,
    ella: Any,
    unet: Any,
    vae: Any,
    ddim: Any,
    hidden_cpu: Any,
    mask_cpu: Any,
    empty_index: int,
    native_hidden_cpu: Any,
    device: str,
    dtype: Any,
    checkpoint_path: Path,
    checkpoint_sha: str,
    checkpoint_step: int,
    mitsua_path: Path,
) -> dict[str, Any]:
    """Render one cell of the native/Cinter-conditioning x base/LoRA-U-Net matrix."""
    output_dir.mkdir(parents=True, exist_ok=False)
    rendered: list[dict[str, Any]] = []
    suite_started = time.monotonic()
    for prompt_index, (prompt_id, prompt, seed) in enumerate(ca.PASS15_REGRESSION_PROMPTS):
        latent_side = ca.PASS15_REGRESSION_SIZE // 8
        latents = ca._seeded_regression_noise(
            torch, (1, unet.config.in_channels, latent_side, latent_side), seed, device, dtype
        )
        ddim.set_timesteps(ca.PASS15_REGRESSION_STEPS, device=device)
        latents = latents * ddim.init_noise_sigma
        started = time.monotonic()

        if conditioning_mode == "native_mitsua":
            cond_native = native_hidden_cpu[prompt_index:prompt_index + 1].to(device=device, dtype=dtype)
            uncond_native = native_hidden_cpu[empty_index:empty_index + 1].to(device=device, dtype=dtype)
            fixed_encoder_states = torch.cat([uncond_native, cond_native], dim=0)
            hidden_pair = None
            lengths = None
        elif conditioning_mode == "cinter_tsc":
            index_tensor = torch.tensor([prompt_index, empty_index], dtype=torch.long)
            hidden_pair = hidden_cpu.index_select(0, index_tensor).to(device=device, dtype=torch.float32)
            mask_pair = mask_cpu.index_select(0, index_tensor).to(device=device, dtype=torch.long)
            lengths = [max(1, int(mask_pair[i].sum().item())) for i in range(2)]
            fixed_encoder_states = None
        else:
            ca.fail(f"Unknown isolation conditioning mode: {conditioning_mode}")

        with torch.no_grad():
            for timestep in ddim.timesteps:
                latent_input = torch.cat([latents, latents], dim=0)
                latent_input = ddim.scale_model_input(latent_input, timestep)
                if conditioning_mode == "native_mitsua":
                    encoder_states = fixed_encoder_states
                else:
                    assert hidden_pair is not None and lengths is not None
                    cond = ella(hidden_pair[0:1, : lengths[0]], timestep)
                    uncond = ella(hidden_pair[1:2, : lengths[1]], timestep)
                    encoder_states = torch.cat([uncond, cond], dim=0).to(dtype=dtype)
                noise = unet(latent_input, timestep, encoder_hidden_states=encoder_states).sample
                noise_uncond, noise_cond = noise.chunk(2)
                guided = noise_uncond + ca.PASS15_REGRESSION_GUIDANCE * (noise_cond - noise_uncond)
                latents = ddim.step(guided, timestep, latents).prev_sample

        image = ca._decode_regression_image(torch, vae, latents)
        image_path = output_dir / f"{prompt_id}.png"
        image.save(image_path, format="PNG")
        report = {
            "schema": "cinterforge.cinter-conditioning-unet-isolation-image.v1",
            "cell": label,
            "conditioning_mode": conditioning_mode,
            "unet_mode": unet_mode,
            "checkpoint": str(checkpoint_path),
            "checkpoint_step": checkpoint_step,
            "checkpoint_sha256": checkpoint_sha,
            "mitsua_model": str(mitsua_path),
            "prompt_id": prompt_id,
            "prompt": prompt,
            "seed": seed,
            "steps": ca.PASS15_REGRESSION_STEPS,
            "guidance": ca.PASS15_REGRESSION_GUIDANCE,
            "width": ca.PASS15_REGRESSION_SIZE,
            "height": ca.PASS15_REGRESSION_SIZE,
            "scheduler": type(ddim).__name__,
            "latent_initialization": "identical seeded _seeded_regression_noise contract across all four cells",
            "elapsed_seconds": time.monotonic() - started,
            "image": image_path.name,
            "image_sha256": _sha(image_path),
        }
        _atomic_json(image_path.with_suffix(".png.json"), report)
        rendered.append(report)
        print(f"  isolation {label} {prompt_id}: {image_path}", flush=True)

    suite = {
        "schema": "cinterforge.cinter-conditioning-unet-isolation-cell.v1",
        "cell": label,
        "conditioning_mode": conditioning_mode,
        "unet_mode": unet_mode,
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "checkpoint_sha256": checkpoint_sha,
        "generation": {
            "steps": ca.PASS15_REGRESSION_STEPS,
            "guidance": ca.PASS15_REGRESSION_GUIDANCE,
            "size": ca.PASS15_REGRESSION_SIZE,
            "scheduler": type(ddim).__name__,
            "same_prompts_seeds_latents_scheduler_cfg_vae_across_cells": True,
        },
        "results": rendered,
        "elapsed_seconds": time.monotonic() - suite_started,
    }
    _atomic_json(output_dir / "regression.json", suite)
    return suite



def render_conditioning_unet_isolation(args: Any) -> None:
    """Render the decisive 2x2 conditioning/U-Net isolation experiment.

    A: native Mitsua conditioning + untouched base Mitsua U-Net
    B: native Mitsua conditioning + checkpoint Mitsua bridge-LoRA U-Net
    C: Cinter TSC conditioning + untouched base Mitsua U-Net
    D: Cinter TSC conditioning + checkpoint Mitsua bridge-LoRA U-Net

    All four cells reuse the authoritative regression prompts, seeds, scheduler,
    CFG, VAE, latent initialization, and denoising implementation.
    """
    try:
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    except Exception as exc:
        ca.fail(f"Conditioning/U-Net isolation dependencies unavailable: {exc}")

    model_root = Path(args.root).resolve()
    checkpoint_input = Path(args.checkpoint).resolve()
    checkpoint_path = _resolve_regression_checkpoint_path(checkpoint_input)
    output_dir = Path(args.output).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        ca.fail(f"Isolation output directory already contains files: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = ca.select_device(torch, args.device)
    dtype = ca.runtime_dtype(torch, device)
    paths = ca.cinter_paths(model_root)
    payload = _load_saved_regression_payload(torch, checkpoint_path)
    signature = payload.get("signature") if isinstance(payload.get("signature"), dict) else {}
    if not bool(signature.get("vision_lora_enabled")):
        ca.fail("2x2 isolation requires a checkpoint with Mitsua bridge LoRA enabled; otherwise columns A/B and C/D are identical")
    checkpoint_sha = _sha(checkpoint_path)
    checkpoint_step = int(payload.get("step") or 0)

    print("Cinter conditioning/U-Net 2x2 isolation: START", flush=True)
    print(f"  device={device}", flush=True)
    print(f"  checkpoint={checkpoint_path}", flush=True)
    print(f"  Mitsua={paths['mitsua']}", flush=True)
    print("  A=native conditioning + BASE U-Net", flush=True)
    print("  B=native conditioning + CINTER-LoRA U-Net", flush=True)
    print("  C=Cinter conditioning + BASE U-Net", flush=True)
    print("  D=Cinter conditioning + CINTER-LoRA U-Net", flush=True)
    print("  invariant: same prompts/seeds/latents/DDIM/CFG/VAE/denoising loop in all cells", flush=True)

    # Compute both conditioning sources once. Cinter's TSC remains timestep-aware;
    # the Pleias representation is cached here, then ELLA is evaluated per denoising step.
    hidden_cpu, mask_cpu, empty_index, text_meta = _checkpoint_regression_inputs(
        torch, paths, payload, device, dtype
    )
    ella = _load_checkpoint_ella(torch, payload, device)

    prompt_texts = [prompt for _pid, prompt, _seed in ca.PASS15_REGRESSION_PROMPTS] + [""]
    native_tokenizer, native_encoder = ca.load_semantic_teacher(paths, device, dtype)
    native_hidden, _native_mask = ca.semantic_teacher_conditioning_and_mask(
        torch, native_tokenizer, native_encoder, prompt_texts, device
    )
    native_hidden_cpu = native_hidden.detach().cpu()
    del native_hidden, _native_mask, native_encoder, native_tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()

    vae = AutoencoderKL.from_pretrained(
        str(paths["mitsua"]), subfolder="vae", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    vae.requires_grad_(False)
    vae.eval().to(device)
    ddim = DDIMScheduler.from_pretrained(
        str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
    )

    cells: dict[str, Any] = {}

    # Base U-Net column: this is the missing test that isolates Cinter conditioning
    # from all vision-side bridge adaptation.
    base_unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    base_unet.requires_grad_(False)
    base_unet.eval().to(device)
    cells["A_native_base"] = _render_isolation_path(
        torch, label="A_native_base", conditioning_mode="native_mitsua", unet_mode="base_mitsua",
        output_dir=output_dir / "A_native_base", ella=ella, unet=base_unet, vae=vae, ddim=ddim,
        hidden_cpu=hidden_cpu, mask_cpu=mask_cpu, empty_index=empty_index,
        native_hidden_cpu=native_hidden_cpu, device=device, dtype=dtype,
        checkpoint_path=checkpoint_path, checkpoint_sha=checkpoint_sha, checkpoint_step=checkpoint_step,
        mitsua_path=paths["mitsua"],
    )
    cells["C_cinter_base"] = _render_isolation_path(
        torch, label="C_cinter_base", conditioning_mode="cinter_tsc", unet_mode="base_mitsua",
        output_dir=output_dir / "C_cinter_base", ella=ella, unet=base_unet, vae=vae, ddim=ddim,
        hidden_cpu=hidden_cpu, mask_cpu=mask_cpu, empty_index=empty_index,
        native_hidden_cpu=native_hidden_cpu, device=device, dtype=dtype,
        checkpoint_path=checkpoint_path, checkpoint_sha=checkpoint_sha, checkpoint_step=checkpoint_step,
        mitsua_path=paths["mitsua"],
    )
    del base_unet
    if device == "cuda":
        torch.cuda.empty_cache()

    # LoRA U-Net column: same base model plus exactly the checkpoint's saved
    # vision bridge state. No other training state is introduced.
    lora_unet = _load_checkpoint_unet(torch, paths, payload, device, dtype)
    cells["B_native_cinter_unet"] = _render_isolation_path(
        torch, label="B_native_cinter_unet", conditioning_mode="native_mitsua", unet_mode="cinter_bridge_lora",
        output_dir=output_dir / "B_native_cinter_unet", ella=ella, unet=lora_unet, vae=vae, ddim=ddim,
        hidden_cpu=hidden_cpu, mask_cpu=mask_cpu, empty_index=empty_index,
        native_hidden_cpu=native_hidden_cpu, device=device, dtype=dtype,
        checkpoint_path=checkpoint_path, checkpoint_sha=checkpoint_sha, checkpoint_step=checkpoint_step,
        mitsua_path=paths["mitsua"],
    )
    cells["D_cinter_cinter_unet"] = _render_isolation_path(
        torch, label="D_cinter_cinter_unet", conditioning_mode="cinter_tsc", unet_mode="cinter_bridge_lora",
        output_dir=output_dir / "D_cinter_cinter_unet", ella=ella, unet=lora_unet, vae=vae, ddim=ddim,
        hidden_cpu=hidden_cpu, mask_cpu=mask_cpu, empty_index=empty_index,
        native_hidden_cpu=native_hidden_cpu, device=device, dtype=dtype,
        checkpoint_path=checkpoint_path, checkpoint_sha=checkpoint_sha, checkpoint_step=checkpoint_step,
        mitsua_path=paths["mitsua"],
    )

    comparison = {
        "schema": "cinterforge.cinter-conditioning-unet-isolation-2x2.v1",
        "purpose": "isolate text-conditioning error from Mitsua bridge-LoRA U-Net semantic drift",
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "checkpoint_sha256": checkpoint_sha,
        "mitsua_model": str(paths["mitsua"]),
        "pleias_representation": text_meta["pleias_representation"],
        "matrix": {
            "A_native_base": {"conditioning": "native_mitsua", "unet": "base_mitsua"},
            "B_native_cinter_unet": {"conditioning": "native_mitsua", "unet": "cinter_bridge_lora"},
            "C_cinter_base": {"conditioning": "cinter_tsc", "unet": "base_mitsua"},
            "D_cinter_cinter_unet": {"conditioning": "cinter_tsc", "unet": "cinter_bridge_lora"},
        },
        "controlled_variables": {
            "prompts": [
                {"prompt_id": pid, "prompt": prompt, "seed": seed}
                for pid, prompt, seed in ca.PASS15_REGRESSION_PROMPTS
            ],
            "steps": ca.PASS15_REGRESSION_STEPS,
            "guidance": ca.PASS15_REGRESSION_GUIDANCE,
            "size": ca.PASS15_REGRESSION_SIZE,
            "scheduler": type(ddim).__name__,
            "vae": "same native Mitsua VAE instance",
            "latent_initialization": "same deterministic seed and shape per prompt in every cell",
        },
        "interpretation": {
            "B_matches_D_failure": "vision bridge LoRA corrupts semantics even with native conditioning",
            "C_matches_D_failure_B_matches_A": "Cinter conditioning is primary semantic failure",
            "C_improves_over_D": "Cinter conditioning may be usable; vision bridge LoRA degrades it",
            "B_and_C_reasonable_D_fails": "learned conditioning and learned U-Net adaptation interact destructively",
        },
        "cells": {name: str(output_dir / name / "regression.json") for name in cells},
    }
    _atomic_json(output_dir / "comparison.json", comparison)
    print("Cinter conditioning/U-Net 2x2 isolation: PASS", flush=True)
    print(f"  comparison: {output_dir / 'comparison.json'}", flush=True)


def render_checkpoint_regression_comparison(args: Any) -> None:
    try:
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler
    except Exception as exc:
        ca.fail(f"Matched checkpoint regression dependencies unavailable: {exc}")

    from types import SimpleNamespace

    model_root = Path(args.root).resolve()
    checkpoint_input = Path(args.checkpoint).resolve()
    checkpoint_path = _resolve_regression_checkpoint_path(checkpoint_input)
    output_dir = Path(args.output).resolve()
    native_dir = output_dir / "native_mitsua"
    cinter_dir = output_dir / "cinter"
    if native_dir.exists() or cinter_dir.exists() or (output_dir / "comparison.json").exists():
        ca.fail(
            "Matched regression output already exists; choose a new --output directory or remove the old output first: "
            f"{output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    native_dir.mkdir(parents=True, exist_ok=False)
    cinter_dir.mkdir(parents=True, exist_ok=False)

    device = ca.select_device(torch, args.device)
    dtype = ca.runtime_dtype(torch, device)
    paths = ca.cinter_paths(model_root)
    payload = _load_saved_regression_payload(torch, checkpoint_path)
    signature = payload.get("signature") if isinstance(payload.get("signature"), dict) else {}
    checkpoint_sha = _sha(checkpoint_path)
    checkpoint_step = int(payload.get("step") or 0)
    checkpoint_created_at = str(payload.get("created_at") or "")

    print("Cinter matched checkpoint/native regression comparison: START", flush=True)
    print(f"  device={device}", flush=True)
    print(f"  checkpoint={checkpoint_path}", flush=True)
    print(f"  output={output_dir}", flush=True)
    print(
        f"  regression contract: prompts={len(ca.PASS15_REGRESSION_PROMPTS)} "
        f"steps={ca.PASS15_REGRESSION_STEPS} guidance={ca.PASS15_REGRESSION_GUIDANCE:g} "
        f"size={ca.PASS15_REGRESSION_SIZE}",
        flush=True,
    )
    print("  native side: untouched Mitsua tokenizer/text encoder + untouched Mitsua U-Net/VAE/scheduler", flush=True)
    print("  Cinter side: saved Pleias/TSC/LoRA checkpoint under the same Mitsua diffusion loop", flush=True)

    render_native_mitsua_control(
        SimpleNamespace(root=str(model_root), device=args.device, output=str(native_dir))
    )
    native_report_path = native_dir / "native_mitsua_control.json"
    if not native_report_path.is_file():
        ca.fail(f"Native matched regression did not produce the expected report: {native_report_path}")
    native_report = json.loads(native_report_path.read_text(encoding="utf-8"))
    _atomic_json(native_dir / "regression.json", native_report)

    hidden_cpu, mask_cpu, empty_index, text_meta = _checkpoint_regression_inputs(
        torch, paths, payload, device, dtype
    )
    ella = _load_checkpoint_ella(torch, payload, device)
    unet = _load_checkpoint_unet(torch, paths, payload, device, dtype)
    vae = AutoencoderKL.from_pretrained(
        str(paths["mitsua"]), subfolder="vae", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    vae.requires_grad_(False)
    vae.eval().to(device)
    ddim = DDIMScheduler.from_pretrained(
        str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
    )

    probe_hidden = hidden_cpu[:1].to(device=device, dtype=torch.float32)
    timestep_probe: list[dict[str, Any]] = []
    with torch.no_grad():
        for probe_t in (999, 500, 0):
            out = ella(probe_hidden, torch.tensor([probe_t], device=device, dtype=torch.long))
            if tuple(out.shape[1:]) != (64, 1024) or not bool(torch.isfinite(out).all().item()):
                ca.fail(f"Saved checkpoint TSC probe failed at timestep {probe_t}: shape={tuple(out.shape)}")
            timestep_probe.append({
                "timestep": probe_t,
                "mean": float(out.float().mean().cpu()),
                "std": float(out.float().std(unbiased=False).cpu()),
                "rms": float(out.float().square().mean().sqrt().cpu()),
            })
    print("  matched Cinter TSC timestep probe: PASS — finite [B,64,1024] at t=999/500/0", flush=True)

    rendered: list[dict[str, Any]] = []
    suite_started = time.monotonic()
    for prompt_index, (prompt_id, prompt, seed) in enumerate(ca.PASS15_REGRESSION_PROMPTS):
        index_tensor = torch.tensor([prompt_index, empty_index], dtype=torch.long)
        hidden_pair = hidden_cpu.index_select(0, index_tensor).to(device=device, dtype=torch.float32)
        mask_pair = mask_cpu.index_select(0, index_tensor).to(device=device, dtype=torch.long)
        lengths = [max(1, int(mask_pair[i].sum().item())) for i in range(2)]
        latent_side = ca.PASS15_REGRESSION_SIZE // 8
        latents = ca._seeded_regression_noise(
            torch, (1, unet.config.in_channels, latent_side, latent_side), seed, device, dtype
        )
        ddim.set_timesteps(ca.PASS15_REGRESSION_STEPS, device=device)
        latents = latents * ddim.init_noise_sigma
        started = time.monotonic()
        with torch.no_grad():
            for timestep in ddim.timesteps:
                latent_input = torch.cat([latents, latents], dim=0)
                latent_input = ddim.scale_model_input(latent_input, timestep)
                cond = ella(hidden_pair[0:1, : lengths[0]], timestep)
                uncond = ella(hidden_pair[1:2, : lengths[1]], timestep)
                encoder_states = torch.cat([uncond, cond], dim=0).to(dtype=dtype)
                noise = unet(latent_input, timestep, encoder_hidden_states=encoder_states).sample
                noise_uncond, noise_cond = noise.chunk(2)
                guided = noise_uncond + ca.PASS15_REGRESSION_GUIDANCE * (noise_cond - noise_uncond)
                latents = ddim.step(guided, timestep, latents).prev_sample
        image = ca._decode_regression_image(torch, vae, latents)
        image_path = cinter_dir / f"{prompt_id}.png"
        image.save(image_path, format="PNG")
        report = {
            "schema": "cinterforge.cinter-matched-regression.v1",
            "checkpoint": str(checkpoint_path),
            "checkpoint_step": checkpoint_step,
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_created_at": checkpoint_created_at,
            "prompt_id": prompt_id,
            "prompt": prompt,
            "seed": seed,
            "steps": ca.PASS15_REGRESSION_STEPS,
            "guidance": ca.PASS15_REGRESSION_GUIDANCE,
            "width": ca.PASS15_REGRESSION_SIZE,
            "height": ca.PASS15_REGRESSION_SIZE,
            "scheduler": type(ddim).__name__,
            "conditioning_mode": "cinter_tsc",
            "mitsua_model": str(paths["mitsua"]),
            "elapsed_seconds": time.monotonic() - started,
            "image": image_path.name,
            "image_sha256": _sha(image_path),
            "conditioning": (
                "Pleias representation + saved Pleias bridge LoRA + saved ELLA/TSC + saved Mitsua bridge LoRA"
                if bool(signature.get("language_lora_enabled")) or bool(signature.get("vision_lora_enabled"))
                else "Pleias representation + saved ELLA/TSC"
            ),
        }
        _atomic_json(image_path.with_suffix(".png.json"), report)
        rendered.append(report)
        print(f"  matched Cinter regression {prompt_id}: {image_path}", flush=True)

    cinter_suite = {
        "schema": "cinterforge.cinter-matched-regression-suite.v1",
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_created_at": checkpoint_created_at,
        "timestep_probe": timestep_probe,
        "generation": {
            "steps": ca.PASS15_REGRESSION_STEPS,
            "guidance": ca.PASS15_REGRESSION_GUIDANCE,
            "size": ca.PASS15_REGRESSION_SIZE,
            "scheduler": type(ddim).__name__,
            "same_prompt_seed_scheduler_cfg_size_as_native_control": True,
            "timestep_aware": True,
            "num_semantic_latents": 64,
            "mitsua_bridge_lora": bool(signature.get("vision_lora_enabled")),
            "pleias_bridge_lora": bool(signature.get("language_lora_enabled")),
        },
        "conditioning": {
            "mode": "cinter_tsc",
            "pleias_representation": text_meta["pleias_representation"],
            "pleias_bridge_lora": bool(signature.get("language_lora_enabled")),
            "mitsua_bridge_lora": bool(signature.get("vision_lora_enabled")),
        },
        "results": rendered,
        "elapsed_seconds": time.monotonic() - suite_started,
    }
    _atomic_json(cinter_dir / "regression.json", cinter_suite)
    print(f"  matched Cinter regression suite: {cinter_dir}", flush=True)

    prompt_rows = [
        {"prompt_id": prompt_id, "prompt": prompt, "seed": seed}
        for prompt_id, prompt, seed in ca.PASS15_REGRESSION_PROMPTS
    ]
    prompt_texts = [row["prompt"] for row in prompt_rows] + [""]
    native_tokenizer, native_encoder = ca.load_semantic_teacher(paths, device, dtype)
    native_hidden, native_mask = ca.semantic_teacher_conditioning_and_mask(
        torch, native_tokenizer, native_encoder, prompt_texts, device
    )
    native_hidden = native_hidden.detach().cpu()
    native_mask = native_mask.detach().cpu()
    del native_encoder, native_tokenizer

    cinter_probe_outputs: dict[str, Any] = {}
    with torch.no_grad():
        for probe_t in (999, 500, 0):
            outputs = []
            for i in range(hidden_cpu.shape[0]):
                length = max(1, int(mask_cpu[i].sum().item()))
                out = ella(
                    hidden_cpu[i:i + 1, : length].to(device=device, dtype=torch.float32),
                    torch.tensor([probe_t], device=device, dtype=torch.long),
                )
                outputs.append(out[0].detach().cpu())
            cinter_probe_outputs[str(probe_t)] = torch.stack(outputs, dim=0)

    native_pooled = torch.stack([
        _pooled_native(torch, native_hidden[i], native_mask[i]) for i in range(native_hidden.shape[0])
    ], dim=0)

    comparison_timesteps: dict[str, Any] = {}
    conditioned_count = len(ca.PASS15_REGRESSION_PROMPTS)
    for timestep_key, cinter_stack in cinter_probe_outputs.items():
        conditioned_rows = []
        cinter_pooled = cinter_stack[:conditioned_count].float().mean(dim=1)
        native_pooled_conditioned = native_pooled[:conditioned_count].float()
        for i, row in enumerate(prompt_rows):
            native_summary = _masked_tensor_summary(torch, native_hidden[i], native_mask[i])
            cinter_summary = _tensor_summary(torch, cinter_stack[i])
            pooled_cos = float(
                torch.nn.functional.cosine_similarity(
                    native_pooled_conditioned[i:i + 1], cinter_pooled[i:i + 1], dim=-1, eps=1e-8
                ).item()
            )
            conditioned_rows.append({
                "prompt_id": row["prompt_id"],
                "prompt": row["prompt"],
                "seed": row["seed"],
                "native": native_summary,
                "cinter": cinter_summary,
                "pooled_cosine_similarity": pooled_cos,
            })
        comparison_timesteps[timestep_key] = {
            "conditioned_prompts": conditioned_rows,
            "pairwise_separation": _pairwise_rows(
                torch, prompt_rows, native_pooled_conditioned, cinter_pooled,
                "native_pooled_cosine_similarity", "cinter_pooled_cosine_similarity",
            ),
            "unconditional": {
                "native": _masked_tensor_summary(torch, native_hidden[empty_index], native_mask[empty_index]),
                "cinter": _tensor_summary(torch, cinter_stack[empty_index]),
                "pooled_cosine_similarity": float(
                    torch.nn.functional.cosine_similarity(
                        native_pooled[empty_index:empty_index + 1].float(),
                        cinter_stack[empty_index:empty_index + 1].float().mean(dim=1),
                        dim=-1,
                        eps=1e-8,
                    ).item()
                ),
            },
        }

    comparison = {
        "schema": "cinterforge.cinter-matched-regression-comparison.v1",
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_created_at": checkpoint_created_at,
        "output": {
            "root": str(output_dir),
            "native_mitsua": str(native_dir),
            "cinter": str(cinter_dir),
            "comparison_json": str(output_dir / "comparison.json"),
        },
        "generation_contract": {
            "prompts": [dict(row) for row in prompt_rows],
            "steps": ca.PASS15_REGRESSION_STEPS,
            "guidance": ca.PASS15_REGRESSION_GUIDANCE,
            "size": ca.PASS15_REGRESSION_SIZE,
            "scheduler": type(ddim).__name__,
            "matched_seed_scheduler_cfg_size": True,
            "differing_variable": "text conditioning source only",
        },
        "conditioning": {
            "native_mitsua": {
                "mode": "native_mitsua",
                "source": "exact Mitsua tokenizer/text encoder",
                "cinter_checkpoint_loaded": False,
                "cinter_lora_loaded": False,
                "mitsua_model": str(paths["mitsua"]),
            },
            "cinter": {
                "mode": "cinter_tsc",
                "source": "Pleias representation + saved ELLA/TSC (+ saved bridge LoRAs when present)",
                "cinter_checkpoint_loaded": True,
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": checkpoint_sha,
                "pleias_representation": text_meta["pleias_representation"],
                "pleias_bridge_lora": bool(signature.get("language_lora_enabled")),
                "mitsua_bridge_lora": bool(signature.get("vision_lora_enabled")),
                "mitsua_model": str(paths["mitsua"]),
            },
        },
        "reports": {
            "native_regression": str(native_dir / "regression.json"),
            "cinter_regression": str(cinter_dir / "regression.json"),
        },
        "tensor_comparison": {
            "timesteps": comparison_timesteps,
        },
    }
    _atomic_json(output_dir / "comparison.json", comparison)
    print("Cinter matched checkpoint/native regression comparison: PASS", flush=True)
    print(f"  native: {native_dir}", flush=True)
    print(f"  cinter: {cinter_dir}", flush=True)
    print(f"  comparison: {output_dir / 'comparison.json'}", flush=True)



def _pass28_source_payload(torch: Any, checkpoint_value: str) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    checkpoint = _resolve_regression_checkpoint_path(Path(checkpoint_value).resolve())
    payload = _load_saved_regression_payload(torch, checkpoint)
    signature = payload["signature"]
    if signature.get("schema") != ELLA_BRIDGE_NATIVE_STRUCTURE_TRAINING_SCHEMA:
        ca.fail(
            "Pass 28 must adopt the exact Pass 27 v7 checkpoint that was functionally isolated; "
            f"found schema={signature.get('schema')!r} at {checkpoint}"
        )
    if not bool(signature.get("language_lora_enabled")):
        ca.fail(f"Pass 28 source has no Pleias bridge LoRA: {checkpoint}")
    if not bool(signature.get("vision_lora_enabled")):
        ca.fail(f"Pass 28 source is expected to record the Pass 27 vision LoRA for provenance: {checkpoint}")
    return checkpoint, payload, signature


def _pass28_combined_cfg_conditioning(
    torch: Any,
    ella: Any,
    hidden: Any,
    mask: Any,
    empty_hidden: Any,
    empty_mask: Any,
    timesteps: Any,
) -> Any:
    batch = int(hidden.shape[0])
    conditional = _ella_runtime_conditioning(torch, ella, hidden, mask, timesteps)
    empty_hidden_batch = empty_hidden.expand(batch, -1, -1)
    empty_mask_batch = empty_mask.expand(batch, -1)
    unconditional = _ella_runtime_conditioning(
        torch, ella, empty_hidden_batch, empty_mask_batch, timesteps
    )
    return torch.cat([unconditional, conditional], dim=0)


def _pass28_native_cfg_conditioning(
    native_hidden: Any,
    native_empty: Any,
) -> Any:
    batch = int(native_hidden.shape[0])
    return __import__("torch").cat([native_empty.expand(batch, -1, -1), native_hidden], dim=0)


def train_functional_distill(args: Any) -> None:
    """Pass 28: distill native Mitsua *behavior* into Cinter conditioning.

    The untouched Mitsua U-Net is the differentiable judge. For each noisy latent
    and timestep the native text path produces a frozen teacher noise prediction;
    Cinter's TSC/Pleias path is optimized so the SAME base U-Net produces the same
    prediction. No Mitsua vision LoRA is injected or trainable in this pass.
    """
    try:
        import torch
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        ca.fail(f"Pass 28 functional distillation dependencies unavailable: {exc}")

    model_root = Path(args.root).resolve()
    cache_root = Path(args.cache_root).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = ca.select_device(torch, args.device)
    dtype = ca.runtime_dtype(torch, device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    print("Cinter Pass 28 base-Mitsua functional conditioning distillation: START", flush=True)
    print("  critical contract: Cinter conditioning must work through UNTOUCHED base Mitsua", flush=True)
    print("  Mitsua vision bridge LoRA: DISABLED / NOT LOADED", flush=True)

    print("Pass 28 startup: validating current cache", flush=True)
    train_cache, train_shards = ca.cache_index(cache_root, "train", verify_hashes=bool(args.verify_cache_hashes))
    validation_cache, validation_shards = ca.cache_index(cache_root, "validation", verify_hashes=bool(args.verify_cache_hashes))
    latent_only_cache = (
        train_cache.get("schema") == ca.LAVIBRIDGE_LATENT_CACHE_SCHEMA
        and validation_cache.get("schema") == ca.LAVIBRIDGE_LATENT_CACHE_SCHEMA
    )
    if (train_cache.get("schema") == ca.LAVIBRIDGE_LATENT_CACHE_SCHEMA) != (validation_cache.get("schema") == ca.LAVIBRIDGE_LATENT_CACHE_SCHEMA):
        ca.fail("Pass 33 train/validation cache formats disagree")
    if latent_only_cache:
        train_captions = validation_captions = None
        print("  cache format: scalable LaVi-Bridge latent-only (captions stored per shard; Pleias stays live)", flush=True)
    else:
        train_captions = _load_caption_index(train_cache)
        validation_captions = _load_caption_index(validation_cache)

    checkpoint, source_payload, source_signature = _pass28_source_payload(torch, args.checkpoint)
    paths = ca.cinter_paths(model_root)
    contract, _config = ca.load_contract_and_config(model_root)
    if source_signature.get("pleias_revision") != contract["sources"]["pleias"]["revision"]:
        ca.fail("Pass 28 source Pleias revision does not match staged Pleias")
    if source_signature.get("mitsua_revision") != contract["sources"]["mitsua"]["revision"]:
        ca.fail("Pass 28 source Mitsua revision does not match staged Mitsua")

    rank = int(source_signature.get("language_lora_rank") or 0)
    alpha = float(source_signature.get("language_lora_alpha") or 0.0)
    if rank < 1 or alpha <= 0:
        ca.fail(f"Pass 28 source Pleias LoRA rank/alpha invalid: rank={rank} alpha={alpha}")

    print("Pass 28 startup: loading untouched base Mitsua U-Net", flush=True)
    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    unet.requires_grad_(False)
    unet.eval().to(device)
    if any(getattr(module, "cinter_bridge_lora", False) for module in unet.modules()):
        ca.fail("Pass 28 isolation contract failed: base Mitsua unexpectedly contains Cinter vision LoRA")
    scheduler = DDPMScheduler.from_pretrained(
        str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
    )

    print("Pass 28 startup: loading Pleias + source language LoRA", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    pleias = AutoModelForCausalLM.from_pretrained(
        str(paths["pleias"]), local_files_only=True, torch_dtype=dtype
    )
    pleias.requires_grad_(False)
    pleias_lora_parameters, pleias_lora_stats = _inject_lavibridge_language_lora(torch, pleias, rank, alpha)
    pleias.to(device)
    pleias_state = source_payload.get("pleias_bridge_lora_state")
    if not isinstance(pleias_state, dict) or not pleias_state:
        ca.fail(f"Pass 28 source checkpoint has no Pleias bridge LoRA state: {checkpoint}")
    _load_pleias_lora_state(pleias, pleias_state)
    pleias.train()

    print("Pass 28 startup: loading source TSC", flush=True)
    ella = _load_checkpoint_ella(torch, source_payload, device)
    ella.train()

    print("Pass 28 startup: loading exact native Mitsua text teacher", flush=True)
    native_tokenizer, native_encoder = ca.load_semantic_teacher(paths, device, dtype)
    native_encoder.requires_grad_(False)
    native_encoder.eval()

    optimizer = torch.optim.AdamW(
        [
            {"params": list(ella.parameters()), "lr": float(args.lr)},
            {"params": pleias_lora_parameters, "lr": float(args.pleias_lora_lr)},
        ],
        weight_decay=float(args.weight_decay),
    )
    source_step = int(source_payload.get("step") or 0)
    signature = {
        "schema": ELLA_BASE_FUNCTIONAL_DISTILL_TRAINING_SCHEMA,
        "architecture": {**ELLA_ARCH, "pleias_layer": "final", "pleias_view": "final_normalized_hidden_state"},
        "method": "Pass 28 frozen base-Mitsua functional conditioning distillation",
        "training_objective": "frozen_base_mitsua_native_vs_cinter_noise_prediction_mse",
        "pleias_revision": contract["sources"]["pleias"]["revision"],
        "mitsua_revision": contract["sources"]["mitsua"]["revision"],
        "train_cache_manifest_sha256": train_cache["manifest_sha256"],
        "validation_cache_manifest_sha256": validation_cache["manifest_sha256"],
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.lr),
        "language_lora_learning_rate": float(args.pleias_lora_lr),
        "weight_decay": float(args.weight_decay),
        "max_grad_norm": float(args.max_grad_norm),
        "seed": int(args.seed),
        "language_lora_enabled": True,
        "language_lora_rank": rank,
        "language_lora_alpha": alpha,
        "pleias_representation": "final_normalized_hidden_state",
        "vision_lora_enabled": False,
        "unet_base_frozen": True,
        "unet_frozen": True,
        "native_teacher": "exact_mitsua_tokenizer_text_encoder_construction_only",
        "functional_weight": float(args.functional_weight),
        "unconditional_functional_weight": float(args.unconditional_functional_weight),
        "adopt_pass27_checkpoint": str(checkpoint),
        "adopt_pass27_source_step": source_step,
        "regression_prompts": [
            {"id": pid, "prompt": prompt, "seed": seed}
            for pid, prompt, seed in ca.PASS15_REGRESSION_PROMPTS
        ],
    }
    print(
        f"Pass 28 startup: adopted TSC + Pleias LoRA from Pass 27 step={source_step}; "
        "Mitsua vision LoRA deliberately discarded", flush=True
    )
    print(
        f"  trainable: TSC={sum(p.numel() for p in ella.parameters())} "
        f"PleiasLoRA={sum(p.numel() for p in pleias_lora_parameters)}; base Mitsua=0", flush=True
    )
    print(
        f"  objective weights: conditional_functional={args.functional_weight:g} "
        f"unconditional_functional={args.unconditional_functional_weight:g}", flush=True
    )

    regression_runtime: dict[str, Any] = {"vae": None, "scheduler": None}
    text_runtime = {"tokenizer": tokenizer}
    recent: list[float] = []
    best_validation: float | None = None
    step = 0
    epoch = 0
    started = time.monotonic()

    def functional_batch(
        texts: list[str], latents: Any, *, grad: bool
    ) -> tuple[Any, Any, Any]:
        live_texts = texts + [""]
        hidden_all, mask_all = _encode_pleias_live(
            torch, tokenizer, pleias, live_texts, device, torch.float32, grad=grad
        )
        hidden = hidden_all[:-1]
        hidden_mask = mask_all[:-1]
        empty_hidden = hidden_all[-1:]
        empty_mask = mask_all[-1:]
        with torch.no_grad():
            native_all, _native_mask = ca.semantic_teacher_conditioning_and_mask(
                torch, native_tokenizer, native_encoder, live_texts, device
            )
        native_hidden = native_all[:-1]
        native_empty = native_all[-1:]
        batch = int(latents.shape[0])
        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0, scheduler.config.num_train_timesteps, (batch,), device=device, dtype=torch.long
        )
        noisy = scheduler.add_noise(latents, noise, timesteps)
        noisy_cfg = torch.cat([noisy, noisy], dim=0).to(dtype=dtype)
        timestep_cfg = torch.cat([timesteps, timesteps], dim=0)
        native_cfg = _pass28_native_cfg_conditioning(native_hidden, native_empty).to(dtype=dtype)
        student_cfg = _pass28_combined_cfg_conditioning(
            torch, ella, hidden, hidden_mask, empty_hidden, empty_mask, timesteps
        ).to(dtype=dtype)
        with torch.no_grad():
            teacher_prediction = unet(
                noisy_cfg, timestep_cfg, encoder_hidden_states=native_cfg
            ).sample.detach().float()
        student_prediction = unet(
            noisy_cfg, timestep_cfg, encoder_hidden_states=student_cfg
        ).sample.float()
        teacher_uncond, teacher_cond = teacher_prediction.chunk(2)
        student_uncond, student_cond = student_prediction.chunk(2)
        cond_loss = torch.nn.functional.mse_loss(student_cond, teacher_cond)
        uncond_loss = torch.nn.functional.mse_loss(student_uncond, teacher_uncond)
        total = float(args.functional_weight) * cond_loss + float(args.unconditional_functional_weight) * uncond_loss
        return total, cond_loss, uncond_loss

    def validate(current_step: int) -> float:
        was_ella_training = ella.training
        was_pleias_training = pleias.training
        ella.eval(); pleias.eval()
        values=[]; cond_values=[]; uncond_values=[]
        # Validation is measurement only.  The previous Pass 28 implementation
        # used torch.enable_grad() here, which caused the frozen base Mitsua U-Net
        # student forward to retain a full autograd graph for every validation
        # batch.  On a 24 GiB 4090 that consumed the remaining VRAM before the
        # first validation report could even print.  inference_mode keeps the
        # exact teacher/student forward math while allocating no backward graph.
        with torch.inference_mode():
            for batch_index, (_h, _m, latents_cpu, sample_ids) in enumerate(
                ca.iter_cache_batches(torch, validation_shards, args.batch_size, False, args.seed + 991)
            ):
                if batch_index >= args.validation_batches:
                    break
                texts = _captions_for_ids(sample_ids, validation_captions)
                latents = latents_cpu.to(device=device, dtype=dtype)
                total, cond, uncond = functional_batch(texts, latents, grad=False)
                values.append(float(total.cpu()))
                cond_values.append(float(cond.cpu()))
                uncond_values.append(float(uncond.cpu()))
                del latents, total, cond, uncond
        if device == "cuda":
            torch.cuda.empty_cache()
        if was_ella_training: ella.train()
        if was_pleias_training: pleias.train()
        score = sum(values) / max(len(values), 1)
        print(
            f"  Pass 28 validation step={current_step} functional={score:.6f} "
            f"conditional={sum(cond_values)/max(len(cond_values),1):.6f} "
            f"unconditional={sum(uncond_values)/max(len(uncond_values),1):.6f}", flush=True
        )
        return score

    while step < args.steps:
        epoch += 1
        for _hidden_cpu, _mask_cpu, latents_cpu, sample_ids in ca.iter_cache_batches(
            torch, train_shards, args.batch_size, True, args.seed + epoch
        ):
            if step >= args.steps:
                break
            texts = _captions_for_ids(sample_ids, train_captions)
            latents = latents_cpu.to(device=device, dtype=dtype)
            optimizer.zero_grad(set_to_none=True)
            total, cond_loss, uncond_loss = functional_batch(texts, latents, grad=True)
            if not bool(torch.isfinite(total).item()):
                ca.fail(f"Pass 28 functional loss became non-finite at step {step+1}")
            total.backward()
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(list(ella.parameters()) + list(pleias_lora_parameters), args.max_grad_norm)
            optimizer.step()
            step += 1
            value=float(total.detach().cpu())
            recent.append(value); recent=recent[-1000:]
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                elapsed=max(time.monotonic()-started,1e-9); rate=step/elapsed; eta=(args.steps-step)/rate if rate else 0
                mean100=sum(recent[-100:])/min(100,len(recent))
                print(
                    f"Cinter Pass 28 train: step={step}/{args.steps} functional={value:.6f} "
                    f"conditional={float(cond_loss.detach().cpu()):.6f} unconditional={float(uncond_loss.detach().cpu()):.6f} "
                    f"mean100={mean100:.6f} rate={rate:.3f} step/s elapsed={ca.format_duration(elapsed)} eta={ca.format_duration(eta)}",
                    flush=True,
                )
            if step % args.validate_every == 0 or step == args.steps:
                # The just-completed training step no longer needs its optimizer
                # gradients or loss graph. Free them before validation/rendering
                # so Pass 28 does not carry training peak memory into the visual
                # gate. The next training step recreates gradients normally.
                optimizer.zero_grad(set_to_none=True)
                del total, cond_loss, uncond_loss, latents
                if device == "cuda":
                    torch.cuda.empty_cache()
                validation = validate(step)
                folder = _render_regression(
                    torch, model_root, output_dir, ella, unet, pleias, None,
                    regression_runtime, text_runtime, device, dtype, step, validation, signature,
                )
                print(
                    "    Pass 28 functional visual gate: inspect Cinter conditioning + UNTOUCHED base Mitsua; "
                    f"checkpoint={folder}", flush=True
                )
                if best_validation is None or validation < best_validation:
                    best_validation=validation
                    torch.save({
                        "schema": ELLA_SCHEMA,
                        "signature": signature,
                        "state_dict": {k:v.detach().cpu() for k,v in ella.state_dict().items()},
                        "pleias_bridge_lora_state": _pleias_lora_state(pleias),
                        "mitsua_bridge_lora_state": {},
                        "step": step,
                        "validation_loss": validation,
                    }, output_dir / "adapter_best.pt")
                    print(f"    Pass 28 best functional checkpoint: step={step} functional={validation:.6f}", flush=True)

    weights_path=output_dir / "adapter.pt"
    text_lora_path=output_dir / "pleias_bridge_lora.pt"
    torch.save({"schema":ELLA_SCHEMA,"state_dict":{k:v.detach().cpu() for k,v in ella.state_dict().items()},"config":dict(signature["architecture"])},weights_path)
    torch.save({"schema":PLEIAS_BRIDGE_LORA_SCHEMA,"state_dict":_pleias_lora_state(pleias),"rank":rank,"alpha":alpha},text_lora_path)
    metadata={
        "schema": ELLA_SCHEMA,
        "status":"trained",
        "signature":signature,
        "weights":weights_path.name,
        "weights_sha256":_sha(weights_path),
        "pleias_bridge_lora":text_lora_path.name,
        "pleias_bridge_lora_sha256":_sha(text_lora_path),
        "mitsua_bridge_lora":None,
        "mitsua_bridge_lora_sha256":None,
        "mitsua_unet_base_frozen":True,
        "mitsua_bridge_lora_loaded":False,
        "native_teacher_runtime_dependency":False,
        "best_functional_validation":best_validation,
    }
    _atomic_json(output_dir / "adapter_metadata.json", metadata)
    print("Cinter Pass 28 base-Mitsua functional conditioning distillation: PASS", flush=True)
    print(f"  TSC: {weights_path}")
    print(f"  Pleias bridge LoRA: {text_lora_path}")
    print("  Mitsua bridge LoRA: NONE")
    print(f"  regressions: {output_dir / 'regression_checkpoints'}")



def _pass29_source_payload(torch: Any, checkpoint_value: str) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    checkpoint = _resolve_regression_checkpoint_path(Path(checkpoint_value).resolve())
    payload = _load_saved_regression_payload(torch, checkpoint)
    signature = payload["signature"]
    if signature.get("schema") != ELLA_BASE_FUNCTIONAL_DISTILL_TRAINING_SCHEMA:
        ca.fail(
            "Pass 29 must adopt a Pass 28 v8 base-Mitsua functional-distillation checkpoint; "
            f"found schema={signature.get('schema')!r} at {checkpoint}"
        )
    if not bool(signature.get("language_lora_enabled")):
        ca.fail(f"Pass 29 source has no Pleias bridge LoRA: {checkpoint}")
    if bool(signature.get("vision_lora_enabled")) or bool(payload.get("mitsua_bridge_lora_state")):
        ca.fail(
            "Pass 29 source must be vision-LoRA-free; the student must remain compatible with untouched base Mitsua: "
            f"{checkpoint}"
        )
    return checkpoint, payload, signature


def train_cfg_delta_distill(args: Any) -> None:
    """Pass 29: distill only the text-dependent CFG response of base Mitsua.

    Pass 28 minimized the full conditional U-Net prediction error.  The 2x2 and
    Pass-28 images showed that this can improve while the semantic denoising
    trajectory remains unusable because most of the U-Net prediction is shared
    latent/timestep response.  Pass 29 subtracts the unconditional response and
    trains on the actual classifier-free-guidance signal:

        native_delta = U(x_t,t,native_prompt) - U(x_t,t,native_empty)
        student_delta = U(x_t,t,cinter_prompt) - U(x_t,t,cinter_empty)

    Untouched base Mitsua is frozen; only TSC + Pleias LoRA can change.
    """
    try:
        import torch
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        ca.fail(f"Pass 29 CFG-delta distillation dependencies unavailable: {exc}")

    model_root = Path(args.root).resolve()
    cache_root = Path(args.cache_root).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = ca.select_device(torch, args.device)
    dtype = ca.runtime_dtype(torch, device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    print("Cinter Pass 29 base-Mitsua CFG-semantic-delta distillation: START", flush=True)
    print("  critical contract: match text-dependent cond-uncond response through UNTOUCHED base Mitsua", flush=True)
    print("  Mitsua vision bridge LoRA: DISABLED / NOT LOADED", flush=True)

    print("Pass 29 startup: validating current cache", flush=True)
    train_cache, train_shards = ca.cache_index(cache_root, "train", verify_hashes=bool(args.verify_cache_hashes))
    validation_cache, validation_shards = ca.cache_index(cache_root, "validation", verify_hashes=bool(args.verify_cache_hashes))
    train_captions = _load_caption_index(train_cache)
    validation_captions = _load_caption_index(validation_cache)

    checkpoint, source_payload, source_signature = _pass29_source_payload(torch, args.checkpoint)
    paths = ca.cinter_paths(model_root)
    contract, _config = ca.load_contract_and_config(model_root)
    if source_signature.get("pleias_revision") != contract["sources"]["pleias"]["revision"]:
        ca.fail("Pass 29 source Pleias revision does not match staged Pleias")
    if source_signature.get("mitsua_revision") != contract["sources"]["mitsua"]["revision"]:
        ca.fail("Pass 29 source Mitsua revision does not match staged Mitsua")

    rank = int(source_signature.get("language_lora_rank") or 0)
    alpha = float(source_signature.get("language_lora_alpha") or 0.0)
    if rank < 1 or alpha <= 0:
        ca.fail(f"Pass 29 source Pleias LoRA rank/alpha invalid: rank={rank} alpha={alpha}")

    print("Pass 29 startup: loading untouched base Mitsua U-Net", flush=True)
    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    unet.requires_grad_(False)
    unet.eval().to(device)
    if any(getattr(module, "cinter_bridge_lora", False) for module in unet.modules()):
        ca.fail("Pass 29 isolation contract failed: base Mitsua unexpectedly contains Cinter vision LoRA")
    scheduler = DDPMScheduler.from_pretrained(
        str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
    )

    print("Pass 29 startup: loading Pleias + source language LoRA", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    pleias = AutoModelForCausalLM.from_pretrained(
        str(paths["pleias"]), local_files_only=True, torch_dtype=dtype
    )
    pleias.requires_grad_(False)
    pleias_lora_parameters, _pleias_lora_stats = _inject_lavibridge_language_lora(torch, pleias, rank, alpha)
    pleias.to(device)
    pleias_state = source_payload.get("pleias_bridge_lora_state")
    if not isinstance(pleias_state, dict) or not pleias_state:
        ca.fail(f"Pass 29 source checkpoint has no Pleias bridge LoRA state: {checkpoint}")
    _load_pleias_lora_state(pleias, pleias_state)
    pleias.train()

    print("Pass 29 startup: loading source TSC", flush=True)
    ella = _load_checkpoint_ella(torch, source_payload, device)
    ella.train()

    print("Pass 29 startup: loading exact native Mitsua text teacher", flush=True)
    native_tokenizer, native_encoder = ca.load_semantic_teacher(paths, device, dtype)
    native_encoder.requires_grad_(False)
    native_encoder.eval()

    optimizer = torch.optim.AdamW(
        [
            {"params": list(ella.parameters()), "lr": float(args.lr)},
            {"params": pleias_lora_parameters, "lr": float(args.pleias_lora_lr)},
        ],
        weight_decay=float(args.weight_decay),
    )
    source_step = int(source_payload.get("step") or 0)
    signature = {
        "schema": ELLA_CFG_DELTA_DISTILL_TRAINING_SCHEMA,
        "architecture": {**ELLA_ARCH, "pleias_layer": "final", "pleias_view": "final_normalized_hidden_state"},
        "method": "Pass 29 frozen base-Mitsua CFG semantic-delta distillation",
        "training_objective": "native_vs_cinter_cond_minus_uncond_base_mitsua_response",
        "pleias_revision": contract["sources"]["pleias"]["revision"],
        "mitsua_revision": contract["sources"]["mitsua"]["revision"],
        "train_cache_manifest_sha256": train_cache["manifest_sha256"],
        "validation_cache_manifest_sha256": validation_cache["manifest_sha256"],
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.lr),
        "language_lora_learning_rate": float(args.pleias_lora_lr),
        "weight_decay": float(args.weight_decay),
        "max_grad_norm": float(args.max_grad_norm),
        "seed": int(args.seed),
        "language_lora_enabled": True,
        "language_lora_rank": rank,
        "language_lora_alpha": alpha,
        "pleias_representation": "final_normalized_hidden_state",
        "vision_lora_enabled": False,
        "mitsua_unet_base_frozen": True,
        "cfg_delta_weight": float(args.cfg_delta_weight),
        "cfg_direction_weight": float(args.cfg_direction_weight),
        "cfg_magnitude_weight": float(args.cfg_magnitude_weight),
        "unconditional_functional_weight": float(args.unconditional_functional_weight),
        "regression_prompts": [
            {"prompt_id": pid, "prompt": prompt, "seed": seed}
            for pid, prompt, seed in ca.PASS15_REGRESSION_PROMPTS
        ],
    }
    print(
        f"Pass 29 startup: adopted TSC + Pleias LoRA from Pass 28 step={source_step}; "
        "Mitsua vision LoRA remains absent", flush=True
    )
    print(
        f"  objective weights: cfg_delta={args.cfg_delta_weight:g} direction={args.cfg_direction_weight:g} "
        f"magnitude={args.cfg_magnitude_weight:g} unconditional={args.unconditional_functional_weight:g}", flush=True
    )

    regression_runtime: dict[str, Any] = {"vae": None, "scheduler": None}
    text_runtime = {"tokenizer": tokenizer}
    recent: list[float] = []
    best_validation: float | None = None
    step = 0
    epoch = 0
    started = time.monotonic()

    def cfg_delta_batch(texts: list[str], latents: Any, *, grad: bool) -> tuple[Any, Any, Any, Any, Any]:
        live_texts = texts + [""]
        hidden_all, mask_all = _encode_pleias_live(
            torch, tokenizer, pleias, live_texts, device, torch.float32, grad=grad
        )
        hidden = hidden_all[:-1]
        hidden_mask = mask_all[:-1]
        empty_hidden = hidden_all[-1:]
        empty_mask = mask_all[-1:]
        with torch.no_grad():
            native_all, _native_mask = ca.semantic_teacher_conditioning_and_mask(
                torch, native_tokenizer, native_encoder, live_texts, device
            )
        native_hidden = native_all[:-1]
        native_empty = native_all[-1:]
        batch = int(latents.shape[0])
        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0, scheduler.config.num_train_timesteps, (batch,), device=device, dtype=torch.long
        )
        noisy = scheduler.add_noise(latents, noise, timesteps)
        noisy_cfg = torch.cat([noisy, noisy], dim=0).to(dtype=dtype)
        timestep_cfg = torch.cat([timesteps, timesteps], dim=0)
        native_cfg = _pass28_native_cfg_conditioning(native_hidden, native_empty).to(dtype=dtype)
        student_cfg = _pass28_combined_cfg_conditioning(
            torch, ella, hidden, hidden_mask, empty_hidden, empty_mask, timesteps
        ).to(dtype=dtype)
        with torch.no_grad():
            teacher_prediction = unet(
                noisy_cfg, timestep_cfg, encoder_hidden_states=native_cfg
            ).sample.detach().float()
        student_prediction = unet(
            noisy_cfg, timestep_cfg, encoder_hidden_states=student_cfg
        ).sample.float()
        teacher_uncond, teacher_cond = teacher_prediction.chunk(2)
        student_uncond, student_cond = student_prediction.chunk(2)
        teacher_delta = teacher_cond - teacher_uncond
        student_delta = student_cond - student_uncond

        delta_mse = torch.nn.functional.mse_loss(student_delta, teacher_delta)
        teacher_flat = teacher_delta.flatten(1)
        student_flat = student_delta.flatten(1)
        direction = (
            1.0 - torch.nn.functional.cosine_similarity(
                student_flat, teacher_flat, dim=-1, eps=1e-8
            )
        ).mean()
        teacher_rms = teacher_flat.square().mean(dim=-1).sqrt().clamp_min(1e-8)
        student_rms = student_flat.square().mean(dim=-1).sqrt().clamp_min(1e-8)
        magnitude = torch.square(torch.log(student_rms / teacher_rms)).mean()
        unconditional = torch.nn.functional.mse_loss(student_uncond, teacher_uncond)
        total = (
            float(args.cfg_delta_weight) * delta_mse
            + float(args.cfg_direction_weight) * direction
            + float(args.cfg_magnitude_weight) * magnitude
            + float(args.unconditional_functional_weight) * unconditional
        )
        return total, delta_mse, direction, magnitude, unconditional

    def validate(current_step: int) -> float:
        was_ella_training = ella.training
        was_pleias_training = pleias.training
        ella.eval(); pleias.eval()
        values=[]; delta_values=[]; direction_values=[]; magnitude_values=[]; uncond_values=[]
        with torch.inference_mode():
            for batch_index, (_h, _m, latents_cpu, sample_ids) in enumerate(
                ca.iter_cache_batches(torch, validation_shards, args.batch_size, False, args.seed + 1299)
            ):
                if batch_index >= args.validation_batches:
                    break
                texts = _captions_for_ids(sample_ids, validation_captions)
                latents = latents_cpu.to(device=device, dtype=dtype)
                total, delta, direction, magnitude, uncond = cfg_delta_batch(texts, latents, grad=False)
                values.append(float(total.cpu())); delta_values.append(float(delta.cpu()))
                direction_values.append(float(direction.cpu())); magnitude_values.append(float(magnitude.cpu()))
                uncond_values.append(float(uncond.cpu()))
                del latents, total, delta, direction, magnitude, uncond
        if device == "cuda":
            torch.cuda.empty_cache()
        if was_ella_training: ella.train()
        if was_pleias_training: pleias.train()
        score = sum(values) / max(len(values), 1)
        print(
            f"  Pass 29 validation step={current_step} total={score:.6f} "
            f"cfg_delta={sum(delta_values)/max(len(delta_values),1):.6f} "
            f"direction={sum(direction_values)/max(len(direction_values),1):.6f} "
            f"magnitude={sum(magnitude_values)/max(len(magnitude_values),1):.6f} "
            f"unconditional={sum(uncond_values)/max(len(uncond_values),1):.6f}", flush=True
        )
        return score

    while step < args.steps:
        epoch += 1
        for _hidden_cpu, _mask_cpu, latents_cpu, sample_ids in ca.iter_cache_batches(
            torch, train_shards, args.batch_size, True, args.seed + epoch
        ):
            if step >= args.steps:
                break
            texts = _captions_for_ids(sample_ids, train_captions)
            latents = latents_cpu.to(device=device, dtype=dtype)
            optimizer.zero_grad(set_to_none=True)
            total, delta_loss, direction_loss, magnitude_loss, uncond_loss = cfg_delta_batch(texts, latents, grad=True)
            if not bool(torch.isfinite(total).item()):
                ca.fail(f"Pass 29 CFG-delta loss became non-finite at step {step+1}")
            total.backward()
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(list(ella.parameters()) + list(pleias_lora_parameters), args.max_grad_norm)
            optimizer.step()
            step += 1
            value=float(total.detach().cpu())
            recent.append(value); recent=recent[-1000:]
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                elapsed=max(time.monotonic()-started,1e-9); rate=step/elapsed; eta=(args.steps-step)/rate if rate else 0
                mean100=sum(recent[-100:])/min(100,len(recent))
                print(
                    f"Cinter Pass 29 train: step={step}/{args.steps} total={value:.6f} "
                    f"cfg_delta={float(delta_loss.detach().cpu()):.6f} "
                    f"direction={float(direction_loss.detach().cpu()):.6f} "
                    f"magnitude={float(magnitude_loss.detach().cpu()):.6f} "
                    f"unconditional={float(uncond_loss.detach().cpu()):.6f} "
                    f"mean100={mean100:.6f} rate={rate:.3f} step/s elapsed={ca.format_duration(elapsed)} eta={ca.format_duration(eta)}",
                    flush=True,
                )
            if step % args.validate_every == 0 or step == args.steps:
                optimizer.zero_grad(set_to_none=True)
                del total, delta_loss, direction_loss, magnitude_loss, uncond_loss, latents
                if device == "cuda":
                    torch.cuda.empty_cache()
                validation = validate(step)
                folder = _render_regression(
                    torch, model_root, output_dir, ella, unet, pleias, None,
                    regression_runtime, text_runtime, device, dtype, step, validation, signature,
                )
                print(
                    "    Pass 29 CFG-delta visual gate: inspect Cinter conditioning + UNTOUCHED base Mitsua; "
                    f"checkpoint={folder}", flush=True
                )
                if best_validation is None or validation < best_validation:
                    best_validation=validation
                    torch.save({
                        "schema": ELLA_SCHEMA,
                        "signature": signature,
                        "state_dict": {k:v.detach().cpu() for k,v in ella.state_dict().items()},
                        "pleias_bridge_lora_state": _pleias_lora_state(pleias),
                        "mitsua_bridge_lora_state": {},
                        "step": step,
                        "validation_loss": validation,
                    }, output_dir / "adapter_best.pt")
                    print(f"    Pass 29 best CFG-delta checkpoint: step={step} total={validation:.6f}", flush=True)

    weights_path=output_dir / "adapter.pt"
    text_lora_path=output_dir / "pleias_bridge_lora.pt"
    torch.save({"schema":ELLA_SCHEMA,"state_dict":{k:v.detach().cpu() for k,v in ella.state_dict().items()},"config":dict(signature["architecture"])},weights_path)
    torch.save({"schema":PLEIAS_BRIDGE_LORA_SCHEMA,"state_dict":_pleias_lora_state(pleias),"rank":rank,"alpha":alpha},text_lora_path)
    metadata={
        "schema": ELLA_SCHEMA,
        "status":"trained",
        "signature":signature,
        "weights":weights_path.name,
        "weights_sha256":_sha(weights_path),
        "pleias_bridge_lora":text_lora_path.name,
        "pleias_bridge_lora_sha256":_sha(text_lora_path),
        "mitsua_bridge_lora":None,
        "mitsua_bridge_lora_sha256":None,
        "mitsua_unet_base_frozen":True,
        "mitsua_bridge_lora_loaded":False,
        "native_teacher_runtime_dependency":False,
        "best_cfg_delta_validation":best_validation,
    }
    _atomic_json(output_dir / "adapter_metadata.json", metadata)
    print("Cinter Pass 29 base-Mitsua CFG-semantic-delta distillation: PASS", flush=True)
    print(f"  TSC: {weights_path}")
    print(f"  Pleias bridge LoRA: {text_lora_path}")
    print("  Mitsua bridge LoRA: NONE")
    print(f"  regressions: {output_dir / 'regression_checkpoints'}")



def _make_native_oracle_ella(torch: Any) -> Any:
    """The exact ELLA Perceiver bottleneck, but fed Mitsua's own 1024-wide CLIP states.

    This intentionally removes Pleias from the experiment.  The only architectural
    question is whether 77 native Mitsua tokens can pass through the same 6-layer,
    64-latent, timestep-aware Perceiver bottleneck and remain usable by untouched
    base Mitsua.
    """
    return ELLA(
        time_channel=320,
        time_embed_dim=768,
        width=768,
        layers=6,
        heads=8,
        num_latents=64,
        input_dim=1024,
        output_dim=1024,
    ).to(dtype=torch.float32)


def _oracle_runtime_conditioning(
    torch: Any, oracle: Any, native_hidden: Any, native_mask: Any, timesteps: Any
) -> Any:
    """Match runtime's variable-length contract while feeding native Mitsua states."""
    outputs = []
    for i in range(int(native_hidden.shape[0])):
        length = max(1, int(native_mask[i].sum().item()))
        outputs.append(oracle(native_hidden[i:i + 1, :length].float(), timesteps[i:i + 1]))
    return torch.cat(outputs, dim=0)


def _render_native_bottleneck_oracle(
    torch: Any,
    model_root: Path,
    output_dir: Path,
    oracle: Any,
    unet: Any,
    native_tokenizer: Any,
    native_encoder: Any,
    device: str,
    dtype: Any,
    step: int,
    validation_loss: float | None,
    *,
    include_controls: bool,
) -> Path:
    """Render native77, native64-truncation, and learned 64-latent oracle through base Mitsua."""
    from diffusers import AutoencoderKL, DDIMScheduler

    paths = ca.cinter_paths(model_root)
    stamp, timestamp_iso = ca._checkpoint_timestamp()
    folder = output_dir / "oracle_regressions" / f"checkpoint_{step:04d}_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    vae = AutoencoderKL.from_pretrained(
        str(paths["mitsua"]), subfolder="vae", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    vae.requires_grad_(False); vae.eval().to(device)
    ddim = DDIMScheduler.from_pretrained(
        str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
    )
    prompts = [prompt for _pid, prompt, _seed in ca.PASS15_REGRESSION_PROMPTS] + [""]
    with torch.inference_mode():
        native_all, native_mask = ca.semantic_teacher_conditioning_and_mask(
            torch, native_tokenizer, native_encoder, prompts, device
        )
    native_all = native_all.to(device=device, dtype=dtype)
    native_mask = native_mask.to(device=device)
    empty_index = len(ca.PASS15_REGRESSION_PROMPTS)

    modes = ["oracle_64"]
    if include_controls:
        modes = ["native_77", "native_64_truncated", "oracle_64"]
    results: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}
    was_training = oracle.training
    oracle.eval(); unet.eval()
    try:
        for mode in modes:
            mode_dir = folder / mode
            mode_dir.mkdir(parents=True, exist_ok=False)
            for prompt_index, (prompt_id, prompt, seed) in enumerate(ca.PASS15_REGRESSION_PROMPTS):
                latent_side = ca.PASS15_REGRESSION_SIZE // 8
                latents = ca._seeded_regression_noise(
                    torch, (1, unet.config.in_channels, latent_side, latent_side), seed, device, dtype
                )
                ddim.set_timesteps(ca.PASS15_REGRESSION_STEPS, device=device)
                latents = latents * ddim.init_noise_sigma
                started = time.monotonic()
                with torch.inference_mode():
                    for timestep in ddim.timesteps:
                        latent_input = torch.cat([latents, latents], dim=0)
                        latent_input = ddim.scale_model_input(latent_input, timestep)
                        if mode == "native_77":
                            cond = native_all[prompt_index:prompt_index + 1]
                            uncond = native_all[empty_index:empty_index + 1]
                        elif mode == "native_64_truncated":
                            # Pure zero-training sequence-length control. This changes only 77 -> 64.
                            cond = native_all[prompt_index:prompt_index + 1, :64]
                            uncond = native_all[empty_index:empty_index + 1, :64]
                        else:
                            pair_index = torch.tensor([empty_index, prompt_index], device=device, dtype=torch.long)
                            pair_hidden = native_all.index_select(0, pair_index).float()
                            pair_mask = native_mask.index_select(0, pair_index)
                            pair_t = torch.full((2,), int(timestep.item()), device=device, dtype=torch.long)
                            pair_out = _oracle_runtime_conditioning(
                                torch, oracle, pair_hidden, pair_mask, pair_t
                            ).to(dtype=dtype)
                            uncond, cond = pair_out[0:1], pair_out[1:2]
                        encoder_states = torch.cat([uncond, cond], dim=0)
                        noise = unet(latent_input, timestep, encoder_hidden_states=encoder_states).sample
                        noise_uncond, noise_cond = noise.chunk(2)
                        guided = noise_uncond + ca.PASS15_REGRESSION_GUIDANCE * (noise_cond - noise_uncond)
                        latents = ddim.step(guided, timestep, latents).prev_sample
                image = ca._decode_regression_image(torch, vae, latents)
                image_path = mode_dir / f"{prompt_id}.png"
                image.save(image_path, format="PNG")
                row = {
                    "schema": "cinterforge.cinter-native-bottleneck-oracle-regression.v1",
                    "mode": mode,
                    "checkpoint_step": int(step),
                    "timestamp": timestamp_iso,
                    "prompt_id": prompt_id,
                    "prompt": prompt,
                    "seed": seed,
                    "steps": ca.PASS15_REGRESSION_STEPS,
                    "guidance": ca.PASS15_REGRESSION_GUIDANCE,
                    "width": ca.PASS15_REGRESSION_SIZE,
                    "height": ca.PASS15_REGRESSION_SIZE,
                    "scheduler": type(ddim).__name__,
                    "unet": "untouched Mitsua base U-Net; no Cinter vision LoRA",
                    "conditioning": {
                        "native_77": "exact native Mitsua 77-token conditioning",
                        "native_64_truncated": "exact native Mitsua conditioning truncated to first 64 tokens; zero training",
                        "oracle_64": "native Mitsua conditioning through 6-layer/64-latent ELLA oracle bottleneck",
                    }[mode],
                    "elapsed_seconds": time.monotonic() - started,
                    "image": image_path.name,
                    "image_sha256": _sha(image_path),
                }
                _atomic_json(image_path.with_suffix(".png.json"), row)
                results[mode].append(row)
                print(f"    oracle regression {mode} {prompt_id}: {image_path}", flush=True)
    finally:
        if was_training:
            oracle.train()
        del vae
        if device == "cuda":
            torch.cuda.empty_cache()

    suite = {
        "schema": "cinterforge.cinter-native-bottleneck-oracle-suite.v1",
        "purpose": "separate 64-token sequence-length viability from learned ELLA bottleneck viability without Pleias",
        "checkpoint_step": int(step),
        "validation_loss": validation_loss,
        "generation": {
            "steps": ca.PASS15_REGRESSION_STEPS,
            "guidance": ca.PASS15_REGRESSION_GUIDANCE,
            "size": ca.PASS15_REGRESSION_SIZE,
            "scheduler": type(ddim).__name__,
            "same_prompts_seeds_latents_scheduler_cfg_vae_unet": True,
        },
        "architecture": {
            "input": "exact native Mitsua CLIP conditioning [<=77,1024]",
            "bottleneck": "ELLA Perceiver width=768 layers=6 heads=8 num_latents=64 timestep-aware",
            "output": "[64,1024]",
            "pleias": False,
            "mitsua_vision_lora": False,
        },
        "results": results,
    }
    _atomic_json(folder / "comparison.json", suite)
    print(f"  native bottleneck oracle regression: {folder}", flush=True)
    return folder


def train_native_bottleneck_oracle(args: Any) -> None:
    """Pass 30 diagnostic: can the 64-latent ELLA bottleneck preserve native Mitsua semantics at all?"""
    try:
        import torch
        from diffusers import DDPMScheduler, UNet2DConditionModel
    except Exception as exc:
        ca.fail(f"Native bottleneck oracle dependencies unavailable: {exc}")

    model_root = Path(args.root).resolve()
    cache_root = Path(args.cache_root).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = ca.select_device(torch, args.device)
    dtype = ca.runtime_dtype(torch, device)
    random.seed(args.seed); torch.manual_seed(args.seed)
    if device == "cuda": torch.cuda.manual_seed_all(args.seed)

    print("Cinter native-Mitsua 64-latent bottleneck oracle: START", flush=True)
    print("  Pleias: DISABLED — this is an architecture-only falsification test", flush=True)
    print("  Mitsua vision LoRA: DISABLED", flush=True)
    print("  base Mitsua U-Net: FROZEN / UNTOUCHED", flush=True)

    train_cache, train_shards = ca.cache_index(cache_root, "train", verify_hashes=bool(args.verify_cache_hashes))
    validation_cache, validation_shards = ca.cache_index(cache_root, "validation", verify_hashes=bool(args.verify_cache_hashes))
    train_captions = _load_caption_index(train_cache)
    validation_captions = _load_caption_index(validation_cache)
    paths = ca.cinter_paths(model_root)
    contract, _config = ca.load_contract_and_config(model_root)

    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    unet.requires_grad_(False); unet.eval().to(device)
    if any(getattr(module, "cinter_bridge_lora", False) for module in unet.modules()):
        ca.fail("Oracle isolation contract failed: base Mitsua unexpectedly contains Cinter vision LoRA")
    scheduler = DDPMScheduler.from_pretrained(
        str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
    )
    native_tokenizer, native_encoder = ca.load_semantic_teacher(paths, device, dtype)
    native_encoder.requires_grad_(False); native_encoder.eval()
    oracle = _make_native_oracle_ella(torch).to(device=device, dtype=torch.float32)
    oracle.train()
    optimizer = torch.optim.AdamW(oracle.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    signature = {
        "schema": ELLA_NATIVE_BOTTLENECK_ORACLE_SCHEMA,
        "method": "native Mitsua -> exact ELLA 64-latent bottleneck -> untouched base Mitsua oracle",
        "purpose": "test whether ELLA 64-latent bottleneck can preserve native Mitsua conditioning without Pleias",
        "architecture": {
            **ELLA_ARCH,
            "input_dim": 1024,
            "output_dim": 1024,
            "num_latents": 64,
            "oracle_input": "exact native Mitsua CLIP hidden states",
        },
        "pleias": False,
        "vision_lora_enabled": False,
        "unet_base_frozen": True,
        "mitsua_revision": contract["sources"]["mitsua"]["revision"],
        "train_cache_manifest_sha256": train_cache["manifest_sha256"],
        "validation_cache_manifest_sha256": validation_cache["manifest_sha256"],
        "steps": int(args.steps), "batch_size": int(args.batch_size), "learning_rate": float(args.lr),
        "structure_weight": float(args.structure_weight),
        "cfg_delta_weight": float(args.cfg_delta_weight),
        "cfg_direction_weight": float(args.cfg_direction_weight),
        "cfg_magnitude_weight": float(args.cfg_magnitude_weight),
        "unconditional_weight": float(args.unconditional_weight),
        "seed": int(args.seed),
    }
    print("  zero-training control: native 77 tokens vs exact native first 64 tokens", flush=True)
    _render_native_bottleneck_oracle(
        torch, model_root, output_dir, oracle, unet, native_tokenizer, native_encoder,
        device, dtype, 0, None, include_controls=True,
    )
    print("  IMPORTANT: inspect checkpoint_0000 native_64_truncated first; it isolates sequence length before learning", flush=True)

    def oracle_batch(texts: list[str], latents: Any) -> tuple[Any, dict[str, float]]:
        live_texts = texts + [""]
        with torch.no_grad():
            native_all, native_mask = ca.semantic_teacher_conditioning_and_mask(
                torch, native_tokenizer, native_encoder, live_texts, device
            )
        native_all = native_all.float(); native_mask = native_mask.to(device=device)
        native_hidden = native_all[:-1]; native_hidden_mask = native_mask[:-1]
        native_empty = native_all[-1:]; native_empty_mask = native_mask[-1:]
        batch = int(latents.shape[0])
        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (batch,), device=device, dtype=torch.long)
        noisy = scheduler.add_noise(latents, noise, timesteps)
        student_cond = _oracle_runtime_conditioning(torch, oracle, native_hidden, native_hidden_mask, timesteps)
        empty_t = timesteps
        student_empty = _oracle_runtime_conditioning(
            torch, oracle, native_empty.expand(batch, -1, -1), native_empty_mask.expand(batch, -1), empty_t
        )
        native_cfg = torch.cat([native_empty.expand(batch, -1, -1), native_hidden], dim=0).to(dtype=dtype)
        student_cfg = torch.cat([student_empty, student_cond], dim=0).to(dtype=dtype)
        noisy_cfg = torch.cat([noisy, noisy], dim=0).to(dtype=dtype)
        timestep_cfg = torch.cat([timesteps, timesteps], dim=0)
        with torch.no_grad():
            teacher = unet(noisy_cfg, timestep_cfg, encoder_hidden_states=native_cfg).sample.detach().float()
        student = unet(noisy_cfg, timestep_cfg, encoder_hidden_states=student_cfg).sample.float()
        teacher_uncond, teacher_cond = teacher.chunk(2); student_uncond, student_cond_pred = student.chunk(2)
        teacher_delta = teacher_cond - teacher_uncond; student_delta = student_cond_pred - student_uncond
        delta_mse = torch.nn.functional.mse_loss(student_delta, teacher_delta)
        tflat = teacher_delta.flatten(1); sflat = student_delta.flatten(1)
        direction = (1.0 - torch.nn.functional.cosine_similarity(sflat, tflat, dim=-1, eps=1e-8)).mean()
        trms = tflat.square().mean(dim=-1).sqrt().clamp_min(1e-8); srms = sflat.square().mean(dim=-1).sqrt().clamp_min(1e-8)
        magnitude = torch.square(torch.log(srms / trms)).mean()
        unconditional = torch.nn.functional.mse_loss(student_uncond, teacher_uncond)
        structure_scores = _token_set_score_matrix(torch, student_cond, native_hidden, native_hidden_mask)
        own_structure = structure_scores.diagonal().mean()
        structure_attraction = 1.0 - own_structure
        total = (
            float(args.structure_weight) * structure_attraction
            + float(args.cfg_delta_weight) * delta_mse
            + float(args.cfg_direction_weight) * direction
            + float(args.cfg_magnitude_weight) * magnitude
            + float(args.unconditional_weight) * unconditional
        )
        return total, {
            "total": float(total.detach().cpu()),
            "structure_own": float(own_structure.detach().cpu()),
            "cfg_delta": float(delta_mse.detach().cpu()),
            "direction": float(direction.detach().cpu()),
            "magnitude": float(magnitude.detach().cpu()),
            "unconditional": float(unconditional.detach().cpu()),
        }

    def validate(step: int) -> tuple[float, dict[str, float]]:
        oracle.eval(); rows=[]
        with torch.inference_mode():
            for batch_index, (_h, _m, latents_cpu, sample_ids) in enumerate(
                ca.iter_cache_batches(torch, validation_shards, args.batch_size, False, args.seed + 3001)
            ):
                if batch_index >= args.validation_batches: break
                texts = _captions_for_ids(sample_ids, validation_captions)
                latents = latents_cpu.to(device=device, dtype=dtype)
                _loss, metrics = oracle_batch(texts, latents)
                rows.append(metrics)
                del latents, _loss
        oracle.train()
        if device == "cuda": torch.cuda.empty_cache()
        keys=rows[0].keys(); means={k:sum(r[k] for r in rows)/len(rows) for k in keys}
        print(
            f"  Oracle validation step={step} total={means['total']:.6f} structure_own={means['structure_own']:.4f} "
            f"cfg_delta={means['cfg_delta']:.6f} direction={means['direction']:.6f} "
            f"magnitude={means['magnitude']:.6f} unconditional={means['unconditional']:.6f}", flush=True
        )
        return means["total"], means

    recent=[]; best=None; started=time.monotonic(); step=0; epoch=0
    while step < args.steps:
        epoch += 1
        for _h, _m, latents_cpu, sample_ids in ca.iter_cache_batches(
            torch, train_shards, args.batch_size, True, args.seed + epoch
        ):
            if step >= args.steps: break
            texts = _captions_for_ids(sample_ids, train_captions)
            latents = latents_cpu.to(device=device, dtype=dtype)
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = oracle_batch(texts, latents)
            if not bool(torch.isfinite(loss).item()): ca.fail(f"Oracle bottleneck loss non-finite at step {step+1}")
            loss.backward()
            if args.max_grad_norm > 0: torch.nn.utils.clip_grad_norm_(oracle.parameters(), args.max_grad_norm)
            optimizer.step(); step += 1
            recent.append(metrics["total"]); recent=recent[-100:]
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                elapsed=max(time.monotonic()-started,1e-9); rate=step/elapsed; eta=(args.steps-step)/rate if rate else 0
                print(
                    f"Cinter oracle bottleneck: step={step}/{args.steps} total={metrics['total']:.6f} "
                    f"structure_own={metrics['structure_own']:.4f} cfg_delta={metrics['cfg_delta']:.6f} "
                    f"direction={metrics['direction']:.6f} magnitude={metrics['magnitude']:.6f} "
                    f"unconditional={metrics['unconditional']:.6f} mean100={sum(recent)/len(recent):.6f} "
                    f"rate={rate:.3f} step/s elapsed={ca.format_duration(elapsed)} eta={ca.format_duration(eta)}", flush=True
                )
            if step % args.validate_every == 0 or step == args.steps:
                optimizer.zero_grad(set_to_none=True); del loss, latents
                if device == "cuda": torch.cuda.empty_cache()
                score, validation_metrics = validate(step)
                folder = _render_native_bottleneck_oracle(
                    torch, model_root, output_dir, oracle, unet, native_tokenizer, native_encoder,
                    device, dtype, step, score, include_controls=False,
                )
                print(f"    Oracle visual gate: inspect oracle_64 vs checkpoint_0000 native controls; {folder}", flush=True)
                if best is None or score < best:
                    best=score
                    torch.save({
                        "schema": ELLA_SCHEMA, "signature": signature,
                        "state_dict": {k:v.detach().cpu() for k,v in oracle.state_dict().items()},
                        "step": step, "validation_loss": score, "validation_metrics": validation_metrics,
                    }, output_dir / "oracle_best.pt")
                    print(f"    Oracle best checkpoint: step={step} total={score:.6f}", flush=True)

    weights=output_dir / "oracle_adapter.pt"
    torch.save({"schema":ELLA_SCHEMA,"signature":signature,"state_dict":{k:v.detach().cpu() for k,v in oracle.state_dict().items()}},weights)
    _atomic_json(output_dir / "oracle_metadata.json", {
        "schema": ELLA_NATIVE_BOTTLENECK_ORACLE_SCHEMA, "status":"trained", "signature":signature,
        "weights":weights.name, "weights_sha256":_sha(weights), "best_validation":best,
        "runtime_product":False, "diagnostic_only":True,
    })
    print("Cinter native-Mitsua 64-latent bottleneck oracle: PASS", flush=True)
    print(f"  weights: {weights}")
    print(f"  regressions: {output_dir / 'oracle_regressions'}")


def train_cached_ella(args: Any) -> None:
    try:
        import torch
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        ca.fail(f"ELLA training dependencies unavailable: {exc}")

    model_root = Path(args.root).resolve()
    cache_root = Path(args.cache_root).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    verify_cache_hashes = bool(getattr(args, "verify_cache_hashes", False))
    validation_mode = "full SHA-256 integrity audit" if verify_cache_hashes else "fast metadata/presence check"
    print(f"ELLA startup: validating frozen cache — {validation_mode}", flush=True)
    train_cache, train_shards = ca.cache_index(
        cache_root, "train", verify_hashes=verify_cache_hashes
    )
    validation_cache, validation_shards = ca.cache_index(
        cache_root, "validation", verify_hashes=verify_cache_hashes
    )
    print("ELLA startup: cache validation complete; building training signature", flush=True)
    signature = _signature(model_root, train_cache, validation_cache, args)
    semantic_geometry_weight = float(getattr(args, "semantic_geometry_weight", 0.0))
    timestep_zero_geometry_weight = float(getattr(args, "timestep_zero_geometry_weight", 0.0))
    semantic_geometry_min_ratio = float(getattr(args, "semantic_geometry_min_ratio", 0.8))
    pass23_enabled = semantic_geometry_weight > 0.0 or timestep_zero_geometry_weight > 0.0
    native_conditioning_weight = float(getattr(args, "native_conditioning_weight", 0.0))
    native_relation_weight = float(getattr(args, "native_relation_weight", 0.0))
    native_moment_weight = float(getattr(args, "native_moment_weight", 0.0))
    pass24_enabled = native_conditioning_weight > 0.0 or native_relation_weight > 0.0 or native_moment_weight > 0.0
    native_separation_weight = float(getattr(args, "native_separation_weight", 0.0))
    native_unconditional_weight = float(getattr(args, "native_unconditional_weight", 0.0))
    native_separation_min_ratio = float(getattr(args, "native_separation_min_ratio", 0.8))
    native_semantic_guard_min_fraction = float(getattr(args, "native_semantic_guard_min_fraction", 0.9))
    native_unconditional_min_cosine = float(getattr(args, "native_unconditional_min_cosine", 0.5))
    pass25_enabled = native_separation_weight > 0.0 or native_unconditional_weight > 0.0
    native_identity_weight = float(getattr(args, "native_identity_weight", 0.0))
    native_identity_temperature = float(getattr(args, "native_identity_temperature", 0.07))
    native_identity_equivalent_cosine = float(getattr(args, "native_identity_equivalent_cosine", 0.995))
    native_identity_min_accuracy = float(getattr(args, "native_identity_min_accuracy", 1.0))
    native_identity_min_margin = float(getattr(args, "native_identity_min_margin", 0.02))
    pass26_enabled = native_identity_weight > 0.0
    native_structure_weight = float(getattr(args, "native_structure_weight", 0.0))
    native_structure_temperature = float(getattr(args, "native_structure_temperature", 0.05))
    native_structure_equivalent_cosine = float(getattr(args, "native_structure_equivalent_cosine", 0.995))
    native_structure_min_accuracy = float(getattr(args, "native_structure_min_accuracy", 1.0))
    native_structure_min_margin = float(getattr(args, "native_structure_min_margin", 0.02))
    native_structure_min_own_score = float(getattr(args, "native_structure_min_own_score", 0.45))
    pass27_enabled = native_structure_weight > 0.0
    if pass27_enabled:
        pass26_enabled = True
    if pass26_enabled:
        pass25_enabled = True
    effective_diffusion_weight = float(getattr(args, "diffusion_weight", 0.02)) if (pass24_enabled or pass25_enabled) else 1.0
    if (pass24_enabled or pass25_enabled) and float(getattr(args, "lora_lr", 0.0)) <= 0.0:
        ca.fail("Pass 24/25 requires live Pleias/Mitsua bridge LoRAs (--lora-lr > 0)")
    if pass25_enabled and not (0.0 < native_separation_min_ratio <= 1.0):
        ca.fail("Pass 25 --native-separation-min-ratio must be in (0,1]")
    if pass25_enabled and not (0.0 <= native_semantic_guard_min_fraction <= 1.0):
        ca.fail("Pass 25 --native-semantic-guard-min-fraction must be in [0,1]")
    if pass25_enabled and not (-1.0 <= native_unconditional_min_cosine <= 1.0):
        ca.fail("Pass 25 --native-unconditional-min-cosine must be in [-1,1]")
    if pass26_enabled and native_identity_temperature <= 0.0:
        ca.fail("Pass 26 --native-identity-temperature must be positive")
    if pass26_enabled and not (-1.0 <= native_identity_equivalent_cosine <= 1.0):
        ca.fail("Pass 26 --native-identity-equivalent-cosine must be in [-1,1]")
    if pass26_enabled and not (0.0 <= native_identity_min_accuracy <= 1.0):
        ca.fail("Pass 26 --native-identity-min-accuracy must be in [0,1]")
    if pass27_enabled and native_structure_temperature <= 0.0:
        ca.fail("Pass 27 --native-structure-temperature must be positive")
    if pass27_enabled and not (-1.0 <= native_structure_equivalent_cosine <= 1.0):
        ca.fail("Pass 27 --native-structure-equivalent-cosine must be in [-1,1]")
    if pass27_enabled and not (0.0 <= native_structure_min_accuracy <= 1.0):
        ca.fail("Pass 27 --native-structure-min-accuracy must be in [0,1]")
    if pass27_enabled and not (-1.0 <= native_structure_min_own_score <= 1.0):
        ca.fail("Pass 27 --native-structure-min-own-score must be in [-1,1]")
    current, detail = _is_current(output_dir, signature)
    if current and not args.retrain:
        print(f"Cinter ELLA training: CURRENT — {detail}")
        return

    device = ca.select_device(torch, args.device)
    paths = ca.cinter_paths(model_root)
    dtype = ca.runtime_dtype(torch, device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    vision_lora_enabled = float(getattr(args, "lora_lr", 0.0)) > 0.0
    language_lora_enabled = vision_lora_enabled
    native_runtime: dict[str, Any] | None = None
    validation_native_runtime: dict[str, Any] | None = None
    if language_lora_enabled:
        regression_inputs = None
        print("ELLA startup: Pass 22 regression will encode prompts through live Pleias final representation + bridge LoRA", flush=True)
    else:
        print("ELLA startup: preparing fixed semantic regression prompt features", flush=True)
        regression_inputs = ca._prepare_regression_inputs(torch, paths, device, dtype)
        print("ELLA startup: semantic regression prompt features ready", flush=True)
    regression_runtime: dict[str, Any] = {"vae": None, "scheduler": None}

    print("ELLA startup: loading frozen Mitsua U-Net", flush=True)
    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    unet.requires_grad_(False)
    bridge_lora_parameters: list[Any] = []
    bridge_lora_stats: dict[str, int] = {}
    if vision_lora_enabled:
        print(
            "ELLA startup: injecting LaVi-Bridge Mitsua vision LoRA "
            f"rank={args.lora_rank} alpha={args.lora_alpha}",
            flush=True,
        )
        bridge_lora_parameters, bridge_lora_stats = _inject_lavibridge_vision_lora(
            torch, unet, int(args.lora_rank), float(args.lora_alpha)
        )
        _verify_only_bridge_lora_trainable(unet)
        # Gradient checkpointing is active only in train mode in Diffusers U-Net.
        # The frozen base weights remain requires_grad=False; train mode is solely
        # for the inserted LoRA path and memory-efficient recomputation.
        unet.train()
    else:
        unet.eval()
    if hasattr(unet, "enable_gradient_checkpointing"):
        unet.enable_gradient_checkpointing()
    unet.to(device)
    print("ELLA startup: frozen Mitsua U-Net loaded on training device", flush=True)
    print("ELLA startup: loading Mitsua diffusion scheduler", flush=True)
    scheduler = DDPMScheduler.from_pretrained(
        str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
    )
    cross_dim = int(getattr(unet.config, "cross_attention_dim", 0) or 0)
    if cross_dim != 1024:
        ca.fail(f"Pass 20 ELLA expected Mitsua cross_attention_dim=1024, found {cross_dim}")
    text_runtime: dict[str, Any] | None = None
    validation_text_runtime: dict[str, Any] | None = None
    pleias = None
    pleias_lora_parameters: list[Any] = []
    pleias_lora_stats: dict[str, int] = {}
    pleias_lora_count = 0
    if language_lora_enabled:
        train_captions = _load_caption_index(train_cache)
        validation_captions = _load_caption_index(validation_cache)
        print("ELLA startup: loading Pleias for LaVi-Bridge language-side LoRA", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
        pleias = AutoModelForCausalLM.from_pretrained(
            str(paths["pleias"]), local_files_only=True, torch_dtype=dtype
        )
        pleias.requires_grad_(False)
        pleias_lora_parameters, pleias_lora_stats = _inject_lavibridge_language_lora(
            torch, pleias, int(args.lora_rank), float(args.lora_alpha)
        )
        pleias.to(device)
        pleias.train()
        _verify_only_pleias_lora_trainable(pleias)
        pleias_lora_count = sum(p.numel() for p in pleias_lora_parameters)
        text_runtime = {"tokenizer": tokenizer, "llm": pleias, "captions": train_captions}
        validation_text_runtime = {"tokenizer": tokenizer, "llm": pleias, "captions": validation_captions}
        native_runtime = None
        validation_native_runtime = None
        if pass24_enabled or pass25_enabled:
            print("ELLA startup: loading exact Mitsua native-conditioning teacher for Pass 24/25", flush=True)
            native_tokenizer, native_encoder = ca.load_semantic_teacher(paths, device, dtype)
            native_runtime = {"tokenizer": native_tokenizer, "encoder": native_encoder, "captions": train_captions}
            validation_native_runtime = {
                "tokenizer": native_tokenizer, "encoder": native_encoder, "captions": validation_captions
            }
            print("ELLA startup: Mitsua native-conditioning teacher ready (construction-only)", flush=True)
        print(
            f"ELLA startup: Pleias bridge LoRA ready — rank={args.lora_rank} alpha={args.lora_alpha} "
            f"params={pleias_lora_count} attention_linear={pleias_lora_stats.get('linear_modules', 0)} "
            f"layers={pleias_lora_stats.get('transformer_layers', 0)}",
            flush=True,
        )

    print("ELLA startup: Mitsua scheduler ready; constructing ELLA TSC", flush=True)

    ella = _make_ella(torch, cross_dim).to(device=device, dtype=torch.float32)
    ella.train()
    training_model = _make_training_model(torch, ella, unet, dtype).to(device)
    print("ELLA startup: ELLA TSC constructed; configuring training devices", flush=True)

    gpu_count = torch.cuda.device_count() if device == "cuda" else 0
    if device == "cuda" and gpu_count > 1 and not args.single_gpu:
        training_model = torch.nn.DataParallel(training_model)
        print(f"Cinter ELLA training: using {gpu_count} CUDA GPUs via DataParallel")
    else:
        print(f"Cinter ELLA training: using {'1 CUDA GPU' if device == 'cuda' else device}")
    trainable_ella = training_model.module.ella if hasattr(training_model, "module") else training_model.ella
    frozen_unet = training_model.module.unet if hasattr(training_model, "module") else training_model.unet
    trainable_count = sum(p.numel() for p in trainable_ella.parameters() if p.requires_grad)
    if vision_lora_enabled:
        _verify_only_bridge_lora_trainable(frozen_unet)
        # Re-resolve master parameters after DataParallel wrapping.
        bridge_lora_parameters = [
            p for module in frozen_unet.modules() if getattr(module, "cinter_bridge_lora", False)
            for p in (module.down.weight, module.up.weight)
        ]
        bridge_lora_count = sum(p.numel() for p in bridge_lora_parameters)
        print(
            f"ELLA startup: creating AdamW optimizer for TSC={trainable_count} + "
            f"Pleias bridge LoRA={pleias_lora_count} + Mitsua bridge LoRA={bridge_lora_count} trainable parameters",
            flush=True,
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": list(trainable_ella.parameters()), "lr": args.lr},
                {"params": pleias_lora_parameters, "lr": args.lora_lr},
                {"params": bridge_lora_parameters, "lr": args.lora_lr},
            ],
            weight_decay=args.weight_decay,
        )
    else:
        if any(p.requires_grad for p in frozen_unet.parameters()):
            ca.fail("ELLA contract violated: Mitsua U-Net has trainable parameters")
        bridge_lora_count = 0
        print(f"ELLA startup: creating AdamW optimizer for {trainable_count} trainable TSC parameters", flush=True)
        optimizer = torch.optim.AdamW(
            trainable_ella.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )

    state_path = output_dir / "training_state.pt"
    print("ELLA startup: checking/restoring training state", flush=True)
    if args.retrain:
        for stale in (state_path, output_dir / "training_progress.json"):
            if stale.exists():
                stale.unlink()
    had_target_state = state_path.is_file()
    step, recent_losses, best_validation = _load_state(
        torch, state_path, signature, trainable_ella, frozen_unet, pleias, optimizer, device
    )
    adopted_from: Path | None = None
    adopted_pass22_step: int | None = None
    adopted_pass25_step: int | None = None
    adopted_pass26_step: int | None = None
    adopt_raw = str(getattr(args, "adopt_pass20_output", "") or "").strip()
    adopt_pass22_raw = str(getattr(args, "adopt_pass22_output", "") or "").strip()
    adopt_pass23_raw = str(getattr(args, "adopt_pass23_output", "") or "").strip()
    adopt_pass24_raw = str(getattr(args, "adopt_pass24_output", "") or "").strip()
    adopt_pass25_raw = str(getattr(args, "adopt_pass25_output", "") or "").strip()
    adopt_pass26_raw = str(getattr(args, "adopt_pass26_output", "") or "").strip()
    adoption_sources = [value for value in (adopt_raw, adopt_pass22_raw, adopt_pass23_raw, adopt_pass24_raw, adopt_pass25_raw, adopt_pass26_raw) if value]
    if len(adoption_sources) > 1:
        ca.fail("Use only one adoption source: --adopt-pass20-output, --adopt-pass22-output, --adopt-pass23-output, --adopt-pass24-output, or --adopt-pass25-output, or --adopt-pass26-output")
    if adopt_raw and not vision_lora_enabled:
        ca.fail("--adopt-pass20-output is valid only when bridge LoRAs are enabled (--lora-lr > 0)")
    if adopt_pass22_raw and not pass23_enabled:
        ca.fail("--adopt-pass22-output requires Pass 23 semantic geometry weights")
    if adopt_pass22_raw and not vision_lora_enabled:
        ca.fail("--adopt-pass22-output requires Pleias/Mitsua bridge LoRAs (--lora-lr > 0)")
    if adopt_pass23_raw and not pass24_enabled:
        ca.fail("--adopt-pass23-output requires a non-zero Pass 24 native-conditioning alignment weight")
    if adopt_pass23_raw and not vision_lora_enabled:
        ca.fail("--adopt-pass23-output requires Pleias/Mitsua bridge LoRAs (--lora-lr > 0)")
    if adopt_pass24_raw and not pass25_enabled:
        ca.fail("--adopt-pass24-output requires a non-zero Pass 25 native separation or unconditional weight")
    if adopt_pass24_raw and not vision_lora_enabled:
        ca.fail("--adopt-pass24-output requires Pleias/Mitsua bridge LoRAs (--lora-lr > 0)")
    if adopt_pass25_raw and not pass26_enabled:
        ca.fail("--adopt-pass25-output requires a non-zero Pass 26 native identity weight")
    if adopt_pass25_raw and not vision_lora_enabled:
        ca.fail("--adopt-pass25-output requires Pleias/Mitsua bridge LoRAs (--lora-lr > 0)")
    if adopt_pass26_raw and not pass27_enabled:
        ca.fail("--adopt-pass26-output requires a non-zero Pass 27 native structure weight")
    if adopt_pass26_raw and not vision_lora_enabled:
        ca.fail("--adopt-pass26-output requires Pleias/Mitsua bridge LoRAs (--lora-lr > 0)")
    if adopt_raw and step == 0:
        source_output = Path(adopt_raw).resolve()
        if source_output == output_dir:
            ca.fail("--adopt-pass20-output must be different from the Pass 21 --output directory")
        step, recent_losses, best_validation, adopted_from = _adopt_pass20_state(
            torch, source_output, signature, trainable_ella
        )
        # LoRA was zero-output initialized above.  Do not import the Pass 20 optimizer: it has no
        # LoRA parameter group.  Persist the adopted ELLA state immediately under the Pass 21
        # signature/new joint optimizer so Ctrl+C after this point is safely resumable.
        _save_state(
            torch, state_path, signature, trainable_ella, frozen_unet, pleias, optimizer,
            step, recent_losses, best_validation,
        )
        _atomic_json(
            output_dir / "training_progress.json",
            {
                "schema": signature["schema"],
                "status": "adopted_pass20",
                "step": step,
                "steps": args.steps,
                "adopted_pass20_training_state": str(adopted_from),
                "pleias_bridge_lora_initialization": "fresh_zero_output",
                "mitsua_bridge_lora_initialization": "fresh_zero_output",
                "optimizer_initialization": "fresh_joint_ella_plus_pleias_and_mitsua_bridge_lora",
            },
        )
    elif adopt_pass22_raw and step == 0:
        source_output = Path(adopt_pass22_raw).resolve()
        if source_output == output_dir:
            ca.fail("--adopt-pass22-output must be different from the Pass 23 --output directory")
        adopted_from, adopted_pass22_step = _adopt_pass22_state(
            torch, source_output, signature, trainable_ella, frozen_unet, pleias
        )
        recent_losses = []
        best_validation = None
        _save_state(
            torch, state_path, signature, trainable_ella, frozen_unet, pleias, optimizer,
            0, recent_losses, best_validation,
        )
        _atomic_json(
            output_dir / "training_progress.json",
            {
                "schema": signature["schema"],
                "status": "adopted_pass22",
                "step": 0,
                "steps": args.steps,
                "adopted_pass22_training_state": str(adopted_from),
                "adopted_pass22_source_step": adopted_pass22_step,
        "adopted_pass25_source_step": adopted_pass25_step,
        "native_prompt_identity_repair": pass26_enabled,
                "optimizer_initialization": "fresh_pass23_geometry_repair",
            },
        )
    elif adopt_pass23_raw and step == 0:
        source_output = Path(adopt_pass23_raw).resolve()
        if source_output == output_dir:
            ca.fail("--adopt-pass23-output must be different from the Pass 24 --output directory")
        adopted_from, adopted_pass22_step = _adopt_pass22_state(
            torch, source_output, signature, trainable_ella, frozen_unet, pleias
        )
        recent_losses = []
        best_validation = None
        _save_state(
            torch, state_path, signature, trainable_ella, frozen_unet, pleias, optimizer,
            0, recent_losses, best_validation,
        )
        _atomic_json(
            output_dir / "training_progress.json",
            {
                "schema": signature["schema"],
                "status": "adopted_pass23",
                "step": 0,
                "steps": args.steps,
                "adopted_pass23_training_state": str(adopted_from),
                "adopted_pass23_source_step": adopted_pass22_step,
                "optimizer_initialization": "fresh_pass24_native_alignment",
            },
        )
    elif adopt_pass24_raw and step == 0:
        source_output = Path(adopt_pass24_raw).resolve()
        if source_output == output_dir:
            ca.fail("--adopt-pass24-output must be different from the Pass 25 --output directory")
        adopted_from, adopted_pass22_step = _adopt_pass22_state(
            torch, source_output, signature, trainable_ella, frozen_unet, pleias
        )
        recent_losses = []
        best_validation = None
        _save_state(
            torch, state_path, signature, trainable_ella, frozen_unet, pleias, optimizer,
            0, recent_losses, best_validation,
        )
        _atomic_json(
            output_dir / "training_progress.json",
            {
                "schema": signature["schema"],
                "status": "adopted_pass24",
                "step": 0,
                "steps": args.steps,
                "adopted_pass24_training_state": str(adopted_from),
                "adopted_pass24_source_step": adopted_pass22_step,
                "optimizer_initialization": "fresh_pass25_native_separation_cfg_repair",
            },
        )
    elif adopt_pass25_raw and step == 0:
        source_output = Path(adopt_pass25_raw).resolve()
        if source_output == output_dir:
            ca.fail("--adopt-pass25-output must be different from the Pass 26 --output directory")
        adopted_from, adopted_pass25_step = _adopt_pass22_state(
            torch, source_output, signature, trainable_ella, frozen_unet, pleias
        )
        recent_losses = []
        best_validation = None
        _save_state(torch, state_path, signature, trainable_ella, frozen_unet, pleias, optimizer, 0, recent_losses, best_validation)
        _atomic_json(output_dir / "training_progress.json", {
            "schema": signature["schema"], "status": "adopted_pass25", "step": 0, "steps": args.steps,
            "adopted_pass25_training_state": str(adopted_from), "adopted_pass25_source_step": adopted_pass25_step,
            "optimizer_initialization": "fresh_pass26_native_prompt_identity_repair",
        })
    elif adopt_pass26_raw and step == 0:
        source_output = Path(adopt_pass26_raw).resolve()
        if source_output == output_dir:
            ca.fail("--adopt-pass26-output must be different from the Pass 27 --output directory")
        adopted_from, adopted_pass26_step = _adopt_pass22_state(
            torch, source_output, signature, trainable_ella, frozen_unet, pleias
        )
        recent_losses = []
        best_validation = None
        _save_state(torch, state_path, signature, trainable_ella, frozen_unet, pleias, optimizer, 0, recent_losses, best_validation)
        _atomic_json(output_dir / "training_progress.json", {
            "schema": signature["schema"], "status": "adopted_pass26", "step": 0, "steps": args.steps,
            "adopted_pass26_training_state": str(adopted_from), "adopted_pass26_source_step": adopted_pass26_step,
            "optimizer_initialization": "fresh_pass27_native_conditioning_structure_repair",
        })
    elif (adopt_raw or adopt_pass22_raw or adopt_pass23_raw or adopt_pass24_raw or adopt_pass25_raw or adopt_pass26_raw) and step > 0 and had_target_state:
        print(
            f"Cinter adoption: existing target state found at step {step}; resuming it instead of re-adopting source",
            flush=True,
        )
    print("ELLA startup: training state ready", flush=True)

    print(
        "Cinter Pass 27 native conditioning-structure + CFG repair"
        if pass27_enabled
        else "Cinter Pass 26 native prompt-identity + CFG baseline repair"
        if pass26_enabled
        else "Cinter Pass 25 native semantic-separation + CFG baseline repair"
        if pass25_enabled
        else (
            "Cinter Pass 24 direct Mitsua-native conditioning alignment"
            if pass24_enabled
            else (
            "Cinter Pass 23 semantic-geometry repair: adopted/fresh ELLA + LaVi-Bridge Pleias/Mitsua LoRA"
            if pass23_enabled
            else (
                "Cinter Pass 22 fresh ELLA + LaVi-Bridge Pleias/Mitsua LoRA"
                if vision_lora_enabled
                else "Cinter Pass 20 ELLA TSC: official architecture/training path"
                )
            )
        )
    )
    print(f"  trainable TSC parameters: {trainable_count}")
    print("  topology: Perceiver Resampler width=768 layers=6 heads=8 latents=64 + timestep AdaLN")
    print(
        "  Pleias: base FROZEN + attention LoRA TRAINABLE; FINAL normalized hidden state computed live"
        if language_lora_enabled else "  Pleias: FROZEN cached last-hidden-state features"
    )
    print(
        "  Mitsua U-Net: base FROZEN + bridge LoRA TRAINABLE"
        if vision_lora_enabled else "  Mitsua U-Net: FROZEN"
    )
    print("  Mitsua VAE: FROZEN cached latents")
    if pass27_enabled:
        print(
            "  objective: FULL native conditioning token-set structure contrastive alignment + CFG + secondary pooled objectives "
            f"(structure={native_structure_weight:g}, temperature={native_structure_temperature:g}, "
            f"structure_accuracy_guard={native_structure_min_accuracy:g}, structure_margin_guard={native_structure_min_margin:g}, "
            f"own_score_guard={native_structure_min_own_score:g}, empty_cos_guard={native_unconditional_min_cosine:g})"
        )
        print("  structure metric: bidirectional cosine token-set matching, 64 Cinter semantic latents vs masked native Mitsua tokens")
        print("  best-checkpoint gate: fixed six-prompt FULL conditioning-structure identity + own-score + empty-prompt cosine must PASS")
        print("  native teacher: exact Mitsua tokenizer/text encoder; CONSTRUCTION ONLY, never packaged")
    elif pass26_enabled:
        print(
            "  objective: native prompt-identity contrastive alignment + Pass 25 separation/CFG + Pass 24 alignment + secondary diffusion "
            f"(identity={native_identity_weight:g}, temperature={native_identity_temperature:g}, equivalent_cos={native_identity_equivalent_cosine:g}, "
            f"identity_accuracy_guard={native_identity_min_accuracy:g}, identity_margin_guard={native_identity_min_margin:g}, "
            f"empty_cos_guard={native_unconditional_min_cosine:g})"
        )
        print("  best-checkpoint gate: fixed six-prompt native identity accuracy/margin + empty-prompt cosine must PASS")
        print("  native teacher: exact Mitsua tokenizer/text encoder; CONSTRUCTION ONLY, never packaged")
    elif pass25_enabled:
        print(
            "  objective: native semantic-distance floor + native empty-prompt CFG alignment + Pass 24 alignment + secondary diffusion "
            f"(separation={native_separation_weight:g}, min_ratio={native_separation_min_ratio:g}, "
            f"empty={native_unconditional_weight:g}, guard_fraction={native_semantic_guard_min_fraction:g}, "
            f"empty_cos_guard={native_unconditional_min_cosine:g})"
        )
        print("  best-checkpoint gate: fixed six-prompt native separation + empty-prompt cosine must PASS")
        print("  native teacher: exact Mitsua tokenizer/text encoder; CONSTRUCTION ONLY, never packaged")
    elif pass24_enabled:
        print(
            "  objective: DIRECT Mitsua-native conditioning alignment + secondary diffusion MSE "
            f"(native_direction={native_conditioning_weight:g}, relation={native_relation_weight:g}, "
            f"moment={native_moment_weight:g}, diffusion={effective_diffusion_weight:g})"
        )
        print("  native teacher: exact Mitsua tokenizer/text encoder; CONSTRUCTION ONLY, never packaged")
    elif pass23_enabled:
        print(
            "  objective: diffusion noise-prediction MSE + TSC semantic-geometry preservation "
            f"(geometry={semantic_geometry_weight:g}, t0_guard={timestep_zero_geometry_weight:g}, "
            f"min_ratio={semantic_geometry_min_ratio:g})"
        )
    else:
        print("  objective: diffusion noise-prediction MSE ONLY")
    print(f"  optimizer: AdamW lr={args.lr} weight_decay={args.weight_decay}")
    print(f"  samples: train={train_cache['sample_count']} validation={validation_cache['sample_count']}")
    visual_minutes = max(0.0, float(getattr(args, "visual_checkpoint_minutes", 0.0)))
    if visual_minutes > 0:
        print(
            f"  steps={args.steps} batch={args.batch_size} resume_state_every={args.checkpoint_every} "
            f"visual_checkpoint_every={visual_minutes:g}m (wall clock)"
        )
    else:
        print(
            f"  steps={args.steps} batch={args.batch_size} resume_state_every={args.checkpoint_every} "
            f"visual_checkpoint_every={args.validate_every} steps"
        )
    print("  V4/native-CLIP distillation: NOT USED")
    if vision_lora_enabled:
        print(
            f"  Mitsua bridge LoRA: rank={args.lora_rank} alpha={args.lora_alpha} "
            f"lr={args.lora_lr} params={bridge_lora_count} policy={LAVIBRIDGE_TARGET_POLICY}"
        )
        print(
            "  LoRA targets: "
            f"resblock={bridge_lora_stats.get('resblock_modules', 0)} "
            f"self_attn={bridge_lora_stats.get('self_attention_modules', 0)} "
            f"cross_attn={bridge_lora_stats.get('cross_attention_modules', 0)} "
            f"linear={bridge_lora_stats.get('linear_modules', 0)} "
            f"conv2d={bridge_lora_stats.get('conv2d_modules', 0)}"
        )
        print(
            f"  Pleias bridge LoRA: rank={args.lora_rank} alpha={args.lora_alpha} "
            f"lr={args.lora_lr} params={pleias_lora_count} policy={LAVIBRIDGE_TEXT_TARGET_POLICY}"
        )
        print(
            "  Pleias LoRA targets: "
            f"attention_linear={pleias_lora_stats.get('linear_modules', 0)} "
            f"transformer_layers={pleias_lora_stats.get('transformer_layers', 0)}"
        )
    else:
        print("  Mitsua LoRA: NONE")
    print("  runtime conditioning: TSC recomputed at every denoising timestep")
    if adopted_from is not None:
        if adopted_pass26_step is not None:
            print(f"  initialization: adopted Pass 26 full bridge checkpoint source_step={adopted_pass26_step} from {adopted_from}; Pass 27 step starts at {step}")
            print("  Pass 27 optimizer: fresh AdamW; TSC + Pleias LoRA + Mitsua LoRA weights preserved")
        elif adopted_pass25_step is not None:
            print(
                f"  initialization: adopted Pass 25 full bridge checkpoint source_step={adopted_pass25_step} "
                f"from {adopted_from}; Pass 26 step starts at {step}"
            )
            print("  Pass 26 optimizer: fresh AdamW; TSC + Pleias LoRA + Mitsua LoRA weights preserved")
        elif adopted_pass22_step is not None:
            source_label = "Pass 24" if pass25_enabled else ("Pass 23" if pass24_enabled else "Pass 22")
            target_label = "Pass 25" if pass25_enabled else ("Pass 24" if pass24_enabled else "Pass 23")
            print(
                f"  initialization: adopted {source_label} full bridge checkpoint source_step={adopted_pass22_step} "
                f"from {adopted_from}; {target_label} step starts at {step}"
            )
            print(f"  {target_label} optimizer: fresh AdamW; TSC + Pleias LoRA + Mitsua LoRA weights preserved")
        else:
            print(f"  initialization: adopted Pass 20 ELLA/TSC at step={step} from {adopted_from}")
            print("  Pass 21 additions: fresh zero-output Pleias + Mitsua bridge LoRAs + fresh joint AdamW optimizer")
    print(f"Cinter ELLA training: {'RESUME step ' + str(step) if step else 'START'}")
    print(
        f"ELLA startup: initialization complete — entering optimizer loop at step {step + 1}/{args.steps}",
        flush=True,
    )

    # Repair a step-based checkpoint whose training state exists but visual gate did not finish.
    # Time-based visual checkpoints are persisted only after their regression suite completes,
    # so there is no inferred wall-clock checkpoint to repair on process restart.
    if (
        visual_minutes <= 0
        and step > 0
        and step % args.validate_every == 0
        and _checkpoint_complete(output_dir, step) is None
    ):
        validation_metrics = _validation_metrics(
            torch, training_model, scheduler, validation_shards, device, dtype,
            args.batch_size, args.validation_batches, args.seed + 100000 + step,
            validation_text_runtime, semantic_geometry_weight, timestep_zero_geometry_weight,
            semantic_geometry_min_ratio, validation_native_runtime, effective_diffusion_weight,
            native_conditioning_weight, native_relation_weight, native_moment_weight,
            native_separation_weight, native_unconditional_weight, native_separation_min_ratio,
            native_identity_weight, native_identity_temperature, native_identity_equivalent_cosine,
            native_structure_weight, native_structure_temperature, native_structure_equivalent_cosine,
        )
        validation = validation_metrics["diffusion_mse"]
        print(
            f"  ELLA resume validation step={step} diffusion_mse={validation:.6f} "
            f"geometry={validation_metrics['semantic_geometry']:.6f} "
            f"t0_geometry={validation_metrics['timestep_zero_geometry']:.6f} "
            f"native_dir={validation_metrics['native_direction']:.6f} "
            f"native_rel={validation_metrics['native_relation']:.6f} "
            f"native_moment={validation_metrics['native_moment']:.6f} "
            f"selection={validation_metrics['selection_score']:.6f}",
            flush=True,
        )
        _render_regression(
            torch, model_root, output_dir, trainable_ella, frozen_unet, pleias,
            regression_inputs, regression_runtime, validation_text_runtime, device, dtype, step,
            validation, signature,
        )

    started = time.monotonic()
    start_step = step
    epoch = 0
    last_validation: float | None = best_validation
    last_regression_folder: str | None = None
    visual_interval_seconds = visual_minutes * 60.0
    last_visual_checkpoint_at = time.monotonic()

    def run_visual_checkpoint(current_step: int) -> None:
        nonlocal last_validation, last_regression_folder, best_validation, last_visual_checkpoint_at
        validation_metrics = _validation_metrics(
            torch, training_model, scheduler, validation_shards, device, dtype,
            args.batch_size, args.validation_batches, args.seed + 100000 + current_step,
            validation_text_runtime, semantic_geometry_weight, timestep_zero_geometry_weight,
            semantic_geometry_min_ratio, validation_native_runtime, effective_diffusion_weight,
            native_conditioning_weight, native_relation_weight, native_moment_weight,
            native_separation_weight, native_unconditional_weight, native_separation_min_ratio,
            native_identity_weight, native_identity_temperature, native_identity_equivalent_cosine,
            native_structure_weight, native_structure_temperature, native_structure_equivalent_cosine,
        )
        validation = validation_metrics["diffusion_mse"]
        selection_score = validation_metrics["selection_score"]
        last_validation = validation
        semantic_guard: dict[str, float | bool] = {
            "native_semantic_guard_pass": True,
            "native_separation_fraction_min": 1.0,
            "native_separation_mean_ratio": 1.0,
            "native_unconditional_cosine_min": 1.0,
            "native_identity_accuracy_min": 1.0,
            "native_identity_margin_min": 1.0,
            "native_structure_accuracy_min": 1.0, "native_structure_margin_min": 1.0, "native_structure_own_score_min": 1.0,
        }
        if pass25_enabled:
            semantic_guard = _canonical_native_semantic_guard(
                torch, trainable_ella, pleias, regression_inputs, validation_text_runtime,
                validation_native_runtime, device, dtype, native_separation_min_ratio,
                native_semantic_guard_min_fraction, native_unconditional_min_cosine,
                pass26_enabled, native_identity_min_accuracy, native_identity_min_margin, native_identity_equivalent_cosine,
                pass27_enabled, native_structure_min_accuracy, native_structure_min_margin, native_structure_min_own_score, native_structure_equivalent_cosine,
            )
        print(
            f"  ELLA validation step={current_step} diffusion_mse={validation:.6f} "
            f"geometry={validation_metrics['semantic_geometry']:.6f} "
            f"t0_geometry={validation_metrics['timestep_zero_geometry']:.6f} "
            f"native_dir={validation_metrics['native_direction']:.6f} "
            f"native_rel={validation_metrics['native_relation']:.6f} "
            f"native_moment={validation_metrics['native_moment']:.6f} "
            f"native_sep={validation_metrics['native_separation']:.6f} "
            f"native_empty={validation_metrics['native_unconditional']:.6f} "
            f"empty_cos={validation_metrics['native_unconditional_cosine']:.6f} "
            f"identity={validation_metrics['native_identity']:.6f} "
            f"identity_acc={validation_metrics['native_identity_accuracy']:.3f} "
            f"identity_margin={validation_metrics['native_identity_margin']:.4f} "
            f"structure={validation_metrics['native_structure']:.6f} structure_acc={validation_metrics['native_structure_accuracy']:.3f} structure_margin={validation_metrics['native_structure_margin']:.4f} structure_own={validation_metrics['native_structure_own_score']:.4f} "
            f"selection={selection_score:.6f} "
            f"best_selection={'unset' if best_validation is None else f'{best_validation:.6f}'}",
            flush=True,
        )
        if pass25_enabled:
            if pass27_enabled:
                print(
                    f"    Pass 27 structure guard: {'PASS' if semantic_guard['native_semantic_guard_pass'] else 'FAIL'} "
                    f"structure_acc_min={float(semantic_guard['native_structure_accuracy_min']):.3f} "
                    f"structure_margin_min={float(semantic_guard['native_structure_margin_min']):.4f} "
                    f"structure_own_min={float(semantic_guard['native_structure_own_score_min']):.4f} "
                    f"empty_cos_min={float(semantic_guard['native_unconditional_cosine_min']):.3f}", flush=True)
            elif pass26_enabled:
                print(
                    f"    Pass 26 semantic guard: {'PASS' if semantic_guard['native_semantic_guard_pass'] else 'FAIL'} "
                    f"identity_acc_min={float(semantic_guard['native_identity_accuracy_min']):.3f} "
                    f"identity_margin_min={float(semantic_guard['native_identity_margin_min']):.4f} "
                    f"pair_mean_ratio={float(semantic_guard['native_separation_mean_ratio']):.3f} "
                    f"empty_cos_min={float(semantic_guard['native_unconditional_cosine_min']):.3f}", flush=True,
                )
            else:
                print(
                    f"    Pass 25 semantic guard: {'PASS' if semantic_guard['native_semantic_guard_pass'] else 'FAIL'} "
                    f"pair_fraction_min={float(semantic_guard['native_separation_fraction_min']):.3f} "
                    f"pair_mean_ratio={float(semantic_guard['native_separation_mean_ratio']):.3f} "
                    f"empty_cos_min={float(semantic_guard['native_unconditional_cosine_min']):.3f}", flush=True,
                )
        # Save resume state before visual rendering so an interrupted render never loses training work.
        _save_state(
            torch, state_path, signature, trainable_ella, frozen_unet, pleias, optimizer,
            current_step, recent_losses, best_validation,
        )
        regression_folder = _render_regression(
            torch, model_root, output_dir, trainable_ella, frozen_unet, pleias,
            regression_inputs, regression_runtime, validation_text_runtime, device, dtype, current_step,
            validation, signature,
        )
        last_regression_folder = str(regression_folder)
        checkpoint_acceptable = bool(semantic_guard["native_semantic_guard_pass"])
        if checkpoint_acceptable and (best_validation is None or selection_score < best_validation):
            best_validation = selection_score
            torch.save(
                {
                    "schema": ELLA_SCHEMA,
                    "state_dict": {k: v.detach().cpu() for k, v in trainable_ella.state_dict().items()},
                    "mitsua_bridge_lora_state": _bridge_lora_state(frozen_unet),
                    "pleias_bridge_lora_state": _pleias_lora_state(pleias) if pleias is not None else {},
                    "config": dict(signature["architecture"]),
                    "step": current_step,
                    "validation_loss": validation,
                    "validation_semantic_geometry": validation_metrics["semantic_geometry"],
                    "validation_timestep_zero_geometry": validation_metrics["timestep_zero_geometry"],
                    "validation_native_direction": validation_metrics["native_direction"],
                    "validation_native_relation": validation_metrics["native_relation"],
                    "validation_native_moment": validation_metrics["native_moment"],
                    "validation_native_separation": validation_metrics["native_separation"],
                    "validation_native_unconditional": validation_metrics["native_unconditional"],
                    "validation_native_unconditional_cosine": validation_metrics["native_unconditional_cosine"],
                    "validation_native_identity": validation_metrics["native_identity"],
                    "validation_native_identity_accuracy": validation_metrics["native_identity_accuracy"],
                    "validation_native_identity_margin": validation_metrics["native_identity_margin"],
                    "validation_native_structure": validation_metrics["native_structure"], "validation_native_structure_accuracy": validation_metrics["native_structure_accuracy"], "validation_native_structure_margin": validation_metrics["native_structure_margin"], "validation_native_structure_own_score": validation_metrics["native_structure_own_score"],
                    "native_semantic_guard": dict(semantic_guard),
                    "selection_score": selection_score,
                    "selection_metric": (
                        "held_out_native_prompt_identity_cfg_alignment_with_canonical_identity_guard"
                        if pass26_enabled
                        else "held_out_native_separation_cfg_alignment_with_canonical_semantic_guard"
                        if pass25_enabled
                        else "held_out_mitsua_native_alignment_plus_secondary_diffusion"
                        if pass24_enabled
                        else "held_out_diffusion_mse_plus_semantic_geometry"
                        if pass23_enabled
                        else "held_out_diffusion_noise_prediction_mse"
                    ),
                    "mitsua_unet_base_frozen": True,
                    "mitsua_unet_frozen": not vision_lora_enabled,
                    "mitsua_bridge_lora": vision_lora_enabled,
                    "pleias_base_frozen": True,
                    "pleias_bridge_lora": language_lora_enabled,
                    "timestep_aware": True,
                },
                output_dir / "adapter_best.pt",
            )
            print(
                f"    ELLA best checkpoint: step={current_step} diffusion_mse={validation:.6f} "
                f"selection={selection_score:.6f}", flush=True
            )
        elif pass25_enabled and not checkpoint_acceptable:
            print(
                f"    checkpoint REJECTED by {'Pass 27' if pass27_enabled else ('Pass 26' if pass26_enabled else 'Pass 25')} semantic guard at step={current_step}; "
                "diffusion/selection improvement cannot override collapsed native geometry or CFG baseline",
                flush=True,
            )
        _save_state(
            torch, state_path, signature, trainable_ella, frozen_unet, pleias, optimizer,
            current_step, recent_losses, best_validation,
        )
        last_visual_checkpoint_at = time.monotonic()

    while step < args.steps:
        epoch += 1
        for hidden_cpu, _mask_cpu, latents_cpu, sample_ids in ca.iter_cache_batches(
            torch, train_shards, args.batch_size, True, args.seed + epoch
        ):
            if step >= args.steps:
                break
            empty_hidden = None
            empty_mask = None
            if language_lora_enabled:
                texts = _captions_for_ids(sample_ids, text_runtime["captions"])
                live_texts = texts + ([""] if pass25_enabled else [])
                live_hidden, live_mask = _encode_pleias_live(
                    torch, text_runtime["tokenizer"], pleias, live_texts, device, torch.float32, grad=True
                )
                hidden = live_hidden[:len(texts)]
                hidden_mask = live_mask[:len(texts)]
                if pass25_enabled:
                    empty_hidden = live_hidden[-1:]
                    empty_mask = live_mask[-1:]
            else:
                hidden = hidden_cpu.to(device=device, dtype=torch.float32)
                hidden_mask = _mask_cpu.to(device=device)
            latents = latents_cpu.to(device=device, dtype=dtype)
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, scheduler.config.num_train_timesteps, (latents.shape[0],),
                device=device, dtype=torch.long,
            )
            noisy = scheduler.add_noise(latents, noise, timesteps)
            optimizer.zero_grad(set_to_none=True)
            predicted = training_model(noisy, timesteps, hidden)
            target = _prediction_target(torch, scheduler, latents, noise, timesteps)
            diffusion_loss = torch.nn.functional.mse_loss(predicted.float(), target.float())
            geometry_loss = diffusion_loss * 0.0
            zero_geometry_loss = diffusion_loss * 0.0
            native_direction_loss = diffusion_loss * 0.0
            native_relation_loss = diffusion_loss * 0.0
            native_moment_loss = diffusion_loss * 0.0
            native_separation_loss = diffusion_loss * 0.0
            native_unconditional_loss = diffusion_loss * 0.0
            native_identity_loss = diffusion_loss * 0.0
            native_structure_loss = diffusion_loss * 0.0
            geometry_diag = {"999": 0.0, "500": 0.0, "0": 0.0}
            native_diag = {"native_direction": 0.0, "native_relation": 0.0, "native_moment": 0.0, "native_mean_cosine": 0.0}
            native_separation_diag = {"native_separation_loss": 0.0, "native_separation_fraction": 1.0, "native_separation_mean_ratio": 1.0}
            native_unconditional_diag = {"native_unconditional_loss": 0.0, "native_unconditional_cosine": 0.0, "native_unconditional_moment": 0.0}
            native_identity_diag = {"native_identity_loss": 0.0, "native_identity_accuracy": 0.0, "native_identity_margin": 0.0, "native_identity_own_cosine": 0.0}
            native_structure_diag = {"native_structure_loss": 0.0, "native_structure_accuracy": 0.0, "native_structure_margin": 0.0, "native_structure_own_score": 0.0}
            if pass23_enabled:
                geometry_loss, zero_geometry_loss, geometry_diag = _semantic_geometry_loss(
                    torch, trainable_ella, hidden, hidden_mask, device, semantic_geometry_min_ratio
                )
            if pass24_enabled or pass25_enabled:
                if native_runtime is None:
                    ca.fail("Pass 24/25 native-conditioning runtime was not initialized")
                native_texts = texts + ([""] if pass25_enabled else [])
                native_all_hidden, native_all_mask = ca.semantic_teacher_conditioning_and_mask(
                    torch, native_runtime["tokenizer"], native_runtime["encoder"], native_texts, device
                )
                native_hidden = native_all_hidden[:len(texts)]
                native_mask = native_all_mask[:len(texts)]
                native_direction_loss, native_relation_loss, native_moment_loss, native_diag = (
                    _native_conditioning_alignment_loss(
                        torch, trainable_ella, hidden, timesteps, native_hidden, native_mask,
                        hidden_mask if pass25_enabled else None,
                    )
                )
                if pass25_enabled:
                    native_separation_loss, native_separation_diag = _native_separation_loss(
                        torch, trainable_ella, hidden, timesteps, native_hidden, native_mask,
                        native_separation_min_ratio, hidden_mask,
                    )
                    if pass26_enabled:
                        native_identity_loss, native_identity_diag = _native_identity_loss(
                            torch, trainable_ella, hidden, hidden_mask, timesteps, native_hidden, native_mask,
                            native_identity_temperature, native_identity_equivalent_cosine,
                        )
                    if pass27_enabled:
                        native_structure_loss, native_structure_diag = _native_structure_loss(
                            torch, trainable_ella, hidden, hidden_mask, timesteps, native_hidden, native_mask,
                            native_structure_temperature, native_structure_equivalent_cosine)
                    if empty_hidden is None or empty_mask is None:
                        ca.fail("Pass 25 empty-prompt alignment requires live Pleias empty conditioning")
                    native_unconditional_loss, native_unconditional_diag = _native_unconditional_alignment_loss(
                        torch, trainable_ella, empty_hidden, empty_mask, timesteps,
                        native_all_hidden[-1:], native_all_mask[-1:]
                    )
            loss = (
                effective_diffusion_weight * diffusion_loss
                + semantic_geometry_weight * geometry_loss
                + timestep_zero_geometry_weight * zero_geometry_loss
                + native_conditioning_weight * native_direction_loss
                + native_relation_weight * native_relation_loss
                + native_moment_weight * native_moment_loss
                + native_separation_weight * native_separation_loss
                + native_unconditional_weight * native_unconditional_loss
                + native_identity_weight * native_identity_loss
                + native_structure_weight * native_structure_loss
            )
            if not bool(torch.isfinite(loss).item()):
                ca.fail(
                    f"ELLA combined loss became non-finite at step {step + 1}: "
                    f"diffusion={diffusion_loss} geometry={geometry_loss} t0={zero_geometry_loss} "
                    f"native_dir={native_direction_loss} native_rel={native_relation_loss} native_moment={native_moment_loss} "
                    f"native_separation={native_separation_loss} native_unconditional={native_unconditional_loss} native_identity={native_identity_loss}"
                )
            loss.backward()
            if args.max_grad_norm > 0:
                grad_parameters = list(trainable_ella.parameters())
                if language_lora_enabled:
                    grad_parameters.extend(pleias_lora_parameters)
                if vision_lora_enabled:
                    grad_parameters.extend(bridge_lora_parameters)
                torch.nn.utils.clip_grad_norm_(grad_parameters, args.max_grad_norm)
            optimizer.step()
            step += 1
            loss_value = float(loss.detach().cpu())
            diffusion_value = float(diffusion_loss.detach().cpu())
            geometry_value = float(geometry_loss.detach().cpu())
            zero_geometry_value = float(zero_geometry_loss.detach().cpu())
            native_direction_value = float(native_direction_loss.detach().cpu())
            native_relation_value = float(native_relation_loss.detach().cpu())
            native_moment_value = float(native_moment_loss.detach().cpu())
            native_separation_value = float(native_separation_loss.detach().cpu())
            native_unconditional_value = float(native_unconditional_loss.detach().cpu())
            native_identity_value = float(native_identity_loss.detach().cpu())
            native_structure_value = float(native_structure_loss.detach().cpu())
            recent_losses.append(loss_value)
            recent_losses = recent_losses[-1000:]

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                elapsed = max(time.monotonic() - started, 1e-9)
                done = step - start_step
                rate = done / elapsed if done else 0.0
                eta = (args.steps - step) / rate if rate > 0 else float("inf")
                mean100 = sum(recent_losses[-100:]) / min(100, len(recent_losses))
                if pass27_enabled:
                    print(
                        f"Cinter Pass 27 train: step={step}/{args.steps} diffusion_mse={diffusion_value:.6f} "
                        f"structure={native_structure_value:.6f} structure_acc={native_structure_diag['native_structure_accuracy']:.3f} "
                        f"structure_margin={native_structure_diag['native_structure_margin']:.4f} structure_own={native_structure_diag['native_structure_own_score']:.4f} "
                        f"identity_acc={native_identity_diag['native_identity_accuracy']:.3f} empty_cos={native_unconditional_diag['native_unconditional_cosine']:.6f} "
                        f"total={loss_value:.6f} mean100_total={mean100:.6f} rate={rate:.3f} step/s elapsed={ca.format_duration(elapsed)} eta={ca.format_duration(eta)}", flush=True)
                elif pass26_enabled:
                    print(
                        f"Cinter Pass 26 train: step={step}/{args.steps} diffusion_mse={diffusion_value:.6f} "
                        f"native_dir={native_direction_value:.6f} identity={native_identity_value:.6f} "
                        f"identity_acc={native_identity_diag['native_identity_accuracy']:.3f} identity_margin={native_identity_diag['native_identity_margin']:.4f} "
                        f"separation={native_separation_value:.6f} empty={native_unconditional_value:.6f} "
                        f"empty_cos={native_unconditional_diag['native_unconditional_cosine']:.6f} "
                        f"total={loss_value:.6f} mean100_total={mean100:.6f} "
                        f"rate={rate:.3f} step/s elapsed={ca.format_duration(elapsed)} eta={ca.format_duration(eta)}", flush=True,
                    )
                elif pass25_enabled:
                    print(
                        f"Cinter Pass 25 train: step={step}/{args.steps} diffusion_mse={diffusion_value:.6f} "
                        f"native_dir={native_direction_value:.6f} native_rel={native_relation_value:.6f} "
                        f"separation={native_separation_value:.6f} sep_fraction={native_separation_diag['native_separation_fraction']:.3f} "
                        f"empty={native_unconditional_value:.6f} empty_cos={native_unconditional_diag['native_unconditional_cosine']:.6f} "
                        f"total={loss_value:.6f} mean100_total={mean100:.6f} "
                        f"rate={rate:.3f} step/s elapsed={ca.format_duration(elapsed)} eta={ca.format_duration(eta)}",
                        flush=True,
                    )
                elif pass24_enabled:
                    print(
                        f"Cinter Pass 24 train: step={step}/{args.steps} diffusion_mse={diffusion_value:.6f} "
                        f"native_dir={native_direction_value:.6f} native_cos={native_diag['native_mean_cosine']:.6f} "
                        f"native_rel={native_relation_value:.6f} native_moment={native_moment_value:.6f} "
                        f"total={loss_value:.6f} mean100_total={mean100:.6f} "
                        f"rate={rate:.3f} step/s elapsed={ca.format_duration(elapsed)} eta={ca.format_duration(eta)}",
                        flush=True,
                    )
                elif pass23_enabled:
                    print(
                        f"Cinter ELLA train: step={step}/{args.steps} diffusion_mse={diffusion_value:.6f} "
                        f"geometry={geometry_value:.6f} "
                        f"g999={geometry_diag['999']:.6f} g500={geometry_diag['500']:.6f} "
                        f"t0_geometry={zero_geometry_value:.6f} total={loss_value:.6f} mean100_total={mean100:.6f} "
                        f"rate={rate:.3f} step/s elapsed={ca.format_duration(elapsed)} eta={ca.format_duration(eta)}",
                        flush=True,
                    )
                else:
                    print(
                        f"Cinter ELLA train: step={step}/{args.steps} diffusion_mse={diffusion_value:.6f} "
                        f"mean100={mean100:.6f} rate={rate:.3f} step/s "
                        f"elapsed={ca.format_duration(elapsed)} eta={ca.format_duration(eta)}",
                        flush=True,
                    )

            visual_due = (
                step == args.steps
                or (visual_minutes > 0 and (time.monotonic() - last_visual_checkpoint_at) >= visual_interval_seconds)
                or (visual_minutes <= 0 and step % args.validate_every == 0)
            )
            if visual_due:
                run_visual_checkpoint(step)

            if step % args.checkpoint_every == 0 or step == args.steps:
                _save_state(
                    torch, state_path, signature, trainable_ella, frozen_unet, pleias, optimizer,
                    step, recent_losses, best_validation,
                )
                _atomic_json(
                    output_dir / "training_progress.json",
                    {
                        "schema": signature["schema"],
                        "status": "training" if step < args.steps else "trained",
                        "step": step,
                        "steps": args.steps,
                        "last_loss": loss_value,
                        "last_diffusion_mse": diffusion_value,
                        "last_semantic_geometry": geometry_value,
                        "last_timestep_zero_geometry": zero_geometry_value,
                        "last_native_direction": native_direction_value,
                        "last_native_relation": native_relation_value,
                        "last_native_moment": native_moment_value,
                        "last_native_mean_cosine": native_diag["native_mean_cosine"],
                        "last_native_separation": native_separation_value,
                        "last_native_separation_fraction": native_separation_diag["native_separation_fraction"],
                        "last_native_unconditional": native_unconditional_value,
                        "last_native_unconditional_cosine": native_unconditional_diag["native_unconditional_cosine"],
                        "last_native_identity": native_identity_value,
                        "last_native_identity_accuracy": native_identity_diag["native_identity_accuracy"],
                        "last_native_identity_margin": native_identity_diag["native_identity_margin"],
                        "last_native_structure": native_structure_value, "last_native_structure_accuracy": native_structure_diag["native_structure_accuracy"], "last_native_structure_margin": native_structure_diag["native_structure_margin"], "last_native_structure_own_score": native_structure_diag["native_structure_own_score"],
                        "mean_last_100_loss": sum(recent_losses[-100:]) / min(100, len(recent_losses)),
                        "last_validation_diffusion_mse": last_validation,
                        "best_validation_selection_score": best_validation,
                        "last_regression_folder": last_regression_folder,
                        "objective": (
                            "Native semantic-separation + CFG baseline repair"
                            if pass25_enabled else (
                                "Direct Mitsua-native conditioning alignment + secondary diffusion MSE"
                                if pass24_enabled else (
                                "ELLA diffusion MSE + TSC semantic geometry preservation"
                                    if pass23_enabled else "ELLA diffusion noise-prediction MSE"
                                )
                            )
                        ),
                    },
                )

            del hidden, hidden_mask, latents, noise, timesteps, noisy, predicted, target
            del diffusion_loss, geometry_loss, zero_geometry_loss
            del native_direction_loss, native_relation_loss, native_moment_loss
            del native_separation_loss, native_unconditional_loss, native_identity_loss, native_structure_loss, loss

    weights_path = output_dir / "adapter.pt"
    torch.save(
        {
            "schema": ELLA_SCHEMA,
            "state_dict": {k: v.detach().cpu() for k, v in trainable_ella.state_dict().items()},
            "config": dict(signature["architecture"]),
            "step": step,
            "validation_loss": last_validation,
            "selection_metric": (
                "held_out_native_separation_cfg_alignment_with_canonical_semantic_guard"
                if pass25_enabled else (
                    "held_out_mitsua_native_alignment_plus_secondary_diffusion"
                    if pass24_enabled else (
                        "held_out_diffusion_mse_plus_semantic_geometry"
                        if pass23_enabled else "held_out_diffusion_noise_prediction_mse"
                    )
                )
            ),
            "mitsua_unet_base_frozen": True,
            "mitsua_unet_frozen": not vision_lora_enabled,
            "mitsua_bridge_lora": vision_lora_enabled,
            "pleias_base_frozen": True,
            "pleias_bridge_lora": language_lora_enabled,
            "timestep_aware": True,
        },
        weights_path,
    )
    lora_path = output_dir / "mitsua_bridge_lora.pt"
    if vision_lora_enabled:
        torch.save(
            {
                "schema": BRIDGE_LORA_SCHEMA,
                "role": "language_vision_bridge",
                "target_policy": LAVIBRIDGE_TARGET_POLICY,
                "rank": int(args.lora_rank),
                "alpha": float(args.lora_alpha),
                "state_dict": _bridge_lora_state(frozen_unet),
                "step": step,
            },
            lora_path,
        )
    text_lora_path = output_dir / "pleias_bridge_lora.pt"
    if language_lora_enabled:
        torch.save(
            {
                "schema": PLEIAS_BRIDGE_LORA_SCHEMA,
                "role": "language_vision_bridge",
                "target_policy": LAVIBRIDGE_TEXT_TARGET_POLICY,
                "conditioning_layer": int(ca.PLEIAS_CONDITIONING_LAYER),
                "rank": int(args.lora_rank),
                "alpha": float(args.lora_alpha),
                "state_dict": _pleias_lora_state(pleias),
                "step": step,
            },
            text_lora_path,
        )
    metadata = {
        "schema": ELLA_SCHEMA,
        "status": "trained",
        "signature": signature,
        "weights": weights_path.name,
        "weights_sha256": _sha(weights_path),
        "best_validation_selection_score": best_validation,
        "trainable_parameters": trainable_count + pleias_lora_count + bridge_lora_count,
        "ella_trainable_parameters": trainable_count,
        "pleias_bridge_lora_trainable_parameters": pleias_lora_count,
        "mitsua_bridge_lora_trainable_parameters": bridge_lora_count,
        "runtime": (
            "Pleias base + bridge LoRA -> FINAL normalized hidden state -> ELLA TSC(timestep) -> Mitsua base + bridge LoRA"
            if vision_lora_enabled
            else "Pleias frozen layer-3 hidden state -> ELLA TSC(timestep) -> frozen Mitsua U-Net"
        ),
        "teacher_runtime_dependency": False,
        "mitsua_unet_base_frozen": True,
        "mitsua_unet_frozen": not vision_lora_enabled,
        "mitsua_bridge_lora": lora_path.name if vision_lora_enabled else None,
        "mitsua_bridge_lora_sha256": _sha(lora_path) if vision_lora_enabled else None,
        "mitsua_bridge_lora_role": "language_vision_bridge" if vision_lora_enabled else None,
        "pleias_base_frozen": True,
        "pleias_bridge_lora": text_lora_path.name if language_lora_enabled else None,
        "pleias_bridge_lora_sha256": _sha(text_lora_path) if language_lora_enabled else None,
        "pleias_bridge_lora_role": "language_vision_bridge" if language_lora_enabled else None,
        "timestep_aware": True,
        "semantic_geometry_preservation": pass23_enabled,
        "mitsua_native_conditioning_alignment": pass24_enabled or pass25_enabled,
        "native_semantic_separation_repair": pass25_enabled,
        "native_separation_weight": native_separation_weight,
        "native_separation_min_ratio": native_separation_min_ratio,
        "native_unconditional_weight": native_unconditional_weight,
        "native_semantic_guard_min_fraction": native_semantic_guard_min_fraction,
        "native_unconditional_min_cosine": native_unconditional_min_cosine,
        "native_identity_weight": native_identity_weight,
        "native_identity_temperature": native_identity_temperature,
        "native_identity_equivalent_cosine": native_identity_equivalent_cosine,
        "native_identity_min_accuracy": native_identity_min_accuracy,
        "native_identity_min_margin": native_identity_min_margin,
        "native_conditioning_weight": native_conditioning_weight,
        "native_relation_weight": native_relation_weight,
        "native_moment_weight": native_moment_weight,
        "diffusion_weight": effective_diffusion_weight,
        "native_teacher_runtime_dependency": False,
        "semantic_geometry_weight": semantic_geometry_weight,
        "timestep_zero_geometry_weight": timestep_zero_geometry_weight,
        "semantic_geometry_min_ratio": semantic_geometry_min_ratio,
        "adopted_pass22_source_step": adopted_pass22_step,
        "adopted_pass25_source_step": adopted_pass25_step,
        "native_prompt_identity_repair": pass26_enabled,
        "source": (
            "TencentQQGYLab/ELLA + ShihaoZhaoZSH/LaVi-Bridge joint language/vision LoRA principle"
            if vision_lora_enabled else "TencentQQGYLab/ELLA (Apache-2.0)"
        ),
    }
    _atomic_json(output_dir / "adapter_metadata.json", metadata)
    print(
        "Cinter Pass 27 native conditioning-structure + CFG repair training: PASS"
        if pass27_enabled
        else "Cinter Pass 26 native prompt-identity + CFG repair training: PASS"
        if pass26_enabled
        else "Cinter Pass 25 native semantic-separation + CFG repair training: PASS"
        if pass25_enabled
        else (
            "Cinter Pass 24 direct Mitsua-native alignment training: PASS"
            if pass24_enabled
            else (
                "Cinter Pass 23 semantic-geometry repair training: PASS"
                if pass23_enabled
                else (
                    "Cinter Pass 22 ELLA + Pleias/Mitsua bridge LoRA training: PASS"
                    if vision_lora_enabled else "Cinter Pass 20 ELLA training: PASS"
                )
            )
        )
    )
    print(f"  weights: {weights_path}")
    if vision_lora_enabled:
        print(f"  Pleias bridge LoRA: {text_lora_path}")
        print(f"  Mitsua bridge LoRA: {lora_path}")
    if best_validation is not None:
        print(
            f"  best held-out {'combined selection score' if (pass23_enabled or pass24_enabled or pass25_enabled) else 'diffusion MSE'}: "
            f"{best_validation:.6f}"
        )
    print(f"  regression checkpoints: {output_dir / 'regression_checkpoints'}")


# ---------------------------------------------------------------------------
# Pass 31: literal LaVi-Bridge-style token-preserving adapters (NO ELLA)
# ---------------------------------------------------------------------------

def _make_lavibridge_token_adapter(torch: Any, input_dim: int, hidden_dim: int = 2048, output_dim: int = 1024) -> Any:
    """Two-feed-forward-layer token adapter with no latent queries/resampling.

    Every input token produces exactly one output token.  This is intentionally
    the opposite of ELLA's learned latent-query bottleneck and is the architecture
    falsification requested after Pass 30.
    """
    nn = torch.nn

    class TokenAdapter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(input_dim, dtype=torch.float32)
            self.fc1 = nn.Linear(input_dim, hidden_dim, dtype=torch.float32)
            self.fc2 = nn.Linear(hidden_dim, output_dim, dtype=torch.float32)
            self.activation = nn.GELU()

        def forward(self, x: Any) -> Any:
            x = self.norm(x.float())
            return self.fc2(self.activation(self.fc1(x)))

    return TokenAdapter()


def _masked_token_reconstruction_loss(torch: Any, predicted: Any, target: Any, mask: Any) -> tuple[Any, Any, Any]:
    if predicted.shape != target.shape:
        ca.fail(f"LaVi-Bridge token reconstruction shape mismatch predicted={tuple(predicted.shape)} target={tuple(target.shape)}")
    weights = mask.to(device=predicted.device, dtype=predicted.dtype).unsqueeze(-1)
    denom = (weights.sum() * predicted.shape[-1]).clamp_min(1.0)
    mse = ((predicted.float() - target.float()).square() * weights).sum() / denom
    pred_n = torch.nn.functional.normalize(predicted.float(), dim=-1, eps=1e-8)
    targ_n = torch.nn.functional.normalize(target.float(), dim=-1, eps=1e-8)
    cosine = 1.0 - ((pred_n * targ_n).sum(dim=-1) * mask.to(pred_n.dtype)).sum() / mask.sum().clamp_min(1)
    total = mse + cosine
    return total, mse, cosine


def _render_lavibridge_oracle(
    torch: Any,
    model_root: Path,
    output_dir: Path,
    adapter: Any,
    native_tokenizer: Any,
    native_encoder: Any,
    device: str,
    dtype: Any,
    step: int,
    validation_loss: float | None,
) -> Path:
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel

    paths = ca.cinter_paths(model_root)
    stamp, timestamp_iso = ca._checkpoint_timestamp()
    folder = output_dir / "oracle_regressions" / f"checkpoint_{step:04d}_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    native_dir = folder / "native_64"
    adapter_dir = folder / "adapter_64"
    native_dir.mkdir(); adapter_dir.mkdir()

    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    unet.requires_grad_(False); unet.eval().to(device)
    vae = AutoencoderKL.from_pretrained(
        str(paths["mitsua"]), subfolder="vae", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    vae.requires_grad_(False); vae.eval().to(device)
    ddim = DDIMScheduler.from_pretrained(str(paths["mitsua"]), subfolder="scheduler", local_files_only=True)

    prompts = [prompt for _pid, prompt, _seed in ca.PASS15_REGRESSION_PROMPTS] + [""]
    native_all, native_mask = ca.semantic_teacher_conditioning_and_mask(
        torch, native_tokenizer, native_encoder, prompts, device
    )
    native64 = native_all[:, :64].to(device=device, dtype=dtype)
    mask64 = native_mask[:, :64].to(device=device)
    was_training = adapter.training
    adapter.eval()
    with torch.inference_mode():
        adapted64 = adapter(native64.float()).to(dtype=dtype)
    empty_index = len(ca.PASS15_REGRESSION_PROMPTS)
    results: dict[str, list[dict[str, Any]]] = {"native_64": [], "adapter_64": []}
    try:
        for mode, states, out_dir in (("native_64", native64, native_dir), ("adapter_64", adapted64, adapter_dir)):
            for i, (prompt_id, prompt, seed) in enumerate(ca.PASS15_REGRESSION_PROMPTS):
                cond = states[i:i+1]
                uncond = states[empty_index:empty_index+1]
                encoder_states = torch.cat([uncond, cond], dim=0)
                latent_side = ca.PASS15_REGRESSION_SIZE // 8
                latents = ca._seeded_regression_noise(
                    torch, (1, unet.config.in_channels, latent_side, latent_side), seed, device, dtype
                )
                ddim.set_timesteps(ca.PASS15_REGRESSION_STEPS, device=device)
                latents = latents * ddim.init_noise_sigma
                with torch.inference_mode():
                    for timestep in ddim.timesteps:
                        latent_input = torch.cat([latents, latents], dim=0)
                        latent_input = ddim.scale_model_input(latent_input, timestep)
                        noise = unet(latent_input, timestep, encoder_hidden_states=encoder_states).sample
                        noise_uncond, noise_cond = noise.chunk(2)
                        guided = noise_uncond + ca.PASS15_REGRESSION_GUIDANCE * (noise_cond - noise_uncond)
                        latents = ddim.step(guided, timestep, latents).prev_sample
                image = ca._decode_regression_image(torch, vae, latents)
                image_path = out_dir / f"{prompt_id}.png"
                image.save(image_path, format="PNG")
                row = {
                    "schema": "cinterforge.cinter-lavibridge-token-oracle-regression.v1",
                    "mode": mode, "checkpoint_step": step, "timestamp": timestamp_iso,
                    "prompt_id": prompt_id, "prompt": prompt, "seed": seed,
                    "steps": ca.PASS15_REGRESSION_STEPS, "guidance": ca.PASS15_REGRESSION_GUIDANCE,
                    "width": ca.PASS15_REGRESSION_SIZE, "height": ca.PASS15_REGRESSION_SIZE,
                    "conditioning": "exact native first 64 tokens" if mode == "native_64" else "native first 64 tokens through two-layer token-preserving FFN",
                    "unet": "untouched Mitsua base U-Net; no vision LoRA",
                    "image": image_path.name, "image_sha256": _sha(image_path),
                }
                _atomic_json(image_path.with_suffix('.png.json'), row)
                results[mode].append(row)
                print(f"    LaVi-Bridge oracle {mode} {prompt_id}: {image_path}", flush=True)
    finally:
        if was_training: adapter.train()
        del unet, vae, native_all, native64, adapted64, native_mask, mask64
        if device == "cuda": torch.cuda.empty_cache()

    _atomic_json(folder / "comparison.json", {
        "schema": "cinterforge.cinter-lavibridge-token-oracle-suite.v1",
        "checkpoint_step": step,
        "validation_loss": validation_loss,
        "architecture": "token-preserving two-layer FFN; no ELLA; no latent queries; 64 native tokens in -> 64 tokens out",
        "results": results,
    })
    print(f"  LaVi-Bridge token oracle regression: {folder}", flush=True)
    return folder


def train_lavibridge_token_oracle(args: Any) -> None:
    """Pass 31A: prove a simple token-preserving FFN can reproduce working native 64-token conditioning."""
    try:
        import torch
    except Exception as exc:
        ca.fail(f"LaVi-Bridge token oracle requires PyTorch: {exc}")

    model_root = Path(args.root).resolve(); cache_root = Path(args.cache_root).resolve(); output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = ca.select_device(torch, args.device); dtype = ca.runtime_dtype(torch, device)
    random.seed(args.seed); torch.manual_seed(args.seed)
    if device == "cuda": torch.cuda.manual_seed_all(args.seed)

    train_cache, _train_shards = ca.cache_index(cache_root, "train", verify_hashes=bool(args.verify_cache_hashes))
    validation_cache, _validation_shards = ca.cache_index(cache_root, "validation", verify_hashes=bool(args.verify_cache_hashes))
    train_captions = list(_load_caption_index(train_cache).values())
    validation_captions = list(_load_caption_index(validation_cache).values())
    paths = ca.cinter_paths(model_root)
    native_tokenizer, native_encoder = ca.load_semantic_teacher(paths, device, dtype)
    native_encoder.requires_grad_(False); native_encoder.eval()
    adapter = _make_lavibridge_token_adapter(torch, 1024, int(args.hidden_dim), 1024).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    print("Cinter Pass 31A LaVi-Bridge token oracle: START", flush=True)
    print("  ELLA: DISABLED", flush=True)
    print("  architecture: native first-64 tokens -> two-layer token-preserving FFN -> native first-64 target", flush=True)
    _render_lavibridge_oracle(torch, model_root, output_dir, adapter, native_tokenizer, native_encoder, device, dtype, 0, None)

    def make_batch(captions: list[str], batch_size: int) -> tuple[Any, Any]:
        texts = random.sample(captions, min(batch_size, len(captions)))
        with torch.no_grad():
            hidden, mask = ca.semantic_teacher_conditioning_and_mask(torch, native_tokenizer, native_encoder, texts, device)
        return hidden[:, :64].float(), mask[:, :64].to(device=device)

    def validate(step: int) -> float:
        adapter.eval(); vals=[]; mses=[]; coses=[]
        with torch.inference_mode():
            for offset in range(0, min(len(validation_captions), args.validation_batches * args.batch_size), args.batch_size):
                texts = validation_captions[offset:offset+args.batch_size]
                target, mask = ca.semantic_teacher_conditioning_and_mask(torch, native_tokenizer, native_encoder, texts, device)
                target = target[:, :64].float(); mask = mask[:, :64].to(device=device)
                pred = adapter(target)
                total, mse, cosine = _masked_token_reconstruction_loss(torch, pred, target, mask)
                vals.append(float(total.cpu())); mses.append(float(mse.cpu())); coses.append(float(cosine.cpu()))
        adapter.train()
        score=sum(vals)/len(vals)
        print(f"  LaVi-Bridge oracle validation step={step} total={score:.6f} mse={sum(mses)/len(mses):.6f} cosine={sum(coses)/len(coses):.6f}", flush=True)
        return score

    best=None; recent=[]; started=time.monotonic()
    for step in range(1, args.steps+1):
        target, mask = make_batch(train_captions, args.batch_size)
        optimizer.zero_grad(set_to_none=True)
        pred = adapter(target)
        total, mse, cosine = _masked_token_reconstruction_loss(torch, pred, target, mask)
        total.backward()
        if args.max_grad_norm > 0: torch.nn.utils.clip_grad_norm_(adapter.parameters(), args.max_grad_norm)
        optimizer.step()
        value=float(total.detach().cpu()); recent.append(value); recent=recent[-100:]
        if step == 1 or step % args.log_every == 0:
            print(f"Cinter LaVi-Bridge oracle: step={step}/{args.steps} total={value:.6f} mse={float(mse.detach().cpu()):.6f} cosine={float(cosine.detach().cpu()):.6f} mean100={sum(recent)/len(recent):.6f}", flush=True)
        if step % args.validate_every == 0 or step == args.steps:
            score=validate(step)
            state_path=output_dir/f"oracle_adapter_step_{step:04d}.pt"
            torch.save({"schema":LAVIBRIDGE_TOKEN_ORACLE_SCHEMA,"step":step,"adapter_state":{k:v.detach().cpu() for k,v in adapter.state_dict().items()},"hidden_dim":int(args.hidden_dim),"validation_loss":score}, state_path)
            _render_lavibridge_oracle(torch, model_root, output_dir, adapter, native_tokenizer, native_encoder, device, dtype, step, score)
            if best is None or score < best:
                best=score; torch.save({"schema":LAVIBRIDGE_TOKEN_ORACLE_SCHEMA,"step":step,"adapter_state":{k:v.detach().cpu() for k,v in adapter.state_dict().items()},"hidden_dim":int(args.hidden_dim),"validation_loss":score}, output_dir/"oracle_adapter_best.pt")
    print("Cinter Pass 31A LaVi-Bridge token oracle: PASS", flush=True)
    print(f"  best validation={best:.6f}" if best is not None else "  no validation", flush=True)


def _render_lavibridge_direct_regression(
    torch: Any, model_root: Path, output_dir: Path, adapter: Any, pleias: Any, tokenizer: Any,
    device: str, dtype: Any, step: int, validation_loss: float,
) -> Path:
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    paths=ca.cinter_paths(model_root); stamp,timestamp_iso=ca._checkpoint_timestamp()
    folder=output_dir/"regression_checkpoints"/f"checkpoint_{step:04d}_{stamp}"; folder.mkdir(parents=True,exist_ok=False)
    checkpoint=folder/"adapter_checkpoint.pt"
    torch.save({"schema":LAVIBRIDGE_DIRECT_TRAINING_SCHEMA,"step":step,"adapter_state":{k:v.detach().cpu() for k,v in adapter.state_dict().items()},"pleias_bridge_lora_state":_pleias_lora_state(pleias),"validation_loss":validation_loss},checkpoint)
    unet=UNet2DConditionModel.from_pretrained(str(paths["mitsua"]),subfolder="unet",local_files_only=True,torch_dtype=dtype,use_safetensors=False)
    unet.requires_grad_(False); unet.eval().to(device)
    vae=AutoencoderKL.from_pretrained(str(paths["mitsua"]),subfolder="vae",local_files_only=True,torch_dtype=dtype,use_safetensors=False)
    vae.requires_grad_(False); vae.eval().to(device)
    ddim=DDIMScheduler.from_pretrained(str(paths["mitsua"]),subfolder="scheduler",local_files_only=True)
    prompts=[prompt for _pid,prompt,_seed in ca.PASS15_REGRESSION_PROMPTS]+[""]
    was_p=pleias.training; was_a=adapter.training; pleias.eval(); adapter.eval()
    with torch.inference_mode():
        hidden,mask=_encode_pleias_live(torch,tokenizer,pleias,prompts,device,torch.float32,grad=False)
        states=adapter(hidden).to(dtype=dtype)
    empty_index=len(ca.PASS15_REGRESSION_PROMPTS); rows=[]
    try:
        for i,(pid,prompt,seed) in enumerate(ca.PASS15_REGRESSION_PROMPTS):
            encoder_states=torch.cat([states[empty_index:empty_index+1],states[i:i+1]],dim=0)
            side=ca.PASS15_REGRESSION_SIZE//8
            latents=ca._seeded_regression_noise(torch,(1,unet.config.in_channels,side,side),seed,device,dtype)
            ddim.set_timesteps(ca.PASS15_REGRESSION_STEPS,device=device); latents=latents*ddim.init_noise_sigma
            with torch.inference_mode():
                for timestep in ddim.timesteps:
                    li=torch.cat([latents,latents],dim=0); li=ddim.scale_model_input(li,timestep)
                    noise=unet(li,timestep,encoder_hidden_states=encoder_states).sample
                    nu,nc=noise.chunk(2); guided=nu+ca.PASS15_REGRESSION_GUIDANCE*(nc-nu)
                    latents=ddim.step(guided,timestep,latents).prev_sample
            image=ca._decode_regression_image(torch,vae,latents); ip=folder/f"{pid}.png"; image.save(ip,format="PNG")
            row={"schema":"cinterforge.cinter-lavibridge-direct-regression.v1","checkpoint_step":step,"prompt_id":pid,"prompt":prompt,"seed":seed,"steps":ca.PASS15_REGRESSION_STEPS,"guidance":ca.PASS15_REGRESSION_GUIDANCE,"width":ca.PASS15_REGRESSION_SIZE,"height":ca.PASS15_REGRESSION_SIZE,"conditioning":"Pleias final hidden -> token-preserving two-layer FFN; NO ELLA","unet":"untouched Mitsua base U-Net; no vision LoRA","image":ip.name,"image_sha256":_sha(ip)}
            _atomic_json(ip.with_suffix('.png.json'),row); rows.append(row); print(f"    LaVi-Bridge direct regression {pid}: {ip}",flush=True)
    finally:
        if was_p: pleias.train()
        if was_a: adapter.train()
        del unet,vae,states,hidden,mask
        if device=="cuda": torch.cuda.empty_cache()
    _atomic_json(folder/"regression.json",{"schema":"cinterforge.cinter-lavibridge-direct-regression-suite.v1","checkpoint_step":step,"validation_loss":validation_loss,"generation":{"steps":ca.PASS15_REGRESSION_STEPS,"guidance":ca.PASS15_REGRESSION_GUIDANCE,"size":ca.PASS15_REGRESSION_SIZE},"results":rows})
    print(f"  LaVi-Bridge direct visual checkpoint: {folder}",flush=True); return folder


def train_lavibridge_direct(args: Any) -> None:
    """Pass 31B: literal token-preserving Pleias -> FFN -> untouched Mitsua bridge, no ELLA and no vision LoRA."""
    try:
        import torch
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        ca.fail(f"LaVi-Bridge direct dependencies unavailable: {exc}")
    model_root=Path(args.root).resolve(); cache_root=Path(args.cache_root).resolve(); output_dir=Path(args.output).resolve(); output_dir.mkdir(parents=True,exist_ok=True)
    device=ca.select_device(torch,args.device); dtype=ca.runtime_dtype(torch,device)
    random.seed(args.seed); torch.manual_seed(args.seed)
    if device=="cuda": torch.cuda.manual_seed_all(args.seed)
    train_cache,train_shards=ca.cache_index(cache_root,"train",verify_hashes=bool(args.verify_cache_hashes)); validation_cache,validation_shards=ca.cache_index(cache_root,"validation",verify_hashes=bool(args.verify_cache_hashes))
    train_captions=_load_caption_index(train_cache); validation_captions=_load_caption_index(validation_cache)
    paths=ca.cinter_paths(model_root); contract,_cfg=ca.load_contract_and_config(model_root)
    print("Cinter Pass 31B literal LaVi-Bridge direct training: START",flush=True)
    print("  ELLA: DISABLED — no latent queries, no Perceiver resampling",flush=True)
    print("  Mitsua vision LoRA: DISABLED — untouched base U-Net is the compatibility gate",flush=True)
    tokenizer=AutoTokenizer.from_pretrained(str(paths["pleias"]),local_files_only=True)
    pleias=AutoModelForCausalLM.from_pretrained(str(paths["pleias"]),local_files_only=True,torch_dtype=dtype); pleias.requires_grad_(False)
    lora_params,_stats=_inject_lavibridge_language_lora(torch,pleias,int(args.lora_rank),float(args.lora_alpha)); pleias.to(device); pleias.train()
    adapter=_make_lavibridge_token_adapter(torch,2048,int(args.hidden_dim),1024).to(device=device,dtype=torch.float32); adapter.train()
    unet=UNet2DConditionModel.from_pretrained(str(paths["mitsua"]),subfolder="unet",local_files_only=True,torch_dtype=dtype,use_safetensors=False); unet.requires_grad_(False); unet.eval().to(device)
    scheduler=DDPMScheduler.from_pretrained(str(paths["mitsua"]),subfolder="scheduler",local_files_only=True)
    native_tokenizer,native_encoder=ca.load_semantic_teacher(paths,device,dtype); native_encoder.requires_grad_(False); native_encoder.eval()
    optimizer=torch.optim.AdamW([{"params":adapter.parameters(),"lr":float(args.lr)},{"params":lora_params,"lr":float(args.lora_lr)}],weight_decay=float(args.weight_decay))

    def batch_loss(texts:list[str],latents:Any,grad:bool)->tuple[Any,Any,Any,Any,Any]:
        live=texts+[""]
        ph,pm=_encode_pleias_live(torch,tokenizer,pleias,live,device,torch.float32,grad=grad)
        student=adapter(ph).to(dtype=dtype)
        with torch.no_grad(): native,_nm=ca.semantic_teacher_conditioning_and_mask(torch,native_tokenizer,native_encoder,live,device)
        b=len(texts); noise=torch.randn_like(latents); ts=torch.randint(0,scheduler.config.num_train_timesteps,(b,),device=device,dtype=torch.long); noisy=scheduler.add_noise(latents,noise,ts)
        noisy2=torch.cat([noisy,noisy],dim=0); ts2=torch.cat([ts,ts],dim=0)
        native_cfg=torch.cat([native[-1:].expand(b,-1,-1),native[:-1]],dim=0).to(dtype=dtype)
        student_cfg=torch.cat([student[-1:].expand(b,-1,-1),student[:-1]],dim=0).to(dtype=dtype)
        with torch.no_grad(): teacher=unet(noisy2,ts2,encoder_hidden_states=native_cfg).sample.detach().float()
        pred=unet(noisy2,ts2,encoder_hidden_states=student_cfg).sample.float(); tu,tc=teacher.chunk(2); su,sc=pred.chunk(2)
        td=tc-tu; sd=sc-su; delta=torch.nn.functional.mse_loss(sd,td)
        tf=td.flatten(1); sf=sd.flatten(1); direction=(1-torch.nn.functional.cosine_similarity(sf,tf,dim=-1,eps=1e-8)).mean(); tr=tf.square().mean(dim=-1).sqrt().clamp_min(1e-8); sr=sf.square().mean(dim=-1).sqrt().clamp_min(1e-8); magnitude=torch.square(torch.log(sr/tr)).mean(); uncond=torch.nn.functional.mse_loss(su,tu)
        total=float(args.cfg_delta_weight)*delta+float(args.cfg_direction_weight)*direction+float(args.cfg_magnitude_weight)*magnitude+float(args.unconditional_weight)*uncond
        return total,delta,direction,magnitude,uncond

    def validate(step:int)->float:
        pleias.eval(); adapter.eval(); vals=[]; ds=[]; dirs=[]
        with torch.inference_mode():
            for bi,(_h,_m,lat_cpu,ids) in enumerate(ca.iter_cache_batches(torch,validation_shards,args.batch_size,False,args.seed+9001)):
                if bi>=args.validation_batches: break
                lat=lat_cpu.to(device=device,dtype=dtype); texts=_captions_for_ids(ids,validation_captions); total,d,di,ma,un=batch_loss(texts,lat,False); vals.append(float(total.cpu())); ds.append(float(d.cpu())); dirs.append(float(di.cpu())); del lat,total,d,di,ma,un
        pleias.train(); adapter.train();
        if device=="cuda": torch.cuda.empty_cache()
        score=sum(vals)/len(vals); print(f"  LaVi-Bridge direct validation step={step} total={score:.6f} cfg_delta={sum(ds)/len(ds):.6f} direction={sum(dirs)/len(dirs):.6f}",flush=True); return score

    best=None; recent=[]; started=time.monotonic(); step=0; epoch=0
    while step<args.steps:
        epoch+=1
        for _h,_m,lat_cpu,ids in ca.iter_cache_batches(torch,train_shards,args.batch_size,True,args.seed+epoch):
            if step>=args.steps: break
            texts=_captions_for_ids(ids,train_captions); lat=lat_cpu.to(device=device,dtype=dtype); optimizer.zero_grad(set_to_none=True); total,d,di,ma,un=batch_loss(texts,lat,True)
            if not torch.isfinite(total): ca.fail(f"LaVi-Bridge direct loss non-finite at step {step+1}")
            total.backward();
            if args.max_grad_norm>0: torch.nn.utils.clip_grad_norm_(list(adapter.parameters())+list(lora_params),args.max_grad_norm)
            optimizer.step(); step+=1; value=float(total.detach().cpu()); recent.append(value); recent=recent[-100:]
            if step==1 or step%args.log_every==0:
                elapsed=max(time.monotonic()-started,1e-9); rate=step/elapsed; eta=(args.steps-step)/rate if rate else 0
                print(f"Cinter LaVi-Bridge direct: step={step}/{args.steps} total={value:.6f} cfg_delta={float(d.detach().cpu()):.6f} direction={float(di.detach().cpu()):.6f} magnitude={float(ma.detach().cpu()):.6f} unconditional={float(un.detach().cpu()):.6f} mean100={sum(recent)/len(recent):.6f} rate={rate:.3f} step/s eta={ca.format_duration(eta)}",flush=True)
            del lat,total,d,di,ma,un
            if step%args.validate_every==0 or step==args.steps:
                optimizer.zero_grad(set_to_none=True)
                if device=="cuda": torch.cuda.empty_cache()
                score=validate(step); folder=_render_lavibridge_direct_regression(torch,model_root,output_dir,adapter,pleias,tokenizer,device,dtype,step,score)
                if best is None or score<best:
                    best=score
                    torch.save({"schema":LAVIBRIDGE_DIRECT_TRAINING_SCHEMA,"step":step,"adapter_state":{k:v.detach().cpu() for k,v in adapter.state_dict().items()},"pleias_bridge_lora_state":_pleias_lora_state(pleias),"validation_loss":score,"architecture":"token-preserving two-layer FFN; no ELLA; no vision LoRA"},output_dir/"adapter_best.pt")
                    print(f"    LaVi-Bridge direct best checkpoint: step={step} total={score:.6f}",flush=True)
    torch.save({"schema":LAVIBRIDGE_DIRECT_TRAINING_SCHEMA,"step":step,"adapter_state":{k:v.detach().cpu() for k,v in adapter.state_dict().items()},"pleias_bridge_lora_state":_pleias_lora_state(pleias),"architecture":"token-preserving two-layer FFN; no ELLA; no vision LoRA","pleias_revision":contract["sources"]["pleias"]["revision"],"mitsua_revision":contract["sources"]["mitsua"]["revision"]},output_dir/"adapter.pt")
    print("Cinter Pass 31B literal LaVi-Bridge direct training: PASS",flush=True)
    print(f"  weights: {output_dir/'adapter.pt'}",flush=True)


# ---------------------------------------------------------------------------
# Pass 32: LaVi-Bridge tokenization-independent position aligner (NO ELLA)
# ---------------------------------------------------------------------------

def _make_lavibridge_position_aligner(
    torch: Any,
    *,
    source_dim: int = 2048,
    target_dim: int = 1024,
    target_tokens: int = 64,
    num_heads: int = 8,
    ffn_dim: int = 2048,
) -> Any:
    """Map an arbitrary Pleias tokenization onto fixed Mitsua/CLIP token positions.

    This is intentionally not an ELLA latent resampler.  The 64 output slots are
    fixed *target positions*: slot j is supervised directly against native Mitsua
    CLIP slot j.  Source-token count/segmentation is free to differ.  Content is
    transferred by cross-attention from those fixed target-position queries over
    the complete masked Pleias sequence.
    """
    nn = torch.nn
    if target_dim % num_heads:
        ca.fail(f"Pass 32 target_dim={target_dim} must be divisible by num_heads={num_heads}")

    def sinusoidal_positions(length: int, dim: int) -> Any:
        position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        table = torch.zeros(length, dim, dtype=torch.float32)
        table[:, 0::2] = torch.sin(position * div_term)
        table[:, 1::2] = torch.cos(position * div_term)
        return table.unsqueeze(0)

    class PositionAligner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.source_norm = nn.LayerNorm(source_dim, dtype=torch.float32)
            self.register_buffer("target_position_base", sinusoidal_positions(target_tokens, target_dim), persistent=True)
            # A zero-initialized per-position correction can adapt the positional
            # basis, but each parameter is permanently associated with one native
            # Mitsua target position rather than being a free semantic latent.
            self.target_position_delta = nn.Parameter(torch.zeros(1, target_tokens, target_dim, dtype=torch.float32))
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=target_dim,
                num_heads=num_heads,
                kdim=source_dim,
                vdim=source_dim,
                dropout=0.0,
                batch_first=True,
                dtype=torch.float32,
            )
            self.attn_norm = nn.LayerNorm(target_dim, dtype=torch.float32)
            self.ffn_norm = nn.LayerNorm(target_dim, dtype=torch.float32)
            self.ffn = nn.Sequential(
                nn.Linear(target_dim, ffn_dim, dtype=torch.float32),
                nn.GELU(),
                nn.Linear(ffn_dim, target_dim, dtype=torch.float32),
            )
            self.output_norm = nn.LayerNorm(target_dim, dtype=torch.float32)

        def forward(self, source: Any, source_mask: Any) -> Any:
            if source.ndim != 3 or source.shape[-1] != source_dim:
                ca.fail(f"Pass 32 Pleias source contract failed: got {tuple(source.shape)}, expected [B,S,{source_dim}]")
            if source_mask.ndim != 2 or source_mask.shape[:2] != source.shape[:2]:
                ca.fail(f"Pass 32 Pleias mask contract failed: source={tuple(source.shape)} mask={tuple(source_mask.shape)}")
            source = self.source_norm(source.float())
            queries = (self.target_position_base + self.target_position_delta).expand(source.shape[0], -1, -1)
            # MultiheadAttention expects True for positions that must be ignored.
            key_padding_mask = ~source_mask.to(device=source.device, dtype=torch.bool)
            attended, _weights = self.cross_attention(
                queries,
                source,
                source,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            x = self.attn_norm(queries + attended)
            x = x + self.ffn(self.ffn_norm(x))
            return self.output_norm(x)

    return PositionAligner()


def _all_token_reconstruction_loss(torch: Any, predicted: Any, target: Any) -> tuple[Any, Any, Any]:
    """Directly supervise every native Mitsua target slot, including padded CLIP slots.

    Mitsua's cross-attention consumes those positions, so Pass 32 deliberately does
    not mask them away.  This is the primary loss and the main difference from the
    Pass 31B experiment, whose direct run used only functional CFG supervision.
    """
    if predicted.shape != target.shape:
        ca.fail(f"Pass 32 token target mismatch predicted={tuple(predicted.shape)} target={tuple(target.shape)}")
    pred = predicted.float(); targ = target.float()
    mse = torch.nn.functional.mse_loss(pred, targ)
    cosine = (1.0 - torch.nn.functional.cosine_similarity(pred, targ, dim=-1, eps=1e-8)).mean()
    return mse + cosine, mse, cosine


def _render_lavibridge_aligned_regression(
    torch: Any,
    model_root: Path,
    output_dir: Path,
    aligner: Any,
    pleias: Any,
    tokenizer: Any,
    device: str,
    dtype: Any,
    step: int,
    validation_loss: float,
    validation_token_mse: float,
    validation_token_cosine: float,
) -> Path:
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel

    paths = ca.cinter_paths(model_root)
    stamp, timestamp_iso = ca._checkpoint_timestamp()
    folder = output_dir / "regression_checkpoints" / f"checkpoint_{step:04d}_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint = folder / "adapter_checkpoint.pt"
    torch.save(
        {
            "schema": LAVIBRIDGE_ALIGNED_TRAINING_SCHEMA,
            "step": step,
            "aligner_state": {k: v.detach().cpu() for k, v in aligner.state_dict().items()},
            "pleias_bridge_lora_state": _pleias_lora_state(pleias),
            "validation_loss": validation_loss,
            "validation_token_mse": validation_token_mse,
            "validation_token_cosine": validation_token_cosine,
            "architecture": "fixed 64 Mitsua target positions cross-attend over masked Pleias tokens; direct native-token supervision; no ELLA; no vision LoRA",
        },
        checkpoint,
    )

    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    unet.requires_grad_(False); unet.eval().to(device)
    vae = AutoencoderKL.from_pretrained(
        str(paths["mitsua"]), subfolder="vae", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    vae.requires_grad_(False); vae.eval().to(device)
    ddim = DDIMScheduler.from_pretrained(str(paths["mitsua"]), subfolder="scheduler", local_files_only=True)

    prompts = [prompt for _pid, prompt, _seed in ca.PASS15_REGRESSION_PROMPTS] + [""]
    was_p = pleias.training; was_a = aligner.training
    pleias.eval(); aligner.eval()
    with torch.inference_mode():
        hidden, mask = _encode_pleias_live(torch, tokenizer, pleias, prompts, device, torch.float32, grad=False)
        states = aligner(hidden, mask).to(dtype=dtype)
    empty_index = len(ca.PASS15_REGRESSION_PROMPTS)
    rows = []
    try:
        for i, (pid, prompt, seed) in enumerate(ca.PASS15_REGRESSION_PROMPTS):
            encoder_states = torch.cat([states[empty_index:empty_index+1], states[i:i+1]], dim=0)
            side = ca.PASS15_REGRESSION_SIZE // 8
            latents = ca._seeded_regression_noise(
                torch, (1, unet.config.in_channels, side, side), seed, device, dtype
            )
            ddim.set_timesteps(ca.PASS15_REGRESSION_STEPS, device=device)
            latents = latents * ddim.init_noise_sigma
            with torch.inference_mode():
                for timestep in ddim.timesteps:
                    li = torch.cat([latents, latents], dim=0)
                    li = ddim.scale_model_input(li, timestep)
                    noise = unet(li, timestep, encoder_hidden_states=encoder_states).sample
                    nu, nc = noise.chunk(2)
                    guided = nu + ca.PASS15_REGRESSION_GUIDANCE * (nc - nu)
                    latents = ddim.step(guided, timestep, latents).prev_sample
            image = ca._decode_regression_image(torch, vae, latents)
            ip = folder / f"{pid}.png"
            image.save(ip, format="PNG")
            row = {
                "schema": "cinterforge.cinter-lavibridge-aligned-regression.v1",
                "checkpoint_step": step, "timestamp": timestamp_iso,
                "prompt_id": pid, "prompt": prompt, "seed": seed,
                "steps": ca.PASS15_REGRESSION_STEPS, "guidance": ca.PASS15_REGRESSION_GUIDANCE,
                "width": ca.PASS15_REGRESSION_SIZE, "height": ca.PASS15_REGRESSION_SIZE,
                "conditioning": "Pleias full masked token sequence -> fixed Mitsua-position cross-attention aligner -> 64x1024; direct native-token supervision; NO ELLA",
                "unet": "untouched Mitsua base U-Net; no vision LoRA",
                "image": ip.name, "image_sha256": _sha(ip),
            }
            _atomic_json(ip.with_suffix(".png.json"), row)
            rows.append(row)
            print(f"    LaVi-Bridge aligned regression {pid}: {ip}", flush=True)
    finally:
        if was_p: pleias.train()
        if was_a: aligner.train()
        del unet, vae, states, hidden, mask
        if device == "cuda": torch.cuda.empty_cache()

    _atomic_json(
        folder / "regression.json",
        {
            "schema": "cinterforge.cinter-lavibridge-aligned-regression-suite.v1",
            "checkpoint_step": step,
            "validation_loss": validation_loss,
            "validation_token_mse": validation_token_mse,
            "validation_token_cosine": validation_token_cosine,
            "generation": {
                "steps": ca.PASS15_REGRESSION_STEPS,
                "guidance": ca.PASS15_REGRESSION_GUIDANCE,
                "size": ca.PASS15_REGRESSION_SIZE,
            },
            "results": rows,
        },
    )
    print(f"  LaVi-Bridge aligned visual checkpoint: {folder}", flush=True)
    return folder


def train_lavibridge_aligned(args: Any) -> None:
    """Pass 32: tokenization-independent Pleias -> fixed Mitsua-position cross-attention bridge."""
    try:
        import torch
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        ca.fail(f"LaVi-Bridge aligned dependencies unavailable: {exc}")

    model_root = Path(args.root).resolve()
    cache_root = Path(args.cache_root).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = ca.select_device(torch, args.device)
    dtype = ca.runtime_dtype(torch, device)
    random.seed(args.seed); torch.manual_seed(args.seed)
    if device == "cuda": torch.cuda.manual_seed_all(args.seed)

    train_cache, train_shards = ca.cache_index(cache_root, "train", verify_hashes=bool(args.verify_cache_hashes))
    validation_cache, validation_shards = ca.cache_index(cache_root, "validation", verify_hashes=bool(args.verify_cache_hashes))
    train_captions = _load_caption_index(train_cache)
    validation_captions = _load_caption_index(validation_cache)
    paths = ca.cinter_paths(model_root)
    contract, _cfg = ca.load_contract_and_config(model_root)

    print("Cinter Pass 32 LaVi-Bridge token-aligned training: START", flush=True)
    print("  ELLA: DISABLED — no Perceiver, no semantic latent resampling", flush=True)
    print("  alignment: 64 fixed Mitsua target positions cross-attend over the complete masked Pleias sequence", flush=True)
    print("  primary supervision: direct output[j] -> native Mitsua CLIP token[j], all 64 positions", flush=True)
    print("  Mitsua vision LoRA: DISABLED — untouched base U-Net remains the visual compatibility gate", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    pleias = AutoModelForCausalLM.from_pretrained(
        str(paths["pleias"]), local_files_only=True, torch_dtype=dtype
    )
    pleias.requires_grad_(False)
    lora_params, _stats = _inject_lavibridge_language_lora(
        torch, pleias, int(args.lora_rank), float(args.lora_alpha)
    )
    pleias.to(device); pleias.train()
    _verify_only_pleias_lora_trainable(pleias)

    aligner = _make_lavibridge_position_aligner(
        torch,
        source_dim=2048,
        target_dim=1024,
        target_tokens=64,
        num_heads=int(args.num_heads),
        ffn_dim=int(args.ffn_dim),
    ).to(device=device, dtype=torch.float32)
    aligner.train()

    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    unet.requires_grad_(False); unet.eval().to(device)
    scheduler = DDPMScheduler.from_pretrained(str(paths["mitsua"]), subfolder="scheduler", local_files_only=True)
    native_tokenizer, native_encoder = ca.load_semantic_teacher(paths, device, dtype)
    native_encoder.requires_grad_(False); native_encoder.eval()

    optimizer = torch.optim.AdamW(
        [
            {"params": aligner.parameters(), "lr": float(args.lr)},
            {"params": lora_params, "lr": float(args.lora_lr)},
        ],
        weight_decay=float(args.weight_decay),
    )

    def batch_loss(texts: list[str], latents: Any, grad: bool) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
        live = texts + [""]
        ph, pm = _encode_pleias_live(
            torch, tokenizer, pleias, live, device, torch.float32, grad=grad
        )
        student = aligner(ph, pm).to(dtype=dtype)
        with torch.no_grad():
            native, _native_mask = ca.semantic_teacher_conditioning_and_mask(
                torch, native_tokenizer, native_encoder, live, device
            )
            native64 = native[:, :64].to(dtype=dtype)

        token_total, token_mse, token_cosine = _all_token_reconstruction_loss(torch, student, native64)

        b = len(texts)
        noise = torch.randn_like(latents)
        ts = torch.randint(0, scheduler.config.num_train_timesteps, (b,), device=device, dtype=torch.long)
        noisy = scheduler.add_noise(latents, noise, ts)
        noisy2 = torch.cat([noisy, noisy], dim=0)
        ts2 = torch.cat([ts, ts], dim=0)
        native_cfg = torch.cat([native64[-1:].expand(b, -1, -1), native64[:-1]], dim=0)
        student_cfg = torch.cat([student[-1:].expand(b, -1, -1), student[:-1]], dim=0)
        with torch.no_grad():
            teacher = unet(noisy2, ts2, encoder_hidden_states=native_cfg).sample.detach().float()
        pred = unet(noisy2, ts2, encoder_hidden_states=student_cfg).sample.float()
        tu, tc = teacher.chunk(2); su, sc = pred.chunk(2)
        td = tc - tu; sd = sc - su
        delta = torch.nn.functional.mse_loss(sd, td)
        tf = td.flatten(1); sf = sd.flatten(1)
        direction = (1.0 - torch.nn.functional.cosine_similarity(sf, tf, dim=-1, eps=1e-8)).mean()
        tr = tf.square().mean(dim=-1).sqrt().clamp_min(1e-8)
        sr = sf.square().mean(dim=-1).sqrt().clamp_min(1e-8)
        magnitude = torch.square(torch.log(sr / tr)).mean()
        uncond = torch.nn.functional.mse_loss(su, tu)
        total = (
            float(args.token_weight) * token_total
            + float(args.cfg_delta_weight) * delta
            + float(args.cfg_direction_weight) * direction
            + float(args.cfg_magnitude_weight) * magnitude
            + float(args.unconditional_weight) * uncond
        )
        return total, token_mse, token_cosine, delta, direction, magnitude, uncond

    def validate(step: int) -> tuple[float, float, float]:
        pleias.eval(); aligner.eval()
        vals=[]; token_mses=[]; token_coses=[]; deltas=[]; directions=[]
        with torch.inference_mode():
            for bi, (_h, _m, lat_cpu, ids) in enumerate(
                ca.iter_cache_batches(torch, validation_shards, args.batch_size, False, args.seed + 9001)
            ):
                if bi >= args.validation_batches: break
                lat = lat_cpu.to(device=device, dtype=dtype)
                texts = _captions_for_ids(ids, validation_captions)
                total, tm, tc, d, di, ma, un = batch_loss(texts, lat, False)
                vals.append(float(total.cpu())); token_mses.append(float(tm.cpu())); token_coses.append(float(tc.cpu()))
                deltas.append(float(d.cpu())); directions.append(float(di.cpu()))
                del lat, total, tm, tc, d, di, ma, un
        pleias.train(); aligner.train()
        if device == "cuda": torch.cuda.empty_cache()
        if not vals: ca.fail("Pass 32 validation produced no batches")
        score = sum(vals) / len(vals)
        token_mse = sum(token_mses) / len(token_mses)
        token_cosine = sum(token_coses) / len(token_coses)
        print(
            f"  LaVi-Bridge aligned validation step={step} total={score:.6f} "
            f"token_mse={token_mse:.6f} token_cosine={token_cosine:.6f} "
            f"cfg_delta={sum(deltas)/len(deltas):.6f} direction={sum(directions)/len(directions):.6f}",
            flush=True,
        )
        return score, token_mse, token_cosine

    best = None; recent=[]; started=time.monotonic(); step=0; epoch=0
    while step < args.steps:
        epoch += 1
        for _h, _m, lat_cpu, ids in ca.iter_cache_batches(
            torch, train_shards, args.batch_size, True, args.seed + epoch
        ):
            if step >= args.steps: break
            texts = _captions_for_ids(ids, train_captions)
            lat = lat_cpu.to(device=device, dtype=dtype)
            optimizer.zero_grad(set_to_none=True)
            total, tm, tc, d, di, ma, un = batch_loss(texts, lat, True)
            if not torch.isfinite(total):
                ca.fail(f"LaVi-Bridge aligned loss non-finite at step {step+1}")
            total.backward()
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(list(aligner.parameters()) + list(lora_params), args.max_grad_norm)
            optimizer.step()
            step += 1
            value = float(total.detach().cpu())
            recent.append(value); recent=recent[-100:]
            if step == 1 or step % args.log_every == 0:
                elapsed=max(time.monotonic()-started,1e-9); rate=step/elapsed; eta=(args.steps-step)/rate if rate else 0
                print(
                    f"Cinter LaVi-Bridge aligned: step={step}/{args.steps} total={value:.6f} "
                    f"token_mse={float(tm.detach().cpu()):.6f} token_cosine={float(tc.detach().cpu()):.6f} "
                    f"cfg_delta={float(d.detach().cpu()):.6f} direction={float(di.detach().cpu()):.6f} "
                    f"magnitude={float(ma.detach().cpu()):.6f} unconditional={float(un.detach().cpu()):.6f} "
                    f"mean100={sum(recent)/len(recent):.6f} rate={rate:.3f} step/s eta={ca.format_duration(eta)}",
                    flush=True,
                )
            del lat, total, tm, tc, d, di, ma, un

            if step % args.validate_every == 0 or step == args.steps:
                optimizer.zero_grad(set_to_none=True)
                if device == "cuda": torch.cuda.empty_cache()
                score, token_mse, token_cosine = validate(step)
                _render_lavibridge_aligned_regression(
                    torch, model_root, output_dir, aligner, pleias, tokenizer,
                    device, dtype, step, score, token_mse, token_cosine,
                )
                if best is None or score < best:
                    best = score
                    torch.save(
                        {
                            "schema": LAVIBRIDGE_ALIGNED_TRAINING_SCHEMA,
                            "step": step,
                            "aligner_state": {k: v.detach().cpu() for k, v in aligner.state_dict().items()},
                            "pleias_bridge_lora_state": _pleias_lora_state(pleias),
                            "validation_loss": score,
                            "validation_token_mse": token_mse,
                            "validation_token_cosine": token_cosine,
                            "architecture": "fixed 64 Mitsua target positions cross-attend over Pleias tokens; direct token target; no ELLA; no vision LoRA",
                        },
                        output_dir / "adapter_best.pt",
                    )
                    print(
                        f"    LaVi-Bridge aligned best checkpoint: step={step} total={score:.6f} "
                        f"token_mse={token_mse:.6f} token_cosine={token_cosine:.6f}",
                        flush=True,
                    )

    torch.save(
        {
            "schema": LAVIBRIDGE_ALIGNED_TRAINING_SCHEMA,
            "step": step,
            "aligner_state": {k: v.detach().cpu() for k, v in aligner.state_dict().items()},
            "pleias_bridge_lora_state": _pleias_lora_state(pleias),
            "architecture": "fixed 64 Mitsua target positions cross-attend over Pleias tokens; direct token target; no ELLA; no vision LoRA",
            "pleias_revision": contract["sources"]["pleias"]["revision"],
            "mitsua_revision": contract["sources"]["mitsua"]["revision"],
        },
        output_dir / "adapter.pt",
    )
    print("Cinter Pass 32 LaVi-Bridge token-aligned training: PASS", flush=True)
    print(f"  weights: {output_dir/'adapter.pt'}", flush=True)


# ---------------------------------------------------------------------------
# Pass 33: literal LaVi-Bridge diffusion training (NO ELLA)
# ---------------------------------------------------------------------------

def _save_lavibridge_diffusion_checkpoint(
    torch: Any,
    output_dir: Path,
    *,
    step: int,
    adapter: Any,
    pleias: Any,
    unet: Any,
    optimizer: Any,
    validation_loss: float | None,
    args: Any,
    contract: dict[str, Any],
    name: str,
) -> Path:
    path = output_dir / name
    payload = {
        "schema": LAVIBRIDGE_DIFFUSION_TRAINING_SCHEMA,
        "step": int(step),
        "validation_loss": None if validation_loss is None else float(validation_loss),
        "architecture": "Pleias language LoRA -> token-preserving 2-layer FFN 2048->1024 -> Mitsua vision LoRA; NO ELLA",
        "training_objective": "native Mitsua diffusion noise-prediction objective on paired image-caption corpus",
        "adapter_state": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
        "pleias_bridge_lora_state": _pleias_lora_state(pleias),
        "mitsua_bridge_lora_state": _bridge_lora_state(unet),
        "optimizer_state": optimizer.state_dict(),
        "pleias_revision": contract["sources"]["pleias"]["revision"],
        "mitsua_revision": contract["sources"]["mitsua"]["revision"],
        "adapter_hidden_dim": int(args.hidden_dim),
        "language_lora_rank": int(args.language_lora_rank),
        "language_lora_alpha": float(args.language_lora_alpha),
        "vision_lora_rank": int(args.vision_lora_rank),
        "vision_lora_alpha": float(args.vision_lora_alpha),
    }
    torch.save(payload, path)
    return path


def _render_lavibridge_diffusion_regression(
    torch: Any,
    model_root: Path,
    output_dir: Path,
    adapter: Any,
    pleias: Any,
    tokenizer: Any,
    trained_unet: Any,
    device: str,
    dtype: Any,
    step: int,
    validation_loss: float,
) -> Path:
    """Render A/B/C controls for Pass 33.

    A: native Mitsua conditioning + untouched base Mitsua.
    B: Cinter bridge conditioning + untouched base Mitsua.
    C: Cinter bridge conditioning + current LaVi-Bridge Mitsua LoRA.
    """
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel

    paths = ca.cinter_paths(model_root)
    stamp, _timestamp_iso = ca._checkpoint_timestamp()
    folder = output_dir / "regression_checkpoints" / f"checkpoint_{step:05d}_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    for mode in ("A_native_base", "B_bridge_base", "C_bridge_lora"):
        (folder / mode).mkdir(parents=True, exist_ok=False)

    base_unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    base_unet.requires_grad_(False); base_unet.eval().to(device)
    vae = AutoencoderKL.from_pretrained(
        str(paths["mitsua"]), subfolder="vae", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    vae.requires_grad_(False); vae.eval().to(device)
    ddim = DDIMScheduler.from_pretrained(str(paths["mitsua"]), subfolder="scheduler", local_files_only=True)
    native_tokenizer, native_encoder = ca.load_semantic_teacher(paths, device, dtype)
    native_encoder.requires_grad_(False); native_encoder.eval()

    prompts = [prompt for _pid, prompt, _seed in ca.PASS15_REGRESSION_PROMPTS] + [""]
    was_p = pleias.training; was_a = adapter.training; was_u = trained_unet.training
    pleias.eval(); adapter.eval(); trained_unet.eval()
    with torch.inference_mode():
        ph, _pm = _encode_pleias_live(torch, tokenizer, pleias, prompts, device, torch.float32, grad=False)
        bridge_states = adapter(ph).to(dtype=dtype)
        native_states, _native_mask = ca.semantic_teacher_conditioning_and_mask(
            torch, native_tokenizer, native_encoder, prompts, device
        )
    empty_index = len(ca.PASS15_REGRESSION_PROMPTS)
    rows = []
    try:
        for i, (pid, prompt, seed) in enumerate(ca.PASS15_REGRESSION_PROMPTS):
            conditions = {
                "A_native_base": torch.cat([native_states[empty_index:empty_index+1], native_states[i:i+1]], dim=0).to(dtype=dtype),
                "B_bridge_base": torch.cat([bridge_states[empty_index:empty_index+1], bridge_states[i:i+1]], dim=0).to(dtype=dtype),
                "C_bridge_lora": torch.cat([bridge_states[empty_index:empty_index+1], bridge_states[i:i+1]], dim=0).to(dtype=dtype),
            }
            for mode, states in conditions.items():
                use_unet = trained_unet if mode == "C_bridge_lora" else base_unet
                side = ca.PASS15_REGRESSION_SIZE // 8
                latents = ca._seeded_regression_noise(
                    torch, (1, use_unet.config.in_channels, side, side), seed, device, dtype
                )
                ddim.set_timesteps(ca.PASS15_REGRESSION_STEPS, device=device)
                latents = latents * ddim.init_noise_sigma
                with torch.inference_mode():
                    for timestep in ddim.timesteps:
                        model_in = torch.cat([latents, latents], dim=0)
                        model_in = ddim.scale_model_input(model_in, timestep)
                        pred = use_unet(model_in, timestep, encoder_hidden_states=states).sample
                        uncond, cond = pred.chunk(2)
                        guided = uncond + ca.PASS15_REGRESSION_GUIDANCE * (cond - uncond)
                        latents = ddim.step(guided, timestep, latents).prev_sample
                image = ca._decode_regression_image(torch, vae, latents)
                image_path = folder / mode / f"{pid}.png"
                image.save(image_path, format="PNG")
                rows.append({
                    "schema": "cinterforge.cinter-lavibridge-diffusion-regression.v1",
                    "checkpoint_step": int(step),
                    "prompt_id": pid,
                    "prompt": prompt,
                    "seed": int(seed),
                    "mode": mode,
                    "image": str(image_path.relative_to(folder)),
                    "image_sha256": _sha(image_path),
                })
                print(f"    Pass 33 regression {mode} {pid}: {image_path}", flush=True)
    finally:
        if was_p: pleias.train()
        if was_a: adapter.train()
        if was_u: trained_unet.train()
        del base_unet, vae, native_encoder, bridge_states, native_states, ph
        if device == "cuda": torch.cuda.empty_cache()

    _atomic_json(folder / "regression.json", {
        "schema": "cinterforge.cinter-lavibridge-diffusion-regression-suite.v1",
        "checkpoint_step": int(step),
        "validation_loss": float(validation_loss),
        "architecture": "literal LaVi-Bridge: language LoRA + 2-layer adapter + vision LoRA; no ELLA",
        "training_objective": "diffusion noise prediction MSE",
        "generation": {
            "steps": ca.PASS15_REGRESSION_STEPS,
            "guidance": ca.PASS15_REGRESSION_GUIDANCE,
            "size": ca.PASS15_REGRESSION_SIZE,
        },
        "modes": {
            "A_native_base": "native Mitsua text conditioning + untouched base Mitsua U-Net",
            "B_bridge_base": "Pleias+adapter conditioning + untouched base Mitsua U-Net",
            "C_bridge_lora": "Pleias+adapter conditioning + trainable LaVi-Bridge Mitsua LoRA",
        },
        "results": rows,
    })
    print(f"  Pass 33 A/B/C visual checkpoint: {folder}", flush=True)
    return folder



def _iter_lavibridge_latent_batches(torch: Any, shard_paths: list[Path], batch_size: int, shuffle: bool, seed: int):
    """Iterate the scalable latent-only LaVi-Bridge cache without frozen Pleias tensors."""
    order=list(range(len(shard_paths))); rng=random.Random(seed)
    if shuffle: rng.shuffle(order)
    for shard_index in order:
        path=shard_paths[shard_index]
        data=torch.load(path,map_location="cpu",weights_only=False)
        latents=data.get("latents"); ids=data.get("ids"); captions=data.get("captions")
        if latents is None or not isinstance(ids,list) or not isinstance(captions,list):
            ca.fail(f"Invalid LaVi-Bridge latent-only cache shard: {path}")
        count=int(latents.shape[0])
        if len(ids)!=count or len(captions)!=count:
            ca.fail(f"LaVi-Bridge latent cache id/caption count mismatch: {path}")
        indices=list(range(count))
        if shuffle: rng.shuffle(indices)
        for start in range(0,count,batch_size):
            batch_indices=indices[start:start+batch_size]; idx=torch.tensor(batch_indices,dtype=torch.long)
            yield latents.index_select(0,idx), [str(ids[i]) for i in batch_indices], [str(captions[i]) for i in batch_indices]

def train_lavibridge_diffusion(args: Any) -> None:
    """Pass 33: train literal LaVi-Bridge on paired image-caption diffusion supervision.

    Frozen foundations:
      * Pleias base model
      * Mitsua base U-Net
    Trainable:
      * Pleias attention LoRA
      * token-preserving 2-layer 2048->1024 adapter
      * Mitsua ResBlock/self-attention/cross-attention LoRA
    Primary/only semantic learning signal is Mitsua's normal diffusion target from
    the real cached image latents.  There is no ELLA, native-token regression, or
    teacher-conditioning loss in this training path.
    """
    try:
        import torch
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        ca.fail(f"Pass 33 LaVi-Bridge diffusion dependencies unavailable: {exc}")

    model_root = Path(args.root).resolve()
    cache_root = Path(args.cache_root).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = ca.select_device(torch, args.device)
    dtype = ca.runtime_dtype(torch, device)
    random.seed(args.seed); torch.manual_seed(args.seed)
    if device == "cuda": torch.cuda.manual_seed_all(args.seed)

    print("Cinter Pass 33 literal LaVi-Bridge diffusion training: START", flush=True)
    print("  ELLA: DISABLED", flush=True)
    print("  native CLIP token reconstruction: DISABLED", flush=True)
    print("  objective: paired image-caption Mitsua diffusion noise prediction", flush=True)

    train_cache, train_shards = ca.cache_index(
        cache_root, "train", verify_hashes=bool(args.verify_cache_hashes)
    )
    validation_cache, validation_shards = ca.cache_index(
        cache_root, "validation", verify_hashes=bool(args.verify_cache_hashes)
    )
    train_is_latent_only = train_cache.get("schema") == ca.LAVIBRIDGE_LATENT_CACHE_SCHEMA
    validation_is_latent_only = validation_cache.get("schema") == ca.LAVIBRIDGE_LATENT_CACHE_SCHEMA
    if train_is_latent_only != validation_is_latent_only:
        ca.fail(
            "Pass 33 train/validation cache formats disagree: "
            f"train_schema={train_cache.get('schema')!r} "
            f"validation_schema={validation_cache.get('schema')!r}"
        )
    latent_only_cache = bool(train_is_latent_only)
    if latent_only_cache:
        # Scalable staged caches carry captions in each latent shard. Pleias must
        # stay live because its LoRA is trainable, so no frozen-hidden/caption
        # side index is required here.
        train_captions = None
        validation_captions = None
        print(
            "  cache format: scalable LaVi-Bridge latent-only "
            "(latents + ids + captions; Pleias encoded live)",
            flush=True,
        )
    else:
        train_captions = _load_caption_index(train_cache)
        validation_captions = _load_caption_index(validation_cache)
    paths = ca.cinter_paths(model_root)
    contract, _cfg = ca.load_contract_and_config(model_root)

    tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    pleias = AutoModelForCausalLM.from_pretrained(
        str(paths["pleias"]), local_files_only=True, torch_dtype=dtype
    )
    pleias.requires_grad_(False)
    language_params, language_stats = _inject_lavibridge_language_lora(
        torch, pleias, int(args.language_lora_rank), float(args.language_lora_alpha)
    )
    pleias.to(device); pleias.train()
    if hasattr(pleias, "gradient_checkpointing_enable"):
        pleias.gradient_checkpointing_enable()
        if hasattr(pleias, "enable_input_require_grads"):
            pleias.enable_input_require_grads()
    if hasattr(pleias.config, "use_cache"):
        pleias.config.use_cache = False
    _verify_only_pleias_lora_trainable(pleias)

    adapter = _make_lavibridge_token_adapter(
        torch, 2048, int(args.hidden_dim), 1024
    ).to(device=device, dtype=torch.float32)
    adapter.train()

    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    unet.requires_grad_(False)
    vision_params, vision_stats = _inject_lavibridge_vision_lora(
        torch, unet, int(args.vision_lora_rank), float(args.vision_lora_alpha)
    )
    unet.to(device); unet.train()
    if hasattr(unet, "enable_gradient_checkpointing"):
        unet.enable_gradient_checkpointing()
    _verify_only_bridge_lora_trainable(unet)
    scheduler = DDPMScheduler.from_pretrained(
        str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": list(adapter.parameters()), "lr": float(args.adapter_lr)},
            {"params": language_params, "lr": float(args.language_lora_lr)},
            {"params": vision_params, "lr": float(args.vision_lora_lr)},
        ],
        weight_decay=float(args.weight_decay),
    )
    resume_step = 0
    resume_best: float | None = None
    if getattr(args, "resume", None):
        resume_path = Path(args.resume).resolve()
        if not resume_path.is_file():
            ca.fail(f"Pass 33 resume checkpoint missing: {resume_path}")
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        if payload.get("schema") != LAVIBRIDGE_DIFFUSION_TRAINING_SCHEMA:
            ca.fail(
                f"Pass 33 resume schema mismatch: expected {LAVIBRIDGE_DIFFUSION_TRAINING_SCHEMA!r}, "
                f"found {payload.get('schema')!r} at {resume_path}"
            )
        if int(payload.get("adapter_hidden_dim", -1)) != int(args.hidden_dim):
            ca.fail("Pass 33 resume adapter hidden dimension does not match command line")
        if int(payload.get("language_lora_rank", -1)) != int(args.language_lora_rank) or float(payload.get("language_lora_alpha", -1)) != float(args.language_lora_alpha):
            ca.fail("Pass 33 resume language LoRA rank/alpha does not match command line")
        if int(payload.get("vision_lora_rank", -1)) != int(args.vision_lora_rank) or float(payload.get("vision_lora_alpha", -1)) != float(args.vision_lora_alpha):
            ca.fail("Pass 33 resume vision LoRA rank/alpha does not match command line")
        adapter.load_state_dict(payload["adapter_state"], strict=True)
        _load_pleias_lora_state(pleias, payload["pleias_bridge_lora_state"])
        _load_bridge_lora_state(unet, payload["mitsua_bridge_lora_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        # Optimizer tensors are loaded on CPU; move them alongside their parameters.
        for state in optimizer.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(device=device)
        resume_step = int(payload.get("step") or 0)
        resume_best = payload.get("validation_loss")
        resume_best = None if resume_best is None else float(resume_best)
        if getattr(args, "reset_resume_best", False):
            resume_best = None
            print("  staged-dataset handoff: validation best reset for the new dataset stage; optimizer/model state retained", flush=True)
        if resume_step >= int(args.steps):
            ca.fail(f"Pass 33 resume step {resume_step} is already >= requested final step {args.steps}")
        print(f"  resumed exact Pass 33 checkpoint: {resume_path} step={resume_step}", flush=True)
    all_trainable = list(adapter.parameters()) + list(language_params) + list(vision_params)
    print(
        f"  trainable parameters: adapter={sum(p.numel() for p in adapter.parameters()):,} "
        f"PleiasLoRA={sum(p.numel() for p in language_params):,} "
        f"MitsuaLoRA={sum(p.numel() for p in vision_params):,}", flush=True
    )
    print(f"  language LoRA targets: {language_stats}", flush=True)
    print(f"  vision LoRA targets: {vision_stats}", flush=True)
    print(
        f"  batch={args.batch_size} grad_accum={args.grad_accum} effective_batch={args.batch_size * args.grad_accum} "
        f"steps={args.steps}", flush=True
    )

    def diffusion_loss(texts: list[str], latents: Any, *, grad: bool, generator: Any | None = None) -> Any:
        hidden, _mask = _encode_pleias_live(
            torch, tokenizer, pleias, texts, device, torch.float32, grad=grad
        )
        states = adapter(hidden).to(dtype=dtype)
        batch = int(latents.shape[0])
        if generator is None:
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, scheduler.config.num_train_timesteps, (batch,), device=device, dtype=torch.long
            )
        else:
            noise = torch.randn(latents.shape, generator=generator, device=device, dtype=latents.dtype)
            timesteps = torch.randint(
                0, scheduler.config.num_train_timesteps, (batch,), generator=generator,
                device=device, dtype=torch.long,
            )
        noisy = scheduler.add_noise(latents, noise, timesteps)
        target = _prediction_target(torch, scheduler, latents, noise, timesteps)
        pred = unet(noisy, timesteps, encoder_hidden_states=states).sample
        return torch.nn.functional.mse_loss(pred.float(), target.float())

    def validate(step: int) -> float:
        pleias.eval(); adapter.eval(); unet.eval()
        vals: list[float] = []
        # Do not use inference_mode: LoRA modules are harmless here, but this path
        # deliberately verifies the exact live training graph inputs under no_grad.
        with torch.no_grad():
            validation_iter = (
                _iter_lavibridge_latent_batches(torch, validation_shards, args.batch_size, False, args.seed + 33001)
                if latent_only_cache else
                ((lat_cpu, ids, _captions_for_ids(ids, validation_captions)) for _h, _m, lat_cpu, ids in ca.iter_cache_batches(torch, validation_shards, args.batch_size, False, args.seed + 33001))
            )
            for bi, (lat_cpu, ids, texts) in enumerate(validation_iter):
                if bi >= args.validation_batches: break
                lat = lat_cpu.to(device=device, dtype=dtype)
                gen = torch.Generator(device=device).manual_seed(int(args.seed + step * 1009 + bi))
                loss = diffusion_loss(texts, lat, grad=False, generator=gen)
                vals.append(float(loss.detach().cpu()))
                del lat, loss
        pleias.train(); adapter.train(); unet.train()
        if device == "cuda": torch.cuda.empty_cache()
        if not vals: ca.fail("Pass 33 validation produced no batches")
        score = sum(vals) / len(vals)
        print(f"  Pass 33 validation step={step} diffusion_mse={score:.6f}", flush=True)
        return score

    step = resume_step; epoch = 0; micro = 0; best: float | None = resume_best
    recent: list[float] = []; started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    while step < int(args.steps):
        epoch += 1
        train_iter = (
            _iter_lavibridge_latent_batches(torch, train_shards, args.batch_size, True, args.seed + epoch)
            if latent_only_cache else
            ((lat_cpu, ids, _captions_for_ids(ids, train_captions)) for _h, _m, lat_cpu, ids in ca.iter_cache_batches(torch, train_shards, args.batch_size, True, args.seed + epoch))
        )
        for lat_cpu, ids, texts in train_iter:
            if step >= int(args.steps): break
            lat = lat_cpu.to(device=device, dtype=dtype)
            loss = diffusion_loss(texts, lat, grad=True)
            if not torch.isfinite(loss):
                ca.fail(f"Pass 33 diffusion loss non-finite before optimizer step {step + 1}")
            scaled = loss / float(args.grad_accum)
            scaled.backward()
            micro += 1
            value = float(loss.detach().cpu())
            del lat, loss, scaled
            if micro < int(args.grad_accum):
                continue

            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(all_trainable, float(args.max_grad_norm))
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            micro = 0; step += 1
            recent.append(value); recent = recent[-100:]
            if step == 1 or step % int(args.log_every) == 0:
                elapsed = max(time.monotonic() - started, 1e-9)
                session_steps = max(step - resume_step, 1)
                rate = session_steps / elapsed
                eta = (int(args.steps) - step) / rate if rate else 0.0
                print(
                    f"Cinter Pass 33 LaVi-Bridge: step={step}/{args.steps} diffusion_mse={value:.6f} "
                    f"mean100={sum(recent)/len(recent):.6f} rate={rate:.3f} step/s "
                    f"elapsed={ca.format_duration(elapsed)} eta={ca.format_duration(eta)}",
                    flush=True,
                )

            checkpoint_due = step % int(args.checkpoint_every) == 0 or step == int(args.steps)
            visual_due = step % int(args.visual_every) == 0 or step == int(args.steps)
            validation_due = step % int(args.validate_every) == 0 or step == int(args.steps)
            score: float | None = None
            if validation_due:
                if device == "cuda": torch.cuda.empty_cache()
                score = validate(step)
            if checkpoint_due:
                ckpt = _save_lavibridge_diffusion_checkpoint(
                    torch, output_dir, step=step, adapter=adapter, pleias=pleias, unet=unet,
                    optimizer=optimizer, validation_loss=score, args=args, contract=contract,
                    name=f"checkpoint_{step:05d}.pt",
                )
                print(f"  Pass 33 checkpoint: {ckpt}", flush=True)
            if score is not None and (best is None or score < best):
                best = score
                best_path = _save_lavibridge_diffusion_checkpoint(
                    torch, output_dir, step=step, adapter=adapter, pleias=pleias, unet=unet,
                    optimizer=optimizer, validation_loss=score, args=args, contract=contract,
                    name="adapter_best.pt",
                )
                print(f"  Pass 33 best checkpoint: step={step} diffusion_mse={score:.6f} {best_path}", flush=True)
            if visual_due:
                if score is None:
                    score = validate(step)
                optimizer.zero_grad(set_to_none=True)
                if device == "cuda": torch.cuda.empty_cache()
                _render_lavibridge_diffusion_regression(
                    torch, model_root, output_dir, adapter, pleias, tokenizer, unet,
                    device, dtype, step, score,
                )

    final = _save_lavibridge_diffusion_checkpoint(
        torch, output_dir, step=step, adapter=adapter, pleias=pleias, unet=unet,
        optimizer=optimizer, validation_loss=best, args=args, contract=contract,
        name="adapter.pt",
    )
    _atomic_json(output_dir / "training_metadata.json", {
        "schema": LAVIBRIDGE_DIFFUSION_TRAINING_SCHEMA,
        "status": "complete",
        "steps": int(step),
        "best_validation_diffusion_mse": best,
        "weights": str(final),
        "architecture": "Pleias language LoRA -> token-preserving 2-layer FFN -> Mitsua vision LoRA; no ELLA",
        "objective": "paired image-caption diffusion noise prediction MSE",
        "cross_platform_runtime_note": "Training uses PyTorch; packaged adapter/LoRA tensors remain backend-neutral for later NVIDIA/AMD/Apple runtime conversion.",
    })
    print("Cinter Pass 33 literal LaVi-Bridge diffusion training: PASS", flush=True)
    print(f"  weights: {final}", flush=True)

# ---------------------------------------------------------------------------
# Pass 34: conditioning-dependence audit (NO TRAINING)
# Pass 35: PEA-style frozen-Mitsua teacher distillation
# ---------------------------------------------------------------------------

CONDITIONING_AUDIT_SCHEMA = "cinterforge.cinter-conditioning-audit.v15"
PEA_DISTILL_TRAINING_SCHEMA = "cinterforge.cinter-pea-distill.v16"


def _tensor_state_sha256(torch: Any, state: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        digest.update(key.encode("utf-8")); digest.update(b"\0")
        if torch.is_tensor(value):
            t = value.detach().cpu().contiguous()
            digest.update(str(t.dtype).encode("ascii")); digest.update(str(tuple(t.shape)).encode("ascii"))
            digest.update(t.view(torch.uint8).numpy().tobytes())
        else:
            digest.update(repr(value).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _load_pass33_runtime(torch: Any, model_root: Path, checkpoint: Path, device: str, dtype: Any):
    from diffusers import UNet2DConditionModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    paths = ca.cinter_paths(model_root)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("schema") != LAVIBRIDGE_DIFFUSION_TRAINING_SCHEMA:
        ca.fail(f"Pass 34 requires exact Pass 33 checkpoint schema {LAVIBRIDGE_DIFFUSION_TRAINING_SCHEMA!r}; found {payload.get('schema')!r}")
    tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    pleias = AutoModelForCausalLM.from_pretrained(str(paths["pleias"]), local_files_only=True, torch_dtype=dtype)
    pleias.requires_grad_(False)
    language_params, _ = _inject_lavibridge_language_lora(torch, pleias, int(payload["language_lora_rank"]), float(payload["language_lora_alpha"]))
    pleias.to(device); pleias.eval(); _load_pleias_lora_state(pleias, payload["pleias_bridge_lora_state"])
    adapter = _make_lavibridge_token_adapter(torch, 2048, int(payload["adapter_hidden_dim"]), 1024).to(device=device, dtype=torch.float32)
    adapter.load_state_dict(payload["adapter_state"], strict=True); adapter.eval()
    trained_unet = UNet2DConditionModel.from_pretrained(str(paths["mitsua"]), subfolder="unet", local_files_only=True, torch_dtype=dtype, use_safetensors=False)
    trained_unet.requires_grad_(False)
    vision_params, _ = _inject_lavibridge_vision_lora(torch, trained_unet, int(payload["vision_lora_rank"]), float(payload["vision_lora_alpha"]))
    trained_unet.to(device); trained_unet.eval(); _load_bridge_lora_state(trained_unet, payload["mitsua_bridge_lora_state"])
    base_unet = UNet2DConditionModel.from_pretrained(str(paths["mitsua"]), subfolder="unet", local_files_only=True, torch_dtype=dtype, use_safetensors=False)
    base_unet.requires_grad_(False); base_unet.to(device); base_unet.eval()
    hashes = {
        "checkpoint_adapter": _tensor_state_sha256(torch, payload["adapter_state"]),
        "loaded_adapter": _tensor_state_sha256(torch, adapter.state_dict()),
        "checkpoint_pleias_lora": _tensor_state_sha256(torch, payload["pleias_bridge_lora_state"]),
        "loaded_pleias_lora": _tensor_state_sha256(torch, _pleias_lora_state(pleias)),
        "checkpoint_mitsua_lora": _tensor_state_sha256(torch, payload["mitsua_bridge_lora_state"]),
        "loaded_mitsua_lora": _tensor_state_sha256(torch, _bridge_lora_state(trained_unet)),
    }
    if hashes["checkpoint_adapter"] != hashes["loaded_adapter"] or hashes["checkpoint_pleias_lora"] != hashes["loaded_pleias_lora"] or hashes["checkpoint_mitsua_lora"] != hashes["loaded_mitsua_lora"]:
        ca.fail(f"Pass 34 checkpoint/runtime state hash mismatch: {hashes}")
    return payload, tokenizer, pleias, adapter, trained_unet, base_unet, language_params, vision_params, hashes


def audit_lavibridge_conditioning(args: Any) -> Path:
    """Pass 34: prove whether correct captions affect denoising more than shuffled/empty captions."""
    try:
        import torch
        from diffusers import DDPMScheduler
    except Exception as exc:
        ca.fail(f"Pass 34 dependencies unavailable: {exc}")
    model_root = Path(args.root).resolve(); cache_root = Path(args.cache_root).resolve(); checkpoint = Path(args.checkpoint).resolve()
    output_dir = Path(args.audit_output).resolve(); output_dir.mkdir(parents=True, exist_ok=True)
    if not checkpoint.is_file(): ca.fail(f"Pass 34 checkpoint missing: {checkpoint}")
    device = ca.select_device(torch, args.device); dtype = ca.runtime_dtype(torch, device)
    validation_cache, validation_shards = ca.cache_index(cache_root, "validation", verify_hashes=bool(getattr(args, "verify_cache_hashes", False)))
    captions = _load_caption_index(validation_cache); paths = ca.cinter_paths(model_root)
    payload, tokenizer, pleias, adapter, trained_unet, base_unet, language_params, vision_params, hashes = _load_pass33_runtime(torch, model_root, checkpoint, device, dtype)
    scheduler = DDPMScheduler.from_pretrained(str(paths["mitsua"]), subfolder="scheduler", local_files_only=True)
    native_tokenizer, native_encoder = ca.load_semantic_teacher(paths, device, dtype); native_encoder.requires_grad_(False); native_encoder.eval()
    accum: dict[str, dict[str, list[float]]] = {m: {k: [] for k in ("correct_mse","shuffled_mse","empty_mse","correct_vs_shuffled_pred_rms","correct_vs_empty_pred_rms")} for m in ("native_base","bridge_base","bridge_lora")}
    first_batch = None
    print("Cinter Pass 34 conditioning-dependence audit: START", flush=True)
    with torch.no_grad():
        for bi, (_h, _m, lat_cpu, ids) in enumerate(ca.iter_cache_batches(torch, validation_shards, int(args.audit_batch_size), False, int(args.seed)+34001)):
            if bi >= int(args.audit_batches): break
            lat = lat_cpu.to(device=device, dtype=dtype); texts = _captions_for_ids(ids, captions)
            if len(texts) < 2: ca.fail("Pass 34 audit batch must contain at least two captions for shuffling")
            shuffled = texts[1:] + texts[:1]; empty = [""] * len(texts)
            gen = torch.Generator(device=device).manual_seed(int(args.seed + bi * 1009))
            noise = torch.randn(lat.shape, generator=gen, device=device, dtype=lat.dtype)
            timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (len(texts),), generator=gen, device=device, dtype=torch.long)
            noisy = scheduler.add_noise(lat, noise, timesteps); target = _prediction_target(torch, scheduler, lat, noise, timesteps)
            native_sets = []
            for txt in (texts, shuffled, empty):
                ns, _ = ca.semantic_teacher_conditioning_and_mask(torch, native_tokenizer, native_encoder, txt, device); native_sets.append(ns.to(dtype=dtype))
            bridge_sets = []
            for txt in (texts, shuffled, empty):
                ph, _ = _encode_pleias_live(torch, tokenizer, pleias, txt, device, torch.float32, grad=False); bridge_sets.append(adapter(ph).to(dtype=dtype))
            for mode, model, states in (("native_base", base_unet, native_sets), ("bridge_base", base_unet, bridge_sets), ("bridge_lora", trained_unet, bridge_sets)):
                preds = [model(noisy, timesteps, encoder_hidden_states=s).sample for s in states]
                vals = [float(torch.nn.functional.mse_loss(p.float(), target.float()).cpu()) for p in preds]
                accum[mode]["correct_mse"].append(vals[0]); accum[mode]["shuffled_mse"].append(vals[1]); accum[mode]["empty_mse"].append(vals[2])
                accum[mode]["correct_vs_shuffled_pred_rms"].append(float(torch.sqrt(torch.mean((preds[0].float()-preds[1].float())**2)).cpu()))
                accum[mode]["correct_vs_empty_pred_rms"].append(float(torch.sqrt(torch.mean((preds[0].float()-preds[2].float())**2)).cpu()))
            if first_batch is None: first_batch = (lat.detach().cpu(), list(texts))
            del lat, noisy, target, noise, native_sets, bridge_sets
    if first_batch is None: ca.fail("Pass 34 audit produced no validation batches")
    summary: dict[str, Any] = {}
    for mode, values in accum.items():
        row = {k: sum(v)/len(v) for k,v in values.items()}
        row["shuffled_penalty"] = row["shuffled_mse"] - row["correct_mse"]
        row["empty_penalty"] = row["empty_mse"] - row["correct_mse"]
        row["shuffled_ratio"] = row["shuffled_mse"] / max(row["correct_mse"], 1e-12)
        row["empty_ratio"] = row["empty_mse"] / max(row["correct_mse"], 1e-12)
        summary[mode] = row
        print(f"  {mode}: correct={row['correct_mse']:.6f} shuffled={row['shuffled_mse']:.6f} empty={row['empty_mse']:.6f} shuffled_ratio={row['shuffled_ratio']:.4f} empty_ratio={row['empty_ratio']:.4f}", flush=True)
    # One exact gradient audit through the loaded Pass 33 graph.
    lat_cpu, texts = first_batch; lat = lat_cpu.to(device=device, dtype=dtype)
    pleias.train(); adapter.train(); trained_unet.train();
    for p in list(adapter.parameters()) + list(language_params) + list(vision_params): p.grad = None
    ph, _ = _encode_pleias_live(torch, tokenizer, pleias, texts, device, torch.float32, grad=True); states = adapter(ph).to(dtype=dtype)
    gen = torch.Generator(device=device).manual_seed(int(args.seed)+34999); noise = torch.randn(lat.shape, generator=gen, device=device, dtype=lat.dtype)
    timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (len(texts),), generator=gen, device=device, dtype=torch.long)
    noisy = scheduler.add_noise(lat, noise, timesteps); target = _prediction_target(torch, scheduler, lat, noise, timesteps)
    loss = torch.nn.functional.mse_loss(trained_unet(noisy, timesteps, encoder_hidden_states=states).sample.float(), target.float()); loss.backward()
    def gnorm(params):
        total = 0.0
        for p in params:
            if p.grad is not None: total += float(p.grad.detach().float().pow(2).sum().cpu())
        return math.sqrt(total)
    gradients = {"adapter": gnorm(list(adapter.parameters())), "pleias_lora": gnorm(language_params), "mitsua_lora": gnorm(vision_params), "loss": float(loss.detach().cpu())}
    print(f"  gradient norms: adapter={gradients['adapter']:.6g} PleiasLoRA={gradients['pleias_lora']:.6g} MitsuaLoRA={gradients['mitsua_lora']:.6g}", flush=True)
    report = {"schema": CONDITIONING_AUDIT_SCHEMA, "checkpoint": str(checkpoint), "checkpoint_step": int(payload.get("step",0)), "state_hash_verification":"PASS", "state_hashes":hashes, "batches":int(args.audit_batches), "batch_size":int(args.audit_batch_size), "conditioning_dependence":summary, "gradient_norms":gradients}
    path = output_dir / "conditioning_audit.json"; _atomic_json(path, report)
    print(f"Cinter Pass 34 conditioning-dependence audit: PASS\n  report: {path}", flush=True)
    return path


def _first_tensor(value: Any) -> Any | None:
    if hasattr(value, "shape"): return value
    if isinstance(value, (tuple, list)):
        for item in value:
            found = _first_tensor(item)
            if found is not None: return found
    if isinstance(value, dict):
        for item in value.values():
            found = _first_tensor(item)
            if found is not None: return found
    return None


def train_pea_distill(args: Any) -> None:
    """Pass 35: PEA-style teacher/student KD through one frozen Mitsua U-Net."""
    try:
        import torch
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        ca.fail(f"Pass 35 dependencies unavailable: {exc}")
    model_root=Path(args.root).resolve(); cache_root=Path(args.cache_root).resolve(); output_dir=Path(args.pea_output).resolve(); output_dir.mkdir(parents=True,exist_ok=True)
    device=ca.select_device(torch,args.device); dtype=ca.runtime_dtype(torch,device); random.seed(args.seed); torch.manual_seed(args.seed)
    train_cache, train_shards=ca.cache_index(cache_root,"train",verify_hashes=bool(getattr(args,"verify_cache_hashes",False))); val_cache,val_shards=ca.cache_index(cache_root,"validation",verify_hashes=bool(getattr(args,"verify_cache_hashes",False)))
    train_captions=_load_caption_index(train_cache); val_captions=_load_caption_index(val_cache); paths=ca.cinter_paths(model_root)
    tokenizer=AutoTokenizer.from_pretrained(str(paths["pleias"]),local_files_only=True); pleias=AutoModelForCausalLM.from_pretrained(str(paths["pleias"]),local_files_only=True,torch_dtype=dtype); pleias.requires_grad_(False); pleias.eval().to(device)
    adapter=_make_lavibridge_token_adapter(torch,2048,int(args.pea_hidden_dim),1024).to(device=device,dtype=torch.float32); adapter.train()
    unet=UNet2DConditionModel.from_pretrained(str(paths["mitsua"]),subfolder="unet",local_files_only=True,torch_dtype=dtype,use_safetensors=False); unet.requires_grad_(False); unet.eval().to(device)
    native_tokenizer,native_encoder=ca.load_semantic_teacher(paths,device,dtype); native_encoder.requires_grad_(False); native_encoder.eval()
    scheduler=DDPMScheduler.from_pretrained(str(paths["mitsua"]),subfolder="scheduler",local_files_only=True)
    optimizer=torch.optim.AdamW(adapter.parameters(),lr=float(args.pea_lr),weight_decay=float(args.weight_decay))
    capture: dict[str,Any]={}; phase={"name":""}
    hook_modules={"down":unet.down_blocks[min(1,len(unet.down_blocks)-1)],"mid":unet.mid_block,"up":unet.up_blocks[min(1,len(unet.up_blocks)-1)]}
    handles=[]
    for name,module in hook_modules.items():
        def make_hook(key):
            def hook(_m,_i,out):
                t=_first_tensor(out)
                if t is not None: capture[f"{phase['name']}:{key}"]=t
            return hook
        handles.append(module.register_forward_hook(make_hook(name)))
    print("Cinter Pass 35 PEA-style frozen-Mitsua distillation: START",flush=True)
    print("  trainable: simple token-preserving adapter only; Pleias and Mitsua frozen",flush=True)
    print("  KD targets: down-block + mid-block + up-block intermediate features + final U-Net prediction",flush=True)
    def kd_loss(texts,latents,gen,grad):
        batch=len(texts); noise=torch.randn(latents.shape,generator=gen,device=device,dtype=latents.dtype); timesteps=torch.randint(0,scheduler.config.num_train_timesteps,(batch,),generator=gen,device=device,dtype=torch.long); noisy=scheduler.add_noise(latents,noise,timesteps)
        with torch.no_grad():
            native,_=ca.semantic_teacher_conditioning_and_mask(torch,native_tokenizer,native_encoder,texts,device); phase["name"]="teacher"; capture.clear(); teacher_pred=unet(noisy,timesteps,encoder_hidden_states=native.to(dtype=dtype)).sample.detach(); teacher_features={k.split(":",1)[1]:v.detach() for k,v in capture.items() if k.startswith("teacher:")}
            ph,_=_encode_pleias_live(torch,tokenizer,pleias,texts,device,torch.float32,grad=False)
        states=adapter(ph).to(dtype=dtype); phase["name"]="student"; capture.clear(); student_pred=unet(noisy,timesteps,encoder_hidden_states=states).sample; student_features={k.split(":",1)[1]:v for k,v in capture.items() if k.startswith("student:")}
        output_loss=torch.nn.functional.mse_loss(student_pred.float(),teacher_pred.float()); feats=[]
        for key,tfeat in teacher_features.items():
            sfeat=student_features.get(key)
            if sfeat is None: ca.fail(f"Pass 35 missing student feature hook {key}")
            feats.append(torch.nn.functional.mse_loss(sfeat.float(),tfeat.float()))
        feature_loss=sum(feats)/len(feats); total=float(args.pea_feature_weight)*feature_loss+float(args.pea_output_weight)*output_loss
        return total,feature_loss,output_loss
    def validate(step):
        adapter.eval(); vals=[]; fvals=[]; ovals=[]
        for bi,(_h,_m,lat_cpu,ids) in enumerate(ca.iter_cache_batches(torch,val_shards,int(args.pea_batch_size),False,int(args.seed)+35001)):
            if bi>=int(args.pea_validation_batches): break
            lat=lat_cpu.to(device=device,dtype=dtype); texts=_captions_for_ids(ids,val_captions); gen=torch.Generator(device=device).manual_seed(int(args.seed)+step*17+bi)
            with torch.enable_grad(): total,fl,ol=kd_loss(texts,lat,gen,False)
            vals.append(float(total.detach().cpu()));fvals.append(float(fl.detach().cpu()));ovals.append(float(ol.detach().cpu()))
        adapter.train(); score=sum(vals)/len(vals); print(f"  Pass 35 validation step={step} total={score:.6f} feature={sum(fvals)/len(fvals):.6f} output={sum(ovals)/len(ovals):.6f}",flush=True); return score
    step=0; recent=[]; best=None; started=time.monotonic()
    try:
        while step<int(args.pea_steps):
            for _h,_m,lat_cpu,ids in ca.iter_cache_batches(torch,train_shards,int(args.pea_batch_size),True,int(args.seed)+step+1):
                if step>=int(args.pea_steps): break
                lat=lat_cpu.to(device=device,dtype=dtype); texts=_captions_for_ids(ids,train_captions); gen=torch.Generator(device=device).manual_seed(int(args.seed)+step*1009)
                optimizer.zero_grad(set_to_none=True); total,fl,ol=kd_loss(texts,lat,gen,True)
                if not torch.isfinite(total): ca.fail("Pass 35 non-finite KD loss")
                total.backward(); torch.nn.utils.clip_grad_norm_(adapter.parameters(),float(args.max_grad_norm)); optimizer.step(); step+=1
                recent.append(float(total.detach().cpu()));recent=recent[-100:]
                if step==1 or step%int(args.log_every)==0:
                    elapsed=max(time.monotonic()-started,1e-9); rate=step/elapsed; print(f"Cinter Pass 35 PEA: step={step}/{args.pea_steps} total={recent[-1]:.6f} feature={float(fl.detach().cpu()):.6f} output={float(ol.detach().cpu()):.6f} mean100={sum(recent)/len(recent):.6f} rate={rate:.3f} step/s",flush=True)
                if step%int(args.pea_validate_every)==0 or step==int(args.pea_steps):
                    score=validate(step); ckpt=output_dir/f"checkpoint_{step:05d}.pt"; torch.save({"schema":PEA_DISTILL_TRAINING_SCHEMA,"step":step,"validation_loss":score,"adapter_state":{k:v.detach().cpu() for k,v in adapter.state_dict().items()},"hidden_dim":int(args.pea_hidden_dim),"feature_hooks":list(hook_modules),"feature_weight":float(args.pea_feature_weight),"output_weight":float(args.pea_output_weight)},ckpt); print(f"  Pass 35 checkpoint: {ckpt}",flush=True)
                    if best is None or score<best: best=score; torch.save(torch.load(ckpt,map_location="cpu",weights_only=False),output_dir/"adapter_best.pt")
                    _render_lavibridge_direct_regression(torch,model_root,output_dir,adapter,pleias,tokenizer,device,dtype,step,score)
    finally:
        for h in handles: h.remove()
    print(f"Cinter Pass 35 PEA-style frozen-Mitsua distillation: PASS\n  best_validation={best}",flush=True)
