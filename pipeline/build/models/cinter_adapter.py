#!/usr/bin/env python3
"""Cinter Phase 0 Pleias -> Mitsua adapter construction.

The final image-conditioning path is:

    Pleias -> Cinter adapter -> Mitsua U-Net

Pleias, the Mitsua base U-Net, Mitsua VAE, and the construction-time Mitsua text
teacher remain frozen during adapter training. Pass 17 may train a tiny low-rank
adaptation on Mitsua cross-attention key/value projections while the base weights
remain frozen. The teacher is used only while
constructing Cinter and is never a runtime dependency of the Cinter adapter.

Long-running Phase 0 work is split into two deterministic/resumable stages:

1. ``cache`` precomputes the frozen Pleias hidden states and frozen Mitsua VAE
   latents for the approved train/validation manifests.
2. ``train-cached`` trains only the adapter from those cached tensors.  CUDA
   training automatically uses all visible GPUs through DataParallel, while
   MPS/CPU remain supported single-device paths.

Both stages checkpoint progress and can be restarted safely.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

SCHEMA = "cinterforge.cinter-adapter.v4"
CACHE_SCHEMA = "cinterforge.cinter-adapter-cache.v2"
TRAINING_SCHEMA = "cinterforge.cinter-adapter-training.v7"
CONTRACT_SCHEMA = "cinterforge.cinter-conditioning-interface.v1"
CACHE_FORMAT_VERSION = 2
LAVIBRIDGE_LATENT_CACHE_SCHEMA = "cinterforge.cinter-lavibridge-latent-cache.v1"
LAVIBRIDGE_LATENT_CACHE_FORMAT_VERSION = 1
PLEIAS_CONDITIONING_LAYER = 3
PLEIAS_CONDITIONING_VIEW = "layer3_sequence_plus_masked_global"


PASS15_REGRESSION_PROMPTS: tuple[tuple[str, str, int], ...] = (
    (
        "teapot",
        "A red ceramic teapot on a wooden table beside exactly two green apples, centered composition, soft studio lighting",
        12345,
    ),
    ("apple", "A single green apple centered on a plain white table, soft studio lighting", 23456),
    ("school_bus", "A yellow school bus parked by itself on a simple road, centered composition", 34567),
    ("black_cat", "A black cat sitting upright on a plain light background, full body visible", 45678),
    ("blue_bicycle", "A blue bicycle viewed from the side on a plain light background", 56789),
    ("two_apples", "Exactly two green apples on a white plate, centered composition", 67890),
)
PASS15_REGRESSION_STEPS = 30
PASS15_REGRESSION_GUIDANCE = 7.5
PASS15_REGRESSION_SIZE = 512
PASS17_LORA_TARGETS: tuple[str, ...] = ("to_k", "to_v")
NATIVE_MITSUA_TARGET_SCHEMA = "cinterforge.mitsua-native-conditioning-target.v1"


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        fail(f"Required JSON file is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        fail(f"Expected JSON object: {path}")
    return value


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def format_duration(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "unknown"
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes = seconds / 60.0
    if minutes < 60:
        return f"{minutes:.1f}m"
    return f"{minutes / 60.0:.2f}h"


@dataclass(frozen=True)
class AdapterConfig:
    architecture: str = "sequence_resampler_v4"
    input_dim: int = 2048
    model_dim: int = 512
    output_dim: int = 1024
    sequence_length: int = 77
    num_heads: int = 8
    num_layers: int = 2
    source_layers: int = 2
    feedforward_dim: int = 2048
    dropout: float = 0.0
    activation: str = "gelu"
    layer_norm: bool = True
    pleias_layer: int = PLEIAS_CONDITIONING_LAYER
    pleias_view: str = PLEIAS_CONDITIONING_VIEW
    time_channel: int = 320
    time_embed_dim: int = 768
    num_latents: int = 64


def make_adapter(torch: Any, cfg: AdapterConfig) -> Any:
    if cfg.architecture == "ella_tsc_v1":
        from cinter_ella import ELLA
        return ELLA(
            time_channel=cfg.time_channel,
            time_embed_dim=cfg.time_embed_dim,
            width=cfg.model_dim,
            layers=cfg.num_layers,
            heads=cfg.num_heads,
            num_latents=cfg.num_latents,
            input_dim=cfg.input_dim,
            output_dim=cfg.output_dim,
        )
    nn = torch.nn

    class SequenceResamplerAdapter(nn.Module):
        """V4 construction-time bridge retained for distillation compatibility."""
        def __init__(self, num_layers: int | None = None) -> None:
            super().__init__()
            decoder_layers = cfg.num_layers if num_layers is None else num_layers
            self.input_norm = nn.LayerNorm(cfg.input_dim) if cfg.layer_norm else nn.Identity()
            self.input_projection = nn.Linear(cfg.input_dim, cfg.model_dim)
            self.input_position = nn.Parameter(torch.empty(cfg.sequence_length, cfg.model_dim))
            self.global_projection = nn.Linear(cfg.input_dim, cfg.model_dim)
            self.output_queries = nn.Parameter(torch.empty(cfg.sequence_length, cfg.model_dim))
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=cfg.model_dim, nhead=cfg.num_heads, dim_feedforward=cfg.feedforward_dim,
                dropout=cfg.dropout, activation=cfg.activation, batch_first=True, norm_first=True,
            )
            self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=decoder_layers)
            self.output_norm = nn.LayerNorm(cfg.model_dim)
            self.output_projection = nn.Linear(cfg.model_dim, cfg.output_dim)
            nn.init.normal_(self.input_position, mean=0.0, std=0.02)
            nn.init.normal_(self.output_queries, mean=0.0, std=0.02)

        def forward(self, hidden_states: Any, attention_mask: Any | None = None) -> Any:
            expected = (cfg.sequence_length, cfg.input_dim)
            if hidden_states.ndim != 3 or tuple(hidden_states.shape[1:]) != expected:
                raise ValueError(f"Adapter expected [B,{cfg.sequence_length},{cfg.input_dim}], got {tuple(hidden_states.shape)}")
            if attention_mask is None:
                raise ValueError("V4 adapter requires the Pleias attention mask")
            if attention_mask.ndim != 2 or tuple(attention_mask.shape) != tuple(hidden_states.shape[:2]):
                raise ValueError(f"Adapter mask expected {tuple(hidden_states.shape[:2])}, got {tuple(attention_mask.shape)}")
            normalized = self.input_norm(hidden_states)
            memory = self.input_projection(normalized) + self.input_position.unsqueeze(0)
            mask = attention_mask.to(device=hidden_states.device, dtype=hidden_states.dtype)
            maskf = mask.unsqueeze(-1)
            pooled = (hidden_states * maskf).sum(dim=1) / maskf.sum(dim=1).clamp_min(1.0)
            global_context = self.global_projection(self.input_norm(pooled)).unsqueeze(1)
            memory = torch.cat((global_context, memory), dim=1)
            global_valid = torch.ones((attention_mask.shape[0], 1), device=attention_mask.device, dtype=attention_mask.dtype)
            memory_padding_mask = ~torch.cat((global_valid, attention_mask), dim=1).to(dtype=torch.bool)
            queries = self.output_queries.unsqueeze(0).expand(hidden_states.shape[0], -1, -1)
            decoded = self.decoder(tgt=queries, memory=memory, memory_key_padding_mask=memory_padding_mask)
            return self.output_projection(self.output_norm(decoded))

    class SemanticConnectorV5(nn.Module):
        """Higher-capacity learned-query connector for Pass 15.

        A dedicated source transformer first contextualizes Pleias layer-3 tokens.
        Seventy-seven learned Mitsua-side queries then repeatedly self-/cross-attend
        through a deeper decoder. Pleias and Mitsua remain frozen.
        """
        def __init__(self) -> None:
            super().__init__()
            self.input_norm = nn.LayerNorm(cfg.input_dim) if cfg.layer_norm else nn.Identity()
            self.input_projection = nn.Linear(cfg.input_dim, cfg.model_dim)
            self.input_position = nn.Parameter(torch.empty(cfg.sequence_length, cfg.model_dim))
            self.global_projection = nn.Linear(cfg.input_dim, cfg.model_dim)
            source_layer = nn.TransformerEncoderLayer(
                d_model=cfg.model_dim, nhead=cfg.num_heads, dim_feedforward=cfg.feedforward_dim,
                dropout=cfg.dropout, activation=cfg.activation, batch_first=True, norm_first=True,
            )
            self.source_encoder = nn.TransformerEncoder(source_layer, num_layers=cfg.source_layers)
            self.output_queries = nn.Parameter(torch.empty(cfg.sequence_length, cfg.model_dim))
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=cfg.model_dim, nhead=cfg.num_heads, dim_feedforward=cfg.feedforward_dim,
                dropout=cfg.dropout, activation=cfg.activation, batch_first=True, norm_first=True,
            )
            self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=cfg.num_layers)
            self.output_norm = nn.LayerNorm(cfg.model_dim)
            self.output_projection = nn.Linear(cfg.model_dim, cfg.output_dim)
            nn.init.normal_(self.input_position, mean=0.0, std=0.02)
            nn.init.normal_(self.output_queries, mean=0.0, std=0.02)

        def forward(self, hidden_states: Any, attention_mask: Any | None = None) -> Any:
            expected = (cfg.sequence_length, cfg.input_dim)
            if hidden_states.ndim != 3 or tuple(hidden_states.shape[1:]) != expected:
                raise ValueError(f"Pass 15 connector expected [B,{cfg.sequence_length},{cfg.input_dim}], got {tuple(hidden_states.shape)}")
            if attention_mask is None or attention_mask.ndim != 2 or tuple(attention_mask.shape) != tuple(hidden_states.shape[:2]):
                raise ValueError("Pass 15 connector requires a [B,77] Pleias attention mask")
            valid = attention_mask.to(dtype=torch.bool, device=hidden_states.device)
            normalized = self.input_norm(hidden_states)
            memory = self.input_projection(normalized) + self.input_position.unsqueeze(0)
            memory = self.source_encoder(memory, src_key_padding_mask=~valid)
            maskf = valid.to(dtype=hidden_states.dtype).unsqueeze(-1)
            pooled = (hidden_states * maskf).sum(dim=1) / maskf.sum(dim=1).clamp_min(1.0)
            global_context = self.global_projection(self.input_norm(pooled)).unsqueeze(1)
            memory = torch.cat((global_context, memory), dim=1)
            global_valid = torch.ones((valid.shape[0], 1), device=valid.device, dtype=torch.bool)
            memory_padding_mask = ~torch.cat((global_valid, valid), dim=1)
            queries = self.output_queries.unsqueeze(0).expand(hidden_states.shape[0], -1, -1)
            decoded = self.decoder(tgt=queries, memory=memory, memory_key_padding_mask=memory_padding_mask)
            return self.output_projection(self.output_norm(decoded))

    class SemanticResidualConnectorV6(nn.Module):
        """Pass 16: expressive residual corrector anchored to the coherent V4 manifold.

        The frozen V4 bridge always supplies the base Mitsua conditioning.  A deeper
        semantic connector learns only a correction.  Its final projection starts at
        exactly zero, so step 0 is bit-for-bit the V4 conditioning path rather than a
        randomly initialized replacement that can immediately drive Mitsua off-manifold.
        """
        def __init__(self) -> None:
            super().__init__()
            self.base = SequenceResamplerAdapter(num_layers=2)
            self.delta = SemanticConnectorV5()
            nn.init.zeros_(self.delta.output_projection.weight)
            if self.delta.output_projection.bias is not None:
                nn.init.zeros_(self.delta.output_projection.bias)

        def forward(self, hidden_states: Any, attention_mask: Any | None = None) -> Any:
            with torch.no_grad():
                base = self.base(hidden_states, attention_mask)
            correction = self.delta(hidden_states, attention_mask)
            return base + correction

    class SemanticResidualConnectorV7(nn.Module):
        """Pass 19: larger native-target residual connector anchored to frozen V4.

        This keeps the proven V4 conditioning manifold as an immutable base while a
        substantially wider/deeper source+decoder connector learns only the correction
        required to reproduce Mitsua's exact native 77x1024 text-conditioning space.
        The residual output projection is zero-initialized, so step 0 remains exactly
        the V4 path and cannot begin off-manifold.
        """
        def __init__(self) -> None:
            super().__init__()
            # The V4 anchor must retain its historical 512-wide/two-layer shape,
            # independent of the larger Pass 19 residual configuration.
            base_cfg = AdapterConfig(
                architecture="sequence_resampler_v4",
                input_dim=cfg.input_dim, model_dim=512, output_dim=cfg.output_dim,
                sequence_length=cfg.sequence_length, num_heads=8, num_layers=2,
                source_layers=2, feedforward_dim=2048, dropout=0.0,
                activation=cfg.activation, layer_norm=cfg.layer_norm,
                pleias_layer=cfg.pleias_layer, pleias_view=cfg.pleias_view,
            )
            # SequenceResamplerAdapter closes over cfg, so construct the historical
            # base explicitly here rather than accidentally inheriting Pass 19 width.
            class FrozenV4Base(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    bc = base_cfg
                    self.input_norm = nn.LayerNorm(bc.input_dim) if bc.layer_norm else nn.Identity()
                    self.input_projection = nn.Linear(bc.input_dim, bc.model_dim)
                    self.input_position = nn.Parameter(torch.empty(bc.sequence_length, bc.model_dim))
                    self.global_projection = nn.Linear(bc.input_dim, bc.model_dim)
                    self.output_queries = nn.Parameter(torch.empty(bc.sequence_length, bc.model_dim))
                    layer = nn.TransformerDecoderLayer(
                        d_model=bc.model_dim, nhead=bc.num_heads, dim_feedforward=bc.feedforward_dim,
                        dropout=bc.dropout, activation=bc.activation, batch_first=True, norm_first=True,
                    )
                    self.decoder = nn.TransformerDecoder(layer, num_layers=bc.num_layers)
                    self.output_norm = nn.LayerNorm(bc.model_dim)
                    self.output_projection = nn.Linear(bc.model_dim, bc.output_dim)

                def forward(self, hidden_states: Any, attention_mask: Any | None = None) -> Any:
                    bc = base_cfg
                    if attention_mask is None:
                        raise ValueError("Pass 19 frozen V4 base requires the Pleias attention mask")
                    normalized = self.input_norm(hidden_states)
                    memory = self.input_projection(normalized) + self.input_position.unsqueeze(0)
                    mask = attention_mask.to(device=hidden_states.device, dtype=hidden_states.dtype)
                    maskf = mask.unsqueeze(-1)
                    pooled = (hidden_states * maskf).sum(dim=1) / maskf.sum(dim=1).clamp_min(1.0)
                    global_context = self.global_projection(self.input_norm(pooled)).unsqueeze(1)
                    memory = torch.cat((global_context, memory), dim=1)
                    global_valid = torch.ones((attention_mask.shape[0], 1), device=attention_mask.device, dtype=attention_mask.dtype)
                    memory_padding_mask = ~torch.cat((global_valid, attention_mask), dim=1).to(dtype=torch.bool)
                    queries = self.output_queries.unsqueeze(0).expand(hidden_states.shape[0], -1, -1)
                    decoded = self.decoder(tgt=queries, memory=memory, memory_key_padding_mask=memory_padding_mask)
                    return self.output_projection(self.output_norm(decoded))

            self.base = FrozenV4Base()
            self.delta = SemanticConnectorV5()
            nn.init.zeros_(self.delta.output_projection.weight)
            if self.delta.output_projection.bias is not None:
                nn.init.zeros_(self.delta.output_projection.bias)

        def forward(self, hidden_states: Any, attention_mask: Any | None = None) -> Any:
            with torch.no_grad():
                base = self.base(hidden_states, attention_mask)
            return base + self.delta(hidden_states, attention_mask)

    if cfg.architecture == "sequence_resampler_v4":
        return SequenceResamplerAdapter()
    if cfg.architecture == "semantic_connector_v5":
        return SemanticConnectorV5()
    if cfg.architecture == "semantic_residual_connector_v6":
        return SemanticResidualConnectorV6()
    if cfg.architecture == "semantic_residual_connector_v7":
        return SemanticResidualConnectorV7()
    raise ValueError(f"Unsupported Cinter adapter architecture: {cfg.architecture!r}")


def pass16_adapter_config() -> AdapterConfig:
    return AdapterConfig(
        architecture="semantic_residual_connector_v6",
        model_dim=512,
        num_heads=8,
        num_layers=6,
        feedforward_dim=2048,
    )


def pass19_adapter_config() -> AdapterConfig:
    return AdapterConfig(
        architecture="semantic_residual_connector_v7",
        model_dim=768,
        num_heads=12,
        num_layers=8,
        source_layers=4,
        feedforward_dim=3072,
    )


def initialize_residual_from_v4(torch: Any, adapter: Any, initial_weights: Path) -> dict[str, Any]:
    """Load the complete historical V4 bridge as a frozen base; initialize only the residual path."""
    checkpoint = torch.load(initial_weights, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict):
        fail(f"Initial V4 adapter checkpoint has no state_dict: {initial_weights}")
    missing, unexpected = adapter.base.load_state_dict(state, strict=False)
    if missing or unexpected:
        fail(f"Residual connector V4 base load mismatch: missing={missing} unexpected={unexpected}")
    adapter.base.requires_grad_(False)
    adapter.base.eval()
    return {
        "source": str(initial_weights),
        "base_tensor_count": len(state),
        "base_frozen": True,
        "residual_output_initialization": "zero",
    }

def select_device(torch: Any, requested: str) -> str:
    if requested != "auto":
        if requested.startswith("cuda"):
            if not torch.cuda.is_available():
                fail(f"CUDA device {requested!r} requested but torch.cuda.is_available() is false")
            if requested != "cuda":
                try:
                    index = int(requested.split(":", 1)[1])
                except Exception:
                    fail(f"Invalid CUDA device {requested!r}; expected cuda or cuda:<index>")
                if index < 0 or index >= torch.cuda.device_count():
                    fail(f"CUDA device {requested!r} requested but only {torch.cuda.device_count()} CUDA device(s) are visible")
        if requested == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            fail("MPS requested but unavailable")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def runtime_dtype(torch: Any, device: str) -> Any:
    if device == "cpu":
        return torch.float32
    if device.startswith("cuda"):
        try:
            index = None if device == "cuda" else int(device.split(":", 1)[1])
            with torch.cuda.device(index if index is not None else torch.cuda.current_device()):
                if torch.cuda.is_bf16_supported():
                    return torch.bfloat16
        except Exception:
            pass
    return torch.float16


def validate_contract(contract: dict[str, Any]) -> AdapterConfig:
    if contract.get("schema") != CONTRACT_SCHEMA:
        fail(f"Unsupported conditioning contract: {contract.get('schema')!r}")
    p = contract["pleias_output"]
    m = contract["mitsua_input"]
    if p["hidden_size"] != 2048 or m["cross_attention_dim"] != 1024:
        fail("Conditioning dimensions changed; adapter architecture must be reviewed")
    if p["conditioning_sequence_length"] != 77 or m["sequence_length"] != 77:
        fail("Conditioning sequence length changed; adapter architecture must be reviewed")
    return AdapterConfig()


def cinter_paths(model_root: Path) -> dict[str, Path]:
    croot = model_root / "Cinter"
    return {
        "croot": croot,
        "pleias": croot / "pleias-rag-1b",
        "mitsua": croot / "mitsua-diffusion-one",
        "construction": croot / "_construction",
        "contract": croot / "_construction" / "conditioning_interface.json",
        "adapter": croot / "_construction" / "adapter",
    }


def load_contract_and_config(model_root: Path) -> tuple[dict[str, Any], AdapterConfig]:
    paths = cinter_paths(model_root)
    contract = load_json(paths["contract"])
    return contract, validate_contract(contract)


def load_tensor_runtime(model_root: Path, device: str, training: bool) -> tuple[Any, Any, Any, Any, Any, dict[str, Any]]:
    try:
        import torch
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        fail(f"Adapter construction dependencies unavailable: {exc}")

    paths = cinter_paths(model_root)
    contract, cfg = load_contract_and_config(model_root)
    dtype = runtime_dtype(torch, device)
    tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    llm = AutoModelForCausalLM.from_pretrained(
        str(paths["pleias"]), local_files_only=True, torch_dtype=dtype
    )
    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False
    )
    vae = AutoencoderKL.from_pretrained(
        str(paths["mitsua"]), subfolder="vae", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False
    )
    scheduler = DDPMScheduler.from_pretrained(
        str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
    )

    for model in (llm, unet, vae):
        model.requires_grad_(False)
        model.eval()
        model.to(device)
    adapter = make_adapter(torch, cfg).to(device=device, dtype=dtype)
    adapter.train(training)
    return torch, tokenizer, llm, unet, vae, {
        "scheduler": scheduler,
        "adapter": adapter,
        "cfg": cfg,
        "dtype": dtype,
        "contract": contract,
    }


def _pleias_padding_id(tokenizer: Any) -> int:
    for attr in ("pad_token_id", "eos_token_id", "bos_token_id", "unk_token_id"):
        value = getattr(tokenizer, attr, None)
        if isinstance(value, int) and 0 <= value < len(tokenizer):
            return value
    if len(tokenizer) <= 0:
        fail("Pleias tokenizer has an empty vocabulary")
    return 0


def _tokenize_pleias_fixed_length(
    torch: Any, tokenizer: Any, texts: list[str], sequence_length: int = 77
) -> tuple[Any, Any]:
    filler_id = _pleias_padding_id(tokenizer)
    encoded = tokenizer(
        texts,
        padding=False,
        truncation=True,
        max_length=sequence_length,
        add_special_tokens=True,
    )["input_ids"]
    batch_ids: list[list[int]] = []
    batch_masks: list[list[int]] = []
    for token_ids in encoded:
        ids = list(token_ids[:sequence_length])
        if not ids:
            ids = [filler_id]
        valid = len(ids)
        ids.extend([filler_id] * (sequence_length - valid))
        batch_ids.append(ids)
        batch_masks.append([1] * valid + [0] * (sequence_length - valid))
    return torch.tensor(batch_ids, dtype=torch.long), torch.tensor(batch_masks, dtype=torch.long)


def encode_pleias(
    torch: Any, tokenizer: Any, llm: Any, texts: list[str], device: str, dtype: Any
) -> tuple[Any, Any]:
    ids, mask = _tokenize_pleias_fixed_length(torch, tokenizer, texts, 77)
    ids = ids.to(device)
    mask = mask.to(device)
    with torch.no_grad():
        out = llm(
            input_ids=ids,
            attention_mask=mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        if len(out.hidden_states) <= PLEIAS_CONDITIONING_LAYER:
            fail(f"Pleias returned only {len(out.hidden_states)} hidden states; layer {PLEIAS_CONDITIONING_LAYER} is required")
        hidden = out.hidden_states[PLEIAS_CONDITIONING_LAYER].to(dtype=dtype)
    if hidden.shape[1:] != (77, 2048):
        fail(f"Pleias tensor contract failed: got {tuple(hidden.shape)}, expected [B,77,2048]")
    return hidden, mask



def teacher_safe_dir(paths: dict[str, Path]) -> Path:
    return paths["construction"] / "teacher" / "mitsua_text_encoder"


def load_semantic_teacher(paths: dict[str, Path], device: str, dtype: Any) -> tuple[Any, Any]:
    """Load the exact Mitsua native tokenizer/text encoder used at image inference.

    The oracle proved that our previous construction target diverged from Diffusers'
    native Mitsua prompt embedding. Two details matter: use the packaged *slow*
    CLIPTokenizer, and pass an attention mask to the text encoder only when its
    configuration explicitly requests one. This mirrors StableDiffusionPipeline.encode_prompt.
    """
    try:
        from transformers import AutoModel, CLIPTokenizer
    except Exception as exc:
        fail(f"Mitsua native-conditioning dependencies unavailable: {exc}")
    tokenizer_path = paths["mitsua"] / "tokenizer"
    encoder_path = teacher_safe_dir(paths)
    weights = encoder_path / "model.safetensors"
    if not tokenizer_path.is_dir() or not weights.is_file():
        fail(
            "Safe Mitsua native-conditioning teacher is not staged. Run setup --update-dlcs so STEP 6 "
            "prepares the construction-only text encoder before adapter training."
        )
    tokenizer = CLIPTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
    if tokenizer.model_max_length != 77:
        fail(f"Mitsua native tokenizer contract failed: model_max_length={tokenizer.model_max_length}, expected 77")
    encoder = AutoModel.from_pretrained(
        str(encoder_path), local_files_only=True, torch_dtype=dtype, use_safetensors=True
    )
    encoder.requires_grad_(False)
    encoder.eval()
    encoder.to(device)
    return tokenizer, encoder


def semantic_teacher_conditioning_and_mask(
    torch: Any, tokenizer: Any, encoder: Any, captions: list[str], device: str
) -> tuple[Any, Any]:
    """Return Mitsua's exact native positive-prompt embedding plus a loss mask.

    The returned attention mask weights Cinter's semantic losses. It is not
    unconditionally passed into CLIP: Stable Diffusion does so only when
    ``text_encoder.config.use_attention_mask`` is true. The old unconditional mask
    was the target mismatch exposed by the oracle.
    """
    tokens = tokenizer(
        captions, padding="max_length", truncation=True, max_length=77,
        return_attention_mask=True, return_tensors="pt"
    )
    input_ids = tokens["input_ids"].to(device)
    attention_mask = tokens.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    attention_mask = attention_mask.to(device=device, dtype=torch.long)
    kwargs: dict[str, Any] = {"input_ids": input_ids}
    if bool(getattr(getattr(encoder, "config", None), "use_attention_mask", False)):
        kwargs["attention_mask"] = attention_mask
    with torch.no_grad():
        output = encoder(**kwargs, return_dict=True)
    hidden = output.last_hidden_state
    if hidden.ndim != 3 or tuple(hidden.shape[1:]) != (77, 1024):
        fail(
            "Mitsua native-conditioning contract failed: expected [B,77,1024], "
            f"got {tuple(hidden.shape)}"
        )
    if tuple(attention_mask.shape) != tuple(hidden.shape[:2]):
        fail(
            "Mitsua native-conditioning loss-mask contract failed: "
            f"hidden={tuple(hidden.shape)} mask={tuple(attention_mask.shape)}"
        )
    if not torch.isfinite(hidden).all().item():
        fail("Mitsua native-conditioning target contains non-finite values")
    return hidden.float(), attention_mask


def semantic_teacher_conditioning(
    torch: Any, tokenizer: Any, encoder: Any, captions: list[str], device: str
) -> Any:
    hidden, _mask = semantic_teacher_conditioning_and_mask(
        torch, tokenizer, encoder, captions, device
    )
    return hidden


def semantic_geometry_losses(
    torch: Any, student: Any, teacher: Any, teacher_token_mask: Any,
    contrastive_temperature: float = 0.07
) -> dict[str, Any]:
    """Pass 15 paired semantic-translation losses in Mitsua conditioning space.

    Pass 13 supervised all 77 teacher positions equally.  For short captions,
    most of those positions are padding, so a bridge could score well while the
    few content-bearing token positions stayed wrong.  Pass 15 masks semantic
    losses to the teacher's real caption tokens, then adds cross-caption
    relation and paired contrastive losses so unrelated prompts cannot collapse
    into the same Mitsua concept region.
    """
    student_f = student.float()
    teacher_f = teacher.float()
    mask = teacher_token_mask.to(device=student_f.device, dtype=student_f.dtype)
    if tuple(mask.shape) != tuple(student_f.shape[:2]):
        fail(
            "Pass 15 teacher-token mask shape mismatch: "
            f"student={tuple(student_f.shape)} mask={tuple(mask.shape)}"
        )
    mask = mask.clamp(0, 1)
    token_count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    token_weight = mask / token_count

    token_cos_values = 1.0 - torch.nn.functional.cosine_similarity(
        student_f, teacher_f, dim=-1
    )
    token_cosine = (token_cos_values * token_weight).sum(dim=1).mean()

    student_norm = torch.nn.functional.normalize(student_f, dim=-1, eps=1e-6)
    teacher_norm = torch.nn.functional.normalize(teacher_f, dim=-1, eps=1e-6)
    student_rel = torch.matmul(student_norm, student_norm.transpose(-1, -2))
    teacher_rel = torch.matmul(teacher_norm, teacher_norm.transpose(-1, -2))
    pair_mask = mask.unsqueeze(2) * mask.unsqueeze(1)
    pair_denominator = pair_mask.sum().clamp_min(1.0)
    token_relation = (((student_rel - teacher_rel) ** 2) * pair_mask).sum() / pair_denominator

    student_pool = (student_f * token_weight.unsqueeze(-1)).sum(dim=1)
    teacher_pool = (teacher_f * token_weight.unsqueeze(-1)).sum(dim=1)
    pooled_direction = 1.0 - torch.nn.functional.cosine_similarity(
        student_pool, teacher_pool, dim=-1
    ).mean()

    student_delta = student_f - student_pool.unsqueeze(1)
    teacher_delta = teacher_f - teacher_pool.unsqueeze(1)
    student_var = ((student_delta ** 2) * token_weight.unsqueeze(-1)).sum(dim=1)
    teacher_var = ((teacher_delta ** 2) * token_weight.unsqueeze(-1)).sum(dim=1)
    variance = torch.nn.functional.mse_loss(student_var, teacher_var)

    pointwise_per_token = ((student_f - teacher_f) ** 2).mean(dim=-1)
    pointwise_mse = (pointwise_per_token * token_weight).sum(dim=1).mean()

    student_pool_norm = torch.nn.functional.normalize(student_pool, dim=-1, eps=1e-6)
    teacher_pool_norm = torch.nn.functional.normalize(teacher_pool, dim=-1, eps=1e-6)
    student_prompt_rel = student_pool_norm @ student_pool_norm.transpose(0, 1)
    teacher_prompt_rel = teacher_pool_norm @ teacher_pool_norm.transpose(0, 1)
    cross_prompt_relation = torch.nn.functional.mse_loss(
        student_prompt_rel, teacher_prompt_rel
    )

    batch = int(student_pool_norm.shape[0])
    if batch > 1:
        temperature = max(float(contrastive_temperature), 1e-4)
        logits = (student_pool_norm @ teacher_pool_norm.transpose(0, 1)) / temperature
        labels = torch.arange(batch, device=logits.device)
        forward_ce = torch.nn.functional.cross_entropy(logits, labels)
        reverse_ce = torch.nn.functional.cross_entropy(logits.transpose(0, 1), labels)
        cross_prompt_contrastive = 0.5 * (forward_ce + reverse_ce)
    else:
        cross_prompt_contrastive = student_pool_norm.sum() * 0.0

    return {
        "token_cosine": token_cosine,
        "token_relation": token_relation,
        "pooled_direction": pooled_direction,
        "variance": variance,
        "pointwise_mse": pointwise_mse,
        "cross_prompt_relation": cross_prompt_relation,
        "cross_prompt_contrastive": cross_prompt_contrastive,
    }

def semantic_geometry_score(
    losses: dict[str, Any],
    token_cosine_weight: float,
    token_relation_weight: float,
    pooled_direction_weight: float,
    variance_weight: float,
    pointwise_mse_weight: float,
    cross_prompt_relation_weight: float,
    cross_prompt_contrastive_weight: float,
) -> Any:
    return (
        token_cosine_weight * losses["token_cosine"]
        + token_relation_weight * losses["token_relation"]
        + pooled_direction_weight * losses["pooled_direction"]
        + variance_weight * losses["variance"]
        + pointwise_mse_weight * losses["pointwise_mse"]
        + cross_prompt_relation_weight * losses["cross_prompt_relation"]
        + cross_prompt_contrastive_weight * losses["cross_prompt_contrastive"]
    )

def caption_map_from_cache(cache_metadata: dict[str, Any]) -> dict[str, str]:
    manifest_value = str(cache_metadata.get("manifest") or "").strip()
    if not manifest_value:
        fail("Adapter cache metadata does not record its source manifest")
    manifest = Path(manifest_value).resolve()
    expected_hash = str(cache_metadata.get("manifest_sha256") or "")
    if not manifest.is_file() or sha256(manifest) != expected_hash:
        fail(f"Adapter cache source manifest is missing or changed: {manifest}")
    result: dict[str, str] = {}
    for row in read_manifest(manifest):
        sid = row["id"]
        if sid in result:
            fail(f"Duplicate training sample id in manifest: {sid}")
        result[sid] = row["caption"]
    return result

def tensor_test(model_root: Path, device_request: str) -> None:
    """Verify Pleias -> adapter -> Mitsua without loading the full image runtime at once.

    This is a construction-time tensor-contract check, not an inference benchmark.
    Keeping Pleias, U-Net, VAE, scheduler, and adapter resident simultaneously made
    the Windows CUDA process vulnerable to native fast-fail termination as the
    connector work grew.  Stage the check instead: encode Pleias, release it, build
    conditioning, then load only the Mitsua U-Net.
    """
    import gc
    import torch
    try:
        from diffusers import UNet2DConditionModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        fail(f"Adapter tensor-test dependencies unavailable: {exc}")

    device = select_device(torch, device_request)
    dtype = runtime_dtype(torch, device)
    paths = cinter_paths(model_root)
    _contract, cfg = load_contract_and_config(model_root)

    # Stage 1: Pleias only.
    tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    llm = AutoModelForCausalLM.from_pretrained(
        str(paths["pleias"]), local_files_only=True, torch_dtype=dtype
    )
    llm.requires_grad_(False)
    llm.eval()
    llm.to(device)
    hidden, mask = encode_pleias(
        torch, tokenizer, llm, ["a red wooden chair", ""], device, dtype
    )
    hidden = hidden.detach()
    mask = mask.detach()
    del llm, tokenizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # Stage 2: conditioning adapter only.  STEP 3 validates the frozen interface
    # contract (V4); later construction stages initialize/train Pass 16 explicitly.
    adapter = make_adapter(torch, cfg).to(device=device, dtype=dtype)
    adapter.requires_grad_(False)
    adapter.eval()
    with torch.no_grad():
        conditioning = adapter(hidden, mask)
    if tuple(conditioning.shape) != (2, 77, 1024):
        fail(f"Adapter tensor contract failed: {tuple(conditioning.shape)}")
    if not torch.isfinite(conditioning).all().item():
        fail("Adapter tensor contract produced non-finite conditioning")
    conditioning = conditioning.detach()
    del adapter, hidden, mask
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # Stage 3: Mitsua U-Net only.  VAE and scheduler are intentionally not loaded;
    # neither is required to prove the conditioning tensor reaches cross-attention.
    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False
    )
    unet.requires_grad_(False)
    unet.eval()
    unet.to(device)
    sample = torch.zeros(
        (2, unet.config.in_channels, 64, 64), device=device, dtype=dtype
    )
    timestep = torch.tensor([500, 500], device=device, dtype=torch.long)
    with torch.no_grad():
        predicted = unet(sample, timestep, encoder_hidden_states=conditioning).sample
    if predicted.shape != sample.shape or not torch.isfinite(predicted).all().item():
        fail("Mitsua rejected adapter conditioning or produced non-finite output")

    print("Cinter adapter tensor test: PASS")
    print(f"  device: {device}")
    print("  Pleias: (2, 77, 2048)")
    print(f"  Adapter: {tuple(conditioning.shape)}")
    print(f"  Mitsua U-Net output: {tuple(predicted.shape)}")
    print("  tensor-test runtime: staged Pleias -> adapter -> Mitsua U-Net (VAE/scheduler not loaded)")


PD12M_CORPUS_SCHEMA = "cinterforge.cinter-ella-pd12m-corpus.v2"


def _manifest_asset_base(path: Path, row: dict[str, Any], line_no: int) -> Path:
    """Resolve relative image paths according to the manifest's declared corpus schema.

    The legacy 25K adapter corpus stores image paths relative to the manifest
    directory (for example ../images/...).  PD12M stores image paths relative
    to the corpus root (images/...) so that the exact same SQLite record can be
    emitted into both the live manifests and arbitrarily deep frozen milestone
    manifests.  Resolve that distinction explicitly from the row schema rather
    than probing multiple filesystem locations.
    """
    schema = str(row.get("schema") or "").strip()
    if schema != PD12M_CORPUS_SCHEMA:
        return path.parent

    current = path.parent
    while True:
        if current.name == "manifests":
            return current.parent
        if current.parent == current:
            break
        current = current.parent
    fail(
        f"Manifest line {line_no} declares {PD12M_CORPUS_SCHEMA} but manifest is not under a manifests directory: {path}"
    )


def read_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        fail(f"Training manifest missing: {path}")
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            image = str(row.get("image") or "").strip()
            caption = str(row.get("caption") or "").strip()
            sample_id = str(row.get("id") or row.get("source_id") or f"line-{line_no}").strip()
            if not image or not caption:
                fail(f"Manifest line {line_no} requires non-empty image and caption")
            p = Path(image)
            if not p.is_absolute():
                p = (_manifest_asset_base(path, row, line_no) / p).resolve()
            if not p.is_file():
                fail(f"Manifest line {line_no} image missing: {p}")
            rows.append({"id": sample_id, "image": str(p), "caption": caption})
    if not rows:
        fail("Training manifest contains no samples")
    return rows


def image_tensor(torch: Any, image_path: str, resolution: int) -> Any:
    try:
        from PIL import Image
        import numpy as np
    except Exception as exc:
        fail(f"Image cache dependencies unavailable: {exc}")
    with Image.open(image_path) as source:
        im = source.convert("RGB").resize((resolution, resolution), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def cache_signature(
    model_root: Path, manifest: Path, split: str, resolution: int, cache_shard_size: int
) -> dict[str, Any]:
    contract, _cfg = load_contract_and_config(model_root)
    return {
        "schema": CACHE_SCHEMA,
        "cache_format_version": CACHE_FORMAT_VERSION,
        "split": split,
        "manifest": str(manifest.resolve()),
        "manifest_sha256": sha256(manifest),
        "source_contract_sha256": sha256(cinter_paths(model_root)["contract"]),
        "pleias_revision": contract["sources"]["pleias"]["revision"],
        "mitsua_revision": contract["sources"]["mitsua"]["revision"],
        "resolution": resolution,
        "cache_shard_size": cache_shard_size,
        "hidden_storage_dtype": "float16",
        "latent_storage_dtype": "float16",
        "latent_source": "mitsua_vae_latent_mean",
        "latent_scale": 0.18215,
    }


def metadata_matches(metadata: dict[str, Any], expected: dict[str, Any], keys: Iterable[str]) -> tuple[bool, str]:
    for key in keys:
        if metadata.get(key) != expected.get(key):
            return False, f"{key} mismatch: found={metadata.get(key)!r} expected={expected.get(key)!r}"
    return True, "matching metadata"


def cache_split_is_current(
    split_dir: Path, expected: dict[str, Any], expected_count: int
) -> tuple[bool, str]:
    metadata_path = split_dir / "cache_metadata.json"
    if not metadata_path.is_file():
        return False, f"missing {metadata_path}"
    try:
        metadata = load_json(metadata_path)
    except Exception as exc:
        return False, f"invalid cache metadata: {exc}"
    keys = (
        "schema", "cache_format_version", "split", "manifest_sha256",
        "source_contract_sha256", "pleias_revision", "mitsua_revision",
        "resolution", "cache_shard_size", "hidden_storage_dtype",
        "latent_storage_dtype", "latent_source", "latent_scale",
    )
    matches, detail = metadata_matches(metadata, expected, keys)
    if not matches:
        return False, detail
    if metadata.get("status") != "complete":
        return False, f"cache status is {metadata.get('status')!r}"
    if int(metadata.get("sample_count", -1)) != expected_count:
        return False, f"sample_count mismatch: found={metadata.get('sample_count')} expected={expected_count}"
    shards = metadata.get("shards")
    if not isinstance(shards, list) or not shards:
        return False, "cache metadata has no shards"
    total = 0
    for shard in shards:
        if not isinstance(shard, dict):
            return False, "invalid shard metadata entry"
        path = split_dir / str(shard.get("file") or "")
        if not path.is_file():
            return False, f"missing cache shard {path}"
        if sha256(path) != shard.get("sha256"):
            return False, f"cache shard hash mismatch: {path}"
        total += int(shard.get("samples", 0))
    if total != expected_count:
        return False, f"cache shard sample total mismatch: found={total} expected={expected_count}"
    return True, f"{expected_count} cached samples across {len(shards)} shards"


def reset_split_cache(split_dir: Path) -> None:
    if split_dir.exists():
        shutil.rmtree(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)


def load_partial_cache_state(split_dir: Path, expected: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    partial_path = split_dir / "cache_metadata.partial.json"
    if not partial_path.is_file():
        return 0, []
    partial = load_json(partial_path)
    keys = (
        "schema", "cache_format_version", "split", "manifest_sha256",
        "source_contract_sha256", "pleias_revision", "mitsua_revision",
        "resolution", "cache_shard_size", "hidden_storage_dtype",
        "latent_storage_dtype", "latent_source", "latent_scale",
    )
    matches, _detail = metadata_matches(partial, expected, keys)
    if not matches:
        print(f"Cinter adapter cache: stale partial {expected['split']} cache; rebuilding split")
        reset_split_cache(split_dir)
        return 0, []
    shards = partial.get("shards")
    if not isinstance(shards, list):
        reset_split_cache(split_dir)
        return 0, []
    completed = 0
    valid_shards: list[dict[str, Any]] = []
    for shard in shards:
        if not isinstance(shard, dict):
            break
        path = split_dir / str(shard.get("file") or "")
        if not path.is_file() or sha256(path) != shard.get("sha256"):
            break
        completed += int(shard.get("samples", 0))
        valid_shards.append(shard)
    if len(valid_shards) != len(shards):
        partial["shards"] = valid_shards
        partial["sample_count"] = completed
        atomic_write_json(partial_path, partial)
    return completed, valid_shards


def cache_one_split(
    args: argparse.Namespace,
    split: str,
    manifest: Path,
    model_root: Path,
    cache_root: Path,
    device: str,
    torch: Any,
    tokenizer: Any,
    llm: Any,
    vae: Any,
    dtype: Any,
) -> None:
    rows = read_manifest(manifest)
    split_dir = cache_root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    expected = cache_signature(model_root, manifest, split, args.resolution, args.cache_shard_size)
    current, detail = cache_split_is_current(split_dir, expected, len(rows))
    if current and not args.rebuild_cache:
        print(f"Cinter adapter cache {split}: CURRENT — {detail}")
        return
    if args.rebuild_cache:
        reset_split_cache(split_dir)
    completed, shard_metadata = load_partial_cache_state(split_dir, expected)
    if completed > len(rows):
        fail(f"Partial {split} cache contains more samples than manifest: {completed} > {len(rows)}")
    if completed:
        print(f"Cinter adapter cache {split}: RESUME {completed}/{len(rows)}")
    else:
        print(f"Cinter adapter cache {split}: BUILD {len(rows)} samples")

    partial_path = split_dir / "cache_metadata.partial.json"
    started = time.monotonic()
    start_completed = completed
    shard_index = len(shard_metadata)

    while completed < len(rows):
        target_end = min(completed + args.cache_shard_size, len(rows))
        shard_rows = rows[completed:target_end]
        hidden_parts: list[Any] = []
        mask_parts: list[Any] = []
        latent_parts: list[Any] = []
        ids: list[str] = []
        for batch_start in range(0, len(shard_rows), args.cache_batch_size):
            batch = shard_rows[batch_start:batch_start + args.cache_batch_size]
            captions = [row["caption"] for row in batch]
            hidden, mask = encode_pleias(torch, tokenizer, llm, captions, device, dtype)
            images = torch.stack([
                image_tensor(torch, row["image"], args.resolution) for row in batch
            ]).to(device=device, dtype=dtype)
            with torch.no_grad():
                encoded = vae.encode(images).latent_dist
                latents = encoded.mean * 0.18215
            hidden_parts.append(hidden.detach().to(device="cpu", dtype=torch.float16))
            mask_parts.append(mask.detach().to(device="cpu", dtype=torch.uint8))
            latent_parts.append(latents.detach().to(device="cpu", dtype=torch.float16))
            ids.extend(row["id"] for row in batch)
            del images, hidden, mask, latents

        shard_data = {
            "format_version": CACHE_FORMAT_VERSION,
            "split": split,
            "ids": ids,
            "hidden": torch.cat(hidden_parts, dim=0),
            "mask": torch.cat(mask_parts, dim=0),
            "latents": torch.cat(latent_parts, dim=0),
        }
        shard_name = f"shard_{shard_index:05d}.pt"
        shard_path = split_dir / shard_name
        temporary = shard_path.with_suffix(".pt.tmp")
        torch.save(shard_data, temporary)
        temporary.replace(shard_path)
        shard_info = {
            "file": shard_name,
            "samples": len(ids),
            "sha256": sha256(shard_path),
        }
        shard_metadata.append(shard_info)
        completed = target_end
        shard_index += 1
        partial = {
            **expected,
            "status": "partial",
            "sample_count": completed,
            "shards": shard_metadata,
        }
        atomic_write_json(partial_path, partial)
        elapsed = max(time.monotonic() - started, 1e-9)
        done_this_run = completed - start_completed
        rate = done_this_run / elapsed if done_this_run else 0.0
        remaining = len(rows) - completed
        eta = remaining / rate if rate > 0 else float("inf")
        print(
            f"Cinter adapter cache {split}: {completed}/{len(rows)} "
            f"({completed / len(rows) * 100.0:.1f}%) rate={rate:.2f}/s "
            f"elapsed={format_duration(elapsed)} eta={format_duration(eta)} "
            f"shards={len(shard_metadata)}",
            flush=True,
        )

    metadata = {
        **expected,
        "status": "complete",
        "sample_count": len(rows),
        "shards": shard_metadata,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write_json(split_dir / "cache_metadata.json", metadata)
    if partial_path.exists():
        partial_path.unlink()
    print(f"Cinter adapter cache {split}: PASS — {len(rows)} samples")


def cache_command(args: argparse.Namespace) -> None:
    try:
        import torch
        from diffusers import AutoencoderKL
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        fail(f"Adapter cache dependencies unavailable: {exc}")

    model_root = Path(args.root).resolve()
    cache_root = Path(args.cache_root).resolve()
    train_manifest = Path(args.train_manifest).resolve()
    validation_manifest = Path(args.validation_manifest).resolve()
    paths = cinter_paths(model_root)
    device = select_device(torch, args.device)
    dtype = runtime_dtype(torch, device)
    print("Cinter adapter frozen-feature cache")
    print(f"  device: {device}")
    if device == "cuda":
        print(f"  CUDA devices visible: {torch.cuda.device_count()} (cache uses cuda:0; training can use all GPUs)")
    print(f"  cache root: {cache_root}")
    print(f"  cache batch size: {args.cache_batch_size}")
    print(f"  cache shard size: {args.cache_shard_size}")

    tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    llm = AutoModelForCausalLM.from_pretrained(
        str(paths["pleias"]), local_files_only=True, torch_dtype=dtype
    )
    vae = AutoencoderKL.from_pretrained(
        str(paths["mitsua"]), subfolder="vae", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False
    )
    for model in (llm, vae):
        model.requires_grad_(False)
        model.eval()
        model.to(device)

    cache_one_split(
        args, "train", train_manifest, model_root, cache_root,
        device, torch, tokenizer, llm, vae, dtype,
    )
    cache_one_split(
        args, "validation", validation_manifest, model_root, cache_root,
        device, torch, tokenizer, llm, vae, dtype,
    )
    print("Cinter adapter frozen-feature cache: PASS")


def cache_index(
    cache_root: Path,
    split: str,
    *,
    verify_hashes: bool = False,
) -> tuple[dict[str, Any], list[Path]]:
    split_dir = cache_root / split
    metadata = load_json(split_dir / "cache_metadata.json")
    if metadata.get("schema") not in (CACHE_SCHEMA, LAVIBRIDGE_LATENT_CACHE_SCHEMA) or metadata.get("status") != "complete":
        fail(f"Cinter adapter cache {split} is not complete/current")
    shards = metadata.get("shards")
    if not isinstance(shards, list) or not shards:
        fail(f"Cinter adapter cache {split} has no shards")

    total_shards = len(shards)
    mode = "SHA-256 integrity" if verify_hashes else "metadata/presence"
    print(
        f"ELLA startup: validating {split} cache ({mode}) — {total_shards} shards "
        f"({int(metadata.get('sample_count') or 0)} samples)",
        flush=True,
    )
    started = time.monotonic()
    paths: list[Path] = []
    progress_every = max(1, min(500, total_shards // 20 if total_shards >= 20 else 1))
    for index, shard in enumerate(shards, start=1):
        path = split_dir / str(shard.get("file") or "")
        if not path.is_file():
            fail(f"Cinter adapter cache shard missing: {path}")
        # A completed cache already recorded each shard SHA-256 at creation time.
        # Normal training startup deliberately avoids rereading every multi-MB shard,
        # which otherwise saturates the corpus disk and competes with acquisition.
        # Presence + nonzero size catches incomplete/missing filesystem entries cheaply;
        # --verify-cache-hashes provides the full integrity audit when requested.
        if path.stat().st_size <= 0:
            fail(f"Cinter adapter cache shard is empty: {path}")
        if verify_hashes:
            recorded = str(shard.get("sha256") or "")
            if not recorded:
                fail(f"Cinter adapter cache shard has no recorded SHA-256: {path}")
            if sha256(path) != recorded:
                fail(f"Cinter adapter cache shard hash mismatch: {path}")
        paths.append(path)
        if index == total_shards or index % progress_every == 0:
            elapsed = max(time.monotonic() - started, 1e-9)
            rate = index / elapsed
            remaining = total_shards - index
            eta = remaining / rate if rate > 0 else float("inf")
            print(
                f"ELLA startup: validating {split} cache {index}/{total_shards} "
                f"({index / total_shards * 100.0:.1f}%) rate={rate:.1f} shards/s "
                f"elapsed={format_duration(elapsed)} eta={format_duration(eta)}",
                flush=True,
            )
    print(
        f"ELLA startup: {split} cache validation PASS — {total_shards} shards ({mode})",
        flush=True,
    )
    return metadata, paths


def training_signature(
    model_root: Path,
    cache_root: Path,
    train_cache: dict[str, Any],
    validation_cache: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    contract, _contract_cfg = load_contract_and_config(model_root)
    cfg = pass19_adapter_config()
    return {
        "schema": TRAINING_SCHEMA,
        "adapter_schema": SCHEMA,
        "architecture": asdict(cfg),
        "source_contract_sha256": sha256(cinter_paths(model_root)["contract"]),
        "pleias_revision": contract["sources"]["pleias"]["revision"],
        "mitsua_revision": contract["sources"]["mitsua"]["revision"],
        "train_cache_manifest_sha256": train_cache["manifest_sha256"],
        "validation_cache_manifest_sha256": validation_cache["manifest_sha256"],
        "train_cache_source_contract_sha256": train_cache["source_contract_sha256"],
        "validation_cache_source_contract_sha256": validation_cache["source_contract_sha256"],
        "steps": args.steps,
        "batch_size": args.batch_size,
        "bridge_learning_rate": args.lr,
        "bridge_only_steps": args.bridge_only_steps,
        "refine_bridge_learning_rate": args.refine_bridge_lr,
        "mitsua_unet_adaptation": "none",
        "mitsua_unet_frozen": True,
        "diffusion_weight": args.diffusion_weight,
        "semantic_token_cosine_weight": args.token_cosine_weight,
        "semantic_token_relation_weight": args.token_relation_weight,
        "semantic_pooled_direction_weight": args.pooled_direction_weight,
        "semantic_variance_weight": args.variance_weight,
        "semantic_pointwise_mse_weight": args.pointwise_mse_weight,
        "semantic_cross_prompt_relation_weight": args.cross_prompt_relation_weight,
        "semantic_cross_prompt_contrastive_weight": args.cross_prompt_contrastive_weight,
        "semantic_contrastive_temperature": args.contrastive_temperature,
        "semantic_teacher_weights_sha256": sha256(teacher_safe_dir(cinter_paths(model_root)) / "model.safetensors"),
        "native_conditioning_target_schema": NATIVE_MITSUA_TARGET_SCHEMA,
        "native_tokenizer_vocab_sha256": sha256(cinter_paths(model_root)["mitsua"] / "tokenizer" / "vocab.json"),
        "native_tokenizer_merges_sha256": sha256(cinter_paths(model_root)["mitsua"] / "tokenizer" / "merges.txt"),
        "semantic_regression_schema": "pass19-large-native-target-v2-frozen-mitsua",
        "semantic_regression_prompts": [
            {"id": prompt_id, "prompt": prompt, "seed": seed}
            for prompt_id, prompt, seed in PASS15_REGRESSION_PROMPTS
        ],
        "initial_adapter_sha256": sha256(Path(args.initial_adapter).resolve()),
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "seed": args.seed,
    }


def adapter_is_current(output_dir: Path, expected: dict[str, Any]) -> tuple[bool, str]:
    metadata_path = output_dir / "adapter_metadata.json"
    weights_path = output_dir / "adapter.pt"
    if not metadata_path.is_file() or not weights_path.is_file():
        return False, "trained adapter outputs are missing"
    try:
        metadata = load_json(metadata_path)
    except Exception as exc:
        return False, f"invalid adapter metadata: {exc}"
    for key, value in expected.items():
        if metadata.get(key) != value:
            return False, f"adapter metadata mismatch for {key}: found={metadata.get(key)!r} expected={value!r}"
    if metadata.get("status") != "trained":
        return False, f"adapter status is {metadata.get('status')!r}"
    if sha256(weights_path) != metadata.get("weights_sha256"):
        return False, "adapter weights hash mismatch"
    if expected.get("mitsua_unet_adaptation") == "none":
        if metadata.get("conditioning_lora"):
            return False, "Pass 19 metadata unexpectedly contains a conditioning LoRA artifact"
        return True, "adapter matches current sources/cache/training configuration; Mitsua U-Net is fully frozen"
    lora_name = metadata.get("conditioning_lora")
    if not lora_name:
        return False, "conditioning LoRA metadata is missing"
    lora_path = output_dir / str(lora_name)
    if not lora_path.is_file():
        return False, "conditioning LoRA weights are missing"
    if sha256(lora_path) != metadata.get("conditioning_lora_sha256"):
        return False, "conditioning LoRA weights hash mismatch"
    return True, "adapter + conditioning LoRA match current sources/cache/training configuration"


def load_training_checkpoint(
    torch: Any, state_path: Path, expected: dict[str, Any], adapter: Any,
    unet: Any, optimizer: Any, device: str
) -> tuple[int, list[float], float | None]:
    if not state_path.is_file():
        return 0, [], None
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    signature = state.get("signature")
    if signature != expected:
        print("Cinter adapter training: stale checkpoint ignored because training signature changed")
        return 0, [], None
    adapter.load_state_dict(state["adapter_state"])
    lora_state = state.get("conditioning_lora_state")
    if not isinstance(lora_state, dict):
        print("Cinter joint conditioning: legacy checkpoint ignored because it has no conditioning LoRA state")
        return 0, [], None
    load_conditioning_lora_state(unet, lora_state)
    optimizer.load_state_dict(state["optimizer_state"])
    for optimizer_state in optimizer.state.values():
        for key, value in optimizer_state.items():
            if torch.is_tensor(value):
                optimizer_state[key] = value.to(device)
    step = int(state.get("step", 0))
    losses = [float(x) for x in state.get("recent_losses", [])]
    best_validation = state.get("best_validation_score")
    if best_validation is None:
        return step, losses, None
    best_value = float(best_validation)
    if not math.isfinite(best_value):
        print("Cinter adapter training: non-finite best checkpoint score ignored")
        return step, losses, None
    return step, losses, best_value


def save_training_checkpoint(
    torch: Any,
    state_path: Path,
    signature: dict[str, Any],
    adapter: Any,
    unet: Any,
    optimizer: Any,
    step: int,
    recent_losses: list[float],
    best_validation_score: float | None,
) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = state_path.with_suffix(state_path.suffix + ".tmp")
    torch.save({
        "signature": signature,
        "step": step,
        "adapter_state": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
        "conditioning_lora_state": conditioning_lora_state(unet),
        "optimizer_state": optimizer.state_dict(),
        "recent_losses": recent_losses[-200:],
        "best_validation_score": best_validation_score,
    }, temporary)
    temporary.replace(state_path)


def iter_cache_batches(
    torch: Any,
    shard_paths: list[Path],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> Iterable[tuple[Any, Any, Any, list[str]]]:
    order = list(range(len(shard_paths)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(order)
    for shard_index in order:
        data = torch.load(shard_paths[shard_index], map_location="cpu", weights_only=False)
        hidden = data["hidden"]
        mask = data["mask"]
        latents = data["latents"]
        ids = data.get("ids")
        count = hidden.shape[0]
        if not isinstance(ids, list) or len(ids) != count:
            fail(f"Invalid adapter cache shard ids: {shard_paths[shard_index]}")
        indices = list(range(count))
        if shuffle:
            rng.shuffle(indices)
        for start in range(0, count, batch_size):
            batch_indices = indices[start:start + batch_size]
            index_tensor = torch.tensor(batch_indices, dtype=torch.long)
            yield (
                hidden.index_select(0, index_tensor),
                mask.index_select(0, index_tensor),
                latents.index_select(0, index_tensor),
                [str(ids[i]) for i in batch_indices],
            )


def inject_conditioning_lora(
    torch: Any, unet: Any, rank: int = 8, alpha: float = 8.0,
    targets: tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0"),
) -> list[Any]:
    """Inject trainable LoRA into selected Mitsua cross-attention projections."""
    nn = torch.nn

    class LoRALinear(nn.Module):
        def __init__(self, base: Any) -> None:
            super().__init__()
            self.base = base
            self.base.requires_grad_(False)
            self.down = nn.Linear(base.in_features, rank, bias=False)
            self.up = nn.Linear(rank, base.out_features, bias=False)
            nn.init.normal_(self.down.weight, std=1.0 / max(rank, 1))
            nn.init.zeros_(self.up.weight)
            self.scale = alpha / float(rank)
            self.cinter_lora_enabled = True
            self.cinter_lora_last_delta_rms = 0.0
            self.cinter_lora_last_base_rms = 0.0

        def forward(self, x: Any) -> Any:
            # Keep the trainable LoRA master weights in FP32 for optimizer
            # stability, but execute the low-rank projections in the activation
            # dtype used by the frozen Mitsua U-Net (BF16 on CUDA). Casting the
            # small weights instead of the full activation avoids a large FP32
            # activation copy and remains differentiable back to the FP32 masters.
            if not self.cinter_lora_enabled:
                return self.base(x)
            activation_dtype = x.dtype
            down_weight = self.down.weight.to(dtype=activation_dtype)
            up_weight = self.up.weight.to(dtype=activation_dtype)
            lora = torch.nn.functional.linear(x, down_weight)
            lora = torch.nn.functional.linear(lora, up_weight)
            scaled_lora = lora * self.scale
            base_output = self.base(x)
            # Keep only scalar diagnostics so instrumentation does not retain the
            # U-Net activation graph or materially change memory use.
            with torch.no_grad():
                self.cinter_lora_last_delta_rms = float(
                    scaled_lora.detach().float().square().mean().sqrt().cpu()
                )
                self.cinter_lora_last_base_rms = float(
                    base_output.detach().float().square().mean().sqrt().cpu()
                )
            return base_output + scaled_lora

    trainable: list[Any] = []
    allowed_targets = {"to_q", "to_k", "to_v", "to_out.0"}
    if not targets or any(target not in allowed_targets for target in targets):
        fail(f"Invalid Mitsua conditioning LoRA targets: {targets!r}")
    for module_name, module in list(unet.named_modules()):
        if module_name != "attn2" and ".attn2" not in module_name:
            continue
        for target in targets:
            parent = module
            parts = target.split(".")
            try:
                for part in parts[:-1]:
                    parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
                leaf = parts[-1]
                original = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)
            except (AttributeError, IndexError, TypeError):
                continue
            if not isinstance(original, nn.Linear) or isinstance(original, LoRALinear):
                continue
            wrapped = LoRALinear(original)
            if leaf.isdigit():
                parent[int(leaf)] = wrapped
            else:
                setattr(parent, leaf, wrapped)
            trainable.extend([wrapped.down.weight, wrapped.up.weight])
    if not trainable:
        fail(f"No Mitsua cross-attention projections were found for Cinter conditioning LoRA targets={targets!r}")
    return trainable



def set_conditioning_lora_enabled(unet: Any, enabled: bool) -> None:
    found = 0
    for module in unet.modules():
        if hasattr(module, "cinter_lora_enabled"):
            module.cinter_lora_enabled = enabled
            found += 1
    if not found:
        fail("Cinter conditioning LoRA enable/disable found no injected modules")

def conditioning_lora_modules(unet: Any) -> list[tuple[str, Any]]:
    modules: list[tuple[str, Any]] = []
    for name, module in unet.named_modules():
        if hasattr(module, "cinter_lora_enabled") and hasattr(module, "down") and hasattr(module, "up"):
            modules.append((name, module))
    return modules


def conditioning_lora_verification_snapshot(torch: Any, unet: Any, optimizer: Any) -> dict[str, Any]:
    modules = conditioning_lora_modules(unet)
    if not modules:
        fail("Pass 17a LoRA verification found no injected Mitsua modules")
    parameter_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    lora_parameters: list[Any] = []
    for _name, module in modules:
        lora_parameters.extend([module.down.weight, module.up.weight])
    optimizer_parameters = [parameter for parameter in lora_parameters if id(parameter) in parameter_ids]
    grad_sq = 0.0
    for parameter in lora_parameters:
        if parameter.grad is not None:
            grad_sq += float(parameter.grad.detach().float().square().sum().cpu())
    delta_rms = [float(module.cinter_lora_last_delta_rms) for _name, module in modules]
    base_rms = [float(module.cinter_lora_last_base_rms) for _name, module in modules]
    return {
        "modules": len(modules),
        "to_k_modules": sum(1 for name, _module in modules if name.endswith("to_k")),
        "to_v_modules": sum(1 for name, _module in modules if name.endswith("to_v")),
        "trainable_parameters": sum(parameter.numel() for parameter in lora_parameters),
        "optimizer_parameters": sum(parameter.numel() for parameter in optimizer_parameters),
        "grad_norm": grad_sq ** 0.5,
        "mean_delta_rms": sum(delta_rms) / max(len(delta_rms), 1),
        "mean_base_rms": sum(base_rms) / max(len(base_rms), 1),
        "max_delta_rms": max(delta_rms, default=0.0),
    }


def conditioning_lora_parameter_copy(torch: Any, unet: Any) -> dict[str, Any]:
    return {
        name: value.detach().float().cpu().clone()
        for name, value in conditioning_lora_state(unet).items()
    }


def conditioning_lora_update_norm(torch: Any, before: dict[str, Any], unet: Any) -> float:
    after = conditioning_lora_state(unet)
    if set(before) != set(after):
        fail("Pass 17a LoRA verification tensor set changed during optimizer step")
    total = 0.0
    for name, previous in before.items():
        delta = after[name].detach().float().cpu() - previous
        total += float(delta.square().sum())
    return total ** 0.5


def conditioning_lora_effective_weight_stats(torch: Any, unet: Any) -> dict[str, float]:
    """Measure the actual low-rank K/V delta matrices on the master module.

    DataParallel replicas do not propagate Python scalar attributes written during
    forward back to the master module, so replica-local `last_delta_rms` values are
    not a valid cross-device verification signal.  The effective LoRA matrix is
    computed directly from the master weights instead.
    """
    rms_values: list[float] = []
    max_values: list[float] = []
    for _name, module in conditioning_lora_modules(unet):
        with torch.no_grad():
            effective = (module.up.weight.detach().float() @ module.down.weight.detach().float()) * float(module.scale)
            rms_values.append(float(effective.square().mean().sqrt().cpu()))
            max_values.append(float(effective.abs().max().cpu()))
    return {
        "mean_effective_weight_rms": sum(rms_values) / max(len(rms_values), 1),
        "max_effective_weight_abs": max(max_values, default=0.0),
    }


def conditioning_lora_unet_ab_probe(
    torch: Any, unet: Any, noisy: Any, timesteps: Any, conditioning: Any, unet_dtype: Any
) -> dict[str, float]:
    """Directly measure whether the updated master LoRA changes Mitsua output.

    This deliberately bypasses DataParallel and runs one sample on cuda:0 twice,
    once with the LoRA disabled and once enabled.  It is only diagnostic and runs
    at sparse checkpoints, so it cannot affect the training graph or optimizer.
    """
    was_training = unet.training
    unet.eval()
    sample_noisy = noisy[:1].detach().to(dtype=unet_dtype)
    sample_timesteps = timesteps[:1].detach()
    sample_conditioning = conditioning[:1].detach().to(dtype=unet_dtype)
    try:
        with torch.no_grad():
            set_conditioning_lora_enabled(unet, False)
            base = unet(
                sample_noisy, sample_timesteps, encoder_hidden_states=sample_conditioning
            ).sample.detach().float()
            set_conditioning_lora_enabled(unet, True)
            adapted = unet(
                sample_noisy, sample_timesteps, encoder_hidden_states=sample_conditioning
            ).sample.detach().float()
        delta = adapted - base
        return {
            "output_delta_rms": float(delta.square().mean().sqrt().cpu()),
            "output_delta_max": float(delta.abs().max().cpu()),
            "base_output_rms": float(base.square().mean().sqrt().cpu()),
        }
    finally:
        set_conditioning_lora_enabled(unet, True)
        if was_training:
            unet.train()


def conditioning_lora_state(unet: Any) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for name, value in unet.state_dict().items():
        if ".down.weight" in name or ".up.weight" in name:
            state[name] = value.detach().cpu()
    return state


def load_conditioning_lora_state(unet: Any, state: dict[str, Any]) -> None:
    current = unet.state_dict()
    unknown = sorted(set(state) - set(current))
    if unknown:
        fail(f"Cinter conditioning LoRA checkpoint has unknown tensors: {unknown[:5]}")
    current.update(state)
    unet.load_state_dict(current, strict=True)


class _Placeholder:
    pass


def make_training_model(torch: Any, adapter: Any, unet: Any, unet_dtype: Any) -> Any:
    nn = torch.nn

    class AdapterThroughFrozenUNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.adapter = adapter
            self.unet = unet

        def forward(self, noisy: Any, timesteps: Any, hidden: Any, mask: Any) -> tuple[Any, Any]:
            conditioning_fp32 = self.adapter(hidden.float(), mask)
            conditioning = conditioning_fp32.to(dtype=unet_dtype)
            student = self.unet(
                noisy.to(dtype=unet_dtype), timesteps,
                encoder_hidden_states=conditioning,
            ).sample
            return student, conditioning_fp32

    return AdapterThroughFrozenUNet()


def validation_loss(
    torch: Any,
    model: Any,
    scheduler: Any,
    shard_paths: list[Path],
    captions: dict[str, str],
    teacher_tokenizer: Any,
    teacher_encoder: Any,
    device: str,
    dtype: Any,
    batch_size: int,
    max_batches: int,
    seed: int,
    diffusion_weight: float,
    token_cosine_weight: float,
    token_relation_weight: float,
    pooled_direction_weight: float,
    variance_weight: float,
    pointwise_mse_weight: float,
    cross_prompt_relation_weight: float,
    cross_prompt_contrastive_weight: float,
    contrastive_temperature: float,
) -> dict[str, float]:
    totals = {
        "objective": [],
        "diffusion": [],
        "semantic_score": [],
        "token_cosine": [],
        "token_relation": [],
        "pooled_direction": [],
        "variance": [],
        "pointwise_mse": [],
        "cross_prompt_relation": [],
        "cross_prompt_contrastive": [],
    }
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for batch_index, (hidden_cpu, mask_cpu, latents_cpu, sample_ids) in enumerate(
            iter_cache_batches(torch, shard_paths, batch_size, False, seed)
        ):
            if batch_index >= max_batches:
                break
            try:
                texts = [captions[sid] for sid in sample_ids]
            except KeyError as exc:
                fail(f"Validation cache sample is absent from its manifest: {exc}")
            hidden = hidden_cpu.to(device=device, dtype=torch.float32)
            mask = mask_cpu.to(device=device)
            latents = latents_cpu.to(device=device, dtype=dtype)
            teacher_conditioning, teacher_token_mask = semantic_teacher_conditioning_and_mask(
                torch, teacher_tokenizer, teacher_encoder, texts, device
            )
            noise = torch.randn(latents.shape, generator=generator, device=device, dtype=dtype)
            timesteps = torch.randint(
                0, scheduler.config.num_train_timesteps,
                (latents.shape[0],), generator=generator, device=device, dtype=torch.long,
            )
            noisy = scheduler.add_noise(latents, noise, timesteps)
            predicted, student_conditioning = model(noisy, timesteps, hidden, mask)
            prediction_type = getattr(scheduler.config, "prediction_type", "epsilon")
            if prediction_type == "epsilon":
                target = noise
            elif prediction_type == "v_prediction":
                target = scheduler.get_velocity(latents, noise, timesteps)
            else:
                fail(f"Unsupported Mitsua scheduler prediction_type: {prediction_type!r}")
            diffusion = torch.nn.functional.mse_loss(predicted.float(), target.float())
            geometry = semantic_geometry_losses(
                torch, student_conditioning, teacher_conditioning, teacher_token_mask,
                contrastive_temperature
            )
            semantic_score = semantic_geometry_score(
                geometry,
                token_cosine_weight,
                token_relation_weight,
                pooled_direction_weight,
                variance_weight,
                pointwise_mse_weight,
                cross_prompt_relation_weight,
                cross_prompt_contrastive_weight,
            )
            objective = semantic_score + diffusion_weight * diffusion
            totals["objective"].append(float(objective.detach().cpu()))
            totals["diffusion"].append(float(diffusion.detach().cpu()))
            totals["semantic_score"].append(float(semantic_score.detach().cpu()))
            for key in (
                "token_cosine", "token_relation", "pooled_direction", "variance",
                "pointwise_mse", "cross_prompt_relation", "cross_prompt_contrastive",
            ):
                totals[key].append(float(geometry[key].detach().cpu()))
    if was_training:
        model.train()
    if not totals["objective"]:
        fail("Validation cache produced no batches")
    return {key: sum(values) / len(values) for key, values in totals.items()}


def _prepare_regression_inputs(
    torch: Any, paths: dict[str, Path], device: str, dtype: Any
) -> dict[str, Any]:
    """Encode the fixed Pass 15 prompts through Pleias once, then release Pleias.

    The cached hidden states are the exact no-planner inputs used by every
    checkpoint regression. This avoids keeping another 1B model resident while
    the joint trainer runs and guarantees that checkpoint comparisons vary only
    with the bridge/LoRA weights.
    """
    try:
        import gc
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        fail(f"Pass 15 regression Pleias dependencies unavailable: {exc}")
    tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    llm = AutoModelForCausalLM.from_pretrained(
        str(paths["pleias"]), local_files_only=True, torch_dtype=dtype
    )
    llm.requires_grad_(False)
    llm.eval()
    llm.to(device)
    texts = [prompt for _prompt_id, prompt, _seed in PASS15_REGRESSION_PROMPTS] + [""]
    hidden, mask = encode_pleias(torch, tokenizer, llm, texts, device, dtype)
    result = {
        "hidden": hidden.detach().to(device="cpu", dtype=torch.float16),
        "mask": mask.detach().to(device="cpu", dtype=torch.uint8),
        "empty_index": len(PASS15_REGRESSION_PROMPTS),
    }
    del hidden, mask, llm, tokenizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


def _seeded_regression_noise(torch: Any, shape: tuple[int, ...], seed: int, device: str, dtype: Any) -> Any:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(device=device, dtype=dtype)


def _decode_regression_image(torch: Any, vae: Any, latents: Any) -> Any:
    try:
        from PIL import Image
        import numpy as np
    except Exception as exc:
        fail(f"Pass 15 regression image dependencies unavailable: {exc}")
    with torch.no_grad():
        image = vae.decode(latents / 0.18215).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    array = (
        image[0].detach().to(device="cpu", dtype=torch.float32)
        .permute(1, 2, 0).numpy()
    )
    array = (array * 255.0).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _checkpoint_timestamp() -> tuple[str, str]:
    from datetime import datetime
    now = datetime.now().astimezone()
    return now.strftime("%Y%m%d_%H%M%S"), now.isoformat(timespec="seconds")


def _save_regression_checkpoint(
    torch: Any,
    folder: Path,
    signature: dict[str, Any],
    adapter: Any,
    unet: Any,
    cfg: AdapterConfig,
    step: int,
    phase: str,
    validation: dict[str, float],
    lora_rank: int,
    lora_alpha: float,
    lora_targets: tuple[str, ...],
    timestamp_iso: str,
) -> Path:
    checkpoint = folder / "adapter_checkpoint.pt"
    payload = {
        "signature": signature,
        "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
        "config": asdict(cfg),
        "step": step,
        "phase": phase,
        "validation": validation,
        "validation_score": validation["semantic_score"],
        "created_at": timestamp_iso,
    }
    # LoRA metadata is part of historical Pass 17 checkpoints only. Pass 19
    # keeps Mitsua fully frozen and must not advertise nonexistent adaptation.
    if conditioning_lora_modules(unet):
        payload.update({
            "conditioning_lora_state": conditioning_lora_state(unet),
            "conditioning_lora_rank": lora_rank,
            "conditioning_lora_alpha": lora_alpha,
            "conditioning_lora_targets": list(lora_targets),
        })
    torch.save(payload, checkpoint)
    return checkpoint



def _fixed_prompt_conditioning_diagnostics(
    torch: Any, adapter: Any, regression_inputs: dict[str, Any], device: str
) -> dict[str, Any]:
    """Measure whether fixed prompts remain distinct in Mitsua conditioning space.

    The visual suite is the acceptance gate, but these matrices make semantic
    collapse directly observable: each student's pooled conditioning should be
    closest to its own teacher prompt and should preserve teacher inter-prompt
    distances.
    """
    hidden = regression_inputs["hidden"][:-1].to(device=device, dtype=torch.float32)
    mask = regression_inputs["mask"][:-1].to(device=device, dtype=torch.long)
    teacher = regression_inputs.get("teacher_conditioning")
    teacher_token_mask = regression_inputs.get("teacher_token_mask")
    if teacher is None or teacher_token_mask is None:
        fail("Pass 17 regression teacher conditioning/mask was not cached")
    teacher = teacher.to(device=device, dtype=torch.float32)
    teacher_token_mask = teacher_token_mask.to(device=device, dtype=torch.float32)
    token_count = teacher_token_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    token_weight = teacher_token_mask / token_count
    with torch.no_grad():
        student = adapter(hidden, mask).float()
    student_pool_raw = (student * token_weight.unsqueeze(-1)).sum(dim=1)
    teacher_pool_raw = (teacher * token_weight.unsqueeze(-1)).sum(dim=1)
    student_pool = torch.nn.functional.normalize(student_pool_raw, dim=-1, eps=1e-6)
    teacher_pool = torch.nn.functional.normalize(teacher_pool_raw, dim=-1, eps=1e-6)
    student_rel = student_pool @ student_pool.transpose(0, 1)
    teacher_rel = teacher_pool @ teacher_pool.transpose(0, 1)
    cross = student_pool @ teacher_pool.transpose(0, 1)
    ids = [prompt_id for prompt_id, _prompt, _seed in PASS15_REGRESSION_PROMPTS]
    rows = []
    correct = 0
    margins = []
    for i, prompt_id in enumerate(ids):
        similarities = cross[i]
        best_index = int(torch.argmax(similarities).item())
        correct += int(best_index == i)
        diagonal = float(similarities[i].item())
        if len(ids) > 1:
            competitors = torch.cat([similarities[:i], similarities[i + 1:]])
            strongest_other = float(torch.max(competitors).item())
        else:
            strongest_other = -1.0
        margin = diagonal - strongest_other
        margins.append(margin)
        rows.append({
            "prompt_id": prompt_id,
            "matched_teacher_prompt_id": ids[best_index],
            "correct_match": best_index == i,
            "self_teacher_cosine": diagonal,
            "strongest_other_teacher_cosine": strongest_other,
            "match_margin": margin,
        })
    token_cos_values = 1.0 - torch.nn.functional.cosine_similarity(student, teacher, dim=-1)
    masked_token_cos = (token_cos_values * token_weight).sum(dim=1)
    masked_pointwise_mse = ((((student - teacher) ** 2).mean(dim=-1)) * token_weight).sum(dim=1)
    offdiag = ~torch.eye(len(ids), device=student_rel.device, dtype=torch.bool)
    student_std = student.std(dim=(1, 2), unbiased=False)
    teacher_std = teacher.std(dim=(1, 2), unbiased=False).clamp_min(1e-6)
    student_norm = student.norm(dim=-1).mean(dim=1)
    teacher_norm = teacher.norm(dim=-1).mean(dim=1).clamp_min(1e-6)
    std_ratio = student_std / teacher_std
    norm_ratio = student_norm / teacher_norm
    mean_delta = (student.mean(dim=(1, 2)) - teacher.mean(dim=(1, 2))).abs()
    manifold_guard_pass = bool(
        torch.all((std_ratio >= 0.60) & (std_ratio <= 1.60)).item()
        and torch.all((norm_ratio >= 0.60) & (norm_ratio <= 1.60)).item()
        and torch.all(mean_delta <= 0.50).item()
    )
    return {
        "schema": "cinterforge.cinter-pass17-conditioning-diagnostics.v1",
        "prompt_ids": ids,
        "student_inter_prompt_cosine": student_rel.detach().cpu().tolist(),
        "teacher_inter_prompt_cosine": teacher_rel.detach().cpu().tolist(),
        "student_to_teacher_cosine": cross.detach().cpu().tolist(),
        "inter_prompt_matrix_mse": float(torch.nn.functional.mse_loss(student_rel, teacher_rel).item()),
        "mean_self_teacher_cosine": float(torch.diagonal(cross).mean().item()),
        "mean_masked_token_cosine_loss": float(masked_token_cos.mean().item()),
        "mean_masked_pointwise_mse": float(masked_pointwise_mse.mean().item()),
        "student_inter_prompt_offdiag_cosine": float(student_rel[offdiag].mean().item()),
        "teacher_inter_prompt_offdiag_cosine": float(teacher_rel[offdiag].mean().item()),
        "top1_teacher_match_accuracy": correct / max(len(ids), 1),
        "mean_match_margin": sum(margins) / max(len(margins), 1),
        "manifold_guard_pass": manifold_guard_pass,
        "student_teacher_std_ratio": std_ratio.detach().cpu().tolist(),
        "student_teacher_norm_ratio": norm_ratio.detach().cpu().tolist(),
        "student_teacher_abs_mean_delta": mean_delta.detach().cpu().tolist(),
        "manifold_guard_thresholds": {"std_ratio": [0.60, 1.60], "norm_ratio": [0.60, 1.60], "abs_mean_delta_max": 0.50},
        "matches": rows,
    }

def _run_checkpoint_regression(
    torch: Any,
    model_root: Path,
    output_dir: Path,
    adapter: Any,
    unet: Any,
    cfg: AdapterConfig,
    signature: dict[str, Any],
    regression_inputs: dict[str, Any],
    regression_runtime: dict[str, Any],
    device: str,
    dtype: Any,
    step: int,
    phase: str,
    validation: dict[str, float],
    lora_rank: int,
    lora_alpha: float,
    lora_targets: tuple[str, ...],
) -> tuple[Path, dict[str, Any]]:
    """Save/render one checkpoint and return its folder plus manifold diagnostics."""
    from diffusers import AutoencoderKL, DDIMScheduler

    stamp, timestamp_iso = _checkpoint_timestamp()
    folder = output_dir / "regression_checkpoints" / f"checkpoint_{step:04d}_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint = _save_regression_checkpoint(
        torch, folder, signature, adapter, unet, cfg, step, phase, validation,
        lora_rank, lora_alpha, lora_targets, timestamp_iso,
    )

    if regression_runtime.get("vae") is None:
        paths = cinter_paths(model_root)
        vae = AutoencoderKL.from_pretrained(
            str(paths["mitsua"]), subfolder="vae", local_files_only=True,
            torch_dtype=dtype, use_safetensors=False,
        )
        vae.requires_grad_(False)
        vae.eval()
        vae.to(device)
        regression_runtime["vae"] = vae
        regression_runtime["scheduler"] = DDIMScheduler.from_pretrained(
            str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
        )
    vae = regression_runtime["vae"]
    ddim = regression_runtime["scheduler"]

    hidden_cpu = regression_inputs["hidden"]
    mask_cpu = regression_inputs["mask"]
    empty_index = int(regression_inputs["empty_index"])
    checkpoint_hash = sha256(checkpoint)
    was_adapter_training = adapter.training
    was_unet_training = unet.training
    adapter.eval()
    unet.eval()
    # Pass 19 intentionally has no Mitsua conditioning LoRA. Older Pass 17
    # checkpoints may still carry injected modules, so only enable them when
    # they actually exist. The strict helper remains fail-loud for callers
    # that explicitly require LoRA.
    if conditioning_lora_modules(unet):
        set_conditioning_lora_enabled(unet, True)

    conditioning_diagnostics = _fixed_prompt_conditioning_diagnostics(
        torch, adapter, regression_inputs, device
    )
    conditioning_diagnostics.update({
        "checkpoint_step": step,
        "checkpoint_phase": phase,
        "timestamp": timestamp_iso,
        "checkpoint_sha256": checkpoint_hash,
    })
    atomic_write_json(folder / "conditioning_diagnostics.json", conditioning_diagnostics)
    print(
        "    conditioning discrimination: "
        f"top1={conditioning_diagnostics['top1_teacher_match_accuracy']:.3f} "
        f"self_cos={conditioning_diagnostics['mean_self_teacher_cosine']:.4f} "
        f"token_cos_loss={conditioning_diagnostics['mean_masked_token_cosine_loss']:.4f} "
        f"matrix_mse={conditioning_diagnostics['inter_prompt_matrix_mse']:.6f} "
        f"margin={conditioning_diagnostics['mean_match_margin']:.6f} "
        f"manifold={'PASS' if conditioning_diagnostics['manifold_guard_pass'] else 'FAIL'}",
        flush=True,
    )

    rendered: list[dict[str, Any]] = []
    started_suite = time.monotonic()
    try:
        for prompt_index, (prompt_id, prompt, seed) in enumerate(PASS15_REGRESSION_PROMPTS):
            index_tensor = torch.tensor([prompt_index, empty_index], dtype=torch.long)
            hidden = hidden_cpu.index_select(0, index_tensor).to(device=device, dtype=torch.float32)
            mask = mask_cpu.index_select(0, index_tensor).to(device=device, dtype=torch.long)
            with torch.no_grad():
                conditioning = adapter(hidden, mask).to(dtype=dtype)
            cond = conditioning[0:1]
            uncond = conditioning[1:2]
            latent_side = PASS15_REGRESSION_SIZE // 8
            latents = _seeded_regression_noise(
                torch, (1, unet.config.in_channels, latent_side, latent_side), seed, device, dtype
            )
            ddim.set_timesteps(PASS15_REGRESSION_STEPS, device=device)
            latents = latents * ddim.init_noise_sigma
            started = time.monotonic()
            for timestep in ddim.timesteps:
                latent_input = torch.cat([latents, latents], dim=0)
                latent_input = ddim.scale_model_input(latent_input, timestep)
                encoder_states = torch.cat([uncond, cond], dim=0)
                with torch.no_grad():
                    noise = unet(latent_input, timestep, encoder_hidden_states=encoder_states).sample
                noise_uncond, noise_cond = noise.chunk(2)
                guided = noise_uncond + PASS15_REGRESSION_GUIDANCE * (noise_cond - noise_uncond)
                latents = ddim.step(guided, timestep, latents).prev_sample
            image = _decode_regression_image(torch, vae, latents)
            image_path = folder / f"{prompt_id}.png"
            image.save(image_path, format="PNG")
            report = {
                "schema": "cinterforge.cinter-pass15-semantic-regression.v1",
                "checkpoint_step": step,
                "checkpoint_phase": phase,
                "checkpoint": checkpoint.name,
                "checkpoint_sha256": checkpoint_hash,
                "timestamp": timestamp_iso,
                "prompt_id": prompt_id,
                "prompt": prompt,
                "planner_used": False,
                "seed": seed,
                "steps": PASS15_REGRESSION_STEPS,
                "guidance": PASS15_REGRESSION_GUIDANCE,
                "width": PASS15_REGRESSION_SIZE,
                "height": PASS15_REGRESSION_SIZE,
                "elapsed_seconds": time.monotonic() - started,
                "image": image_path.name,
                "image_sha256": sha256(image_path),
            }
            atomic_write_json(image_path.with_suffix(".png.json"), report)
            rendered.append(report)
            print(f"    semantic regression {prompt_id}: {image_path}", flush=True)
    finally:
        if was_adapter_training:
            adapter.train()
        if was_unet_training:
            unet.train()

    suite = {
        "schema": "cinterforge.cinter-pass15-semantic-regression-suite.v1",
        "checkpoint_step": step,
        "checkpoint_phase": phase,
        "timestamp": timestamp_iso,
        "folder": str(folder),
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": checkpoint_hash,
        "validation": validation,
        "conditioning_diagnostics": conditioning_diagnostics,
        "selection_metric": "semantic_score (lower is better); images remain the Phase 0 acceptance gate",
        "generation": {
            "planner_used": False,
            "steps": PASS15_REGRESSION_STEPS,
            "guidance": PASS15_REGRESSION_GUIDANCE,
            "size": PASS15_REGRESSION_SIZE,
        },
        "results": rendered,
        "elapsed_seconds": time.monotonic() - started_suite,
    }
    atomic_write_json(folder / "regression.json", suite)
    print(f"  semantic regression checkpoint: {folder}", flush=True)
    return folder, conditioning_diagnostics


def _completed_regression_folder(output_dir: Path, step: int) -> Path | None:
    """Return a complete visual-regression folder for *step*, if one exists.

    Training state is deliberately persisted before rendering. If rendering fails,
    the resumable checkpoint can therefore exist without its visual gate. A resume
    at a validation boundary must repair that missing gate before advancing.
    """
    root = output_dir / "regression_checkpoints"
    if not root.is_dir():
        return None
    required = {
        "adapter_checkpoint.pt",
        "conditioning_diagnostics.json",
        "regression.json",
    }
    for prompt_id, _prompt, _seed in PASS15_REGRESSION_PROMPTS:
        required.add(f"{prompt_id}.png")
        required.add(f"{prompt_id}.png.json")
    for folder in sorted(root.glob(f"checkpoint_{step:04d}_*"), reverse=True):
        if folder.is_dir() and all((folder / name).is_file() for name in required):
            return folder
    return None


def _set_training_phase(
    step: int,
    bridge_only_steps: int,
    optimizer: Any,
    lora_parameters: list[Any],
    bridge_lr: float,
    refine_bridge_lr: float,
    lora_lr: float,
) -> str:
    if not lora_parameters:
        optimizer.param_groups[0]["lr"] = bridge_lr if step < bridge_only_steps else refine_bridge_lr
        return "bridge_only" if step < bridge_only_steps else "bridge_refine"
    if step < bridge_only_steps:
        optimizer.param_groups[0]["lr"] = bridge_lr
        optimizer.param_groups[1]["lr"] = 0.0
        for parameter in lora_parameters:
            parameter.requires_grad_(False)
        return "bridge_only"
    optimizer.param_groups[0]["lr"] = refine_bridge_lr
    optimizer.param_groups[1]["lr"] = lora_lr
    for parameter in lora_parameters:
        parameter.requires_grad_(True)
    return "bridge_plus_lora_refine"


def train_cached_command(args: argparse.Namespace) -> None:
    # Pass 20 deliberately leaves the legacy static-embedding experiments intact
    # but does not execute them.  The active construction path is the published
    # ELLA timestep-aware semantic connector and diffusion objective.
    from cinter_ella_train import train_cached_ella
    return train_cached_ella(args)


def _legacy_train_cached_command(args: argparse.Namespace) -> None:
    try:
        import torch
        from diffusers import DDPMScheduler, UNet2DConditionModel
    except Exception as exc:
        fail(f"Cached adapter training dependencies unavailable: {exc}")

    model_root = Path(args.root).resolve()
    cache_root = Path(args.cache_root).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_cache, train_shards = cache_index(cache_root, "train")
    validation_cache, validation_shards = cache_index(cache_root, "validation")
    expected = training_signature(model_root, cache_root, train_cache, validation_cache, args)
    current, detail = adapter_is_current(output_dir, expected)
    if current and not args.retrain:
        print(f"Cinter adapter training: CURRENT — {detail}")
        return

    device = select_device(torch, args.device)
    paths = cinter_paths(model_root)
    _contract, _contract_cfg = load_contract_and_config(model_root)
    cfg = pass19_adapter_config()
    dtype = runtime_dtype(torch, device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # Encode the fixed visual regression suite before allocating the training
    # U-Net. Pleias is then released so checkpoint rendering does not require a
    # second language model to remain resident during training.
    print("Cinter Pass 19 large native-target regression: caching fixed Pleias prompt features")
    regression_inputs = _prepare_regression_inputs(torch, paths, device, dtype)
    regression_runtime: dict[str, Any] = {"vae": None, "scheduler": None}

    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False
    )
    unet.requires_grad_(False)
    unet.eval()
    if hasattr(unet, "enable_gradient_checkpointing"):
        unet.enable_gradient_checkpointing()
    unet.to(device)
    scheduler = DDPMScheduler.from_pretrained(
        str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
    )
    teacher_tokenizer, teacher_encoder = load_semantic_teacher(paths, device, dtype)
    fixed_teacher_conditioning, fixed_teacher_mask = semantic_teacher_conditioning_and_mask(
        torch, teacher_tokenizer, teacher_encoder,
        [prompt for _prompt_id, prompt, _seed in PASS15_REGRESSION_PROMPTS], device
    )
    regression_inputs["teacher_conditioning"] = fixed_teacher_conditioning.detach().to(
        device="cpu", dtype=torch.float16
    )
    regression_inputs["teacher_token_mask"] = fixed_teacher_mask.detach().to(
        device="cpu", dtype=torch.uint8
    )
    train_captions = caption_map_from_cache(train_cache)
    validation_captions = caption_map_from_cache(validation_cache)
    adapter = make_adapter(torch, cfg).to(device=device, dtype=torch.float32)

    distilled_weights = Path(args.initial_adapter).resolve()
    if not distilled_weights.is_file():
        fail("Pass 19 requires the completed exact-native-target V4 distilled adapter.pt as its frozen base")
    initialization = initialize_residual_from_v4(torch, adapter, distilled_weights)
    trainable_residual_parameters = sum(p.numel() for p in adapter.delta.parameters() if p.requires_grad)
    frozen_base_parameters = sum(p.numel() for p in adapter.base.parameters())
    print(
        "Cinter Pass 19 connector initialization: frozen exact-native-target V4 base "
        "+ zero-initialized 768-wide/4-source/8-decoder residual corrector"
    )
    print(
        f"Cinter Pass 19 connector parameters: residual_trainable={trainable_residual_parameters} "
        f"frozen_v4_base={frozen_base_parameters}"
    )
    adapter.train()
    training_model = make_training_model(torch, adapter, unet, dtype).to(device)

    gpu_count = torch.cuda.device_count() if device == "cuda" else 0
    if device == "cuda" and gpu_count > 1 and not args.single_gpu:
        training_model = torch.nn.DataParallel(training_model)
        print(f"Cinter adapter training: using {gpu_count} CUDA GPUs via DataParallel")
    else:
        label = "1 CUDA GPU" if device == "cuda" else device
        print(f"Cinter adapter training: using {label}")

    trainable_adapter = training_model.module.adapter if hasattr(training_model, "module") else training_model.adapter
    trainable_unet = training_model.module.unet if hasattr(training_model, "module") else training_model.unet
    lora_parameters: list[Any] = []
    if conditioning_lora_modules(trainable_unet):
        fail("Pass 19 invariant violated: Mitsua U-Net contains injected conditioning LoRA modules")
    if any(parameter.requires_grad for parameter in trainable_unet.parameters()):
        fail("Pass 19 invariant violated: Mitsua U-Net has trainable parameters")
    optimizer = torch.optim.AdamW(
        [{"params": list(trainable_adapter.parameters()), "lr": args.lr}],
        weight_decay=args.weight_decay,
    )
    print("Cinter Pass 19 Mitsua freeze verification: PASS — no LoRA modules; 0 trainable U-Net parameters")
    state_path = output_dir / "training_state.pt"
    if args.retrain:
        for stale in (state_path, output_dir / "training_progress.json"):
            if stale.exists():
                stale.unlink()
    step, recent_losses, best_validation_score = load_training_checkpoint(
        torch, state_path, expected, trainable_adapter, trainable_unet, optimizer, device
    )
    phase = _set_training_phase(
        step, args.bridge_only_steps, optimizer, lora_parameters,
        args.lr, args.refine_bridge_lr, args.lora_lr,
    )
    if step:
        print(f"Cinter adapter training: RESUME step {step}/{args.steps}")
    else:
        print("Cinter adapter training: START")
    print(f"  train samples: {train_cache['sample_count']}")
    print(f"  validation samples: {validation_cache['sample_count']}")
    print(f"  steps: {args.steps}")
    print(f"  batch size: {args.batch_size} total (DataParallel splits across GPUs)")
    print(f"  checkpoint every: {args.checkpoint_every} steps")
    print(f"  validate every: {args.validate_every} steps")
    print("  Pass 19 objective: large residual connector -> exact native Mitsua conditioning target; Mitsua fully frozen")
    print(f"  connector-only steps: {args.bridge_only_steps} @ lr={args.lr}")
    print(f"  refinement bridge lr: {args.refine_bridge_lr}")
    print("  Mitsua U-Net adaptation: NONE (fully frozen; no LoRA modules injected)")
    print(f"  diffusion weight: {args.diffusion_weight}")
    print(
        "  semantic weights: "
        f"token_cos={args.token_cosine_weight} relation={args.token_relation_weight} "
        f"pooled={args.pooled_direction_weight} variance={args.variance_weight} "
        f"pointwise_mse={args.pointwise_mse_weight} "
        f"cross_prompt_relation={args.cross_prompt_relation_weight} "
        f"cross_prompt_contrastive={args.cross_prompt_contrastive_weight} "
        f"temperature={args.contrastive_temperature}"
    )
    print("  checkpoint selection: lowest manifold-safe held-out combined objective; images remain the semantic gate")
    print("  visual gate: fixed deterministic regression images at EVERY validation checkpoint")
    print("  native Mitsua text encoder: construction-only exact target; final runtime dependency: NONE")

    started = time.monotonic()
    start_step = step
    epoch = 0
    last_validation_score: float | None = best_validation_score
    last_validation_objective: float | None = None
    last_regression_folder: str | None = None
    last_phase = phase
    lora_first_update_verified = step > args.bridge_only_steps
    lora_forward_contribution_verified = step > args.bridge_only_steps

    # A validation checkpoint is saved before its visual regression suite. If a
    # previous render failed, resuming at that exact step must complete the missing
    # visual gate before any more optimizer steps are taken. Otherwise step 250 can
    # silently advance to 500 with no images, defeating the checkpoint gate.
    if step > 0 and (step % args.validate_every == 0 or step == args.steps):
        completed_regression = _completed_regression_folder(output_dir, step)
        if completed_regression is None:
            print(
                f"Cinter Pass 19 resume repair: validation checkpoint {step} has no complete "
                "visual regression; rendering it before training continues",
                flush=True,
            )
            validation = validation_loss(
                torch, training_model, scheduler, validation_shards, validation_captions,
                teacher_tokenizer, teacher_encoder, device, dtype, args.batch_size,
                args.validation_batches, args.seed + 100000 + step,
                args.diffusion_weight,
                args.token_cosine_weight,
                args.token_relation_weight,
                args.pooled_direction_weight,
                args.variance_weight,
                args.pointwise_mse_weight,
                args.cross_prompt_relation_weight,
                args.cross_prompt_contrastive_weight,
                args.contrastive_temperature,
            )
            last_validation_score = validation["semantic_score"]
            last_validation_objective = validation["objective"]
            print(
                f"  validation step={step} phase={phase} "
                f"semantic={validation['semantic_score']:.6f} objective={validation['objective']:.6f} "
                f"diffusion={validation['diffusion']:.6f} "
                f"token_cos={validation['token_cosine']:.6f} "
                f"relation={validation['token_relation']:.6f} "
                f"pooled={validation['pooled_direction']:.6f} "
                f"variance={validation['variance']:.6f} "
                f"mse={validation['pointwise_mse']:.6f} "
                f"cross_rel={validation['cross_prompt_relation']:.6f} "
                f"contrastive={validation['cross_prompt_contrastive']:.6f} "
                f"best_objective={'unset' if best_validation_score is None else f'{best_validation_score:.6f}'}",
                flush=True,
            )
            regression_folder, regression_diagnostics = _run_checkpoint_regression(
                torch, model_root, output_dir, trainable_adapter, trainable_unet, cfg,
                expected, regression_inputs, regression_runtime, device, dtype, step,
                phase, validation, args.lora_rank, args.lora_alpha, PASS17_LORA_TARGETS,
            )
            last_regression_folder = str(regression_folder)
            if regression_diagnostics["manifold_guard_pass"]:
                selection_score = float(validation["objective"])
                if not math.isfinite(selection_score):
                    print("    checkpoint REJECTED: non-finite validation objective", flush=True)
                elif best_validation_score is None or selection_score < best_validation_score:
                    best_validation_score = selection_score
                    best_path = output_dir / "adapter_best.pt"
                    torch.save({
                        "state_dict": {k: v.detach().cpu() for k, v in trainable_adapter.state_dict().items()},
                        "config": asdict(cfg),
                        "step": step,
                        "phase": phase,
                        "validation_loss": validation["objective"],
                        "validation_score": best_validation_score,
                        "semantic_validation_score": validation["semantic_score"],
                        "validation_components": validation,
                        "conditioning_diagnostics": regression_diagnostics,
                        "selection_metric": "combined_objective_with_manifold_guard",
                        "mitsua_unet_adaptation": "none",
                        "mitsua_unet_frozen": True,
                    }, best_path)
                    print(
                        f"    best checkpoint accepted by manifold guard: step={step} "
                        f"objective={best_validation_score:.6f} semantic={validation['semantic_score']:.6f}",
                        flush=True,
                    )
            else:
                print(
                    f"    checkpoint REJECTED by conditioning-manifold guard: {regression_folder}",
                    flush=True,
                )
            save_training_checkpoint(
                torch, state_path, expected, trainable_adapter, trainable_unet, optimizer,
                step, recent_losses, best_validation_score,
            )
        else:
            last_regression_folder = str(completed_regression)
            print(
                f"Cinter Pass 19 resume verification: checkpoint {step} visual regression already complete: "
                f"{completed_regression}",
                flush=True,
            )

    while step < args.steps:
        epoch += 1
        for hidden_cpu, mask_cpu, latents_cpu, sample_ids in iter_cache_batches(
            torch, train_shards, args.batch_size, True, args.seed + epoch
        ):
            if step >= args.steps:
                break
            phase = _set_training_phase(
                step, args.bridge_only_steps, optimizer, lora_parameters,
                args.lr, args.refine_bridge_lr, args.lora_lr,
            )
            if phase != last_phase:
                print(
                    f"Cinter adapter training: phase transition at step {step}: {last_phase} -> {phase} "
                    f"(bridge_lr={optimizer.param_groups[0]['lr']} lora_lr={optimizer.param_groups[1]['lr']})",
                    flush=True,
                )
                last_phase = phase
            try:
                texts = [train_captions[sid] for sid in sample_ids]
            except KeyError as exc:
                fail(f"Training cache sample is absent from its manifest: {exc}")
            hidden = hidden_cpu.to(device=device, dtype=torch.float32)
            mask = mask_cpu.to(device=device)
            latents = latents_cpu.to(device=device, dtype=dtype)
            teacher_conditioning, teacher_token_mask = semantic_teacher_conditioning_and_mask(
                torch, teacher_tokenizer, teacher_encoder, texts, device
            )
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, scheduler.config.num_train_timesteps,
                (latents.shape[0],), device=device, dtype=torch.long,
            )
            noisy = scheduler.add_noise(latents, noise, timesteps)
            predicted, student_conditioning = training_model(noisy, timesteps, hidden, mask)
            prediction_type = getattr(scheduler.config, "prediction_type", "epsilon")
            if prediction_type == "epsilon":
                target = noise
            elif prediction_type == "v_prediction":
                target = scheduler.get_velocity(latents, noise, timesteps)
            else:
                fail(f"Unsupported Mitsua scheduler prediction_type: {prediction_type!r}")
            diffusion_loss = torch.nn.functional.mse_loss(predicted.float(), target.float())
            geometry = semantic_geometry_losses(
                torch, student_conditioning, teacher_conditioning, teacher_token_mask,
                args.contrastive_temperature
            )
            semantic_score = semantic_geometry_score(
                geometry,
                args.token_cosine_weight,
                args.token_relation_weight,
                args.pooled_direction_weight,
                args.variance_weight,
                args.pointwise_mse_weight,
                args.cross_prompt_relation_weight,
                args.cross_prompt_contrastive_weight,
            )
            loss = semantic_score + args.diffusion_weight * diffusion_loss
            optimizer.zero_grad(set_to_none=True)
            lora_before_update = None
            if phase == "bridge_plus_lora_refine" and not lora_first_update_verified:
                lora_before_update = conditioning_lora_parameter_copy(torch, trainable_unet)
            loss.backward()
            if phase == "bridge_plus_lora_refine" and not lora_first_update_verified:
                verification = conditioning_lora_verification_snapshot(torch, trainable_unet, optimizer)
                if not math.isfinite(verification["grad_norm"]) or verification["grad_norm"] <= 0.0:
                    fail(
                        "Pass 17a LoRA verification FAILED: Mitsua K/V LoRA gradient norm is zero/non-finite "
                        f"at step {step + 1} (grad_norm={verification['grad_norm']})"
                    )
            grad_parameters = list(trainable_adapter.parameters()) + [p for p in lora_parameters if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(grad_parameters, args.max_grad_norm)
            optimizer.step()
            if phase == "bridge_plus_lora_refine" and not lora_first_update_verified:
                assert lora_before_update is not None
                update_norm = conditioning_lora_update_norm(torch, lora_before_update, trainable_unet)
                verification = conditioning_lora_verification_snapshot(torch, trainable_unet, optimizer)
                if not math.isfinite(update_norm) or update_norm <= 0.0:
                    fail(
                        "Pass 17a LoRA verification FAILED: Mitsua K/V LoRA optimizer update is zero/non-finite "
                        f"at step {step + 1} (update_norm={update_norm})"
                    )
                effective = conditioning_lora_effective_weight_stats(torch, trainable_unet)
                if (
                    not math.isfinite(effective["mean_effective_weight_rms"])
                    or effective["mean_effective_weight_rms"] <= 0.0
                    or effective["max_effective_weight_abs"] <= 0.0
                ):
                    fail(
                        "Pass 17a LoRA verification FAILED: optimizer updated tensors but effective K/V delta matrix is zero/non-finite "
                        f"at step {step + 1} (rms={effective['mean_effective_weight_rms']} "
                        f"max={effective['max_effective_weight_abs']})"
                    )
                probe = conditioning_lora_unet_ab_probe(
                    torch, trainable_unet, noisy, timesteps, student_conditioning, dtype
                )
                print(
                    "Cinter Pass 17a LoRA first update: PASS "
                    f"step={step + 1} grad_norm={verification['grad_norm']:.9g} "
                    f"update_norm={update_norm:.9g} "
                    f"effective_weight_rms={effective['mean_effective_weight_rms']:.9g} "
                    f"effective_weight_max={effective['max_effective_weight_abs']:.9g}",
                    flush=True,
                )
                if probe["output_delta_rms"] > 0.0 and math.isfinite(probe["output_delta_rms"]):
                    ratio = probe["output_delta_rms"] / max(probe["base_output_rms"], 1e-12)
                    print(
                        "Cinter Pass 17a LoRA U-Net A/B contribution: PASS "
                        f"step={step + 1} output_delta_rms={probe['output_delta_rms']:.9g} "
                        f"output_delta_max={probe['output_delta_max']:.9g} "
                        f"base_output_rms={probe['base_output_rms']:.9g} ratio={ratio:.9g}",
                        flush=True,
                    )
                    lora_forward_contribution_verified = True
                else:
                    print(
                        "Cinter Pass 17a LoRA U-Net A/B contribution: BELOW OUTPUT PRECISION "
                        f"step={step + 1} output_delta_rms={probe['output_delta_rms']:.9g} "
                        f"output_delta_max={probe['output_delta_max']:.9g}; "
                        "effective K/V delta is non-zero, so training continues and will be re-probed",
                        flush=True,
                    )
                lora_first_update_verified = True
            step += 1
            if (
                phase == "bridge_plus_lora_refine"
                and lora_first_update_verified
                and not lora_forward_contribution_verified
                and step % 25 == 0
            ):
                effective = conditioning_lora_effective_weight_stats(torch, trainable_unet)
                probe = conditioning_lora_unet_ab_probe(
                    torch, trainable_unet, noisy, timesteps, student_conditioning, dtype
                )
                if (
                    not math.isfinite(effective["mean_effective_weight_rms"])
                    or effective["mean_effective_weight_rms"] <= 0.0
                ):
                    fail(
                        "Pass 17a LoRA verification FAILED: effective K/V delta became zero/non-finite "
                        f"at step {step} (rms={effective['mean_effective_weight_rms']})"
                    )
                if probe["output_delta_rms"] > 0.0 and math.isfinite(probe["output_delta_rms"]):
                    ratio = probe["output_delta_rms"] / max(probe["base_output_rms"], 1e-12)
                    print(
                        "Cinter Pass 17a LoRA U-Net A/B contribution: PASS "
                        f"step={step} output_delta_rms={probe['output_delta_rms']:.9g} "
                        f"output_delta_max={probe['output_delta_max']:.9g} "
                        f"base_output_rms={probe['base_output_rms']:.9g} ratio={ratio:.9g}",
                        flush=True,
                    )
                    lora_forward_contribution_verified = True
                else:
                    print(
                        "Cinter Pass 17a LoRA U-Net A/B contribution: STILL BELOW OUTPUT PRECISION "
                        f"step={step} effective_weight_rms={effective['mean_effective_weight_rms']:.9g}",
                        flush=True,
                    )
            loss_value = float(loss.detach().cpu())
            recent_losses.append(loss_value)
            if len(recent_losses) > 1000:
                recent_losses = recent_losses[-1000:]

            do_validate = step % args.validate_every == 0 or step == args.steps
            if do_validate:
                validation = validation_loss(
                    torch, training_model, scheduler, validation_shards, validation_captions,
                    teacher_tokenizer, teacher_encoder, device, dtype, args.batch_size,
                    args.validation_batches, args.seed + 100000 + step,
                    args.diffusion_weight,
                    args.token_cosine_weight,
                    args.token_relation_weight,
                    args.pooled_direction_weight,
                    args.variance_weight,
                    args.pointwise_mse_weight,
                    args.cross_prompt_relation_weight,
                    args.cross_prompt_contrastive_weight,
                    args.contrastive_temperature,
                )
                last_validation_score = validation["semantic_score"]
                last_validation_objective = validation["objective"]
                print(
                    f"  validation step={step} phase={phase} "
                    f"semantic={validation['semantic_score']:.6f} objective={validation['objective']:.6f} "
                    f"diffusion={validation['diffusion']:.6f} "
                    f"token_cos={validation['token_cosine']:.6f} "
                    f"relation={validation['token_relation']:.6f} "
                    f"pooled={validation['pooled_direction']:.6f} "
                    f"variance={validation['variance']:.6f} "
                    f"mse={validation['pointwise_mse']:.6f} "
                    f"cross_rel={validation['cross_prompt_relation']:.6f} "
                    f"contrastive={validation['cross_prompt_contrastive']:.6f} "
                    f"best_objective={'unset' if best_validation_score is None else f'{best_validation_score:.6f}'}", flush=True
                )
                # Persist the resumable training state before rendering. If a visual
                # regression is interrupted or fails, rerunning resumes from this exact
                # validation checkpoint rather than repeating the preceding 250 steps.
                save_training_checkpoint(
                    torch, state_path, expected, trainable_adapter, trainable_unet, optimizer,
                    step, recent_losses, best_validation_score,
                )
                regression_folder, regression_diagnostics = _run_checkpoint_regression(
                    torch, model_root, output_dir, trainable_adapter, trainable_unet, cfg,
                    expected, regression_inputs, regression_runtime, device, dtype, step,
                    phase, validation, args.lora_rank, args.lora_alpha, PASS17_LORA_TARGETS,
                )
                last_regression_folder = str(regression_folder)
                if regression_diagnostics["manifold_guard_pass"]:
                    selection_score = float(validation["objective"])
                    if not math.isfinite(selection_score):
                        print("    checkpoint REJECTED: non-finite validation objective", flush=True)
                    elif best_validation_score is None or selection_score < best_validation_score:
                        best_validation_score = selection_score
                        best_path = output_dir / "adapter_best.pt"
                        torch.save({
                            "state_dict": {k: v.detach().cpu() for k, v in trainable_adapter.state_dict().items()},
                            "config": asdict(cfg),
                            "step": step,
                            "phase": phase,
                            "validation_loss": validation["objective"],
                            "validation_score": best_validation_score,
                            "semantic_validation_score": validation["semantic_score"],
                            "validation_components": validation,
                            "conditioning_diagnostics": regression_diagnostics,
                            "selection_metric": "combined_objective_with_manifold_guard",
                            "mitsua_unet_adaptation": "none",
                            "mitsua_unet_frozen": True,
                        }, best_path)
                        print(f"    best checkpoint accepted by manifold guard: step={step} objective={best_validation_score:.6f} semantic={validation['semantic_score']:.6f}", flush=True)
                else:
                    print(f"    checkpoint REJECTED by conditioning-manifold guard: {regression_folder}", flush=True)
                save_training_checkpoint(
                    torch, state_path, expected, trainable_adapter, trainable_unet, optimizer,
                    step, recent_losses, best_validation_score,
                )

            do_log = step == 1 or step % args.log_every == 0 or step == args.steps
            if do_log:
                elapsed = max(time.monotonic() - started, 1e-9)
                done_this_run = step - start_step
                rate = done_this_run / elapsed if done_this_run else 0.0
                remaining = args.steps - step
                eta = remaining / rate if rate > 0 else float("inf")
                mean_100 = sum(recent_losses[-100:]) / min(100, len(recent_losses))
                print(
                    f"Cinter adapter train: step={step}/{args.steps} phase={phase} "
                    f"loss={loss_value:.6f} mean100={mean_100:.6f} "
                    f"semantic={float(semantic_score.detach().cpu()):.6f} "
                    f"cross_rel={float(geometry['cross_prompt_relation'].detach().cpu()):.6f} "
                    f"contrastive={float(geometry['cross_prompt_contrastive'].detach().cpu()):.6f} "
                    f"diff={float(diffusion_loss.detach().cpu()):.6f} "
                    f"token_cos={float(geometry['token_cosine'].detach().cpu()):.6f} "
                    f"relation={float(geometry['token_relation'].detach().cpu()):.6f} "
                    f"rate={rate:.3f} step/s elapsed={format_duration(elapsed)} "
                    f"eta={format_duration(eta)}",
                    flush=True,
                )

            do_checkpoint = step % args.checkpoint_every == 0 or step == args.steps
            if do_checkpoint:
                save_training_checkpoint(
                    torch, state_path, expected, trainable_adapter, trainable_unet, optimizer,
                    step, recent_losses, best_validation_score,
                )
                progress = {
                    "schema": TRAINING_SCHEMA,
                    "status": "training" if step < args.steps else "trained",
                    "step": step,
                    "steps": args.steps,
                    "phase": phase,
                    "last_loss": loss_value,
                    "mean_last_100_loss": sum(recent_losses[-100:]) / min(100, len(recent_losses)),
                    "last_validation_objective": last_validation_objective,
                    "last_validation_score": last_validation_score,
                    "best_validation_score": best_validation_score,
                    "last_regression_folder": last_regression_folder,
                    "cuda_gpu_count": gpu_count,
                    "device": device,
                    "objective": "pass19_large_native_target_connector_frozen_mitsua",
                    "selection_metric": "combined_objective_with_manifold_guard",
                    "semantic_teacher_runtime_dependency": False,
                }
                atomic_write_json(output_dir / "training_progress.json", progress)

            del hidden, mask, latents, teacher_conditioning, noise, timesteps, noisy
            del predicted, student_conditioning, target, loss, diffusion_loss, semantic_score, geometry

    weights = output_dir / "adapter.pt"
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in trainable_adapter.state_dict().items()},
        "config": asdict(cfg),
    }, weights)
    final_loss = recent_losses[-1]
    metadata = {
        **expected,
        "status": "trained",
        "training_device": device,
        "cuda_gpu_count": gpu_count,
        "multi_gpu": bool(device == "cuda" and gpu_count > 1 and not args.single_gpu),
        "final_loss": final_loss,
        "mean_last_100_loss": sum(recent_losses[-100:]) / min(100, len(recent_losses)),
        "last_validation_objective": last_validation_objective,
        "last_validation_score": last_validation_score,
        "best_validation_score": best_validation_score,
        "weights": weights.name,
        "weights_sha256": sha256(weights),
        "conditioning_lora": None,
        "mitsua_unet_adaptation": "none",
        "mitsua_unet_frozen": True,
        "training_objective": "pass19_large_native_target_connector_frozen_mitsua_v1",
        "selection_metric": "manifold_safe_combined_objective",
        "semantic_regression_directory": "regression_checkpoints",
        "semantic_regression_visual_gate": True,
        "semantic_teacher_runtime_dependency": False,
        "best_weights": "adapter_best.pt" if (output_dir / "adapter_best.pt").is_file() else None,
        "frozen": {
            "pleias": True,
            "mitsua_unet_base": True,
            "mitsua_vae": True,
            "mitsua_cross_attention_lora": False,
        },
        "final_runtime_openclip_dependency": False,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write_json(output_dir / "adapter_metadata.json", metadata)
    if state_path.exists():
        state_path.unlink()
    print("Cinter adapter training: PASS")
    print(f"  weights: {weights}")
    print(f"  metadata: {output_dir / 'adapter_metadata.json'}")
    print(f"  final loss: {final_loss:.6f}")
    if best_validation_score is not None:
        print(f"  best semantic validation score: {best_validation_score:.6f}")
    print(f"  regression checkpoints: {output_dir / 'regression_checkpoints'}")





def _iter_jsonl_rows_with_raw(path: Path):
    """Stream non-empty JSONL rows while preserving exact line bytes for prefix verification."""
    with path.open("rb") as handle:
        line_no = 0
        for raw in handle:
            line_no += 1
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped.decode("utf-8"))
            except Exception as exc:
                fail(f"Invalid JSONL at {path}:{line_no}: {exc}")
            if not isinstance(row, dict):
                fail(f"Expected JSON object at {path}:{line_no}")
            yield row, stripped


def _manifest_count(path: Path) -> int:
    count = 0
    with path.open("rb") as handle:
        for raw in handle:
            if raw.strip():
                count += 1
    return count


def _prefix_digest(path: Path, count: int) -> str:
    h = hashlib.sha256()
    seen = 0
    for _row, raw in _iter_jsonl_rows_with_raw(path):
        if seen >= count:
            break
        h.update(raw); h.update(b"\n")
        seen += 1
    if seen != count:
        fail(f"Manifest prefix shorter than expected: {path} expected={count} found={seen}")
    return h.hexdigest()


def _resolve_lavibridge_source_image(row: dict[str, Any], manifest: Path, pd12m_root: Path) -> Path:
    """Resolve a frozen PD12M manifest image path against the corpus root.

    PD12M stage manifests intentionally keep source image paths relative (for example
    ``images/ab/cd/<sha>.jpg``) so the manifests remain relocatable and their frozen
    hashes remain stable.  Never resolve those paths against the process CWD.
    """
    raw = str(row.get("image") or "").strip()
    if not raw:
        fail(f"LaVi-Bridge cache row missing image path in {manifest}: id={row.get('id') or row.get('source_id')!r}")
    source = Path(raw)
    attempts: list[Path] = []
    if source.is_absolute():
        attempts.append(source)
    else:
        # Canonical PD12M contract: image paths in the frozen stage manifests are
        # relative to the PD12M corpus root, not to CWD or to the manifest folder.
        attempts.append((pd12m_root / source).resolve())
        # Keep one explicit secondary interpretation for older manifests that may
        # have been emitted relative to the manifest file itself.
        attempts.append((manifest.parent / source).resolve())
    for candidate in attempts:
        if candidate.is_file():
            return candidate
    attempted = "; ".join(str(x) for x in attempts)
    fail(
        "LaVi-Bridge source image missing after deterministic PD12M path resolution: "
        f"id={row.get('id') or row.get('source_id')!r} manifest={manifest} raw_image={raw!r} "
        f"pd12m_root={pd12m_root} attempted=[{attempted}]"
    )


def _lavibridge_latent_signature(model_root: Path, manifest: Path, split: str, resolution: int, shard_size: int, pd12m_root: Path) -> dict[str, Any]:
    contract, _cfg = load_contract_and_config(model_root)
    return {
        "schema": LAVIBRIDGE_LATENT_CACHE_SCHEMA,
        "cache_format_version": LAVIBRIDGE_LATENT_CACHE_FORMAT_VERSION,
        "split": split,
        "manifest": str(manifest.resolve()),
        "manifest_sha256": sha256(manifest),
        "source_contract_sha256": sha256(cinter_paths(model_root)["contract"]),
        "mitsua_revision": contract["sources"]["mitsua"]["revision"],
        "resolution": int(resolution),
        "cache_shard_size": int(shard_size),
        "latent_storage_dtype": "float16",
        "latent_source": "mitsua_vae_latent_mean",
        "latent_scale": 0.18215,
        "contents": "ids+captions+latents; Pleias is intentionally live for language-LoRA training",
        "source_image_root": str(pd12m_root.resolve()),
    }


def _seed_lavibridge_stage_split_from_previous(
    torch: Any,
    previous_split_dir: Path,
    target_split_dir: Path,
    target_manifest: Path,
    expected: dict[str, Any],
) -> tuple[int, list[dict[str, Any]], str]:
    """Hard-link an exact verified prefix from the previous cache stage.

    This is intentionally fail-loud: staged caches live on the same volume and must use
    hard links. Silently copying hundreds of GB would violate the incremental-cache contract.
    """
    meta_path = previous_split_dir / "cache_metadata.json"
    if not meta_path.is_file():
        return 0, [], hashlib.sha256().hexdigest()
    previous = load_json(meta_path)
    if previous.get("schema") != LAVIBRIDGE_LATENT_CACHE_SCHEMA or previous.get("status") != "complete":
        fail(f"Previous LaVi-Bridge cache stage is not a completed latent-only cache: {previous_split_dir}")
    completed = int(previous.get("sample_count", 0))
    if completed <= 0:
        return 0, [], hashlib.sha256().hexdigest()
    expected_digest = str(previous.get("row_prefix_sha256") or "")
    actual_digest = _prefix_digest(target_manifest, completed)
    if not expected_digest or actual_digest != expected_digest:
        fail(
            f"LaVi-Bridge staged-cache prefix mismatch for {target_manifest}: "
            f"previous={expected_digest!r} target_prefix={actual_digest!r}. "
            "The deterministic pair prefix changed; refusing to reuse cache shards."
        )
    target_split_dir.mkdir(parents=True, exist_ok=True)
    shards = previous.get("shards")
    if not isinstance(shards, list) or not shards:
        fail(f"Previous LaVi-Bridge cache metadata has no shards: {meta_path}")
    linked: list[dict[str, Any]] = []
    for shard in shards:
        if not isinstance(shard, dict):
            fail(f"Invalid previous cache shard metadata: {meta_path}")
        src = previous_split_dir / str(shard.get("file") or "")
        dst = target_split_dir / src.name
        if not src.is_file():
            fail(f"Previous cache shard missing: {src}")
        if dst.exists():
            # An interrupted attempt may already have linked it. Verify same underlying file when possible.
            try:
                if not os.path.samefile(src, dst):
                    fail(f"Target staged-cache shard already exists but is not the expected hard link: {dst}")
            except OSError as exc:
                fail(f"Could not verify existing staged-cache hard link {dst}: {exc}")
        else:
            try:
                os.link(src, dst)
            except OSError as exc:
                fail(
                    f"Could not hard-link staged cache shard {src} -> {dst}: {exc}. "
                    "Staged cache reuse requires source/target on the same hard-link-capable volume; refusing a full copy."
                )
        linked.append(dict(shard))
    partial = {**expected, "status": "partial", "sample_count": completed, "shards": linked, "row_prefix_sha256": actual_digest}
    atomic_write_json(target_split_dir / "cache_metadata.partial.json", partial)
    print(f"Cinter LaVi-Bridge latent cache: REUSE {completed:,} {expected['split']} samples via {len(linked):,} hard-linked shards", flush=True)
    return completed, linked, actual_digest


def _build_lavibridge_latent_split(
    args: argparse.Namespace,
    *,
    split: str,
    manifest: Path,
    stage_root: Path,
    previous_stage_root: Path | None,
    model_root: Path,
    device: str,
    torch: Any,
    vae: Any,
    dtype: Any,
) -> None:
    split_dir = stage_root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    pd12m_root = Path(args.pd12m_root)
    if not pd12m_root.is_absolute():
        pd12m_root = (Path.cwd() / pd12m_root).resolve()
    expected = _lavibridge_latent_signature(model_root, manifest, split, args.cache_resolution, args.cache_shard_size, pd12m_root)
    total = _manifest_count(manifest)
    complete_path = split_dir / "cache_metadata.json"
    if complete_path.is_file():
        current = load_json(complete_path)
        keys = ("schema","cache_format_version","split","manifest_sha256","source_contract_sha256","mitsua_revision","resolution","cache_shard_size","latent_storage_dtype","latent_source","latent_scale","source_image_root")
        ok, _detail = metadata_matches(current, expected, keys)
        if ok and current.get("status") == "complete" and int(current.get("sample_count", -1)) == total:
            print(f"Cinter LaVi-Bridge latent cache {split}: CURRENT — {total:,} samples", flush=True)
            return
        fail(f"Existing completed LaVi-Bridge stage cache does not match requested stage; refusing overwrite: {split_dir}")

    partial_path = split_dir / "cache_metadata.partial.json"
    completed = 0
    shards: list[dict[str, Any]] = []
    if partial_path.is_file():
        partial = load_json(partial_path)
        keys = ("schema","cache_format_version","split","manifest_sha256","source_contract_sha256","mitsua_revision","resolution","cache_shard_size","latent_storage_dtype","latent_source","latent_scale","source_image_root")
        ok, detail = metadata_matches(partial, expected, keys)
        if not ok:
            fail(f"Existing partial LaVi-Bridge stage cache is for different inputs: {detail}; {partial_path}")
        completed = int(partial.get("sample_count", 0))
        shards = list(partial.get("shards") or [])
        digest = _prefix_digest(manifest, completed)
        if digest != partial.get("row_prefix_sha256"):
            fail(f"Partial LaVi-Bridge cache prefix digest mismatch: {partial_path}")
        for shard in shards:
            path = split_dir / str(shard.get("file") or "")
            if not path.is_file() or path.stat().st_size <= 0:
                fail(f"Partial LaVi-Bridge cache shard missing/empty: {path}")
        print(f"Cinter LaVi-Bridge latent cache {split}: RESUME {completed:,}/{total:,}", flush=True)
    else:
        live_root = Path(args.cache_root)
        if not live_root.is_absolute(): live_root = (Path.cwd() / live_root).resolve()
        live_root = live_root / "live"
        if live_root.is_dir():
            completed, shards, _digest = _seed_lavibridge_stage_split_from_live(
                torch, live_root, split, split_dir, manifest, expected
            )
        if completed == 0 and previous_stage_root is not None:
            completed, shards, _digest = _seed_lavibridge_stage_split_from_previous(
                torch, previous_stage_root / split, split_dir, manifest, expected
            )

    if completed > total:
        fail(f"Staged LaVi-Bridge cache has more {split} samples than target manifest: {completed:,}>{total:,}")
    # Rebuild the rolling prefix hash deterministically so interruption/resume is exact.
    prefix_hasher = hashlib.sha256()
    iterator = _iter_jsonl_rows_with_raw(manifest)
    skipped = 0
    while skipped < completed:
        try:
            _row, raw = next(iterator)
        except StopIteration:
            fail(f"Manifest ended while restoring cache prefix: {manifest}")
        prefix_hasher.update(raw); prefix_hasher.update(b"\n"); skipped += 1

    started = time.monotonic(); start_completed = completed; shard_index = len(shards)
    pending: list[tuple[dict[str, Any], bytes]] = []

    def flush_pending(batch_rows: list[tuple[dict[str, Any], bytes]]) -> None:
        nonlocal completed, shard_index, shards
        if not batch_rows: return
        latent_parts: list[Any] = []; ids: list[str] = []; captions: list[str] = []
        for batch_start in range(0, len(batch_rows), int(args.cache_batch_size)):
            group = batch_rows[batch_start:batch_start + int(args.cache_batch_size)]
            rows = [x[0] for x in group]
            for row in rows:
                if not str(row.get("caption") or "").strip(): fail(f"LaVi-Bridge cache row missing caption in {manifest}")
                if not str(row.get("id") or row.get("source_id") or "").strip(): fail(f"LaVi-Bridge cache row missing id/source_id in {manifest}")
            resolved_images = [_resolve_lavibridge_source_image(row, manifest, pd12m_root) for row in rows]
            images = torch.stack([image_tensor(torch, str(path), int(args.cache_resolution)) for path in resolved_images]).to(device=device, dtype=dtype)
            with torch.no_grad():
                latents = vae.encode(images).latent_dist.mean * 0.18215
            latent_parts.append(latents.detach().to(device="cpu", dtype=torch.float16))
            ids.extend(str(row.get("id") or row.get("source_id")) for row in rows)
            captions.extend(str(row["caption"]) for row in rows)
            del images, latents
        shard_data = {"format_version": LAVIBRIDGE_LATENT_CACHE_FORMAT_VERSION, "split": split, "ids": ids, "captions": captions, "latents": torch.cat(latent_parts, dim=0)}
        shard_name = f"shard_{shard_index:06d}.pt"; shard_path = split_dir / shard_name; tmp = shard_path.with_suffix(".pt.tmp")
        torch.save(shard_data, tmp); tmp.replace(shard_path)
        info = {"file": shard_name, "samples": len(ids), "sha256": sha256(shard_path), "bytes": shard_path.stat().st_size}
        shards.append(info); completed += len(ids); shard_index += 1
        partial = {**expected, "status": "partial", "sample_count": completed, "shards": shards, "row_prefix_sha256": prefix_hasher.hexdigest()}
        atomic_write_json(partial_path, partial)
        elapsed=max(time.monotonic()-started,1e-9); done=completed-start_completed; rate=done/elapsed if done else 0.0; eta=(total-completed)/rate if rate else float("inf")
        print(f"Cinter LaVi-Bridge latent cache {split}: {completed:,}/{total:,} ({completed/max(total,1)*100:.1f}%) rate={rate:.2f}/s elapsed={format_duration(elapsed)} eta={format_duration(eta)} shards={len(shards):,}", flush=True)

    for row, raw in iterator:
        pending.append((row, raw)); prefix_hasher.update(raw); prefix_hasher.update(b"\n")
        if len(pending) >= int(args.cache_shard_size):
            flush_pending(pending); pending=[]
    if pending: flush_pending(pending)
    if completed != total:
        fail(f"LaVi-Bridge latent cache count mismatch after build: {split} completed={completed:,} expected={total:,}")
    metadata = {**expected, "status": "complete", "sample_count": total, "shards": shards, "row_prefix_sha256": prefix_hasher.hexdigest(), "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(complete_path, metadata)
    if partial_path.exists(): partial_path.unlink()
    print(f"Cinter LaVi-Bridge latent cache {split}: PASS — {total:,} samples", flush=True)


def build_lavibridge_latent_stage_cache(args: argparse.Namespace, stage_manifest_dir: Path, stage_count: int, previous_stage_count: int | None) -> Path:
    """Build/reuse the latent-only cache for one deterministic dataset stage."""
    try:
        import torch
        from diffusers import AutoencoderKL
    except Exception as exc:
        fail(f"LaVi-Bridge staged-cache dependencies unavailable: {exc}")
    model_root = Path(args.root).resolve(); paths = cinter_paths(model_root)
    base = Path(args.cache_root)
    if not base.is_absolute(): base=(Path.cwd()/base).resolve()
    stage_root = base / "stages" / f"{stage_count:08d}"
    previous_root = None if previous_stage_count is None else base / "stages" / f"{previous_stage_count:08d}"
    device=select_device(torch,args.device); dtype=runtime_dtype(torch,device)
    print(f"Cinter LaVi-Bridge staged latent cache: target={stage_count:,} stage={stage_root}",flush=True)
    vae=AutoencoderKL.from_pretrained(str(paths["mitsua"]),subfolder="vae",local_files_only=True,torch_dtype=dtype,use_safetensors=False)
    vae.requires_grad_(False); vae.eval().to(device)
    try:
        _build_lavibridge_latent_split(args,split="train",manifest=stage_manifest_dir/"train.jsonl",stage_root=stage_root,previous_stage_root=previous_root,model_root=model_root,device=device,torch=torch,vae=vae,dtype=dtype)
        _build_lavibridge_latent_split(args,split="validation",manifest=stage_manifest_dir/"validation.jsonl",stage_root=stage_root,previous_stage_root=previous_root,model_root=model_root,device=device,torch=torch,vae=vae,dtype=dtype)
    finally:
        del vae
        if device=="cuda": torch.cuda.empty_cache()
    return stage_root


def parse_positive_int_csv(value: str, label: str) -> list[int]:
    try: values=[int(x.strip()) for x in str(value).split(",") if x.strip()]
    except Exception as exc: fail(f"Invalid {label}: {value!r}: {exc}")
    if not values or any(x<1 for x in values): fail(f"{label} requires comma-separated positive integers")
    if values != sorted(set(values)): fail(f"{label} must be strictly increasing with no duplicates: {values}")
    return values


def _latest_pass33_checkpoint(stage_output: Path) -> Path | None:
    complete=stage_output/"adapter.pt"
    if complete.is_file(): return complete
    candidates=[]
    for path in stage_output.glob("checkpoint_*.pt"):
        try: step=int(path.stem.split("_")[-1]); candidates.append((step,path))
        except Exception: continue
    return max(candidates,key=lambda x:x[0])[1] if candidates else None


def lavibridge_autopilot_command(args: argparse.Namespace) -> None:
    """Continuously train staged LaVi-Bridge data, using the last ready stage while waiting."""
    from cinter_ella_train import train_lavibridge_diffusion

    stages = parse_positive_int_csv(args.stages, "--stages")
    per_stage = int(args.train_steps_per_stage)
    wait_extra_steps = int(args.wait_extra_steps)
    if per_stage < 1:
        fail("--train-steps-per-stage must be positive")
    if wait_extra_steps < 1:
        fail("--wait-extra-steps must be positive")

    output_base = Path(args.output)
    if not output_base.is_absolute():
        output_base = (Path.cwd() / output_base).resolve()
    output_base.mkdir(parents=True, exist_ok=True)
    resume_override = Path(args.resume).resolve() if getattr(args, "resume", None) else None

    pd12m_root = Path(args.pd12m_root)
    if not pd12m_root.is_absolute():
        pd12m_root = (Path.cwd() / pd12m_root).resolve()
    ingestion_db = pd12m_root / "state" / "ingestion.sqlite"

    def checkpoint_step(path: Path | None) -> int:
        if path is None or not path.is_file():
            return 0
        try:
            import torch
            payload = torch.load(path, map_location="cpu", weights_only=False)
            return int(payload.get("step") or 0)
        except Exception as exc:
            fail(f"Could not inspect staged training checkpoint {path}: {exc}")

    def accepted_count() -> int:
        if not ingestion_db.is_file():
            fail(f"PD12M ingestion database missing: {ingestion_db}")
        with sqlite3.connect(str(ingestion_db), timeout=60.0) as connection:
            row = connection.execute("SELECT COUNT(*) FROM accepted").fetchone()
        return int(row[0] if row else 0)

    def run_training(cache_root: Path, stage_output: Path, resume: Path | None,
                     target_step: int, seed_index: int, label: str) -> Path:
        train_args = argparse.Namespace(**vars(args))
        train_args.cache_root = str(cache_root)
        train_args.output = str(stage_output)
        train_args.resume = None if resume is None else str(resume)
        train_args.reset_resume_best = bool(resume is not None and not _latest_pass33_checkpoint(stage_output))
        train_args.steps = int(target_step)
        train_args.batch_size = int(args.batch_size)
        train_args.grad_accum = int(args.grad_accum)
        train_args.adapter_lr = float(args.adapter_lr)
        train_args.language_lora_lr = float(args.language_lora_lr)
        train_args.vision_lora_lr = float(args.vision_lora_lr)
        train_args.hidden_dim = int(args.hidden_dim)
        train_args.language_lora_rank = int(args.language_lora_rank)
        train_args.language_lora_alpha = float(args.language_lora_alpha)
        train_args.vision_lora_rank = int(args.vision_lora_rank)
        train_args.vision_lora_alpha = float(args.vision_lora_alpha)
        train_args.weight_decay = float(args.weight_decay)
        train_args.max_grad_norm = float(args.max_grad_norm)
        train_args.seed = int(args.seed) + int(seed_index)
        train_args.log_every = int(args.log_every)
        train_args.validate_every = int(args.validate_every)
        train_args.validation_batches = int(args.validation_batches)
        train_args.checkpoint_every = int(args.checkpoint_every)
        train_args.visual_every = int(args.visual_every)
        train_args.verify_cache_hashes = bool(args.verify_cache_hashes)
        print(f"{label}: TRAIN -> cumulative step {target_step:,} using {cache_root}", flush=True)
        train_lavibridge_diffusion(train_args)
        final_checkpoint = stage_output / "adapter.pt"
        if not final_checkpoint.is_file():
            fail(f"Training completed without final checkpoint: {final_checkpoint}")
        return final_checkpoint

    previous_stage_count = None
    previous_stage_cache = None
    previous_checkpoint = resume_override
    previous_step = checkpoint_step(resume_override)

    print("Cinter LaVi-Bridge AUTOPILOT: START", flush=True)
    print(f"  stages: {', '.join(f'{x:,}' for x in stages)}", flush=True)
    print(f"  training: {per_stage:,} optimizer steps per new dataset stage", flush=True)
    print(f"  wait training: +{wait_extra_steps:,} steps on the largest ready stage while the next dataset milestone is unavailable", flush=True)
    print("  behavior: train -> checkpoint/visuals -> keep GPU busy on current corpus while waiting -> advance automatically", flush=True)

    for index, stage_count in enumerate(stages):
        # If a larger requested corpus is not downloaded yet, do useful optimization on
        # the largest completed stage instead of exiting or idling.  The extra steps are
        # cumulative: the next dataset stage still receives a full per_stage block.
        if index > 0:
            while accepted_count() < stage_count:
                if previous_stage_count is None or previous_stage_cache is None or previous_checkpoint is None:
                    fail(f"Cannot wait-train for {stage_count:,}: no previous completed stage is available")
                accepted = accepted_count()
                wait_output = output_base / "stages" / f"{previous_stage_count:08d}"
                current = _latest_pass33_checkpoint(wait_output) or previous_checkpoint
                current_step = checkpoint_step(current)
                target_step = current_step + wait_extra_steps
                print(
                    f"\nCinter AUTOPILOT WAIT: next stage {stage_count:,} not ready "
                    f"({accepted:,}/{stage_count:,} accepted). Continuing {previous_stage_count:,} "
                    f"for +{wait_extra_steps:,} steps instead of idling.",
                    flush=True,
                )
                previous_checkpoint = run_training(
                    previous_stage_cache, wait_output, current, target_step, index - 1,
                    f"Cinter AUTOPILOT wait-train {previous_stage_count:,}",
                )
                previous_step = checkpoint_step(previous_checkpoint) or target_step
                atomic_write_json(
                    wait_output / "stage_extended.json",
                    {
                        "schema": "cinterforge.cinter-lavibridge-autopilot-extension.v1",
                        "pair_count": previous_stage_count,
                        "waiting_for_pair_count": stage_count,
                        "extended_to_step": previous_step,
                        "checkpoint": str(previous_checkpoint),
                        "accepted_after_block": accepted_count(),
                        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                )

        print(f"\nCinter AUTOPILOT stage {index+1}/{len(stages)}: {stage_count:,} pairs — PREPARE", flush=True)
        pair_args = argparse.Namespace(**vars(args))
        pair_args.pair_count = stage_count
        manifest_dir = prepare_pd12m_pair_stage(pair_args)
        stage_cache = build_lavibridge_latent_stage_cache(args, manifest_dir, stage_count, previous_stage_count)
        stage_output = output_base / "stages" / f"{stage_count:08d}"
        stage_output.mkdir(parents=True, exist_ok=True)

        current = _latest_pass33_checkpoint(stage_output)
        complete_marker = stage_output / "stage_complete.json"
        if complete_marker.is_file() and (stage_output / "adapter.pt").is_file():
            current_for_step = current or (stage_output / "adapter.pt")
            existing_step = checkpoint_step(current_for_step)
            print(
                f"Cinter AUTOPILOT stage {stage_count:,}: COMPLETE — latest step={existing_step:,}; moving on",
                flush=True,
            )
            previous_checkpoint = stage_output / "adapter.pt"
            previous_step = checkpoint_step(previous_checkpoint) or existing_step
            previous_stage_count = stage_count
            previous_stage_cache = stage_cache
            continue

        # Every newly introduced dataset size gets a full per_stage optimization block,
        # even if the preceding stage accumulated extra wait-training steps.
        stage_start_step = previous_step
        final_step = stage_start_step + per_stage
        resume = current or previous_checkpoint
        if current is not None:
            existing_step = checkpoint_step(current)
            if existing_step >= final_step and (stage_output / "adapter.pt").is_file():
                print(f"Cinter AUTOPILOT stage {stage_count:,}: TRAINING CURRENT — step={existing_step:,}; moving on", flush=True)
                atomic_write_json(stage_output / "stage_complete.json", {
                    "schema": "cinterforge.cinter-lavibridge-autopilot-stage.v1",
                    "pair_count": stage_count,
                    "final_step": existing_step,
                    "cache_root": str(stage_cache),
                    "checkpoint": str(stage_output / "adapter.pt"),
                    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                })
                previous_checkpoint = stage_output / "adapter.pt"
                previous_step = checkpoint_step(previous_checkpoint) or existing_step
                previous_stage_count = stage_count
                previous_stage_cache = stage_cache
                continue

        final_checkpoint = run_training(
            stage_cache, stage_output, resume, final_step, index,
            f"Cinter AUTOPILOT stage {stage_count:,}",
        )
        actual_final_step = checkpoint_step(final_checkpoint) or final_step
        atomic_write_json(stage_output / "stage_complete.json", {
            "schema": "cinterforge.cinter-lavibridge-autopilot-stage.v1",
            "pair_count": stage_count,
            "final_step": actual_final_step,
            "cache_root": str(stage_cache),
            "checkpoint": str(final_checkpoint),
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        previous_checkpoint = final_checkpoint
        previous_step = actual_final_step
        previous_stage_count = stage_count
        previous_stage_cache = stage_cache
        print(f"Cinter AUTOPILOT stage {stage_count:,}: PASS — automatically continuing", flush=True)

    print("Cinter LaVi-Bridge AUTOPILOT: PASS — all requested cache/training stages complete", flush=True)


LAVIBRIDGE_LIVE_CACHE_SCHEMA = "cinterforge.cinter-lavibridge-live-cache.v1"


def _live_cache_state_path(live_root: Path) -> Path:
    return live_root / "live_state.json"


def _live_cache_default_state(args: argparse.Namespace, model_root: Path, pd12m_root: Path) -> dict[str, Any]:
    contract, _cfg = load_contract_and_config(model_root)
    return {
        "schema": LAVIBRIDGE_LIVE_CACHE_SCHEMA,
        "status": "partial",
        "target_count": int(args.target_count),
        "pd12m_root": str(pd12m_root.resolve()),
        "source_contract_sha256": sha256(cinter_paths(model_root)["contract"]),
        "mitsua_revision": contract["sources"]["mitsua"]["revision"],
        "resolution": int(args.cache_resolution),
        "cache_shard_size": int(args.cache_shard_size),
        "latent_storage_dtype": "float16",
        "latent_source": "mitsua_vae_latent_mean",
        "latent_scale": 0.18215,
        "pair_seed": int(args.pair_seed),
        "pair_validation_per_10000": int(args.pair_validation_per_10000),
        "last_ordinal": 0,
        "pending": {"train": [], "validation": []},
        "splits": {
            "train": {"sample_count": 0, "shards": []},
            "validation": {"sample_count": 0, "shards": []},
        },
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }



def _adopt_largest_stage_into_live_state(
    args: argparse.Namespace,
    state: dict[str, Any],
    live_root: Path,
) -> dict[str, Any]:
    """Seed a new live cache from the largest compatible completed staged cache."""
    stages_root = live_root.parent / "stages"
    if not stages_root.is_dir():
        return state
    candidates: list[tuple[int, Path]] = []
    for path in stages_root.iterdir():
        if not path.is_dir() or not path.name.isdigit():
            continue
        count = int(path.name)
        if count <= int(args.target_count):
            candidates.append((count, path))
    for stage_count, stage_root in sorted(candidates, reverse=True):
        split_meta: dict[str, dict[str, Any]] = {}
        compatible = True
        for split in ("train", "validation"):
            meta_path = stage_root / split / "cache_metadata.json"
            if not meta_path.is_file():
                compatible = False; break
            meta = load_json(meta_path)
            checks = {
                "schema": LAVIBRIDGE_LATENT_CACHE_SCHEMA,
                "status": "complete",
                "source_contract_sha256": state["source_contract_sha256"],
                "mitsua_revision": state["mitsua_revision"],
                "resolution": state["resolution"],
                "cache_shard_size": state["cache_shard_size"],
                "latent_storage_dtype": state["latent_storage_dtype"],
                "latent_source": state["latent_source"],
                "latent_scale": state["latent_scale"],
                "source_image_root": state["pd12m_root"],
            }
            if any(meta.get(k) != v for k, v in checks.items()):
                compatible = False; break
            split_meta[split] = meta
        if not compatible:
            continue
        for split in ("train", "validation"):
            meta = split_meta[split]
            manifest_path = Path(str(meta.get("manifest") or ""))
            if not manifest_path.is_file():
                compatible = False; break
            iterator = _iter_jsonl_rows_with_raw(manifest_path)
            destination = live_root / split
            destination.mkdir(parents=True, exist_ok=True)
            adopted: list[dict[str, Any]] = []
            for shard in meta.get("shards") or []:
                samples = int(shard.get("samples", 0))
                if samples <= 0:
                    compatible = False; break
                ids: list[str] = []
                for _ in range(samples):
                    try: row, _raw = next(iterator)
                    except StopIteration:
                        compatible = False; break
                    ids.append(str(row.get("id") or row.get("source_id") or ""))
                if not compatible: break
                src = stage_root / split / str(shard.get("file") or "")
                dst = destination / src.name
                if not src.is_file():
                    compatible = False; break
                if dst.exists():
                    try:
                        if not os.path.samefile(src, dst):
                            dst.unlink(); os.link(src, dst)
                    except OSError as exc: fail(f"Could not verify/adopt staged cache into live cache {dst}: {exc}")
                else:
                    try: os.link(src, dst)
                    except OSError as exc: fail(f"Could not hard-link staged cache into live cache {src} -> {dst}: {exc}")
                adopted.append({
                    "file": src.name,
                    "samples": samples,
                    "sha256": str(shard.get("sha256") or sha256(src)),
                    "bytes": int(shard.get("bytes") or src.stat().st_size),
                    "ids_sha256": _ids_digest(ids),
                })
            if not compatible: break
            state["splits"][split] = {"sample_count": int(meta.get("sample_count", 0)), "shards": adopted}
        if not compatible:
            # Any partial hard links are harmless but not committed to state; clean them.
            for split in ("train", "validation"):
                d = live_root / split
                if d.is_dir():
                    for f in d.glob("shard_*.pt"): f.unlink()
            state = _live_cache_default_state(args, Path(args.root).resolve(), Path(state["pd12m_root"]))
            continue
        state["last_ordinal"] = stage_count
        state["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_write_json(_live_cache_state_path(live_root), state)
        print(
            f"Cinter LaVi-Bridge LIVE PREP: adopted completed {stage_count:,}-pair staged cache "
            f"({ _live_cached_total(state):,} cached latents) as live-cache prefix",
            flush=True,
        )
        return state
    return state

def _load_or_initialize_live_cache_state(
    args: argparse.Namespace,
    model_root: Path,
    pd12m_root: Path,
    live_root: Path,
) -> dict[str, Any]:
    path = _live_cache_state_path(live_root)
    desired = _live_cache_default_state(args, model_root, pd12m_root)
    if not path.is_file():
        live_root.mkdir(parents=True, exist_ok=True)
        desired = _adopt_largest_stage_into_live_state(args, desired, live_root)
        atomic_write_json(path, desired)
        return desired
    state = load_json(path)
    keys = (
        "schema", "target_count", "pd12m_root", "source_contract_sha256", "mitsua_revision",
        "resolution", "cache_shard_size", "latent_storage_dtype", "latent_source", "latent_scale",
        "pair_seed", "pair_validation_per_10000",
    )
    for key in keys:
        if state.get(key) != desired.get(key):
            fail(
                "Existing live LaVi-Bridge cache was created with different inputs: "
                f"{key}: stored={state.get(key)!r} requested={desired.get(key)!r}; {path}"
            )
    pending = state.get("pending")
    splits = state.get("splits")
    if not isinstance(pending, dict) or not isinstance(splits, dict):
        fail(f"Invalid live LaVi-Bridge cache state: {path}")
    for split in ("train", "validation"):
        if not isinstance(pending.get(split), list) or not isinstance(splits.get(split), dict):
            fail(f"Invalid live LaVi-Bridge split state {split}: {path}")
        shard_dir = live_root / split
        shard_dir.mkdir(parents=True, exist_ok=True)
        referenced = {str(x.get("file")) for x in splits[split].get("shards", []) if isinstance(x, dict)}
        for shard in splits[split].get("shards", []):
            if not isinstance(shard, dict):
                fail(f"Invalid live cache shard metadata for {split}: {path}")
            file_path = shard_dir / str(shard.get("file") or "")
            if not file_path.is_file() or file_path.stat().st_size <= 0:
                fail(f"Live LaVi-Bridge cache shard missing/empty: {file_path}")
            if bool(getattr(args, "verify_cache_hashes", False)) and sha256(file_path) != shard.get("sha256"):
                fail(f"Live LaVi-Bridge cache shard hash mismatch: {file_path}")
        # Clean only uncommitted orphan shard files left by an interrupted write.
        for file_path in shard_dir.glob("shard_*.pt"):
            if file_path.name not in referenced:
                file_path.unlink()
    return state


def _live_row_split(pd12m: Any, record: dict[str, Any], args: argparse.Namespace) -> str:
    sample_id = str(record.get("id") or "").strip()
    if not sample_id:
        fail("Live LaVi-Bridge row is missing id")
    bucket = pd12m.stable_bucket(sample_id, int(args.pair_seed))
    return "validation" if bucket < int(args.pair_validation_per_10000) else "train"


def _ids_digest(ids: list[str]) -> str:
    h = hashlib.sha256()
    for value in ids:
        h.update(value.encode("utf-8")); h.update(b"\n")
    return h.hexdigest()


def _flush_live_split(
    args: argparse.Namespace,
    *,
    split: str,
    state: dict[str, Any],
    live_root: Path,
    pd12m_root: Path,
    torch: Any,
    vae: Any,
    device: str,
    dtype: Any,
    force: bool,
) -> int:
    pending: list[dict[str, Any]] = state["pending"][split]
    shard_size = int(args.cache_shard_size)
    if not pending or (len(pending) < shard_size and not force):
        return 0
    take = min(len(pending), shard_size)
    rows = pending[:take]
    latent_parts: list[Any] = []
    ids: list[str] = []
    captions: list[str] = []
    for start in range(0, len(rows), int(args.cache_batch_size)):
        group = rows[start:start + int(args.cache_batch_size)]
        records = [json.loads(str(item["record_json"])) for item in group]
        image_paths: list[Path] = []
        for record in records:
            raw_image = str(record.get("image") or "").strip()
            caption = str(record.get("caption") or "").strip()
            sample_id = str(record.get("id") or "").strip()
            if not raw_image or not caption or not sample_id:
                fail(f"Live LaVi-Bridge row is incomplete: id={sample_id!r} image={raw_image!r} caption_len={len(caption)}")
            image_path = (pd12m_root / raw_image).resolve()
            if not image_path.is_file():
                fail(f"Live LaVi-Bridge source image missing: id={sample_id!r} path={image_path}")
            image_paths.append(image_path)
        images = torch.stack([image_tensor(torch, str(path), int(args.cache_resolution)) for path in image_paths]).to(device=device, dtype=dtype)
        with torch.no_grad():
            latents = vae.encode(images).latent_dist.mean * 0.18215
        latent_parts.append(latents.detach().to(device="cpu", dtype=torch.float16))
        ids.extend(str(record["id"]) for record in records)
        captions.extend(str(record["caption"]) for record in records)
        del images, latents
    split_state = state["splits"][split]
    shard_index = len(split_state.get("shards", []))
    shard_dir = live_root / split
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f"shard_{shard_index:06d}.pt"
    shard_path = shard_dir / shard_name
    if shard_path.exists():
        shard_path.unlink()
    tmp = shard_path.with_suffix(".pt.tmp")
    shard_data = {
        "format_version": LAVIBRIDGE_LATENT_CACHE_FORMAT_VERSION,
        "split": split,
        "ids": ids,
        "captions": captions,
        "latents": torch.cat(latent_parts, dim=0),
    }
    torch.save(shard_data, tmp)
    tmp.replace(shard_path)
    info = {
        "file": shard_name,
        "samples": len(ids),
        "sha256": sha256(shard_path),
        "bytes": shard_path.stat().st_size,
        "ids_sha256": _ids_digest(ids),
        "first_ordinal": int(rows[0]["ordinal"]),
        "last_ordinal": int(rows[-1]["ordinal"]),
    }
    split_state.setdefault("shards", []).append(info)
    split_state["sample_count"] = int(split_state.get("sample_count", 0)) + len(ids)
    del pending[:take]
    state["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(_live_cache_state_path(live_root), state)
    return len(ids)


def _live_cached_total(state: dict[str, Any]) -> int:
    return sum(int(state["splits"][split].get("sample_count", 0)) for split in ("train", "validation"))


def _live_pending_total(state: dict[str, Any]) -> int:
    return sum(len(state["pending"][split]) for split in ("train", "validation"))


def lavibridge_live_prep_command(args: argparse.Namespace, *, downloader_process: Any | None = None) -> Path:
    """Tail accepted PD12M rows and make each one LaVi-Bridge training-ready.

    Existing rows are backfilled first. New accepted rows are consumed continuously from
    SQLite while acquisition proceeds. The Mitsua VAE is loaded once on worker_device.
    """
    try:
        import torch
        from diffusers import AutoencoderKL
        import build_cinter_ella_pd12m_corpus as pd12m
    except Exception as exc:
        fail(f"Live LaVi-Bridge prep dependencies unavailable: {exc}")
    model_root = Path(args.root).resolve()
    pd12m_root = Path(args.pd12m_root)
    if not pd12m_root.is_absolute(): pd12m_root = (Path.cwd() / pd12m_root).resolve()
    state_db = pd12m_root / "state" / "ingestion.sqlite"
    if not state_db.is_file(): fail(f"PD12M ingestion database missing: {state_db}")
    cache_base = Path(args.cache_root)
    if not cache_base.is_absolute(): cache_base = (Path.cwd() / cache_base).resolve()
    live_root = cache_base / "live"
    device = str(args.worker_device).strip()
    if not device: fail("--worker-device must not be empty")
    if device.startswith("cuda") and not torch.cuda.is_available(): fail(f"CUDA requested for live prep but unavailable: {device}")
    dtype = runtime_dtype(torch, device)
    paths = cinter_paths(model_root)
    state = _load_or_initialize_live_cache_state(args, model_root, pd12m_root, live_root)
    print("Cinter LaVi-Bridge LIVE PREP: START", flush=True)
    print(f"  target accepted/training-ready: {int(args.target_count):,}", flush=True)
    print(f"  device: {device}", flush=True)
    print(f"  live cache: {live_root}", flush=True)
    print(f"  resume ordinal: {int(state.get('last_ordinal', 0)):,}; cached={_live_cached_total(state):,}; pending={_live_pending_total(state):,}", flush=True)
    vae = AutoencoderKL.from_pretrained(str(paths["mitsua"]), subfolder="vae", local_files_only=True, torch_dtype=dtype, use_safetensors=False)
    vae.requires_grad_(False); vae.eval().to(device)
    started = time.monotonic(); last_report = started; cached_at_start = _live_cached_total(state)
    try:
        while True:
            if downloader_process is not None:
                code = downloader_process.poll()
                if code is not None and code != 0:
                    fail(f"PD12M downloader exited with code {code}; live prep stopped without declaring success")
            last_ordinal = int(state.get("last_ordinal", 0))
            with sqlite3.connect(str(state_db), timeout=60.0) as connection:
                rows = connection.execute(
                    """
                    SELECT a.ordinal,a.record_json
                    FROM accepted AS a
                    INNER JOIN pair_cache AS p ON p.sample_id=a.sample_id
                    WHERE a.ordinal>? AND a.ordinal<=?
                    ORDER BY a.ordinal
                    LIMIT ?
                    """,
                    (last_ordinal, int(args.target_count), int(args.live_fetch_rows)),
                ).fetchall()
                accepted_row = connection.execute("SELECT COUNT(*) FROM accepted").fetchone()
                pair_row = connection.execute("SELECT COUNT(*) FROM pair_cache").fetchone()
                accepted = int(accepted_row[0] if accepted_row else 0)
                pair_count = int(pair_row[0] if pair_row else 0)
            if rows:
                for ordinal, record_json in rows:
                    try: record = json.loads(str(record_json))
                    except Exception as exc: fail(f"Invalid accepted PD12M record at ordinal {ordinal}: {exc}")
                    split = _live_row_split(pd12m, record, args)
                    state["pending"][split].append({"ordinal": int(ordinal), "record_json": str(record_json)})
                    state["last_ordinal"] = int(ordinal)
                    # Keep both split queues bounded while preserving large efficient shards.
                    while len(state["pending"][split]) >= int(args.cache_shard_size):
                        _flush_live_split(args, split=split, state=state, live_root=live_root, pd12m_root=pd12m_root, torch=torch, vae=vae, device=device, dtype=dtype, force=False)
                atomic_write_json(_live_cache_state_path(live_root), state)
            ready = _live_cached_total(state) + _live_pending_total(state)
            target = int(args.target_count)
            if accepted >= target and pair_count >= target and int(state.get("last_ordinal", 0)) >= target:
                # The downloader is finished; flush the final partial train/validation shards.
                for split in ("train", "validation"):
                    while state["pending"][split]:
                        _flush_live_split(args, split=split, state=state, live_root=live_root, pd12m_root=pd12m_root, torch=torch, vae=vae, device=device, dtype=dtype, force=True)
                if _live_cached_total(state) != target:
                    fail(f"Live LaVi-Bridge final cache count mismatch: cached={_live_cached_total(state):,} target={target:,}")
                state["status"] = "complete"
                state["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                atomic_write_json(_live_cache_state_path(live_root), state)
                print(f"Cinter LaVi-Bridge LIVE PREP: PASS — {target:,}/{target:,} accepted images are training-ready", flush=True)
                return live_root
            now = time.monotonic()
            if now - last_report >= float(args.live_report_seconds):
                cached = _live_cached_total(state)
                elapsed = max(now - started, 1e-9)
                rate = (cached - cached_at_start) / elapsed if cached >= cached_at_start else 0.0
                backlog = max(min(accepted, target) - ready, 0)
                eta = backlog / rate if rate > 0 else float("inf")
                print(
                    "Cinter LaVi-Bridge LIVE PREP: "
                    f"accepted={accepted:,}/{target:,} pair_cache={pair_count:,} training_ready={ready:,}/{target:,} "
                    f"cached={cached:,} pending={_live_pending_total(state):,} backlog={backlog:,} "
                    f"rate={rate:.2f}/s catchup_eta={format_duration(eta)}",
                    flush=True,
                )
                last_report = now
            if not rows:
                time.sleep(float(args.live_poll_seconds))
    finally:
        del vae
        if device.startswith("cuda"):
            try: torch.cuda.empty_cache()
            except Exception: pass


def _seed_lavibridge_stage_split_from_live(
    torch: Any,
    live_root: Path,
    split: str,
    target_split_dir: Path,
    target_manifest: Path,
    expected: dict[str, Any],
) -> tuple[int, list[dict[str, Any]], str]:
    state_path = _live_cache_state_path(live_root)
    if not state_path.is_file():
        return 0, [], hashlib.sha256().hexdigest()
    state = load_json(state_path)
    if state.get("schema") != LAVIBRIDGE_LIVE_CACHE_SCHEMA:
        fail(f"Unsupported live LaVi-Bridge cache schema: {state_path}")
    compatibility = {
        "pd12m_root": expected.get("source_image_root"),
        "source_contract_sha256": expected.get("source_contract_sha256"),
        "mitsua_revision": expected.get("mitsua_revision"),
        "resolution": expected.get("resolution"),
        "cache_shard_size": expected.get("cache_shard_size"),
        "latent_storage_dtype": expected.get("latent_storage_dtype"),
        "latent_source": expected.get("latent_source"),
        "latent_scale": expected.get("latent_scale"),
    }
    for key, value in compatibility.items():
        if state.get(key) != value:
            fail(f"Live LaVi-Bridge cache is incompatible with requested stage: {key}: live={state.get(key)!r} stage={value!r}")
    target_total = _manifest_count(target_manifest)
    shards = list((state.get("splits") or {}).get(split, {}).get("shards") or [])
    if not shards:
        return 0, [], hashlib.sha256().hexdigest()
    target_split_dir.mkdir(parents=True, exist_ok=True)
    iterator = _iter_jsonl_rows_with_raw(target_manifest)
    linked: list[dict[str, Any]] = []
    completed = 0
    for shard in shards:
        samples = int(shard.get("samples", 0))
        if samples <= 0 or completed + samples > target_total:
            break
        ids: list[str] = []
        for _ in range(samples):
            try: row, _raw = next(iterator)
            except StopIteration: fail(f"Target manifest ended while verifying live cache prefix: {target_manifest}")
            ids.append(str(row.get("id") or row.get("source_id") or ""))
        digest = _ids_digest(ids)
        if digest != shard.get("ids_sha256"):
            fail(
                f"Live LaVi-Bridge cache prefix mismatch for {target_manifest}: "
                f"split={split} shard={shard.get('file')} live_ids={shard.get('ids_sha256')} target_ids={digest}"
            )
        src = live_root / split / str(shard.get("file") or "")
        dst = target_split_dir / src.name
        if not src.is_file(): fail(f"Live LaVi-Bridge shard missing: {src}")
        if dst.exists():
            try:
                if not os.path.samefile(src, dst): fail(f"Stage shard exists but is not expected live-cache hard link: {dst}")
            except OSError as exc: fail(f"Could not verify live-cache hard link {dst}: {exc}")
        else:
            try: os.link(src, dst)
            except OSError as exc:
                fail(f"Could not hard-link live cache shard {src} -> {dst}: {exc}; refusing a full copy")
        linked.append({k: v for k, v in shard.items() if k in ("file", "samples", "sha256", "bytes")})
        completed += samples
    if completed <= 0:
        return 0, [], hashlib.sha256().hexdigest()
    digest = _prefix_digest(target_manifest, completed)
    print(f"Cinter LaVi-Bridge latent cache {split}: REUSE {completed:,}/{target_total:,} samples from live training-ready cache via {len(linked):,} hard-linked shards", flush=True)
    return completed, linked, digest


def lavibridge_prepare_12m_command(args: argparse.Namespace) -> None:
    """One-command acquisition + immediate training prep through the final 12M corpus."""
    target = int(args.target_count)
    if target < 1: fail("--target-count must be positive")
    script = Path(__file__).with_name("build_cinter_ella_pd12m_corpus.py")
    if not script.is_file(): fail(f"PD12M downloader script missing: {script}")
    pd12m_root = Path(args.pd12m_root)
    if not pd12m_root.is_absolute(): pd12m_root = (Path.cwd() / pd12m_root).resolve()
    command = [
        sys.executable, str(script),
        "--output", str(pd12m_root),
        "--count", str(target),
        "--workers", str(int(args.download_workers)),
        "--seed", str(int(args.pair_seed)),
        "--validation-per-10000", str(int(args.pair_validation_per_10000)),
        "--min-dimension", str(int(args.min_dimension)),
        "--max-dimension", str(int(args.max_dimension)),
        "--max-aspect-ratio", str(float(args.max_aspect_ratio)),
        "--jpeg-quality", str(int(args.jpeg_quality)),
    ]
    print("Cinter LaVi-Bridge 12M DATA PREP: START", flush=True)
    print(f"  downloader: {' '.join(command)}", flush=True)
    print(f"  invariant: accepted image -> pair cache -> Mitsua VAE latent; final success requires {target:,} training-ready rows", flush=True)
    downloader = subprocess.Popen(command, cwd=str(Path.cwd()))
    try:
        live_root = lavibridge_live_prep_command(args, downloader_process=downloader)
        code = downloader.wait()
        if code != 0: fail(f"PD12M downloader exited with code {code}")
        pair_args = argparse.Namespace(**vars(args)); pair_args.pair_count = target
        manifest_dir = prepare_pd12m_pair_stage(pair_args)
        # Materialize the canonical final staged cache entirely from the live cache.
        build_lavibridge_latent_stage_cache(args, manifest_dir, target, None)
        marker = Path(args.cache_root)
        if not marker.is_absolute(): marker = (Path.cwd() / marker).resolve()
        final_marker = marker / "training_ready_12m.json"
        atomic_write_json(final_marker, {
            "schema": "cinterforge.cinter-lavibridge-data-ready.v1",
            "pair_count": target,
            "pd12m_root": str(pd12m_root),
            "live_cache": str(live_root),
            "stage_manifest": str(manifest_dir),
            "stage_cache": str(marker / "stages" / f"{target:08d}"),
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        print(f"Cinter LaVi-Bridge 12M DATA PREP: PASS — all {target:,} images are downloaded, paired, latent-cached, and ready for training", flush=True)
        print(f"  ready marker: {final_marker}", flush=True)
    except BaseException:
        if downloader.poll() is None:
            downloader.terminate()
        raise

def lavibridge_precache_worker_command(args: argparse.Namespace) -> None:
    """Continuously prepare future LaVi-Bridge dataset/cache stages on a second device.

    The frozen PD12M records already contain captions, so this worker validates/freezes
    those caption manifests and precomputes only the expensive Mitsua VAE latents.
    Captions are embedded in every latent shard. The main autopilot can therefore skip
    cache work entirely when it reaches a stage that this worker completed.
    """
    stages = parse_positive_int_csv(args.stages, "--stages")
    worker_device = str(args.worker_device).strip()
    if not worker_device:
        fail("--worker-device must not be empty")
    worker_args = argparse.Namespace(**vars(args))
    worker_args.device = worker_device
    print("Cinter LaVi-Bridge PRE-CACHE WORKER: START", flush=True)
    print(f"  device: {worker_device}", flush=True)
    print(f"  future stages: {', '.join(f'{x:,}' for x in stages)}", flush=True)
    print("  work: freeze/validate caption manifests -> cache missing VAE latents -> next stage", flush=True)
    print("  note: existing PD12M captions are preserved in latent shards; Pleias remains live during training", flush=True)
    previous_stage_count = int(args.previous_stage) if int(args.previous_stage) > 0 else None
    for index, stage_count in enumerate(stages):
        print(f"\nCinter PRE-CACHE stage {index+1}/{len(stages)}: {stage_count:,} pairs", flush=True)
        pair_args = argparse.Namespace(**vars(worker_args))
        pair_args.pair_count = stage_count
        manifest_dir = prepare_pd12m_pair_stage(pair_args)
        stage_cache = build_lavibridge_latent_stage_cache(
            worker_args, manifest_dir, stage_count, previous_stage_count
        )
        marker = stage_cache / "precache_complete.json"
        atomic_write_json(marker, {
            "schema": "cinterforge.cinter-lavibridge-precache.v1",
            "pair_count": stage_count,
            "device": worker_device,
            "cache_root": str(stage_cache),
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        print(f"Cinter PRE-CACHE stage {stage_count:,}: PASS — {stage_cache}", flush=True)
        previous_stage_count = stage_count
    print("Cinter LaVi-Bridge PRE-CACHE WORKER: PASS — all requested future stages ready", flush=True)


def prepare_pd12m_pair_stage(args: argparse.Namespace) -> Path:
    """Expose an already-downloaded PD12M accepted prefix as deterministic image/caption pairs.

    The acquisition database already contains the image path, caption, rights/provenance,
    dimensions, hashes, and deterministic ordinal for every accepted download.  Pair
    preparation therefore does not re-download or re-encode images: it freezes an exact
    accepted prefix into train/validation/provenance JSONL manifests.
    """
    try:
        import build_cinter_ella_pd12m_corpus as pd12m
    except Exception as exc:
        fail(f"Could not load PD12M corpus builder for pair preparation: {exc}")
    root = Path(args.pd12m_root)
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
    state_db = root / "state" / "ingestion.sqlite"
    if not state_db.is_file():
        fail(f"PD12M ingestion database missing: {state_db}")
    with sqlite3.connect(str(state_db), timeout=60.0) as connection:
        row = connection.execute("SELECT COUNT(*) FROM accepted").fetchone()
        accepted = int(row[0] if row else 0)
    requested = int(args.pair_count)
    if accepted < requested:
        fail(f"Requested {requested:,} pairs but only {accepted:,} accepted PD12M downloads are committed")
    stage_args = argparse.Namespace(
        revision=pd12m.DATASET_REVISION,
        seed=int(args.pair_seed),
        validation_per_10000=int(args.pair_validation_per_10000),
    )
    destination = root / "manifests" / "stages" / f"{requested:08d}"
    if not pd12m.stage_manifest_is_ready(root, stage_args, requested):
        print(f"Cinter pair builder: freezing {requested:,} of {accepted:,} accepted PD12M downloads", flush=True)
        pd12m.freeze_stage_manifest_from_db(root, state_db, stage_args, requested)
    required = [destination / "train.jsonl", destination / "validation.jsonl", destination / "provenance.jsonl", destination / "manifest.json"]
    missing = [str(x) for x in required if not x.is_file()]
    if missing:
        fail(f"PD12M pair stage incomplete after freeze: {missing}")
    report_dir = Path(args.pairs_output)
    if not report_dir.is_absolute(): report_dir = (Path.cwd() / report_dir).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_json(destination / "manifest.json")
    atomic_write_json(report_dir / "pair_selection.json", {
        "schema": "cinterforge.cinter-lavibridge-pair-selection.v1",
        "source": "Spawning/PD12M accepted corpus",
        "accepted_available": accepted,
        "selected_pairs": requested,
        "stage": str(destination),
        "train_manifest": str(destination / "train.jsonl"),
        "validation_manifest": str(destination / "validation.jsonl"),
        "provenance_manifest": str(destination / "provenance.jsonl"),
        "stage_manifest": manifest,
        "note": "PD12M rows are already image-caption pairs; this freezes an immutable deterministic accepted prefix without re-downloading images.",
    })
    print("Cinter PD12M pair preparation: PASS", flush=True)
    print(f"  accepted available: {accepted:,}", flush=True)
    print(f"  selected pairs: {requested:,}", flush=True)
    print(f"  train: {destination / 'train.jsonl'}", flush=True)
    print(f"  validation: {destination / 'validation.jsonl'}", flush=True)
    return destination

def _builds_default(relative_path: str) -> str:
    """Resolve CLI defaults through the central CinterForge storage authority.

    Explicit CLI paths are still honored unchanged. Only default paths are
    rooted at the sibling Builds directory instead of the shell's cwd.
    """
    server_root = Path(__file__).resolve().parents[3]
    if str(server_root) not in sys.path:
        sys.path.insert(0, str(server_root))

    from cf.io.CinterFileIO import cinterforgeBuildsRootPath

    source_root = Path(__file__).resolve().parents[4]
    return str(cinterforgeBuildsRootPath(source_root) / relative_path)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=_builds_default('Models'))
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("tensor-test")

    q = sub.add_parser("semantic-probe", help="Compare Pleias/TSC semantic separation against Mitsua native conditioning")
    q.add_argument("--adapter-only-checkpoint", required=True, help="Pass 20/adapter-only training_state.pt or adapter_checkpoint.pt")
    q.add_argument("--full-checkpoint", required=True, help="Pass 22 full Pleias+TSC+Mitsua checkpoint")
    q.add_argument("--output", default=_builds_default('CinterTraining/SemanticProbe'), help="Probe report directory")

    n = sub.add_parser(
        "native-regression",
        help="Render the six semantic regression prompts through untouched native Mitsua as an inference-path control",
    )
    n.add_argument(
        "--output",
        default=_builds_default('CinterTraining/Tests/mitsua_native_control'),
        help="Output directory for native Mitsua control images/reports",
    )

    m = sub.add_parser(
        "matched-regression",
        help=(
            "Render the six canonical prompts through both untouched native Mitsua and a saved "
            "Cinter checkpoint under the exact same Mitsua diffusion loop, then write comparison.json"
        ),
    )
    m.add_argument(
        "--checkpoint",
        required=True,
        help=(
            "Saved Cinter regression checkpoint file or directory. Accepts adapter_checkpoint.pt, training_state.pt, "
            "or a checkpoint folder that contains one of them."
        ),
    )
    m.add_argument(
        "--output",
        default=_builds_default('CinterTraining/Tests/matched_regression'),
        help="Output directory containing native_mitsua/, cinter/, and comparison.json",
    )

    x = sub.add_parser(
        "isolate-conditioning-unet",
        help=(
            "Render the decisive 2x2 diagnostic: native vs Cinter conditioning crossed with "
            "base vs Cinter-LoRA Mitsua U-Net"
        ),
    )
    x.add_argument(
        "--checkpoint",
        required=True,
        help="Saved joint Cinter checkpoint file or folder containing adapter_checkpoint.pt/training_state.pt",
    )
    x.add_argument(
        "--output",
        default=_builds_default('CinterTraining/Tests/conditioning_unet_isolation'),
        help="Output directory for A/B/C/D regression cells plus comparison.json",
    )

    lo = sub.add_parser(
        "lavibridge-oracle",
        help="Pass 31A: no-ELLA token-preserving two-layer FFN oracle on native Mitsua first-64 conditioning tokens",
    )
    lo.add_argument("--cache-root", default=_builds_default('CinterTraining/AdapterCache'))
    lo.add_argument("--output", default=_builds_default('Models/Cinter/_construction/lavibridge_token_oracle'))
    lo.add_argument("--steps", type=int, default=200)
    lo.add_argument("--batch-size", type=int, default=32)
    lo.add_argument("--lr", type=float, default=1e-3)
    lo.add_argument("--hidden-dim", type=int, default=2048)
    lo.add_argument("--weight-decay", type=float, default=1e-4)
    lo.add_argument("--max-grad-norm", type=float, default=1.0)
    lo.add_argument("--seed", type=int, default=20260814)
    lo.add_argument("--log-every", type=int, default=25)
    lo.add_argument("--validate-every", type=int, default=50)
    lo.add_argument("--validation-batches", type=int, default=4)
    lo.add_argument("--verify-cache-hashes", action="store_true")

    ld = sub.add_parser(
        "lavibridge-direct",
        help="Pass 31B: literal no-ELLA Pleias -> token-preserving two-layer FFN -> untouched base Mitsua",
    )
    ld.add_argument("--cache-root", default=_builds_default('CinterTraining/AdapterCache'))
    ld.add_argument("--output", default=_builds_default('Models/Cinter/_construction/lavibridge_direct'))
    ld.add_argument("--steps", type=int, default=300)
    ld.add_argument("--batch-size", type=int, default=8)
    ld.add_argument("--lr", type=float, default=2e-5, help="token adapter learning rate")
    ld.add_argument("--lora-lr", type=float, default=1e-6, help="fresh Pleias language LoRA learning rate")
    ld.add_argument("--lora-rank", type=int, default=32)
    ld.add_argument("--lora-alpha", type=float, default=32.0)
    ld.add_argument("--hidden-dim", type=int, default=2048)
    ld.add_argument("--cfg-delta-weight", type=float, default=1.0)
    ld.add_argument("--cfg-direction-weight", type=float, default=0.25)
    ld.add_argument("--cfg-magnitude-weight", type=float, default=0.10)
    ld.add_argument("--unconditional-weight", type=float, default=0.10)
    ld.add_argument("--weight-decay", type=float, default=1e-2)
    ld.add_argument("--max-grad-norm", type=float, default=1.0)
    ld.add_argument("--seed", type=int, default=20260814)
    ld.add_argument("--log-every", type=int, default=25)
    ld.add_argument("--validate-every", type=int, default=50)
    ld.add_argument("--validation-batches", type=int, default=4)
    ld.add_argument("--verify-cache-hashes", action="store_true")

    la = sub.add_parser(
        "lavibridge-aligned",
        help=(
            "Pass 32: no-ELLA Pleias -> tokenization-independent fixed Mitsua-position "
            "cross-attention aligner -> untouched base Mitsua"
        ),
    )
    la.add_argument("--cache-root", default=_builds_default('CinterTraining/AdapterCache'))
    la.add_argument("--output", default=_builds_default('Models/Cinter/_construction/lavibridge_aligned'))
    la.add_argument("--steps", type=int, default=300)
    la.add_argument("--batch-size", type=int, default=8)
    la.add_argument("--lr", type=float, default=5e-5, help="position aligner learning rate")
    la.add_argument("--lora-lr", type=float, default=1e-6, help="fresh Pleias language LoRA learning rate")
    la.add_argument("--lora-rank", type=int, default=32)
    la.add_argument("--lora-alpha", type=float, default=32.0)
    la.add_argument("--num-heads", type=int, default=8)
    la.add_argument("--ffn-dim", type=int, default=2048)
    la.add_argument("--token-weight", type=float, default=1.0, help="primary direct native-token reconstruction weight")
    la.add_argument("--cfg-delta-weight", type=float, default=0.25)
    la.add_argument("--cfg-direction-weight", type=float, default=0.10)
    la.add_argument("--cfg-magnitude-weight", type=float, default=0.05)
    la.add_argument("--unconditional-weight", type=float, default=0.05)
    la.add_argument("--weight-decay", type=float, default=1e-2)
    la.add_argument("--max-grad-norm", type=float, default=1.0)
    la.add_argument("--seed", type=int, default=20260814)
    la.add_argument("--log-every", type=int, default=25)
    la.add_argument("--validate-every", type=int, default=50)
    la.add_argument("--validation-batches", type=int, default=4)
    la.add_argument("--verify-cache-hashes", action="store_true")

    ldt = sub.add_parser(
        "lavibridge-train",
        help=(
            "Pass 33: literal LaVi-Bridge training on paired image-caption diffusion loss: "
            "Pleias LoRA -> token-preserving 2-layer adapter -> Mitsua vision LoRA; NO ELLA"
        ),
    )
    ldt.add_argument("--cache-root", default=_builds_default('CinterTraining/AdapterCache'))
    ldt.add_argument("--output", default=_builds_default('Models/Cinter/_construction/lavibridge_pass33'))
    ldt.add_argument("--resume", default=None, help="exact Pass 33 checkpoint .pt to resume")
    ldt.add_argument("--steps", type=int, default=10000)
    ldt.add_argument("--batch-size", type=int, default=1, help="physical batch size; use grad accumulation for effective batch")
    ldt.add_argument("--grad-accum", type=int, default=8)
    ldt.add_argument("--adapter-lr", type=float, default=1e-4)
    ldt.add_argument("--language-lora-lr", type=float, default=1e-5)
    ldt.add_argument("--vision-lora-lr", type=float, default=1e-5)
    ldt.add_argument("--hidden-dim", type=int, default=2048)
    ldt.add_argument("--language-lora-rank", type=int, default=32)
    ldt.add_argument("--language-lora-alpha", type=float, default=32.0)
    ldt.add_argument("--vision-lora-rank", type=int, default=16)
    ldt.add_argument("--vision-lora-alpha", type=float, default=16.0)
    ldt.add_argument("--weight-decay", type=float, default=1e-2)
    ldt.add_argument("--max-grad-norm", type=float, default=1.0)
    ldt.add_argument("--seed", type=int, default=20260820)
    ldt.add_argument("--log-every", type=int, default=25)
    ldt.add_argument("--validate-every", type=int, default=250)
    ldt.add_argument("--validation-batches", type=int, default=8)
    ldt.add_argument("--checkpoint-every", type=int, default=250)
    ldt.add_argument("--visual-every", type=int, default=250)
    ldt.add_argument("--verify-cache-hashes", action="store_true")

    pa = sub.add_parser("conditioning-audit", help="Pass 34: no-training correct-vs-shuffled-vs-empty conditioning audit of an exact Pass 33 checkpoint")
    pa.add_argument("--checkpoint", required=True)
    pa.add_argument("--cache-root", default=_builds_default('CinterTraining/AdapterCache'))
    pa.add_argument("--audit-output", default=_builds_default('Models/Cinter/_construction/pass34_conditioning_audit'))
    pa.add_argument("--audit-batches", type=int, default=8)
    pa.add_argument("--audit-batch-size", type=int, default=4)
    pa.add_argument("--seed", type=int, default=20260821)
    pa.add_argument("--verify-cache-hashes", action="store_true")

    pp = sub.add_parser("pea-distill", help="Pass 35: PEA-style frozen-Mitsua intermediate-feature + final-output teacher distillation")
    pp.add_argument("--cache-root", default=_builds_default('CinterTraining/AdapterCache'))
    pp.add_argument("--pea-output", default=_builds_default('Models/Cinter/_construction/pea_pass35'))
    pp.add_argument("--pea-steps", type=int, default=500)
    pp.add_argument("--pea-batch-size", type=int, default=1)
    pp.add_argument("--pea-lr", type=float, default=1e-4)
    pp.add_argument("--pea-hidden-dim", type=int, default=2048)
    pp.add_argument("--pea-feature-weight", type=float, default=1.0)
    pp.add_argument("--pea-output-weight", type=float, default=1.0)
    pp.add_argument("--pea-validation-batches", type=int, default=4)
    pp.add_argument("--pea-validate-every", type=int, default=100)
    pp.add_argument("--weight-decay", type=float, default=1e-2)
    pp.add_argument("--max-grad-norm", type=float, default=1.0)
    pp.add_argument("--log-every", type=int, default=25)
    pp.add_argument("--seed", type=int, default=20260821)
    pp.add_argument("--verify-cache-hashes", action="store_true")

    pb = sub.add_parser("prepare-pairs", help="Freeze already-downloaded PD12M accepted rows into deterministic LaVi-Bridge image-caption pair manifests")
    pb.add_argument("--pd12m-root", default=_builds_default('CinterTraining/ELLA-PD12M'))
    pb.add_argument("--pair-count", type=int, default=4_000_000)
    pb.add_argument("--pair-seed", type=int, default=20260817)
    pb.add_argument("--pair-validation-per-10000", type=int, default=500)
    pb.add_argument("--pairs-output", default=_builds_default('CinterTraining/LaViBridgePairs'))

    auto = sub.add_parser("lavibridge-autopilot", help="Continuously train LaVi-Bridge across staged PD12M sizes and keep training the largest ready stage while waiting for the next")
    auto.add_argument("--pd12m-root", default=_builds_default('CinterTraining/ELLA-PD12M'))
    auto.add_argument("--pairs-output", default=_builds_default('CinterTraining/LaViBridgePairs'))
    auto.add_argument("--cache-root", default=_builds_default('CinterTraining/LaViBridgeLatentCache'))
    auto.add_argument("--output", default=_builds_default('Models/Cinter/_construction/lavibridge_scaled'))
    auto.add_argument("--stages", default="100000,250000,500000,1000000,5000000,8000000,12000000")
    auto.add_argument("--pair-seed", type=int, default=20260817)
    auto.add_argument("--pair-validation-per-10000", type=int, default=500)
    auto.add_argument("--cache-resolution", type=int, default=512)
    auto.add_argument("--cache-batch-size", type=int, default=8)
    auto.add_argument("--cache-shard-size", type=int, default=256)
    auto.add_argument("--train-steps-per-stage", type=int, default=10000, help="optimizer steps added for each newly available dataset stage")
    auto.add_argument("--wait-extra-steps", type=int, default=2500, help="extra optimizer steps to run on the largest ready stage each time the next requested dataset milestone is not yet available")
    auto.add_argument("--resume", default=None, help="optional exact Pass 33-compatible checkpoint for the first stage; normally start fresh")
    auto.add_argument("--batch-size", type=int, default=1)
    auto.add_argument("--grad-accum", type=int, default=8)
    auto.add_argument("--adapter-lr", type=float, default=1e-4)
    auto.add_argument("--language-lora-lr", type=float, default=1e-5)
    auto.add_argument("--vision-lora-lr", type=float, default=1e-5)
    auto.add_argument("--hidden-dim", type=int, default=2048)
    auto.add_argument("--language-lora-rank", type=int, default=32)
    auto.add_argument("--language-lora-alpha", type=float, default=32.0)
    auto.add_argument("--vision-lora-rank", type=int, default=16)
    auto.add_argument("--vision-lora-alpha", type=float, default=16.0)
    auto.add_argument("--weight-decay", type=float, default=1e-2)
    auto.add_argument("--max-grad-norm", type=float, default=1.0)
    auto.add_argument("--seed", type=int, default=20260821)
    auto.add_argument("--log-every", type=int, default=25)
    auto.add_argument("--validate-every", type=int, default=250)
    auto.add_argument("--validation-batches", type=int, default=8)
    auto.add_argument("--checkpoint-every", type=int, default=250)
    auto.add_argument("--visual-every", type=int, default=250)
    auto.add_argument("--verify-cache-hashes", action="store_true")

    live = sub.add_parser("lavibridge-live-prep", help="Continuously tail accepted PD12M downloads and make every image LaVi-Bridge training-ready as it is committed")
    live.add_argument("--pd12m-root", default=_builds_default('CinterTraining/ELLA-PD12M'))
    live.add_argument("--cache-root", default=_builds_default('CinterTraining/LaViBridgeLatentCache'))
    live.add_argument("--target-count", type=int, default=12_000_000)
    live.add_argument("--worker-device", default="cuda:1")
    live.add_argument("--pair-seed", type=int, default=20260817)
    live.add_argument("--pair-validation-per-10000", type=int, default=500)
    live.add_argument("--cache-resolution", type=int, default=512)
    live.add_argument("--cache-batch-size", type=int, default=8)
    live.add_argument("--cache-shard-size", type=int, default=256)
    live.add_argument("--live-fetch-rows", type=int, default=4096)
    live.add_argument("--live-poll-seconds", type=float, default=2.0)
    live.add_argument("--live-report-seconds", type=float, default=30.0)
    live.add_argument("--verify-cache-hashes", action="store_true")

    prep12 = sub.add_parser("lavibridge-prepare-12m", help="Run PD12M acquisition to 12M while immediately pair-caching and VAE-latent-caching every accepted image")
    prep12.add_argument("--pd12m-root", default=_builds_default('CinterTraining/ELLA-PD12M'))
    prep12.add_argument("--pairs-output", default=_builds_default('CinterTraining/LaViBridgePairs'))
    prep12.add_argument("--cache-root", default=_builds_default('CinterTraining/LaViBridgeLatentCache'))
    prep12.add_argument("--target-count", type=int, default=12_000_000)
    prep12.add_argument("--download-workers", type=int, default=64)
    prep12.add_argument("--worker-device", default="cuda:1")
    prep12.add_argument("--pair-seed", type=int, default=20260817)
    prep12.add_argument("--pair-validation-per-10000", type=int, default=500)
    prep12.add_argument("--cache-resolution", type=int, default=512)
    prep12.add_argument("--cache-batch-size", type=int, default=8)
    prep12.add_argument("--cache-shard-size", type=int, default=256)
    prep12.add_argument("--live-fetch-rows", type=int, default=4096)
    prep12.add_argument("--live-poll-seconds", type=float, default=2.0)
    prep12.add_argument("--live-report-seconds", type=float, default=30.0)
    prep12.add_argument("--verify-cache-hashes", action="store_true")
    prep12.add_argument("--min-dimension", type=int, default=256)
    prep12.add_argument("--max-dimension", type=int, default=768)
    prep12.add_argument("--max-aspect-ratio", type=float, default=4.0)
    prep12.add_argument("--jpeg-quality", type=int, default=90)

    pre = sub.add_parser("lavibridge-precache-worker", help="Prepare future LaVi-Bridge caption manifests and latent caches on a second GPU while the main autopilot trains")
    pre.add_argument("--pd12m-root", default=_builds_default('CinterTraining/ELLA-PD12M'))
    pre.add_argument("--pairs-output", default=_builds_default('CinterTraining/LaViBridgePairs'))
    pre.add_argument("--cache-root", default=_builds_default('CinterTraining/LaViBridgeLatentCache'))
    pre.add_argument("--stages", default="250000,500000,1000000,5000000,12000000", help="future stages to prepare; normally omit the 100k stage currently training")
    pre.add_argument("--previous-stage", type=int, default=100000, help="completed stage whose cache prefix should be hard-linked into the first future stage")
    pre.add_argument("--worker-device", default="cuda:1", help="device used only by this worker, e.g. cuda:1 on a dual-GPU machine")
    pre.add_argument("--pair-seed", type=int, default=20260817)
    pre.add_argument("--pair-validation-per-10000", type=int, default=500)
    pre.add_argument("--cache-resolution", type=int, default=512)
    pre.add_argument("--cache-batch-size", type=int, default=8)
    pre.add_argument("--cache-shard-size", type=int, default=256)

    allp = sub.add_parser("bridge-review-all", help="Run all three: prepare 4M PD12M pairs, Pass 34 conditioning audit, then Pass 35 PEA distillation")
    allp.add_argument("--checkpoint", required=True, help="Exact stopped Pass 33 checkpoint, e.g. checkpoint_06750.pt")
    allp.add_argument("--cache-root", default=_builds_default('CinterTraining/AdapterCache'))
    allp.add_argument("--pd12m-root", default=_builds_default('CinterTraining/ELLA-PD12M'))
    allp.add_argument("--pair-count", type=int, default=4_000_000)
    allp.add_argument("--pair-seed", type=int, default=20260817)
    allp.add_argument("--pair-validation-per-10000", type=int, default=500)
    allp.add_argument("--pairs-output", default=_builds_default('CinterTraining/LaViBridgePairs'))
    allp.add_argument("--audit-output", default=_builds_default('Models/Cinter/_construction/pass34_conditioning_audit'))
    allp.add_argument("--audit-batches", type=int, default=8)
    allp.add_argument("--audit-batch-size", type=int, default=4)
    allp.add_argument("--pea-output", default=_builds_default('Models/Cinter/_construction/pea_pass35'))
    allp.add_argument("--pea-steps", type=int, default=500)
    allp.add_argument("--pea-batch-size", type=int, default=1)
    allp.add_argument("--pea-lr", type=float, default=1e-4)
    allp.add_argument("--pea-hidden-dim", type=int, default=2048)
    allp.add_argument("--pea-feature-weight", type=float, default=1.0)
    allp.add_argument("--pea-output-weight", type=float, default=1.0)
    allp.add_argument("--pea-validation-batches", type=int, default=4)
    allp.add_argument("--pea-validate-every", type=int, default=100)
    allp.add_argument("--weight-decay", type=float, default=1e-2)
    allp.add_argument("--max-grad-norm", type=float, default=1.0)
    allp.add_argument("--log-every", type=int, default=25)
    allp.add_argument("--seed", type=int, default=20260821)
    allp.add_argument("--verify-cache-hashes", action="store_true")

    o = sub.add_parser(
        "oracle-bottleneck",
        help=(
            "Architecture falsification test: native Mitsua conditioning -> same 64-latent ELLA bottleneck -> untouched base Mitsua; no Pleias"
        ),
    )
    o.add_argument("--cache-root", default=_builds_default('CinterTraining/AdapterCache'))
    o.add_argument("--output", default=_builds_default('Models/Cinter/_construction/native_bottleneck_oracle'))
    o.add_argument("--steps", type=int, default=300)
    o.add_argument("--batch-size", type=int, default=8)
    o.add_argument("--lr", type=float, default=2e-5)
    o.add_argument("--structure-weight", type=float, default=2.0)
    o.add_argument("--cfg-delta-weight", type=float, default=1.0)
    o.add_argument("--cfg-direction-weight", type=float, default=0.25)
    o.add_argument("--cfg-magnitude-weight", type=float, default=0.10)
    o.add_argument("--unconditional-weight", type=float, default=0.10)
    o.add_argument("--weight-decay", type=float, default=1e-2)
    o.add_argument("--max-grad-norm", type=float, default=1.0)
    o.add_argument("--seed", type=int, default=20260814)
    o.add_argument("--log-every", type=int, default=25)
    o.add_argument("--validate-every", type=int, default=50)
    o.add_argument("--validation-batches", type=int, default=4)
    o.add_argument("--verify-cache-hashes", action="store_true")

    g = sub.add_parser(
        "cfg-delta-distill",
        help="Pass 29: train Cinter conditioning to match the native cond-uncond CFG semantic response of untouched base Mitsua",
    )
    g.add_argument("--checkpoint", required=True, help="Exact Pass 28 adapter_checkpoint.pt or checkpoint folder")
    g.add_argument("--cache-root", default=_builds_default('CinterTraining/AdapterCache'))
    g.add_argument("--output", default=_builds_default('Models/Cinter/_construction/ella_cfg_delta_pass29'))
    g.add_argument("--steps", type=int, default=300)
    g.add_argument("--batch-size", type=int, default=8)
    g.add_argument("--lr", type=float, default=5e-7, help="Pass 29 TSC learning rate")
    g.add_argument("--pleias-lora-lr", type=float, default=1e-6, help="Pass 29 Pleias bridge-LoRA learning rate")
    g.add_argument("--cfg-delta-weight", type=float, default=1.0, help="MSE weight for student vs native cond-uncond U-Net response")
    g.add_argument("--cfg-direction-weight", type=float, default=0.25, help="Cosine-direction loss weight for the CFG semantic delta")
    g.add_argument("--cfg-magnitude-weight", type=float, default=0.10, help="Log-RMS magnitude loss weight for the CFG semantic delta")
    g.add_argument("--unconditional-functional-weight", type=float, default=0.10, help="Base-Mitsua empty-prompt response MSE weight")
    g.add_argument("--weight-decay", type=float, default=1e-2)
    g.add_argument("--max-grad-norm", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=20260814)
    g.add_argument("--log-every", type=int, default=25)
    g.add_argument("--validate-every", type=int, default=50)
    g.add_argument("--validation-batches", type=int, default=4)
    g.add_argument("--verify-cache-hashes", action="store_true")

    f = sub.add_parser(
        "functional-distill",
        help="Pass 28: train Cinter conditioning to reproduce untouched base-Mitsua native U-Net behavior",
    )
    f.add_argument("--checkpoint", required=True, help="Exact probed Pass 27 adapter_checkpoint.pt or checkpoint folder")
    f.add_argument("--cache-root", default=_builds_default('CinterTraining/AdapterCache'))
    f.add_argument("--output", default=_builds_default('Models/Cinter/_construction/ella_functional_pass28'))
    f.add_argument("--steps", type=int, default=500)
    f.add_argument("--batch-size", type=int, default=8)
    f.add_argument("--lr", type=float, default=5e-7, help="Pass 28 TSC learning rate")
    f.add_argument("--pleias-lora-lr", type=float, default=1e-6, help="Pass 28 Pleias bridge-LoRA learning rate")
    f.add_argument("--functional-weight", type=float, default=1.0, help="Conditional base-Mitsua teacher/student noise-prediction MSE weight")
    f.add_argument("--unconditional-functional-weight", type=float, default=0.25, help="Empty-prompt/CFG base-Mitsua functional MSE weight")
    f.add_argument("--weight-decay", type=float, default=1e-2)
    f.add_argument("--max-grad-norm", type=float, default=1.0)
    f.add_argument("--seed", type=int, default=20260814)
    f.add_argument("--log-every", type=int, default=25)
    f.add_argument("--validate-every", type=int, default=100)
    f.add_argument("--validation-batches", type=int, default=4)
    f.add_argument("--verify-cache-hashes", action="store_true")

    c = sub.add_parser("cache", help="Precompute frozen Pleias hidden states and Mitsua VAE latents")
    c.add_argument("--train-manifest", default=_builds_default('CinterTraining/Adapter/manifests/train.jsonl'))
    c.add_argument("--validation-manifest", default=_builds_default('CinterTraining/Adapter/manifests/validation.jsonl'))
    c.add_argument("--cache-root", default=_builds_default('CinterTraining/AdapterCache'))
    c.add_argument("--resolution", type=int, default=512)
    c.add_argument("--cache-batch-size", type=int, default=8)
    c.add_argument("--cache-shard-size", type=int, default=128)
    c.add_argument("--rebuild-cache", action="store_true")

    t = sub.add_parser("train-cached", help="Train Pass 20/22, Pass 23 geometry repair, or Pass 24 direct Mitsua-native alignment")
    t.add_argument("--cache-root", default=_builds_default('CinterTraining/AdapterCache'))
    t.add_argument("--output", default=_builds_default('Models/Cinter/_construction/adapter'))
    t.add_argument(
        "--adopt-pass20-output",
        default="",
        help=(
            "Historical bridge experiment: initialize ELLA/TSC from Pass 20; bridge LoRAs and optimizer start fresh."
        ),
    )
    t.add_argument(
        "--adopt-pass22-output",
        default="",
        help=(
            "Pass 23: load TSC + Pleias bridge LoRA + Mitsua bridge LoRA from a stopped Pass 22 output directory, "
            "reset the repair step to 0, and start a fresh optimizer under the semantic-geometry objective."
        ),
    )
    t.add_argument(
        "--adopt-pass23-output",
        default="",
        help=(
            "Pass 24: load TSC + Pleias bridge LoRA + Mitsua bridge LoRA from a stopped Pass 23 output directory, "
            "reset the alignment step to 0, and start a fresh optimizer under the direct Mitsua-native conditioning objective."
        ),
    )
    t.add_argument(
        "--adopt-pass24-output",
        default="",
        help=(
            "Pass 25: load TSC + Pleias bridge LoRA + Mitsua bridge LoRA from a stopped Pass 24 training output "
            "or exact regression adapter_checkpoint.pt/folder, reset the repair step to 0, and start a fresh optimizer "
            "under native semantic-separation + CFG alignment."
        ),
    )
    t.add_argument(
        "--adopt-pass25-output",
        default="",
        help=(
            "Pass 26: load TSC + Pleias bridge LoRA + Mitsua bridge LoRA from an exact Pass 25 training/regression "
            "checkpoint, reset the repair step to 0, and start a fresh optimizer under native prompt-identity alignment."
        ),
    )
    t.add_argument(
        "--adopt-pass26-output",
        default="",
        help=(
            "Pass 27: load TSC + Pleias bridge LoRA + Mitsua bridge LoRA from an exact Pass 26 training/regression "
            "checkpoint, reset the repair step to 0, and start a fresh optimizer under full native conditioning-structure alignment."
        ),
    )
    t.add_argument("--initial-adapter", default=_builds_default('Models/Cinter/_construction/adapter_distilled/adapter.pt'))
    t.add_argument("--steps", type=int, default=1000)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-4, help="ELLA SD1.5 published connector learning rate")
    t.add_argument("--bridge-only-steps", type=int, default=1000)
    t.add_argument("--refine-bridge-lr", type=float, default=0.0)
    t.add_argument(
        "--lora-lr", type=float, default=0.0,
        help="0 keeps Pass 20 Pleias/Mitsua fully frozen; >0 enables Pass 22 fresh joint ELLA + Pleias/Mitsua bridge LoRA training",
    )
    t.add_argument("--lora-rank", type=int, default=32, help="Pass 22 language+vision LoRA rank; LaVi-Bridge published setting is 32")
    t.add_argument("--lora-alpha", type=float, default=32.0, help="Pass 22/23 language+vision LoRA alpha")
    t.add_argument(
        "--semantic-geometry-weight", type=float, default=0.0,
        help="Pass 23 weight for preserving Pleias pairwise cosine-distance geometry through TSC at t=999/500",
    )
    t.add_argument(
        "--timestep-zero-geometry-weight", type=float, default=0.0,
        help="Pass 23 extra weight for the t=0 TSC semantic-collapse guard",
    )
    t.add_argument(
        "--semantic-geometry-min-ratio", type=float, default=0.8,
        help="Pass 23 minimum fraction of each Pleias pairwise cosine distance that TSC must preserve (0..1)",
    )
    t.add_argument(
        "--native-conditioning-weight", type=float, default=0.0,
        help="Pass 24 pooled-direction alignment weight against Mitsua's exact native text conditioning",
    )
    t.add_argument(
        "--native-relation-weight", type=float, default=0.0,
        help="Pass 24 cross-prompt cosine-geometry alignment weight against Mitsua native conditioning",
    )
    t.add_argument(
        "--native-moment-weight", type=float, default=0.0,
        help="Pass 24 per-channel mean/std alignment weight; valid despite 64-vs-77 sequence length",
    )
    t.add_argument(
        "--native-separation-weight", type=float, default=0.0,
        help="Pass 25 weight for preventing Cinter prompt-pair cosine-distance contraction versus native Mitsua",
    )
    t.add_argument(
        "--native-separation-min-ratio", type=float, default=0.8,
        help="Pass 25 minimum Cinter/native prompt-pair cosine-distance ratio used by the contraction loss",
    )
    t.add_argument(
        "--native-unconditional-weight", type=float, default=0.0,
        help="Pass 25 weight for aligning Cinter empty-prompt conditioning to Mitsua's native CFG baseline",
    )
    t.add_argument(
        "--native-semantic-guard-min-fraction", type=float, default=0.9,
        help="Pass 25 best-checkpoint gate: minimum fraction of canonical native prompt pairs meeting the distance floor",
    )
    t.add_argument(
        "--native-unconditional-min-cosine", type=float, default=0.5,
        help="Pass 25 best-checkpoint gate: minimum canonical empty-prompt pooled cosine versus native Mitsua",
    )
    t.add_argument(
        "--native-identity-weight", type=float, default=0.0,
        help="Pass 26 weight for matching each Cinter prompt to its own Mitsua-native target against in-batch native negatives",
    )
    t.add_argument(
        "--native-identity-temperature", type=float, default=0.07,
        help="Pass 26 contrastive temperature for prompt-to-native identity logits",
    )
    t.add_argument(
        "--native-identity-equivalent-cosine", type=float, default=0.995,
        help="Pass 26 native-target cosine threshold above which another target is treated as equivalent rather than a negative",
    )
    t.add_argument(
        "--native-identity-min-accuracy", type=float, default=1.0,
        help="Pass 26 best-checkpoint gate: minimum canonical own-native top-1 accuracy across t=999/500/0",
    )
    t.add_argument(
        "--native-identity-min-margin", type=float, default=0.02,
        help="Pass 26 best-checkpoint gate: minimum own-native cosine margin over the hardest non-equivalent native target",
    )
    t.add_argument(
        "--native-structure-weight", type=float, default=0.0,
        help="Pass 27 weight for direct bidirectional token-set alignment against Mitsua's full masked native conditioning",
    )
    t.add_argument(
        "--native-structure-temperature", type=float, default=0.05,
        help="Pass 27 contrastive temperature for full conditioning-set identity logits",
    )
    t.add_argument(
        "--native-structure-equivalent-cosine", type=float, default=0.995,
        help="Pass 27 pooled-native cosine threshold for masking effectively equivalent targets as negatives",
    )
    t.add_argument(
        "--native-structure-min-accuracy", type=float, default=1.0,
        help="Pass 27 best-checkpoint gate: minimum canonical full-conditioning own-native top-1 accuracy",
    )
    t.add_argument(
        "--native-structure-min-margin", type=float, default=0.02,
        help="Pass 27 best-checkpoint gate: minimum full-conditioning own-target score margin over hardest negative",
    )
    t.add_argument(
        "--native-structure-min-own-score", type=float, default=0.45,
        help="Pass 27 best-checkpoint gate: minimum bidirectional token-set cosine score for the correct native target",
    )
    t.add_argument("--weight-decay", type=float, default=1e-2)
    t.add_argument("--max-grad-norm", type=float, default=1.0)
    t.add_argument("--seed", type=int, default=20260814)
    t.add_argument("--log-every", type=int, default=25)
    t.add_argument("--checkpoint-every", type=int, default=250)
    t.add_argument("--validate-every", type=int, default=250)
    t.add_argument(
        "--visual-checkpoint-minutes",
        type=float,
        default=0.0,
        help=(
            "Optional wall-clock cadence for ELLA validation + checkpoint + six-image visual regression. "
            "Default 0 uses --validate-every (250 steps by default); a positive value overrides "
            "the step-based visual cadence."
        ),
    )
    t.add_argument("--validation-batches", type=int, default=8)
    t.add_argument("--diffusion-weight", type=float, default=0.02)
    t.add_argument("--token-cosine-weight", type=float, default=4.0)
    t.add_argument("--token-relation-weight", type=float, default=0.5)
    t.add_argument("--pooled-direction-weight", type=float, default=2.0)
    t.add_argument("--variance-weight", type=float, default=0.02)
    t.add_argument("--pointwise-mse-weight", type=float, default=0.25)
    t.add_argument("--cross-prompt-relation-weight", type=float, default=1.0)
    t.add_argument("--cross-prompt-contrastive-weight", type=float, default=0.5)
    t.add_argument("--contrastive-temperature", type=float, default=0.07)
    t.add_argument("--single-gpu", action="store_true", help="Disable automatic multi-GPU DataParallel")
    t.add_argument(
        "--verify-cache-hashes",
        action="store_true",
        help=(
            "Recompute SHA-256 for every completed cache shard before training. "
            "Normal startup trusts creation-time hashes and checks metadata/presence only to avoid saturating the corpus disk."
        ),
    )
    t.add_argument("--retrain", action="store_true", help="Discard a resumable training checkpoint and retrain")

    args = p.parse_args()
    if args.command == "tensor-test":
        tensor_test(Path(args.root).resolve(), args.device)
    elif args.command == "semantic-probe":
        from cinter_semantic_probe import run as run_semantic_probe
        run_semantic_probe(args)
    elif args.command == "native-regression":
        from cinter_ella_train import render_native_mitsua_control
        render_native_mitsua_control(args)
    elif args.command == "lavibridge-oracle":
        from cinter_ella_train import train_lavibridge_token_oracle
        if args.steps < 1 or args.batch_size < 1 or args.validate_every < 1 or args.validation_batches < 1:
            fail("LaVi-Bridge oracle steps/batch/validation settings must be positive")
        if args.lr <= 0 or args.hidden_dim < 1:
            fail("LaVi-Bridge oracle learning rate and hidden dimension must be positive")
        train_lavibridge_token_oracle(args)
    elif args.command == "lavibridge-direct":
        from cinter_ella_train import train_lavibridge_direct
        if args.steps < 1 or args.batch_size < 1 or args.validate_every < 1 or args.validation_batches < 1:
            fail("LaVi-Bridge direct steps/batch/validation settings must be positive")
        if args.lr <= 0 or args.lora_lr <= 0 or args.lora_rank < 1 or args.lora_alpha <= 0 or args.hidden_dim < 1:
            fail("LaVi-Bridge direct adapter/LoRA learning rates, rank/alpha, and hidden dimension must be positive")
        if min(args.cfg_delta_weight, args.cfg_direction_weight, args.cfg_magnitude_weight, args.unconditional_weight) < 0 or args.cfg_delta_weight <= 0:
            fail("LaVi-Bridge direct CFG-delta weight must be positive and auxiliary weights non-negative")
        train_lavibridge_direct(args)
    elif args.command == "lavibridge-aligned":
        from cinter_ella_train import train_lavibridge_aligned
        if args.steps < 1 or args.batch_size < 1 or args.validate_every < 1 or args.validation_batches < 1:
            fail("LaVi-Bridge aligned steps/batch/validation settings must be positive")
        if args.lr <= 0 or args.lora_lr <= 0 or args.lora_rank < 1 or args.lora_alpha <= 0 or args.num_heads < 1 or args.ffn_dim < 1:
            fail("LaVi-Bridge aligned adapter/LoRA learning rates, rank/alpha, heads, and FFN dimension must be positive")
        if min(args.token_weight, args.cfg_delta_weight, args.cfg_direction_weight, args.cfg_magnitude_weight, args.unconditional_weight) < 0 or args.token_weight <= 0:
            fail("LaVi-Bridge aligned direct token weight must be positive and auxiliary weights non-negative")
        train_lavibridge_aligned(args)
    elif args.command == "lavibridge-train":
        from cinter_ella_train import train_lavibridge_diffusion
        if args.steps < 1 or args.batch_size < 1 or args.grad_accum < 1:
            fail("Pass 33 steps, physical batch size, and gradient accumulation must be positive")
        if min(args.adapter_lr, args.language_lora_lr, args.vision_lora_lr) <= 0:
            fail("Pass 33 adapter/language-LoRA/vision-LoRA learning rates must be positive")
        if args.hidden_dim < 1 or args.language_lora_rank < 1 or args.vision_lora_rank < 1:
            fail("Pass 33 adapter hidden dimension and LoRA ranks must be positive")
        if args.language_lora_alpha <= 0 or args.vision_lora_alpha <= 0:
            fail("Pass 33 LoRA alpha values must be positive")
        if min(args.log_every, args.validate_every, args.validation_batches, args.checkpoint_every, args.visual_every) < 1:
            fail("Pass 33 log/validation/checkpoint/visual intervals must be positive")
        train_lavibridge_diffusion(args)
    elif args.command == "prepare-pairs":
        if args.pair_count < 100: fail("Pair count must be at least 100")
        prepare_pd12m_pair_stage(args)
    elif args.command == "conditioning-audit":
        from cinter_ella_train import audit_lavibridge_conditioning
        if args.audit_batches < 1 or args.audit_batch_size < 2: fail("Pass 34 requires positive batches and audit batch size >= 2")
        audit_lavibridge_conditioning(args)
    elif args.command == "pea-distill":
        from cinter_ella_train import train_pea_distill
        if min(args.pea_steps,args.pea_batch_size,args.pea_hidden_dim,args.pea_validation_batches,args.pea_validate_every) < 1: fail("Pass 35 step/batch/hidden/validation settings must be positive")
        if args.pea_lr <= 0 or args.pea_feature_weight < 0 or args.pea_output_weight <= 0: fail("Pass 35 LR/output weight must be positive and feature weight non-negative")
        train_pea_distill(args)
    elif args.command == "lavibridge-live-prep":
        if args.cache_resolution != 512: fail("LaVi-Bridge live cache resolution is fixed at 512")
        if min(args.cache_batch_size, args.cache_shard_size, args.live_fetch_rows) < 1: fail("Live prep batch/shard/fetch settings must be positive")
        if args.target_count < 100: fail("Live prep target count must be at least 100")
        lavibridge_live_prep_command(args)
    elif args.command == "lavibridge-prepare-12m":
        if args.cache_resolution != 512: fail("LaVi-Bridge live cache resolution is fixed at 512")
        if min(args.cache_batch_size, args.cache_shard_size, args.live_fetch_rows, args.download_workers) < 1: fail("12M prep batch/shard/fetch/worker settings must be positive")
        if args.target_count < 100: fail("12M prep target count must be at least 100")
        lavibridge_prepare_12m_command(args)
    elif args.command == "lavibridge-precache-worker":
        if args.cache_resolution != 512: fail("LaVi-Bridge staged cache resolution is fixed at 512")
        if min(args.cache_batch_size, args.cache_shard_size) < 1: fail("Pre-cache worker batch/shard settings must be positive")
        if args.previous_stage < 0: fail("--previous-stage cannot be negative")
        lavibridge_precache_worker_command(args)
    elif args.command == "lavibridge-autopilot":
        if args.cache_resolution != 512: fail("LaVi-Bridge staged cache resolution is fixed at 512")
        if min(args.cache_batch_size,args.cache_shard_size,args.batch_size,args.grad_accum,args.train_steps_per_stage,args.wait_extra_steps) < 1: fail("Autopilot cache/training batch/shard/step settings must be positive")
        lavibridge_autopilot_command(args)
    elif args.command == "bridge-review-all":
        from cinter_ella_train import audit_lavibridge_conditioning, train_pea_distill
        if args.pair_count < 100: fail("Pair count must be at least 100")
        if args.audit_batches < 1 or args.audit_batch_size < 2: fail("Pass 34 requires positive batches and audit batch size >= 2")
        if min(args.pea_steps,args.pea_batch_size,args.pea_hidden_dim,args.pea_validation_batches,args.pea_validate_every) < 1: fail("Pass 35 settings must be positive")
        print("Cinter bridge review ALL: 1/3 prepare PD12M pairs", flush=True)
        prepare_pd12m_pair_stage(args)
        print("Cinter bridge review ALL: 2/3 Pass 34 conditioning audit", flush=True)
        audit_lavibridge_conditioning(args)
        print("Cinter bridge review ALL: 3/3 Pass 35 PEA distillation", flush=True)
        train_pea_distill(args)
        print("Cinter bridge review ALL: PASS", flush=True)
    elif args.command == "oracle-bottleneck":
        from cinter_ella_train import train_native_bottleneck_oracle
        if args.steps < 1 or args.batch_size < 1 or args.validate_every < 1 or args.validation_batches < 1:
            fail("Oracle bottleneck steps/batch/validation settings must be positive")
        if args.lr <= 0:
            fail("Oracle bottleneck learning rate must be positive")
        if min(args.structure_weight, args.cfg_delta_weight, args.cfg_direction_weight, args.cfg_magnitude_weight, args.unconditional_weight) < 0:
            fail("Oracle bottleneck loss weights must be non-negative")
        if args.structure_weight == 0 and args.cfg_delta_weight == 0:
            fail("Oracle bottleneck requires structure or CFG-delta supervision")
        train_native_bottleneck_oracle(args)
    elif args.command == "cfg-delta-distill":
        from cinter_ella_train import train_cfg_delta_distill
        if args.steps < 1 or args.batch_size < 1:
            fail("Pass 29 steps and batch size must be positive")
        if args.lr <= 0 or args.pleias_lora_lr <= 0:
            fail("Pass 29 TSC and Pleias LoRA learning rates must be positive")
        if args.cfg_delta_weight <= 0 or args.cfg_direction_weight < 0 or args.cfg_magnitude_weight < 0 or args.unconditional_functional_weight < 0:
            fail("Pass 29 CFG-delta weight must be positive and auxiliary weights non-negative")
        train_cfg_delta_distill(args)
    elif args.command == "functional-distill":
        from cinter_ella_train import train_functional_distill
        if args.steps < 1 or args.batch_size < 1:
            fail("Pass 28 steps and batch size must be positive")
        if args.lr <= 0 or args.pleias_lora_lr <= 0:
            fail("Pass 28 TSC and Pleias LoRA learning rates must be positive")
        if args.functional_weight <= 0 or args.unconditional_functional_weight < 0:
            fail("Pass 28 functional weight must be positive and unconditional weight non-negative")
        train_functional_distill(args)
    elif args.command == "matched-regression":
        from cinter_ella_train import render_checkpoint_regression_comparison
        render_checkpoint_regression_comparison(args)
    elif args.command == "isolate-conditioning-unet":
        from cinter_ella_train import render_conditioning_unet_isolation
        render_conditioning_unet_isolation(args)
    elif args.command == "cache":
        if args.resolution != 512:
            fail("Phase 0 Mitsua adapter cache resolution is fixed at 512")
        if args.cache_batch_size < 1 or args.cache_shard_size < 1:
            fail("Cache batch/shard sizes must be positive")
        cache_command(args)
    elif args.command == "train-cached":
        if args.steps < 1 or args.batch_size < 1 or args.lora_rank < 1:
            fail("Training steps/batch size must be positive")
        if args.log_every < 1 or args.checkpoint_every < 1 or args.validate_every < 1:
            fail("Logging/checkpoint/validation intervals must be positive")
        if args.validation_batches < 1:
            fail("--validation-batches must be positive")
        if args.bridge_only_steps < 0 or args.bridge_only_steps > args.steps:
            fail("--bridge-only-steps must be between 0 and --steps")
        if min(
            args.diffusion_weight, args.token_cosine_weight, args.token_relation_weight,
            args.pooled_direction_weight, args.variance_weight, args.pointwise_mse_weight,
            args.cross_prompt_relation_weight, args.cross_prompt_contrastive_weight,
        ) < 0:
            fail("Legacy semantic objective weights must be non-negative")
        if args.contrastive_temperature <= 0:
            fail("--contrastive-temperature must be positive")
        if min(args.lr, args.refine_bridge_lr, args.lora_lr) < 0:
            fail("Training learning rates must be non-negative")
        if min(
            args.semantic_geometry_weight, args.timestep_zero_geometry_weight,
            args.native_conditioning_weight, args.native_relation_weight, args.native_moment_weight,
            args.native_separation_weight, args.native_unconditional_weight, args.native_identity_weight, args.native_structure_weight,
        ) < 0:
            fail("Pass 23/24/25/26/27 semantic alignment weights must be non-negative")
        if not (0.0 < args.semantic_geometry_min_ratio <= 1.0):
            fail("--semantic-geometry-min-ratio must be in (0, 1]")
        if sum(bool(v) for v in (args.adopt_pass20_output, args.adopt_pass22_output, args.adopt_pass23_output, args.adopt_pass24_output, args.adopt_pass25_output, args.adopt_pass26_output)) > 1:
            fail("Use only one adoption source: --adopt-pass20-output, --adopt-pass22-output, --adopt-pass23-output, --adopt-pass24-output, or --adopt-pass25-output, or --adopt-pass26-output")
        if args.adopt_pass22_output and args.semantic_geometry_weight <= 0 and args.timestep_zero_geometry_weight <= 0:
            fail("--adopt-pass22-output requires a non-zero Pass 23 semantic geometry weight")
        if args.adopt_pass23_output and max(
            args.native_conditioning_weight, args.native_relation_weight, args.native_moment_weight
        ) <= 0:
            fail("--adopt-pass23-output requires a non-zero Pass 24 native-conditioning alignment weight")
        if args.adopt_pass24_output and max(args.native_separation_weight, args.native_unconditional_weight) <= 0:
            fail("--adopt-pass24-output requires a non-zero Pass 25 native separation or unconditional weight")
        if args.adopt_pass25_output and args.native_identity_weight <= 0:
            fail("--adopt-pass25-output requires a non-zero Pass 26 native identity weight")
        if args.adopt_pass26_output and args.native_structure_weight <= 0:
            fail("--adopt-pass26-output requires a non-zero Pass 27 native structure weight")
        if not (0.0 < args.native_separation_min_ratio <= 1.0):
            fail("--native-separation-min-ratio must be in (0, 1]")
        if not (0.0 <= args.native_semantic_guard_min_fraction <= 1.0):
            fail("--native-semantic-guard-min-fraction must be in [0, 1]")
        if not (-1.0 <= args.native_unconditional_min_cosine <= 1.0):
            fail("--native-unconditional-min-cosine must be in [-1, 1]")
        if args.native_identity_temperature <= 0:
            fail("--native-identity-temperature must be positive")
        if not (-1.0 <= args.native_identity_equivalent_cosine <= 1.0):
            fail("--native-identity-equivalent-cosine must be in [-1, 1]")
        if not (0.0 <= args.native_identity_min_accuracy <= 1.0):
            fail("--native-identity-min-accuracy must be in [0, 1]")
        if args.native_structure_temperature <= 0:
            fail("--native-structure-temperature must be positive")
        if not (-1.0 <= args.native_structure_equivalent_cosine <= 1.0):
            fail("--native-structure-equivalent-cosine must be in [-1, 1]")
        if not (0.0 <= args.native_structure_min_accuracy <= 1.0):
            fail("--native-structure-min-accuracy must be in [0, 1]")
        if not (-1.0 <= args.native_structure_min_own_score <= 1.0):
            fail("--native-structure-min-own-score must be in [-1, 1]")
        if max(
            args.native_conditioning_weight, args.native_relation_weight, args.native_moment_weight,
            args.native_separation_weight, args.native_unconditional_weight, args.native_identity_weight, args.native_structure_weight,
        ) > 0 and args.lora_lr <= 0:
            fail("Pass 24/25/26/27 native alignment requires --lora-lr > 0 so live Pleias captions/LoRA and the full joint bridge are active")
        if args.lora_alpha <= 0:
            fail("--lora-alpha must be positive")
        if args.lora_lr > 0.0:
            if args.bridge_only_steps != 0:
                fail("Pass 22/23 LaVi-Bridge joint training requires --bridge-only-steps 0 so Pleias LoRA, ELLA, and Mitsua bridge LoRA train together")
        elif args.bridge_only_steps != args.steps:
            fail("Pass 20 ELLA requires --bridge-only-steps == --steps so Mitsua remains fully frozen")
        train_cached_command(args)
    else:
        fail(f"Unsupported command: {args.command}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCinter adapter operation: INTERRUPTED — completed cache shards/training checkpoints are preserved for resume.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
