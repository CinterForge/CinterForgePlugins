#!/usr/bin/env python3
"""Cinter Phase 0 conditioning oracle / falsification suite.

This is deliberately NOT a training pass. It renders the same fixed semantic
prompts through four conditioning routes while holding seed, scheduler, steps,
CFG, latent initialization, U-Net, and VAE constant as far as each route allows:

  1. native_mitsua  - Mitsua's original tokenizer/text encoder through an explicitly
                      assembled StableDiffusionPipeline using the packaged local components
  2. direct_teacher - construction-safe Mitsua teacher embeddings injected into
                      the same manual U-Net generation path used by Cinter tests
  3. v4_bridge      - frozen Pleias -> distilled V4 adapter -> base Mitsua U-Net
  4. pass17a        - frozen Pleias -> current V4-residual connector -> Mitsua U-Net
                      with the checkpoint's K/V LoRA enabled

The suite is a diagnostic decision gate:
  * native fails => Mitsua itself is unsuitable for these target prompts/settings.
  * native works, direct_teacher fails => Cinter's manual conditioning/generation path
    differs materially from Mitsua's native pipeline.
  * native + direct work, bridges fail => the learned Pleias->Mitsua translation is
    the failure, not the image model or generation plumbing.

No model is modified on disk. No outer build script needs to change.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
import sys
from pathlib import Path
from typing import Any

from cinter_adapter import (
    AdapterConfig,
    PASS15_REGRESSION_GUIDANCE,
    PASS15_REGRESSION_PROMPTS,
    PASS15_REGRESSION_SIZE,
    PASS15_REGRESSION_STEPS,
    cinter_paths,
    encode_pleias,
    fail,
    inject_conditioning_lora,
    load_conditioning_lora_state,
    load_semantic_teacher,
    make_adapter,
    pass16_adapter_config,
    runtime_dtype,
    select_device,
    semantic_teacher_conditioning,
    set_conditioning_lora_enabled,
    sha256,
)

# Standalone DLC scripts must resolve generated products outside Cinter.
SERVER_ROOT = Path(__file__).resolve().parents[3]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from cf.io.CinterFileIO import cinterforgeBuildsRootPath

BUILDS_ROOT = cinterforgeBuildsRootPath(Path(__file__).resolve().parents[4])

SCHEMA = "cinterforge.cinter-conditioning-oracle.v1"


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def seeded_noise(torch: Any, shape: tuple[int, ...], seed: int, device: str, dtype: Any) -> Any:
    # CPU generator makes the latent source deterministic across CUDA/MPS/CPU runs.
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(device=device, dtype=dtype)


def decode_image(torch: Any, vae: Any, latents: Any) -> Any:
    from PIL import Image
    import numpy as np

    with torch.no_grad():
        image = vae.decode(latents / 0.18215).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    array = (
        image[0].detach().to(device="cpu", dtype=torch.float32)
        .permute(1, 2, 0).numpy()
    )
    array = (array * 255.0).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def manual_generate(
    torch: Any,
    unet: Any,
    vae: Any,
    scheduler: Any,
    cond: Any,
    uncond: Any,
    seed: int,
    device: str,
    dtype: Any,
) -> Any:
    latent_side = PASS15_REGRESSION_SIZE // 8
    raw_noise = seeded_noise(
        torch, (1, unet.config.in_channels, latent_side, latent_side), seed, device, dtype
    )
    scheduler.set_timesteps(PASS15_REGRESSION_STEPS, device=device)
    latents = raw_noise * scheduler.init_noise_sigma
    cond = cond.to(device=device, dtype=dtype)
    uncond = uncond.to(device=device, dtype=dtype)
    with torch.no_grad():
        for timestep in scheduler.timesteps:
            latent_input = torch.cat([latents, latents], dim=0)
            latent_input = scheduler.scale_model_input(latent_input, timestep)
            encoder_states = torch.cat([uncond, cond], dim=0)
            noise = unet(latent_input, timestep, encoder_hidden_states=encoder_states).sample
            noise_uncond, noise_cond = noise.chunk(2)
            guided = noise_uncond + PASS15_REGRESSION_GUIDANCE * (noise_cond - noise_uncond)
            latents = scheduler.step(guided, timestep, latents).prev_sample
    return decode_image(torch, vae, latents)


def image_metrics(a_path: Path, b_path: Path) -> dict[str, float]:
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(a_path).convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(Image.open(b_path).convert("RGB"), dtype=np.float32) / 255.0
    delta = a - b
    return {
        "pixel_mae": float(np.mean(np.abs(delta))),
        "pixel_rmse": float(np.sqrt(np.mean(delta * delta))),
        "pixel_max_abs": float(np.max(np.abs(delta))),
    }


def conditioning_metrics(torch: Any, a: Any, b: Any) -> dict[str, float]:
    af = a.detach().float().reshape(-1, a.shape[-1])
    bf = b.detach().float().reshape(-1, b.shape[-1])
    if af.shape != bf.shape:
        return {"shape_match": False, "a_tokens": int(af.shape[0]), "b_tokens": int(bf.shape[0])}
    cosine = torch.nn.functional.cosine_similarity(af, bf, dim=-1)
    diff = af - bf
    return {
        "shape_match": True,
        "mean_token_cosine": float(cosine.mean().item()),
        "min_token_cosine": float(cosine.min().item()),
        "mse": float((diff * diff).mean().item()),
        "max_abs": float(diff.abs().max().item()),
    }


def release(torch: Any, *objects: Any) -> None:
    for obj in objects:
        try:
            if obj is not None and hasattr(obj, "to"):
                obj.to("cpu")
        except Exception:
            pass
    del objects
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_manual_mitsua(torch: Any, paths: dict[str, Path], device: str, dtype: Any) -> tuple[Any, Any, Any]:
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel

    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]), subfolder="unet", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    vae = AutoencoderKL.from_pretrained(
        str(paths["mitsua"]), subfolder="vae", local_files_only=True,
        torch_dtype=dtype, use_safetensors=False,
    )
    scheduler = DDIMScheduler.from_pretrained(
        str(paths["mitsua"]), subfolder="scheduler", local_files_only=True
    )
    for model in (unet, vae):
        model.requires_grad_(False)
        model.eval()
        model.to(device)
    return unet, vae, scheduler


def load_v4_adapter(torch: Any, checkpoint_path: Path, device: str, dtype: Any) -> Any:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict):
        fail(f"V4 checkpoint has no state_dict: {checkpoint_path}")
    adapter = make_adapter(torch, AdapterConfig())
    missing, unexpected = adapter.load_state_dict(state, strict=False)
    if missing or unexpected:
        fail(f"V4 checkpoint mismatch: missing={missing} unexpected={unexpected}")
    adapter.requires_grad_(False)
    adapter.eval()
    adapter.to(device=device, dtype=dtype)
    return adapter


def load_current_checkpoint(torch: Any, checkpoint_path: Path, device: str, dtype: Any) -> tuple[Any, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        fail(f"Current Cinter checkpoint is not a mapping: {checkpoint_path}")

    state = checkpoint.get("state_dict")
    if not isinstance(state, dict):
        state = checkpoint.get("adapter_state")
    if not isinstance(state, dict):
        fail(f"Current Cinter checkpoint has no adapter state: {checkpoint_path}")

    cfg_raw = checkpoint.get("config")
    if isinstance(cfg_raw, dict):
        cfg = AdapterConfig(**cfg_raw)
    else:
        cfg = pass16_adapter_config()
    adapter = make_adapter(torch, cfg)
    missing, unexpected = adapter.load_state_dict(state, strict=False)
    if missing or unexpected:
        fail(f"Current connector checkpoint mismatch: missing={missing} unexpected={unexpected}")
    adapter.requires_grad_(False)
    adapter.eval()
    adapter.to(device=device, dtype=dtype)

    lora_state = checkpoint.get("conditioning_lora_state")
    if not isinstance(lora_state, dict):
        fail(
            f"Current checkpoint has no conditioning_lora_state: {checkpoint_path}. "
            "Use adapter_best.pt or a Pass 17a training_state.pt."
        )
    rank = int(checkpoint.get("conditioning_lora_rank", 4))
    alpha = float(checkpoint.get("conditioning_lora_alpha", 4.0))
    targets_raw = checkpoint.get("conditioning_lora_targets", ["to_k", "to_v"])
    targets = tuple(str(value) for value in targets_raw)
    return adapter, {"state": lora_state, "rank": rank, "alpha": alpha, "targets": targets, "config": cfg_raw}


def make_contact_sheet(output_dir: Path) -> Path:
    from PIL import Image, ImageDraw

    routes = ["native_mitsua", "direct_teacher", "v4_bridge", "pass17a"]
    prompts = [prompt_id for prompt_id, _prompt, _seed in PASS15_REGRESSION_PROMPTS]
    cell = PASS15_REGRESSION_SIZE
    header = 48
    label_w = 150
    canvas = Image.new("RGB", (label_w + cell * len(routes), header + cell * len(prompts)), "white")
    draw = ImageDraw.Draw(canvas)
    for col, route in enumerate(routes):
        draw.text((label_w + col * cell + 8, 14), route, fill="black")
    for row, prompt_id in enumerate(prompts):
        draw.text((8, header + row * cell + 14), prompt_id, fill="black")
        for col, route in enumerate(routes):
            image_path = output_dir / route / f"{prompt_id}.png"
            image = Image.open(image_path).convert("RGB")
            canvas.paste(image, (label_w + col * cell, header + row * cell))
    path = output_dir / "oracle_contact_sheet.png"
    canvas.save(path, format="PNG")
    return path


def oracle_command(args: argparse.Namespace) -> None:
    try:
        import torch
        from diffusers import DDIMScheduler, StableDiffusionPipeline
        from transformers import AutoModelForCausalLM, AutoTokenizer, CLIPTokenizer
    except Exception as exc:
        fail(f"Cinter oracle dependencies unavailable: {exc}")

    def project_path(value: str | Path) -> Path:
        """Resolve explicit user paths without silently rebasing them."""
        return Path(value).expanduser().resolve()

    model_root = project_path(args.root)
    paths = cinter_paths(model_root)
    device = select_device(torch, args.device)
    dtype = runtime_dtype(torch, device)
    output_dir = project_path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    v4_path = project_path(args.v4_adapter)
    current_path = project_path(args.current_checkpoint) if args.current_checkpoint else paths["adapter"] / "adapter_best.pt"
    if not v4_path.is_file():
        fail(f"V4 adapter checkpoint missing: {v4_path}")
    if not current_path.is_file():
        fallback = paths["adapter"] / "training_state.pt"
        if args.current_checkpoint is None and fallback.is_file():
            current_path = fallback
        else:
            fail(f"Current Pass 17a checkpoint missing: {current_path}")

    print("Cinter conditioning oracle: START", flush=True)
    print(f"  device: {device}", flush=True)
    print(f"  output: {output_dir}", flush=True)
    print(f"  V4 checkpoint: {v4_path}", flush=True)
    print(f"  current checkpoint: {current_path}", flush=True)
    print("  routes: native_mitsua -> direct_teacher -> v4_bridge -> pass17a", flush=True)

    for route in ("native_mitsua", "direct_teacher", "v4_bridge", "pass17a"):
        (output_dir / route).mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": device,
        "dtype": str(dtype),
        "generation": {
            "steps": PASS15_REGRESSION_STEPS,
            "guidance": PASS15_REGRESSION_GUIDANCE,
            "size": PASS15_REGRESSION_SIZE,
            "scheduler": "DDIM",
            "negative_prompt": "",
            "shared_seed_per_prompt": True,
        },
        "inputs": {
            "v4_adapter": str(v4_path),
            "v4_adapter_sha256": sha256(v4_path),
            "current_checkpoint": str(current_path),
            "current_checkpoint_sha256": sha256(current_path),
        },
        "prompts": {},
    }

    # ------------------------------------------------------------------
    # Stage A: native Mitsua oracle + cache construction-safe teacher embeddings.
    # ------------------------------------------------------------------
    # Load the construction-safe original Mitsua text encoder, but deliberately
    # use the *slow* CLIPTokenizer for StableDiffusionPipeline.  The installed
    # Diffusers version type-checks this constructor slot against
    # PreTrainedTokenizer; CLIPTokenizerFast is a PreTrainedTokenizerFast and is
    # rejected even though it tokenizes the same CLIP vocabulary.  This is a
    # loader/API compatibility issue, not a model incompatibility.
    _fast_teacher_tokenizer, teacher_encoder = load_semantic_teacher(paths, device, dtype)
    teacher_tokenizer = CLIPTokenizer.from_pretrained(
        str(paths["mitsua"] / "tokenizer"), local_files_only=True
    )
    del _fast_teacher_tokenizer

    # Assemble the native Mitsua pipeline explicitly from the exact same local
    # U-Net/VAE/scheduler components used by the manual oracle routes.  Do not
    # call StableDiffusionPipeline.from_pretrained(): that path tries to infer
    # and validate packaged tokenizer/text-encoder component classes and is the
    # source of the CLIPTokenizerFast type failure seen on Windows.
    native_unet, native_vae, native_scheduler = load_manual_mitsua(
        torch, paths, device, dtype
    )
    native_pipe = StableDiffusionPipeline(
        vae=native_vae,
        text_encoder=teacher_encoder,
        tokenizer=teacher_tokenizer,
        unet=native_unet,
        scheduler=DDIMScheduler.from_config(native_scheduler.config),
        safety_checker=None,
        feature_extractor=None,
        image_encoder=None,
        requires_safety_checker=False,
    )
    native_pipe.set_progress_bar_config(disable=True)
    native_pipe.to(device)

    texts = [prompt for _prompt_id, prompt, _seed in PASS15_REGRESSION_PROMPTS] + [""]
    direct_teacher_all = semantic_teacher_conditioning(
        torch, teacher_tokenizer, teacher_encoder, texts, device
    ).detach().to(device="cpu", dtype=torch.float32)
    torch.save({"texts": texts, "conditioning": direct_teacher_all}, output_dir / "saved_teacher_conditioning.pt")

    native_prompt_embeds: dict[str, Any] = {}
    for index, (prompt_id, prompt, seed) in enumerate(PASS15_REGRESSION_PROMPTS):
        print(f"  native Mitsua: {prompt_id}", flush=True)
        latent_side = PASS15_REGRESSION_SIZE // 8
        raw_noise = seeded_noise(
            torch, (1, native_pipe.unet.config.in_channels, latent_side, latent_side), seed, device, dtype
        )
        started = time.monotonic()
        with torch.no_grad():
            result = native_pipe(
                prompt=prompt,
                negative_prompt="",
                num_inference_steps=PASS15_REGRESSION_STEPS,
                guidance_scale=PASS15_REGRESSION_GUIDANCE,
                width=PASS15_REGRESSION_SIZE,
                height=PASS15_REGRESSION_SIZE,
                latents=raw_noise,
                output_type="pil",
            )
        image_path = output_dir / "native_mitsua" / f"{prompt_id}.png"
        result.images[0].save(image_path, format="PNG")

        prompt_report: dict[str, Any] = {
            "prompt": prompt,
            "seed": seed,
            "routes": {
                "native_mitsua": {
                    "image": str(image_path.relative_to(output_dir)),
                    "image_sha256": sha256(image_path),
                    "elapsed_seconds": time.monotonic() - started,
                }
            },
        }
        # Compare the training-time teacher encoding with Diffusers' own native
        # prompt encoder when this installed Diffusers version exposes encode_prompt.
        try:
            with torch.no_grad():
                encoded = native_pipe.encode_prompt(
                    prompt=prompt,
                    device=device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=True,
                    negative_prompt="",
                )
            native_positive = encoded[0] if isinstance(encoded, tuple) else None
            if native_positive is not None:
                native_prompt_embeds[prompt_id] = native_positive.detach().to(device="cpu", dtype=torch.float32)
                prompt_report["teacher_vs_native_prompt_embedding"] = conditioning_metrics(
                    torch, direct_teacher_all[index:index + 1], native_prompt_embeds[prompt_id]
                )
        except Exception as exc:
            prompt_report["native_prompt_embedding_probe"] = f"unavailable: {type(exc).__name__}: {exc}"
        report["prompts"][prompt_id] = prompt_report

    # Release the native pipeline before loading the manual stack. Teacher tensors
    # have been serialized and cached in CPU memory, so the teacher is no longer needed.
    release(torch, native_pipe, teacher_encoder)
    del native_pipe, teacher_encoder, teacher_tokenizer

    # ------------------------------------------------------------------
    # Stage B: one manual Mitsua stack shared by direct/V4/current routes.
    # ------------------------------------------------------------------
    unet, vae, manual_scheduler = load_manual_mitsua(torch, paths, device, dtype)
    saved_teacher = torch.load(output_dir / "saved_teacher_conditioning.pt", map_location="cpu", weights_only=False)["conditioning"]
    empty_teacher = saved_teacher[-1:]

    for index, (prompt_id, _prompt, seed) in enumerate(PASS15_REGRESSION_PROMPTS):
        print(f"  direct teacher injection: {prompt_id}", flush=True)
        image = manual_generate(
            torch, unet, vae, manual_scheduler,
            saved_teacher[index:index + 1], empty_teacher,
            seed, device, dtype,
        )
        image_path = output_dir / "direct_teacher" / f"{prompt_id}.png"
        image.save(image_path, format="PNG")
        report["prompts"][prompt_id]["routes"]["direct_teacher"] = {
            "image": str(image_path.relative_to(output_dir)),
            "image_sha256": sha256(image_path),
        }
        report["prompts"][prompt_id]["native_vs_direct_image"] = image_metrics(
            output_dir / "native_mitsua" / f"{prompt_id}.png", image_path
        )

    # Pleias is needed only once. Encode all prompts + empty, then release the 1B model.
    pleias_tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    pleias_llm = AutoModelForCausalLM.from_pretrained(
        str(paths["pleias"]), local_files_only=True, torch_dtype=dtype
    )
    pleias_llm.requires_grad_(False)
    pleias_llm.eval()
    pleias_llm.to(device)
    pleias_hidden, pleias_mask = encode_pleias(
        torch, pleias_tokenizer, pleias_llm, texts, device, dtype
    )
    pleias_hidden = pleias_hidden.detach().to(device="cpu", dtype=torch.float16)
    pleias_mask = pleias_mask.detach().to(device="cpu", dtype=torch.uint8)
    release(torch, pleias_llm)
    del pleias_llm, pleias_tokenizer

    # ------------------------------------------------------------------
    # Stage C: V4 bridge, base Mitsua U-Net, no conditioning LoRA.
    # ------------------------------------------------------------------
    v4 = load_v4_adapter(torch, v4_path, device, dtype)
    with torch.no_grad():
        v4_conditioning = v4(
            pleias_hidden.to(device=device, dtype=dtype),
            pleias_mask.to(device=device, dtype=torch.long),
        ).detach().to(device="cpu", dtype=torch.float32)
    release(torch, v4)
    del v4
    for index, (prompt_id, _prompt, seed) in enumerate(PASS15_REGRESSION_PROMPTS):
        print(f"  V4 bridge: {prompt_id}", flush=True)
        image = manual_generate(
            torch, unet, vae, manual_scheduler,
            v4_conditioning[index:index + 1], v4_conditioning[-1:],
            seed, device, dtype,
        )
        image_path = output_dir / "v4_bridge" / f"{prompt_id}.png"
        image.save(image_path, format="PNG")
        report["prompts"][prompt_id]["routes"]["v4_bridge"] = {
            "image": str(image_path.relative_to(output_dir)),
            "image_sha256": sha256(image_path),
            "conditioning_vs_teacher": conditioning_metrics(
                torch, v4_conditioning[index:index + 1], saved_teacher[index:index + 1]
            ),
        }

    # ------------------------------------------------------------------
    # Stage D: current Pass 17a connector + checkpoint K/V LoRA.
    # ------------------------------------------------------------------
    current_adapter, lora = load_current_checkpoint(torch, current_path, device, dtype)
    injected = inject_conditioning_lora(
        torch, unet, rank=lora["rank"], alpha=lora["alpha"], targets=lora["targets"]
    )
    # inject_conditioning_lora creates new FP32 LoRA Linear layers.  Because the
    # base U-Net is already resident on CUDA at this point, those newly-created
    # layers begin life on CPU unless we explicitly move the augmented module.
    # Preserve their FP32 master dtype while moving them to the same device as
    # the frozen Mitsua projections; otherwise the first Pass 17a matmul mixes
    # CUDA activations with CPU LoRA weights.
    unet.to(device=device)
    load_conditioning_lora_state(unet, lora["state"])
    set_conditioning_lora_enabled(unet, True)
    requested_device = torch.device(device)
    if requested_device.type == "cuda" and requested_device.index is None:
        requested_device = torch.device("cuda", torch.cuda.current_device())
    lora_devices = {parameter.device for parameter in injected}
    mismatched_devices = sorted(
        {str(actual) for actual in lora_devices if actual != requested_device}
    )
    if mismatched_devices:
        fail(
            "Pass 17a oracle LoRA device placement failed: "
            f"expected={requested_device} actual={sorted(str(value) for value in lora_devices)}"
        )
    print(
        f"  Pass 17a oracle LoRA: modules={len(injected) // 2} device={device} "
        f"master_dtype={injected[0].dtype}",
        flush=True,
    )
    with torch.no_grad():
        current_conditioning = current_adapter(
            pleias_hidden.to(device=device, dtype=dtype),
            pleias_mask.to(device=device, dtype=torch.long),
        ).detach().to(device="cpu", dtype=torch.float32)
    for index, (prompt_id, _prompt, seed) in enumerate(PASS15_REGRESSION_PROMPTS):
        print(f"  Pass 17a: {prompt_id}", flush=True)
        image = manual_generate(
            torch, unet, vae, manual_scheduler,
            current_conditioning[index:index + 1], current_conditioning[-1:],
            seed, device, dtype,
        )
        image_path = output_dir / "pass17a" / f"{prompt_id}.png"
        image.save(image_path, format="PNG")
        report["prompts"][prompt_id]["routes"]["pass17a"] = {
            "image": str(image_path.relative_to(output_dir)),
            "image_sha256": sha256(image_path),
            "conditioning_vs_teacher": conditioning_metrics(
                torch, current_conditioning[index:index + 1], saved_teacher[index:index + 1]
            ),
        }
    report["pass17a_lora"] = {
        "modules_injected": int(len(injected)),
        "rank": int(lora["rank"]),
        "alpha": float(lora["alpha"]),
        "targets": list(lora["targets"]),
    }

    contact_sheet = make_contact_sheet(output_dir)
    report["contact_sheet"] = contact_sheet.name
    atomic_json(output_dir / "oracle_report.json", report)

    print("Cinter conditioning oracle: PASS (diagnostic suite completed)", flush=True)
    print(f"  report: {output_dir / 'oracle_report.json'}", flush=True)
    print(f"  contact sheet: {contact_sheet}", flush=True)
    print("  Decision rule:", flush=True)
    print("    native fails -> Mitsua capability/model problem", flush=True)
    print("    native works + direct fails -> manual conditioning/generation path problem", flush=True)
    print("    native/direct work + bridges fail -> Pleias->Mitsua connector problem", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(BUILDS_ROOT / "Packs" / "Built"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument(
        "--output",
        default=str(BUILDS_ROOT / "Packs" / "Built" / "Cinter" / "_construction" / "oracle"),
        help="Diagnostic output directory; existing route images may be overwritten",
    )
    parser.add_argument(
        "--v4-adapter",
        default=str(BUILDS_ROOT / "Packs" / "Built" / "Cinter" / "_construction" / "adapter_distilled" / "adapter.pt"),
    )
    parser.add_argument(
        "--current-checkpoint",
        default=None,
        help="Pass 17a adapter_best.pt/training_state.pt; defaults to adapter_best.pt then training_state.pt",
    )
    args = parser.parse_args()
    oracle_command(args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=__import__("sys").stderr)
        raise SystemExit(1)
