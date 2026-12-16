#!/usr/bin/env python3
"""Standalone Phase 0 Cinter tester.

This tool deliberately bypasses CinterForge UI/runtime integration so the
constructed model stack can be evaluated independently before Phase 1/2 app
wiring.

Two test surfaces are provided:

* ``chat`` exercises Pleias as Cinter's language core.  This is a base-model
  chat test only; Phase 1 RAG routing is intentionally not implemented here.
* ``image`` exercises the trained Pleias -> Cinter adapter -> Mitsua path.
  Long user prompts are first interpreted by Pleias into a compact visual
  conditioning description, then encoded through the trained adapter.  The
  original Mitsua/OpenCLIP text encoder is never loaded.

The image command fails loudly until adapter training has completed and the
adapter metadata/weights are present and valid.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

SERVER_ROOT = Path(__file__).resolve().parents[3]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from cinter_adapter import (
    AdapterConfig,
    cinter_paths,
    encode_pleias,
    fail,
    load_contract_and_config,
    make_adapter,
    inject_conditioning_lora,
    load_conditioning_lora_state,
    runtime_dtype,
    select_device,
    sha256,
)

STANDALONE_SCHEMA = "cinterforge.cinter-standalone-test.v1"
ADAPTER_TRAINING_SCHEMA = "cinterforge.cinter-adapter-training.v1"
DEFAULT_IMAGE_PROMPT_BUDGET = 72


def _cinterforge_repo_root() -> Path:
    """Resolve the CinterForge repository root from this source file.

    The normal developer shell is the parent Cinter repository (for example
    D:\\Source\\Cinter), so CLI defaults must never depend on cwd.
    """
    script = Path(__file__).resolve()
    try:
        repo_root = script.parents[4]
    except IndexError:
        fail(f"Unable to resolve CinterForge repository root from script path: {script}")
    if not (repo_root / "CinterForgeServer").is_dir():
        fail(f"Resolved CinterForge repository root is invalid: {repo_root}")
    return repo_root


def _default_model_root() -> Path:
    from cf.io.CinterFileIO import cinterforgeBuildsRootPath

    return cinterforgeBuildsRootPath(_cinterforge_repo_root()) / "Packs" / "Built"


def _default_test_output() -> Path:
    from cf.io.CinterFileIO import cinterforgeBuildsRootPath

    return cinterforgeBuildsRootPath(_cinterforge_repo_root()) / "CinterTraining" / "Tests" / "cinter_test.png"


def _load_torch_and_transformers() -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        fail(f"Cinter standalone language dependencies unavailable: {exc}")
    return torch, AutoModelForCausalLM, AutoTokenizer


def _load_language_runtime(model_root: Path, device_request: str) -> dict[str, Any]:
    torch, AutoModelForCausalLM, AutoTokenizer = _load_torch_and_transformers()
    pleias_path = cinter_paths(model_root)["pleias"]
    if not pleias_path.is_dir():
        fail(f"Staged Pleias model directory is missing: {pleias_path}")
    device = select_device(torch, device_request)
    dtype = runtime_dtype(torch, device)
    paths = cinter_paths(model_root)
    tokenizer = AutoTokenizer.from_pretrained(str(paths["pleias"]), local_files_only=True)
    llm = AutoModelForCausalLM.from_pretrained(
        str(paths["pleias"]), local_files_only=True, torch_dtype=dtype
    )
    llm.requires_grad_(False)
    llm.eval()
    llm.to(device)
    return {
        "torch": torch,
        "tokenizer": tokenizer,
        "llm": llm,
        "device": device,
        "dtype": dtype,
        "paths": paths,
    }


def _model_context_length(llm: Any, tokenizer: Any) -> int:
    values: list[int] = []
    for value in (
        getattr(llm.config, "max_position_embeddings", None),
        getattr(tokenizer, "model_max_length", None),
    ):
        if isinstance(value, int) and 0 < value < 1_000_000:
            values.append(value)
    return min(values) if values else 4096


def _format_conversation(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    template = getattr(tokenizer, "chat_template", None)
    if template:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception as exc:
            fail(f"Pleias tokenizer chat template failed: {exc}")
    parts: list[str] = []
    for message in messages:
        role = message["role"].strip().upper()
        content = message["content"].strip()
        parts.append(f"{role}: {content}")
    parts.append("ASSISTANT:")
    return "\n\n".join(parts)



def _first_assistant_turn(text: str) -> str:
    """Return only the first assistant turn from free-running causal output.

    Pleias can continue the transcript after answering, emitting role markers such
    as ``USER:``/``ASSISTANT:``.  A standalone Cinter request is exactly one
    assistant turn, so later synthetic turns are never part of the answer.
    """
    value = text.strip()
    if not value:
        return value

    # Role continuations are accepted only at line boundaries so ordinary prose
    # containing words such as "user" or "assistant" is not truncated.
    markers = (
        "\nUSER:",
        "\nUSER :",
        "\nASSISTANT:",
        "\nASSISTANT :",
        "\nSYSTEM:",
        "\nSYSTEM :",
        "\nUser:",
        "\nAssistant:",
        "\nSystem:",
    )
    cut = len(value)
    for marker in markers:
        pos = value.find(marker)
        if pos >= 0:
            cut = min(cut, pos)
    return value[:cut].strip()

def _sanitize_image_plan(text: str) -> str:
    """Remove transcript/role leakage from Pleias image-planner output."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        upper = line.upper()
        for prefix in ("CINTER:", "ASSISTANT:", "USER:", "SYSTEM:"):
            if upper.startswith(prefix):
                line = line[len(prefix):].strip()
                upper = line.upper()
                break
        if not line or upper in {"CINTER", "ASSISTANT", "USER", "SYSTEM"}:
            continue
        key = line.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(line)
    if not cleaned:
        return ""
    # The planner is instructed to emit one literal description.  Joining
    # unique lines preserves wrapped output while removing repeated transcript
    # continuations such as multiple CINTER: copies of the same prompt.
    return " ".join(cleaned).strip()


def _generate_text(
    rt: dict[str, Any],
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    torch = rt["torch"]
    tokenizer = rt["tokenizer"]
    llm = rt["llm"]
    prompt = _format_conversation(tokenizer, messages)
    context_limit = _model_context_length(llm, tokenizer)
    max_input = context_limit - max_new_tokens
    if max_input < 32:
        fail(
            f"Pleias context limit {context_limit} is too small for "
            f"max_new_tokens={max_new_tokens}"
        )
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=max_input,
    )
    input_ids = encoded["input_ids"].to(rt["device"])
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(rt["device"])
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": getattr(tokenizer, "eos_token_id", None)
        or getattr(tokenizer, "bos_token_id", None)
        or 0,
        "use_cache": True,
    }
    if temperature > 0:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p
    with torch.no_grad():
        output = llm.generate(**kwargs)
    generated = output[0, input_ids.shape[1]:]
    decoded = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return _first_assistant_turn(decoded)


def _read_prompt(prompt: str | None, prompt_file: str | None) -> str:
    if prompt and prompt_file:
        fail("Use either --prompt or --prompt-file, not both")
    if prompt_file:
        path = Path(prompt_file).resolve()
        if not path.is_file():
            fail(f"Prompt file does not exist: {path}")
        value = path.read_text(encoding="utf-8").strip()
    else:
        value = (prompt or "").strip()
    if not value:
        fail("A non-empty prompt is required")
    return value


def _truncate_conditioning_text(tokenizer: Any, text: str, token_budget: int) -> str:
    ids = tokenizer(
        text,
        add_special_tokens=False,
        padding=False,
        truncation=False,
    )["input_ids"]
    if len(ids) <= token_budget:
        return text.strip()
    return tokenizer.decode(ids[:token_budget], skip_special_tokens=True).strip()


def _plan_image_prompt(rt: dict[str, Any], user_prompt: str, token_budget: int) -> str:
    instruction = (
        "You are the image-planning stage of Cinter. Convert the user's full request into one concise, "
        "literal visual description for an image generator. Preserve the important subjects, counts, "
        "appearance, clothing, pose, camera/framing, background, lighting, style, and explicit constraints. "
        "Do not discuss the request, explain decisions, or add commentary. Return only the visual description. "
        f"Keep it compact enough to fit within approximately {token_budget} tokenizer tokens."
    )
    planned = _generate_text(
        rt,
        [
            {"role": "system", "content": instruction},
            {"role": "user", "content": user_prompt},
        ],
        max_new_tokens=max(96, token_budget * 2),
        temperature=0.0,
        top_p=1.0,
    )
    planned = _sanitize_image_plan(planned)
    if not planned:
        fail("Pleias returned an empty image plan")
    return _truncate_conditioning_text(rt["tokenizer"], planned, token_budget)


def _adapter_weights(paths: dict[str, Path], prefer_best: bool) -> tuple[Path, dict[str, Any]]:
    adapter_dir = paths["adapter"]
    best_path = adapter_dir / "adapter_best.pt"
    metadata_path = adapter_dir / "adapter_metadata.json"

    # The best validation checkpoint is deliberately self-contained so an
    # interrupted joint-training run can be evaluated before final runtime
    # artifacts/metadata are emitted.  --prefer-best is therefore a diagnostic
    # path and does not require the final trained metadata to exist yet.
    if prefer_best and best_path.is_file():
        metadata: dict[str, Any] = {}
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("schema") != ADAPTER_TRAINING_SCHEMA:
                fail(f"Unsupported adapter metadata schema: {metadata.get('schema')!r}")
        return best_path, metadata

    if not metadata_path.is_file():
        fail(
            "Cinter adapter has not completed training: missing "
            f"{metadata_path}. Use --prefer-best to test an available "
            "adapter_best.pt from an interrupted/in-progress training run."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema") != ADAPTER_TRAINING_SCHEMA:
        fail(f"Unsupported adapter metadata schema: {metadata.get('schema')!r}")
    if metadata.get("status") != "trained":
        fail(f"Cinter adapter is not trained: status={metadata.get('status')!r}")
    weights = adapter_dir / str(metadata.get("weights") or "adapter.pt")
    if not weights.is_file():
        fail(f"Trained Cinter adapter weights are missing: {weights}")
    if weights.name == str(metadata.get("weights")):
        declared_hash = metadata.get("weights_sha256")
        if declared_hash and sha256(weights) != declared_hash:
            fail(f"Cinter adapter hash mismatch: {weights}")
    return weights, metadata


def _load_image_runtime(model_root: Path, device_request: str, prefer_best: bool, teacher: bool = False) -> dict[str, Any]:
    language = _load_language_runtime(model_root, device_request)
    try:
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    except Exception as exc:
        fail(f"Cinter standalone image dependencies unavailable: {exc}")

    torch = language["torch"]
    paths = language["paths"]
    _contract, contract_cfg = load_contract_and_config(model_root)
    weights_path, adapter_metadata = _adapter_weights(paths, prefer_best)
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    checkpoint_config = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    if isinstance(checkpoint_config, dict):
        try:
            cfg = AdapterConfig(**checkpoint_config)
        except TypeError as exc:
            fail(f"Unsupported adapter checkpoint config in {weights_path}: {exc}")
    else:
        cfg = contract_cfg
    adapter_dtype = torch.float32 if cfg.architecture == "ella_tsc_v1" else language["dtype"]
    adapter = make_adapter(torch, cfg).to(device=language["device"], dtype=adapter_dtype)
    state_dict = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else None
    if not isinstance(state_dict, dict):
        fail(f"Adapter checkpoint has no state_dict: {weights_path}")
    adapter.load_state_dict(state_dict, strict=True)
    adapter.requires_grad_(False)
    adapter.eval()

    unet = UNet2DConditionModel.from_pretrained(
        str(paths["mitsua"]),
        subfolder="unet",
        local_files_only=True,
        torch_dtype=language["dtype"],
        use_safetensors=False,
    )
    if not teacher and cfg.architecture == "ella_tsc_v1":
        print("  conditioning: ELLA TSC; Mitsua U-Net remains frozen; no construction LoRA")
    elif not teacher and weights_path.name == "adapter_best.pt":
        lora_state = checkpoint.get("conditioning_lora_state") if isinstance(checkpoint, dict) else None
        if not isinstance(lora_state, dict):
            fail(f"Best Cinter checkpoint has no conditioning LoRA state: {weights_path}")
        rank = int(checkpoint.get("conditioning_lora_rank") or 8)
        alpha = float(checkpoint.get("conditioning_lora_alpha") or rank)
        raw_targets = checkpoint.get("conditioning_lora_targets")
        targets = tuple(raw_targets) if isinstance(raw_targets, list) and raw_targets else ("to_q", "to_k", "to_v", "to_out.0")
        inject_conditioning_lora(torch, unet, rank=rank, alpha=alpha, targets=targets)
        load_conditioning_lora_state(unet, lora_state)
        best_step = checkpoint.get("step")
        best_loss = checkpoint.get("validation_loss")
        print(
            f"  conditioning LoRA: embedded in {weights_path} "
            f"(step={best_step}, validation_loss={best_loss})"
        )
    else:
        lora_name = adapter_metadata.get("conditioning_lora")
        if lora_name and not teacher:
            lora_path = paths["adapter"] / str(lora_name)
            if not lora_path.is_file():
                fail(f"Cinter conditioning LoRA is missing: {lora_path}")
            rank = int(adapter_metadata.get("conditioning_lora_rank") or 8)
            alpha = float(adapter_metadata.get("conditioning_lora_alpha") or rank)
            raw_targets = adapter_metadata.get("conditioning_lora_targets")
            targets = tuple(raw_targets) if isinstance(raw_targets, list) and raw_targets else ("to_q", "to_k", "to_v", "to_out.0")
            inject_conditioning_lora(torch, unet, rank=rank, alpha=alpha, targets=targets)
            lora_checkpoint = torch.load(lora_path, map_location="cpu", weights_only=False)
            lora_state = lora_checkpoint.get("state_dict") if isinstance(lora_checkpoint, dict) else None
            if not isinstance(lora_state, dict):
                fail(f"Cinter conditioning LoRA checkpoint has no state_dict: {lora_path}")
            load_conditioning_lora_state(unet, lora_state)
            print(f"  conditioning LoRA: {lora_path}")

    vae = AutoencoderKL.from_pretrained(
        str(paths["mitsua"]),
        subfolder="vae",
        local_files_only=True,
        torch_dtype=language["dtype"],
        use_safetensors=False,
    )
    scheduler = DDIMScheduler.from_pretrained(
        str(paths["mitsua"]),
        subfolder="scheduler",
        local_files_only=True,
    )
    for model in (unet, vae):
        model.requires_grad_(False)
        model.eval()
        model.to(language["device"])
    language.update(
        {
            "adapter": adapter,
            "adapter_config": cfg,
            "unet": unet,
            "vae": vae,
            "scheduler": scheduler,
            "adapter_weights": weights_path,
            "adapter_metadata": adapter_metadata,
        }
    )
    return language


def _mitsua_teacher_conditioning(rt: dict[str, Any], texts: list[str]) -> Any:
    """Training/reference diagnostic only; never used by final Cinter runtime."""
    try:
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:
        fail(f"Mitsua teacher diagnostic dependencies unavailable: {exc}")
    tokenizer_path = rt["paths"]["mitsua"] / "tokenizer"
    encoder_path = rt["paths"]["construction"] / "teacher" / "mitsua_text_encoder"
    weights_path = encoder_path / "model.safetensors"
    if not weights_path.is_file():
        fail(
            "Safe Mitsua diagnostic teacher is not staged. Run `.\\Cinter setup --update-dlcs` "
            "first; setup downloads the official safetensors teacher artifact."
        )
    teacher_tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
    teacher_encoder = AutoModel.from_pretrained(
        str(encoder_path), local_files_only=True, torch_dtype=rt["dtype"], use_safetensors=True
    )
    teacher_encoder.requires_grad_(False)
    teacher_encoder.eval()
    teacher_encoder.to(rt["device"])
    tokens = teacher_tokenizer(
        texts, padding="max_length", truncation=True, max_length=77, return_tensors="pt"
    )
    kwargs = {"input_ids": tokens["input_ids"].to(rt["device"])}
    if "attention_mask" in tokens:
        kwargs["attention_mask"] = tokens["attention_mask"].to(rt["device"])
    with rt["torch"].no_grad():
        conditioning = teacher_encoder(**kwargs, return_dict=True).last_hidden_state
    if tuple(conditioning.shape[1:]) != (77, 1024):
        fail(f"Mitsua teacher conditioning shape mismatch: {tuple(conditioning.shape)}")
    return conditioning.to(dtype=rt["dtype"])


def _seeded_noise(torch: Any, shape: tuple[int, ...], seed: int, device: str, dtype: Any) -> Any:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(device=device, dtype=dtype)


def _decode_image(rt: dict[str, Any], latents: Any) -> Any:
    try:
        from PIL import Image
        import numpy as np
    except Exception as exc:
        fail(f"Image output dependencies unavailable: {exc}")
    torch = rt["torch"]
    with torch.no_grad():
        image = rt["vae"].decode(latents / 0.18215).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    array = (
        image[0]
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .permute(1, 2, 0)
        .numpy()
    )
    array = (array * 255.0).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def image_command(args: argparse.Namespace) -> None:
    user_prompt = _read_prompt(args.prompt, args.prompt_file)
    model_root = Path(args.root).resolve()
    rt = _load_image_runtime(model_root, args.device, args.prefer_best, args.teacher)
    torch = rt["torch"]

    if args.teacher:
        conditioning_text = user_prompt
        planner_used = False
    elif args.no_plan:
        conditioning_text = _truncate_conditioning_text(
            rt["tokenizer"], user_prompt, args.conditioning_tokens
        )
        planner_used = False
    else:
        print("Cinter image test: Pleias planning long-form request...", flush=True)
        conditioning_text = _plan_image_prompt(rt, user_prompt, args.conditioning_tokens)
        planner_used = True

    print("Cinter image test")
    print(f"  device: {rt['device']}")
    print(f"  original prompt chars: {len(user_prompt)}")
    print(f"  planner used: {planner_used}")
    print(f"  conditioning text: {conditioning_text}")
    print(f"  adapter: {rt['adapter_weights']}")
    print(f"  seed: {args.seed}")
    print(f"  steps: {args.steps}")
    print(f"  guidance: {args.guidance}")

    timestep_aware_ella = (not args.teacher and rt["adapter_config"].architecture == "ella_tsc_v1")
    hidden = mask = None
    cond = uncond = None
    if args.teacher:
        print("  conditioning source: Mitsua original text encoder (DIAGNOSTIC ONLY)")
        conditioning = _mitsua_teacher_conditioning(rt, [user_prompt, ""])
        cond = conditioning[0:1]
        uncond = conditioning[1:2]
    else:
        hidden, mask = encode_pleias(
            torch,
            rt["tokenizer"],
            rt["llm"],
            [conditioning_text, ""],
            rt["device"],
            rt["dtype"],
        )
        if not timestep_aware_ella:
            with torch.no_grad():
                conditioning = rt["adapter"](hidden, mask)
            cond = conditioning[0:1]
            uncond = conditioning[1:2]
        else:
            print("  conditioning source: Pleias -> ELLA TSC, recomputed every diffusion timestep")

    latent_h = args.height // 8
    latent_w = args.width // 8
    latents = _seeded_noise(
        torch,
        (1, rt["unet"].config.in_channels, latent_h, latent_w),
        args.seed,
        rt["device"],
        rt["dtype"],
    )
    scheduler = rt["scheduler"]
    scheduler.set_timesteps(args.steps, device=rt["device"])
    latents = latents * scheduler.init_noise_sigma

    started = time.monotonic()
    for index, timestep in enumerate(scheduler.timesteps, 1):
        latent_input = torch.cat([latents, latents], dim=0)
        latent_input = scheduler.scale_model_input(latent_input, timestep)
        if timestep_aware_ella:
            assert hidden is not None and mask is not None
            cond_len = max(1, int(mask[0].sum().item()))
            uncond_len = max(1, int(mask[1].sum().item()))
            with torch.no_grad():
                cond_t = rt["adapter"](hidden[0:1, :cond_len].float(), timestep)
                uncond_t = rt["adapter"](hidden[1:2, :uncond_len].float(), timestep)
            encoder_states = torch.cat([uncond_t, cond_t], dim=0).to(dtype=rt["dtype"])
        else:
            encoder_states = torch.cat([uncond, cond], dim=0)
        with torch.no_grad():
            noise = rt["unet"](
                latent_input,
                timestep,
                encoder_hidden_states=encoder_states,
            ).sample
        noise_uncond, noise_cond = noise.chunk(2)
        guided = noise_uncond + args.guidance * (noise_cond - noise_uncond)
        latents = scheduler.step(guided, timestep, latents).prev_sample
        if index == 1 or index % max(1, args.log_every) == 0 or index == args.steps:
            elapsed = max(time.monotonic() - started, 1e-9)
            rate = index / elapsed
            eta = (args.steps - index) / rate if rate > 0 else float("inf")
            print(
                f"  diffusion {index}/{args.steps} "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )

    image = _decode_image(rt, latents)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG")
    report = {
        "schema": STANDALONE_SCHEMA,
        "mode": "image",
        "output": str(output),
        "original_prompt": user_prompt,
        "conditioning_text": conditioning_text,
        "planner_used": planner_used,
        "teacher_diagnostic": bool(args.teacher),
        "conditioning_token_budget": args.conditioning_tokens,
        "seed": args.seed,
        "steps": args.steps,
        "guidance": args.guidance,
        "width": args.width,
        "height": args.height,
        "device": rt["device"],
        "adapter_weights": str(rt["adapter_weights"]),
        "adapter_sha256": sha256(rt["adapter_weights"]),
        "openclip_loaded": False,
        "elapsed_seconds": time.monotonic() - started,
    }
    report_path = output.with_suffix(output.suffix + ".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Cinter image test: PASS")
    print(f"  image: {output}")
    print(f"  report: {report_path}")


def chat_once(rt: dict[str, Any], history: list[dict[str, str]], user_text: str, args: argparse.Namespace) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are Cinter, the local CinterForge assistant. Be helpful, concise, and explicit when you "
                "do not know something. This standalone Phase 0 test has no RAG loaded, so do not claim to "
                "have retrieved CinterForge or specialist knowledge."
            ),
        },
        *history,
        {"role": "user", "content": user_text},
    ]
    return _generate_text(rt, messages, args.max_new_tokens, args.temperature, args.top_p)


def chat_command(args: argparse.Namespace) -> None:
    model_root = Path(args.root).resolve()
    rt = _load_language_runtime(model_root, args.device)
    print("Cinter standalone chat")
    print(f"  device: {rt['device']}")
    print("  knowledge: base Pleias only (no Phase 1 RAG in this standalone tester)")

    history: list[dict[str, str]] = []
    if args.prompt or args.prompt_file:
        user_text = _read_prompt(args.prompt, args.prompt_file)
        response = chat_once(rt, history, user_text, args)
        print(response)
        return

    print("  interactive: type /quit to exit, /clear to reset conversation")
    while True:
        try:
            user_text = input("\nYou> ").strip()
        except EOFError:
            print()
            break
        if not user_text:
            continue
        if user_text.lower() in {"/quit", "/exit"}:
            break
        if user_text.lower() == "/clear":
            history.clear()
            print("Cinter> Conversation cleared.")
            continue
        response = chat_once(rt, history, user_text, args)
        print(f"Cinter> {response}")
        history.extend(
            [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": response},
            ]
        )
        if len(history) > args.history_messages:
            history = history[-args.history_messages:]


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone Cinter chat/image tester")
    parser.add_argument("--root", default=None, help="Override Builds/Packs/Built; defaults to external Builds beside Cinter")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    sub = parser.add_subparsers(dest="command", required=True)

    chat = sub.add_parser("chat", help="Test Pleias/Cinter language behavior without the app")
    chat.add_argument("--prompt")
    chat.add_argument("--prompt-file")
    chat.add_argument("--max-new-tokens", type=int, default=256)
    chat.add_argument("--temperature", type=float, default=0.2)
    chat.add_argument("--top-p", type=float, default=0.9)
    chat.add_argument("--history-messages", type=int, default=12)

    image = sub.add_parser("image", help="Test trained Pleias -> adapter -> Mitsua image generation")
    image.add_argument("--prompt")
    image.add_argument("--prompt-file")
    image.add_argument("--output", default=None, help="Output PNG; defaults under external Builds/CinterTraining/Tests")
    image.add_argument("--seed", type=int, default=20260814)
    image.add_argument("--steps", type=int, default=30)
    image.add_argument("--guidance", type=float, default=7.5)
    image.add_argument("--width", type=int, default=512)
    image.add_argument("--height", type=int, default=512)
    image.add_argument("--conditioning-tokens", type=int, default=DEFAULT_IMAGE_PROMPT_BUDGET)
    image.add_argument("--log-every", type=int, default=5)
    image.add_argument("--no-plan", action="store_true", help="Skip Pleias long-prompt planning and directly truncate")
    image.add_argument("--prefer-best", action="store_true", help="Use adapter_best.pt when present instead of final adapter.pt")
    image.add_argument("--teacher", action="store_true", help="DIAGNOSTIC ONLY: condition Mitsua with its original text encoder to establish the backbone reference output")

    args = parser.parse_args()
    if args.root is None:
        args.root = str(_default_model_root())
    if args.command == "image" and args.output is None:
        args.output = str(_default_test_output())
    if args.command == "chat":
        if args.max_new_tokens < 1 or args.history_messages < 2:
            fail("Chat token/history limits must be positive")
        if args.temperature < 0 or not (0 < args.top_p <= 1):
            fail("Chat temperature/top-p values are invalid")
        chat_command(args)
    elif args.command == "image":
        if args.steps < 1:
            fail("--steps must be positive")
        if args.width < 64 or args.height < 64 or args.width % 8 or args.height % 8:
            fail("Image width/height must be >=64 and divisible by 8")
        if args.guidance < 0:
            fail("--guidance must be non-negative")
        if not 8 <= args.conditioning_tokens <= 75:
            fail("--conditioning-tokens must be between 8 and 75")
        image_command(args)
    else:
        fail(f"Unsupported command: {args.command}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCinter standalone test interrupted.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
