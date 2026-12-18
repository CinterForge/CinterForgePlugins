"""Metadata-first Hugging Face model installation, shared by Suite and update-data.

Selection is conservative: unknown layouts fail rather than mirroring entire repos.
"""
from __future__ import annotations

import json
from pathlib import Path

WEIGHTS = ('.safetensors', '.gguf', '.onnx', '.pth', '.pt', '.bin')
EXCLUDED = ('optimizer', 'training', 'checkpoint-', 'logs/', 'samples/', 'examples/', '.git/', 'README', '.md', '.png', '.jpg', '.jpeg', '.webp', '.ckpt')


def inspect(repository: str, revision: str | None = None, filename: str | None = None) -> dict:
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    info = api.model_info(repository, revision=revision, files_metadata=True, token=False)
    available = {entry.rfilename: entry for entry in info.siblings}
    names = set(available)
    if filename:
        if filename not in names:
            raise ValueError(f'{repository}: required file not found: {filename}')
        chosen = {filename}
        format_name = Path(filename).suffix.lower().lstrip('.')
    elif 'model_index.json' in names:
        # Diffusers: only components declared in model_index.json, no root checkpoint duplicates.
        index_path = hf_hub_download(repository, 'model_index.json', revision=info.sha, token=False)
        components = json.loads(Path(index_path).read_text(encoding='utf-8'))
        directories = {key for key, value in components.items() if not key.startswith('_') and isinstance(value, list) and value[0] is not None}
        chosen = {'model_index.json'}
        for directory in directories:
            component_files = {name for name in names if name.startswith(directory + '/')}
            if not component_files:
                raise ValueError(f'{repository}: missing Diffusers component {directory}')
            weight_files = {name for name in component_files if name.lower().endswith(WEIGHTS)}
            safetensors = {name for name in weight_files if name.endswith('.safetensors') and not any(tag in name for tag in ('fp16', 'fp32', 'non_ema'))}
            if safetensors:
                weight_files = safetensors
            elif any(name.endswith('.safetensors') for name in weight_files):
                weight_files = {name for name in weight_files if name.endswith('.safetensors')}
            elif any(name.endswith('.bin') for name in weight_files):
                weight_files = {name for name in weight_files if name.endswith('.bin')}
            chosen.update(weight_files)
            chosen.update(name for name in component_files if not name.lower().endswith(WEIGHTS) and not any(tag in name for tag in EXCLUDED))
        format_name = 'diffusers'
    elif 'config.json' in names or 'adapter_config.json' in names:
        # Transformers / PEFT: prefer safetensors and their sharded indexes.
        chosen = {name for name in names if '/' not in name and name.endswith(('.json', '.txt', '.model', '.tiktoken'))}
        weights = {name for name in names if '/' not in name and name.endswith(WEIGHTS)}
        safetensors = {name for name in weights if name.endswith('.safetensors')}
        chosen.update(safetensors if safetensors else {name for name in weights if name.endswith('.bin')})
        format_name = 'transformers'
    elif len([name for name in names if name.endswith('.gguf')]) == 1:
        chosen = {name for name in names if name.endswith('.gguf')}
        format_name = 'gguf'
    else:
        raise ValueError(f'{repository}: no unambiguous supported runtime layout; choose a specific artifact')
    chosen = {name for name in chosen if not any(part in name for part in EXCLUDED)}
    weights = {name for name in chosen if name.lower().endswith(WEIGHTS)}
    if not weights:
        raise ValueError(f'{repository}: selected layout contains no model weights')
    missing = [name for name in chosen if available[name].size is None]
    if missing:
        raise ValueError(f'{repository}: Hugging Face did not provide sizes: {missing}')
    return {'repo_id': repository, 'sha': info.sha, 'format': format_name,
            'files': sorted(chosen), 'bytes': sum(available[name].size for name in chosen),
            'sizes': {name: available[name].size for name in sorted(chosen)}}


def install(plan: dict, destination: Path) -> dict:
    from huggingface_hub import snapshot_download
    destination.mkdir(parents=True, exist_ok=True)
    print(f"[models] {plan['repo_id']} {plan['format']}: {len(plan['files'])} files, {plan['bytes']:,} bytes -> {destination}", flush=True)
    manifest = destination / 'cinterforge-model.json'
    if manifest.is_file():
        previous = json.loads(manifest.read_text(encoding='utf-8'))
        if all(previous.get(key) == value for key, value in plan.items()) and all(
                (destination / name).is_file() and (destination / name).stat().st_size == size
                for name, size in plan['sizes'].items()):
            print(f'[models] unchanged: {destination}', flush=True)
            return plan
    snapshot_download(repo_id=plan['repo_id'], revision=plan['sha'],
                      allow_patterns=plan['files'], local_dir=str(destination), token=False)
    for name, size in plan['sizes'].items():
        target = destination / name
        if not target.is_file() or target.stat().st_size != size:
            raise RuntimeError(f'Incomplete model file: {target} (expected {size} bytes)')
    manifest = destination / 'cinterforge-model.json'
    manifest.write_text(json.dumps({**plan, 'status': 'downloaded; inference not verified'}, indent=2) + '\n', encoding='utf-8')
    return plan
