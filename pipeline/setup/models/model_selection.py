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


def install(plan: dict, destination: Path, *, progress=None) -> dict:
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
    if progress is None:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=plan['repo_id'], revision=plan['sha'],
                          allow_patterns=plan['files'], local_dir=str(destination), token=False)
    else:
        # Native Forge acquisition only: stream the exact pinned layout, report
        # bytes written (not a guessed percentage), and avoid a second HF cache.
        import re
        import time
        from urllib.parse import quote, urlsplit
        import requests
        repository, revision = plan['repo_id'], plan['sha']
        if not re.fullmatch(r'[\w.-]+/[\w.-]+', repository) or not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ValueError('Native model acquisition requires a pinned repository revision')
        sizes = plan['sizes']
        if set(plan['files']) != set(sizes) or any(type(n) is not int or n < 0 for n in sizes.values()) or sum(sizes.values()) != plan['bytes'] or plan['bytes'] <= 0:
            raise ValueError('Invalid pinned model file inventory')
        done = 0
        progress(done, plan['bytes'], 'Starting download')
        for name in plan['files']:
            if not isinstance(name, str) or '\\' in name or ':' in name or any(not part or part.startswith('.') for part in name.split('/')):
                raise ValueError(f'Unsafe model member: {name!r}')
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = sizes[name]
            url = f'https://huggingface.co/{repository}/resolve/{revision}/{quote(name, safe="/")}'
            partial = target.with_name(target.name + '.part')
            written = 0
            last = time.monotonic()
            try:
                with requests.get(url, stream=True, timeout=(30, 120), headers={'Accept-Encoding': 'identity'}) as response:
                    response.raise_for_status()
                    if 'text/html' in response.headers.get('Content-Type', '').lower():
                        raise RuntimeError(f'HTML returned for model member: {name}')
                    if urlsplit(response.url).scheme != 'https':
                        raise RuntimeError('Model download did not remain on HTTPS')
                    with partial.open('wb') as output:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            written += len(chunk)
                            if written > expected:
                                raise RuntimeError(f'Model file exceeds pinned size: {name}')
                            output.write(chunk)
                            now = time.monotonic()
                            if now - last >= 0.5:
                                progress(done + written, plan['bytes'], name)
                                last = now
                if written != expected:
                    raise RuntimeError(f'Incomplete model file: {name} ({written}/{expected} bytes)')
                partial.replace(target)
                done += written
                progress(done, plan['bytes'], name)
            except requests.RequestException as exc:
                status = getattr(getattr(exc, 'response', None), 'status_code', None)
                raise RuntimeError(f'Model download failed for {name}: {type(exc).__name__}' + (f' (HTTP {status})' if status else '')) from None
            finally:
                partial.unlink(missing_ok=True)
    for name, size in plan['sizes'].items():
        target = destination / name
        if not target.is_file() or target.stat().st_size != size:
            raise RuntimeError(f'Incomplete model file: {target} (expected {size} bytes)')
    manifest = destination / 'cinterforge-model.json'
    manifest.write_text(json.dumps({**plan, 'status': 'downloaded; inference not verified'}, indent=2) + '\n', encoding='utf-8')
    return plan
