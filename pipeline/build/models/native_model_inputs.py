#!/usr/bin/env python3
"""Read-only native consumer check for Plugins-owned model assets."""
from pathlib import Path

def validate(builds: Path) -> dict:
    model_root=builds/'Models'
    if not model_root.is_dir() or not any(p.is_file() for p in model_root.rglob('*')):
        raise RuntimeError(f'No Plugins-produced model assets available for CFOS: {model_root}')
    return {'model_root':str(model_root),'source':'CinterForgePlugins','present':True,'native_inference_accepted':False}
