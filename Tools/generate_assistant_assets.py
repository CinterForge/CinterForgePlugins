#!/usr/bin/env python3
"""Run the canonical SVG producer with the tested native Server RuntimeEnv."""
from __future__ import annotations

import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN_ROOT))

from pipeline.production import run_card_assets


def main() -> int:
    if any(arg in ('-h', '--help') for arg in sys.argv[1:]):
        sys.path.insert(0, str(PLUGIN_ROOT / 'pipeline/build'))
        from assets.generate_build_assets import main as generate_assets
        return generate_assets(['--help'])
    sys.path.insert(0, str(PLUGIN_ROOT.parent / 'CinterForgeServer'))
    from cf.io.CinterIO import cinterforgeBuildsRootPath
    return run_card_assets(cinterforgeBuildsRootPath(PLUGIN_ROOT.parent), [
        '--repo-root', str(PLUGIN_ROOT.parent), '--templates-only', *sys.argv[1:],
    ])


if __name__ == '__main__':
    raise SystemExit(main())
