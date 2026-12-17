#!/usr/bin/env python3
"""Build current IF Projects and Packs using a tested, extracted RuntimeEnv."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parent
WORKSPACE = SOURCE.parents[1].parent


def runtime_toolchain() -> Path:
    """Resolve the IF toolchain beside the running RuntimeEnv interpreter."""
    executable = Path(sys.executable).resolve()
    python_root = executable.parent if sys.platform == 'win32' else executable.parent.parent
    return python_root / 'iftoolchain'


def configure(builds: Path, toolchain: Path) -> Path:
    """Use the sealed tools; explicit local development uses current Server code."""
    toolchain = toolchain.resolve()
    server = toolchain / 'CinterForgeServer'
    browser = server / 'cf/ifserver/resources/Code'
    tools = toolchain / 'Tools'
    if os.environ.get('CINTERFORGE_LOCAL_DEV') == '1':
        server = WORKSPACE / 'CinterForgeServer'
    required = (server / 'cf/io/CinterIO.py',
                server / 'cf/ifserver/maintenance/update_data.py',
                server / 'ServerSDK/Common/InteractiveFiction/StoryEntities.py',
                server / 'cf/build_cinterforge/input/Interactive Fiction.csv',
                tools / 'manifest.json', browser / 'IFPlayer/ifplayer.html')
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError('Incomplete accepted RuntimeEnv IF toolchain: ' + ', '.join(missing))
    os.environ.update(CINTER_BUILDS_ROOT=str(builds),
                      CINTERFORGE_STORAGE_ROOT=str(builds),
                      CINTERFORGE_IF_TOOLCHAIN_ROOT=str(toolchain),
                      CINTERFORGE_IF_BROWSER_CODE_ROOT=str(browser),
                      CINTERFORGE_IF_RUNTIME_ROOT=str(tools),
                      CINTERFORGE_UPDATE_DATA_PIPELINE='1',
                      PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
                      PYTHONPATH=str(server))
    for key in ('CINTERFORGE_INSTALL_STORAGE_ROOT', 'CINTERFORGE_IF_BUILD_PROJECT',
                'CINTERFORGE_INFORM7_COMPILE', 'CINTERFORGE_INF7', 'CINTERFORGE_IF_TOOL_BIN'):
        os.environ.pop(key, None)
    sys.path[:0] = [str(server), str(SOURCE)]
    return server


def report(message: str) -> None:
    print(message, flush=True)


def run_runtime(server: Path, module: str, *args: object) -> None:
    """Invoke shared compiler/replay code from RuntimeEnv, fail on its real error."""
    command = [sys.executable, '-B', '-m', module, *map(str, args)]
    report('[Plugins IF] ' + ' '.join(command))
    subprocess.run(command, cwd=server, check=True)


def stage_runtime(builds: Path, workspace: Path) -> None:
    """Preserve the shared Collaboration runtime while staging playable Games."""
    from cf.ifserver.maintenance.runtime_staging import stage_many
    from cf.ifserver.data.project_paths import story_root, project_game_root
    from cf.build_cinterforge.interactiveFiction.lifecycle import _copy

    ids = sorted(p.name for p in story_root().glob('STORY-*')
                 if (project_game_root(p) / 'manifest.json').is_file())
    scratch_root = builds / 'InteractiveFiction/Intermediates'
    scratch_root.mkdir(parents=True, exist_ok=True)
    current = builds / 'InteractiveFiction/Runtime/Collaboration'
    with tempfile.TemporaryDirectory(prefix='plugins-if-runtime-', dir=scratch_root) as temporary:
        saved = Path(temporary) / 'Collaboration'
        if current.is_dir():
            _copy(current, saved)
        stage_many(workspace, ids)
        if saved.is_dir():
            _copy(saved, current)


def execute(phase: str, builds: Path, server: Path) -> None:
    from cf.build_cinterforge.interactiveFiction import lifecycle, build_if_inform_toolchain
    from cf.ifserver.data.project_paths import story_root
    from pack_producers import (build_if_packs, stage_if_story_products,
                                build_if_product_bundle, build_if_story_pack_bundle,
                                if_starter_resource_sync)

    root = builds / 'InteractiveFiction'
    bundle = root / 'ToolBundles/InteractiveFictionStoryPacks'
    starter = root / 'Intermediates/Interactive Fiction Starter Pack'
    catalog = root / 'Intermediates/ProductStaging/Interactive Fiction Starter Pack/interactive_fiction.json'
    # RuntimeEnv's native tools and compiler library are the already-tested bytes.
    # Source selection and native-tool selection are independent in local dev.
    # configure() binds this to the verified, extracted RuntimeEnv in both modes.
    tools_root = Path(os.environ['CINTERFORGE_IF_RUNTIME_ROOT'])
    system, arch = lifecycle.native_target()
    tools = lifecycle._validate_tools(tools_root, system, arch)
    os.environ.update(CINTERFORGE_INFORM_HOME=str(tools['home']),
                      CINTERFORGE_INFORM6=str(build_if_inform_toolchain.require_standalone_inform6(tools_root, system)),
                      CINTERFORGE_GRAPHVIZ_DOT=str(tools['dot']))
    report(f'[Plugins IF {phase}] Pack sources: {SOURCE / "pack_producers"}; RuntimeEnv: {server}')
    if phase == 'build':
        # These modules use the packaged Server root for their immutable registry
        # and input CSV; Projects and Assets resolve through explicit storage.
        run_runtime(server, 'cf.ifserver.maintenance.update_data', '--repo-root',
                    server.parent, '--produce-only')
        run_runtime(server, 'cf.ifserver.maintenance.solution_validation', '--repo-root', server.parent)
        report('[Plugins IF] Staging Story products')
        stage_if_story_products.stage(WORKSPACE)
        report('[Plugins IF] Building playable Packs')
        build_if_packs.build(WORKSPACE)
        stage_runtime(builds, WORKSPACE)
        build_if_product_bundle.stage_shared_browser_runtime(starter)
        manifest = build_if_product_bundle.validate(starter)
        (starter / 'product_manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        build_if_story_pack_bundle.build(story_root(), starter, bundle, catalog)
        build_if_story_pack_bundle.validate_bundle(bundle)
        if_starter_resource_sync.build(starter, root / 'ToolBundles/InteractiveFictionStarterResources',
                                       asset_root=builds / 'Assets', asset_prefix='assets')
    elif phase == 'stage':
        lifecycle._validate_source_backed_release_readiness()
        build_if_story_pack_bundle.validate_bundle(bundle)
    elif phase == 'test':
        run_runtime(server, 'cf.ifserver.maintenance.update_data', '--repo-root',
                    server.parent, '--source-acceptance-only')
        lifecycle._validate_source_backed_release_readiness(require_test=True)
    else:
        raise ValueError(f'Unknown IF phase: {phase}')
    report(f'[Plugins IF {phase}] PASS')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('build', 'stage', 'test'))
    parser.add_argument('--builds', type=Path, required=True)
    args = parser.parse_args()
    builds = args.builds.resolve()
    server = configure(builds, runtime_toolchain())
    execute(args.phase, builds, server)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
