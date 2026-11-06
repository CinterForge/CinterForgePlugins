#!/usr/bin/env python3
"""Plugins-owned producer execution graph after the Beta 1 global cutover.

This is an intentional *structural* cutover. The moved producers retain their
original behavior and will need subsequent repair for paths, imports and external
inputs. No source is silently routed through Server --update-data/assets.

Run --plan to inspect the entire graph without performing acquisition or writes.
"""
from __future__ import annotations

import argparse
import os
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent

# Producers are ordered in one owner and one phase, not in a global maintainer
# command. Native CFOS, Converter, Steam and WebApp production is NOT invoked here.
GRAPH: dict[str, tuple[tuple[str, str, tuple[str, ...]], ...]] = {
    'setup': (
        ('assistant-source', 'pipeline/setup/external/external_assistant_sources.py', ('--repo-root', '{workspace}')),
        ('template-source', 'pipeline/setup/external/external_template_sources.py', ('--repo-root', '{workspace}')),
        ('acquisition', 'pipeline/setup/acquisition/run_acquisition.py', ('--repo-root', '{workspace}')),
        ('data-sources', 'pipeline/setup/dataSources/build_data_sources.py', ('--repo-root', '{workspace}')),
        ('registry', 'pipeline/setup/registry/create_registry.py', ('--no-upload', 'True')),
        ('assistant-rags', 'RAG/build_assistant_rags.py', ('--repo-root', '{workspace}')),
        ('topic-rags', 'RAG/build_all_rags.py', ('--repo-root', '{workspace}', '--output-root', '{builds}/Intermediates/RAG')),
    ),
    'build': (
        ('assistant-assets', 'Tools/generate_assistant_assets.py', ('--repo-root', '{workspace}')),
        ('asset-fingerprints', 'pipeline/build/assets/compute_asset_input_state.py', ('--repo-root', '{workspace}')),
        ('dirty-assets', 'pipeline/build/assets/select_dirty_asset_targets.py', ('--repo-root', '{workspace}')),
        ('card-and-pack-assets', 'pipeline/build/assets/generate_build_assets.py', ('--repo-root', '{workspace}')),
    ),
    'stage': (
        ('pack-payloads', 'pipeline/stage/stage_steam_packs.py', ('prepare', '--builds-root', '{builds}')),
    ),
    'test': (
        ('asset-validation', 'pipeline/test/assets/verify_update_assets.py', ('--builds-root', '{builds}', '--repo-root', '{workspace}')),
    ),
}

# These are *separate explicit targets*, NOT heavy side effects of routine Packs.
# Model training and DLC baking are not appropriate on a Website test machine.
EXPLICIT_TARGETS = {
    'model-sources': ('pipeline/setup/models/prepare_cinter_sources.py', ()),
    'model-catalog-downloads': ('pipeline/setup/models/lifecycle.py', ('setup', '--dry-run')),
    'model-catalog-state': ('pipeline/setup/models/lifecycle.py', ('build', '--dry-run')),
    'model-bake': ('pipeline/build/models/cinterforge_build_all_dlc.sh', ('--skip-cinter-construction',)),
    'model-discovery': ('pipeline/stage/models/pack_discovery.py', ()),
    'registry-state': ('pipeline/setup/provenance/compute_producer_input_state.py', ('--repo-root', '{workspace}', '--kind', 'registry')),
}


def plan(phase: str, builds: Path, topics: tuple[str, ...] = ()) -> list[dict]:
    if phase not in GRAPH:
        raise ValueError(f'Unknown phase: {phase}')
    result: list[dict] = []
    for name, relative, args in GRAPH[phase]:
        source = REPO / relative
        # A missing input will be reported as a failing owner source during execution;
        # never attempt Server maintenance as a fallback.
        argv = [str(x).replace('{workspace}', str(WORKSPACE)).replace('{builds}', str(builds)) for x in args]
        if name == 'topic-rags' and topics:
            argv.extend(['--topics', *topics])
        executable = 'bash' if source.suffix == '.sh' else sys.executable
        result.append({'name': name, 'source': relative, 'owner': 'CinterForgePlugins',
                       'phase': phase, 'exists': source.is_file(), 'command': [executable, str(source), *argv]})
    return result


def execute(phase: str, builds: Path, topics: tuple[str, ...] = ()) -> dict:
    tasks = plan(phase, builds, topics)
    completed = []
    report_path = builds / 'Intermediates/Plugins/OwnerCutover' / f'{phase}.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # The moved producers remain repo-owned. Share only lightweight Server I/O
    # and existing read-only common libraries until the owner source can remove
    # those dependencies. Do not require Server's cinterenv or old monolith.
    environment = os.environ.copy()
    shared = [str(REPO), str(REPO / 'pipeline'), str(REPO / 'pipeline/build'),
              str(WORKSPACE / 'CinterForgeServer'),
              str(WORKSPACE / 'CinterForgeServer/cf/build_cinterforge')]
    environment['PYTHONPATH'] = os.pathsep.join([*shared, environment.get('PYTHONPATH', '')])
    for task in tasks:
        if not task['exists']:
            task['returncode'] = 127
        else:
            print(f"[Plugins {phase}] {task['name']}: {' '.join(task['command'])}", flush=True)
            task['returncode'] = subprocess.run(task['command'], cwd=WORKSPACE, env=environment, check=False).returncode
        completed.append(task)
        if task['returncode']:
            # Preserve the partial report at the first failing producer. Subsequent
            # passes fix the moved implementation rather than hiding failures.
            break
    report = {'schema': 'cinterforge.plugins.owner-cutover.v1', 'phase': phase,
              'ok': len(completed) == len(tasks) and all(t['returncode'] == 0 for t in completed),
              'completed': completed, 'remaining': [t['name'] for t in tasks[len(completed):]]}
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    if not report['ok']:
        failed = completed[-1]
        raise RuntimeError(f"Plugins {phase} producer '{failed['name']}' exited {failed['returncode']}; report: {report_path}")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=tuple(GRAPH))
    p.add_argument('--builds', type=Path, default=WORKSPACE / 'Builds')
    p.add_argument('--rag-topics', nargs='*', default=[])
    p.add_argument('--plan', action='store_true')
    args = p.parse_args()
    if args.plan:
        print(json.dumps({'phase': args.phase, 'tasks': plan(args.phase, args.builds.resolve(), tuple(args.rag_topics))}, indent=2))
        return 0
    execute(args.phase, args.builds.resolve(), tuple(args.rag_topics))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
