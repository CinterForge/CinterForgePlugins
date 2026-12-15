#!/usr/bin/env python3
"""Plugins-owned producer execution graph after the Beta 1 global cutover.

This is an intentional *structural* cutover. The moved producers retain their
original behavior and will need subsequent repair for paths, imports and external
inputs. No source is silently routed through Server --update-data/assets.

Run --plan to inspect the entire graph without performing acquisition or writes.
"""
from __future__ import annotations

import argparse
import hashlib
import platform
import tempfile
import zipfile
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
        # Creative Suite source-provider catalog generation is deferred with
        # the remaining Suite tools. Its authored CSV is retained; no shipping
        # Pack or RAG producer consumes the retired data_sources.json output.
        ('registry', 'pipeline/setup/registry/create_registry.py', ('--no-upload', 'True')),
        ('assistant-rags', 'RAG/build_assistant_rags.py', ('--repo-root', '{workspace}')),
        ('topic-rags', 'RAG/build_all_rags.py', ('--repo-root', '{workspace}', '--output-root', '{builds}/Intermediates/RAG')),
        # Only Q4 is required for the loaded Cinter Card. The much larger
        # BuiltIn inference models remain an explicit model installation target.
        ('card-model', 'pipeline/build/models/model_pipeline.py', ('prepare', '--builds', '{builds}')),
    ),
    'build': (
        # The canonical generator owns SVG template rendering and its per-template
        # fingerprints. The old PSD adapter invoked it twice, and the separate
        # artwork selector's output was never passed to this full Build.
        # RAG production belongs to Setup, not a nested Build subprocess.
        ('card-and-pack-assets', 'pipeline/build/assets/generate_build_assets.py',
         ('--repo-root', '{workspace}', '--skip-rags')),
    ),
    'stage': (
        ('pack-payloads', 'pipeline/stage/stage_steam_packs.py', ('prepare', '--builds-root', '{builds}')),
    ),
    'test': (
        ('asset-validation', 'pipeline/test/assets/verify_update_assets.py',
         ('--builds-root', '{builds}', '--repo-root', '{workspace}', '--full-build')),
    ),
}

# These are *separate explicit targets*, NOT heavy side effects of routine Packs.
# Model training and DLC baking are not appropriate on a Website test machine.
EXPLICIT_TARGETS = {
    'model-sources': ('pipeline/setup/models/prepare_cinter_sources.py', ()),
    'model-catalog-downloads': ('pipeline/build/models/lifecycle.py', ('setup', '--dry-run')),
    'model-catalog-state': ('pipeline/build/models/lifecycle.py', ('build', '--dry-run')),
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
        runtime = 'Server RuntimeEnv' if name == 'card-and-pack-assets' else 'host'
        result.append({'name': name, 'source': relative, 'owner': 'CinterForgePlugins',
                       'phase': phase, 'exists': source.is_file(), 'runtime': runtime,
                       'command': [executable, str(source), *argv]})
    return result


def card_runtime(builds: Path) -> tuple[Path, str]:
    """Select the already accepted native Server RuntimeEnv, not host Python."""
    target = {'Darwin': 'mac', 'Linux': 'linux', 'Windows': 'win'}.get(platform.system())
    arch = {'aarch64': 'arm64', 'arm64': 'arm64', 'x86_64': 'x64',
            'amd64': 'x64'}.get(platform.machine().lower())
    if (target, arch) not in {('mac', 'arm64'), ('linux', 'x64'), ('win', 'x64')}:
        raise RuntimeError(f'Unsupported native Card build target: {target}/{arch}')
    stage = builds / 'CinterForgeServer/Staged/0.1.0/Environments' / target / arch
    archive = stage / 'RuntimeEnv.zip'
    receipt_path = stage / 'RuntimeEnv.test.json'
    if not archive.is_file() or not receipt_path.is_file():
        raise RuntimeError(f'Card Build requires the tested Server RuntimeEnv: {archive} '
                           f'and {receipt_path}; run Server ./Cinter all {target}')
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    with archive.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    expected = {'schema': 'cinterforge.python-environment.test.v1', 'version': '0.1.0',
                'profile': 'RuntimeEnv', 'platform': target, 'arch': arch,
                'archive_sha256': digest, 'bytes': archive.stat().st_size, 'result': 'pass'}
    if any(receipt.get(key) != value for key, value in expected.items()) or \
            'bundled Cairo SVG' not in receipt.get('passed_probes', []):
        raise RuntimeError(f'Server RuntimeEnv Cairo Test receipt does not match archive: {receipt_path}')
    with zipfile.ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read('manifest.json'))
        entrypoint = ('python/python.exe' if target == 'win' else 'python/bin/cinter-python')
        if (manifest.get('schema') != 'cinterforge.python-environment.candidate.v1'
                or manifest.get('version') != '0.1.0' or manifest.get('profile') != 'RuntimeEnv'
                or manifest.get('inputs', {}).get('platform') != target
                or manifest.get('inputs', {}).get('arch') != arch
                or entrypoint not in manifest['files']
                or (target != 'win' and manifest.get('entrypoint') != entrypoint)):
            raise RuntimeError(f'Unexpected Server RuntimeEnv manifest: {archive}')
    return archive, entrypoint


def run_card_assets(builds: Path, arguments: list[str]) -> int:
    """Run one Card producer in the verified relocated environment.

    The Server archive already includes Cairo, Pillow, EXIF, fonts and the
    other Card I/O dependencies. Use the Server extraction implementation;
    no host pip installation, second environment build, or retained scratch.
    """
    archive, entrypoint = card_runtime(builds)
    server = WORKSPACE / 'CinterForgeServer'
    sys.path.insert(0, str(server))
    try:
        from cf.build_cinterforge.runtime.developer_runtime_bundle import _safe_extract
    finally:
        sys.path.remove(str(server))

    scratch_root = builds / 'Intermediates/Plugins'
    scratch_root.mkdir(parents=True, exist_ok=True)
    source = REPO / 'pipeline/build/assets/generate_build_assets.py'
    with tempfile.TemporaryDirectory(prefix='card-producer-', dir=scratch_root) as temporary:
        scratch = Path(temporary)
        print(f'[Plugins Card Build] Using tested {archive}', flush=True)
        _safe_extract(archive, scratch)
        interpreter = scratch / entrypoint
        command = [str(interpreter), '-B', '-I', str(source), *arguments]
        environment = os.environ.copy()
        for key in ('PYTHONHOME', 'PYTHONPATH', 'PYTHONUSERBASE', 'VIRTUAL_ENV',
                    'LD_LIBRARY_PATH', 'LD_PRELOAD', 'DYLD_LIBRARY_PATH',
                    'DYLD_FALLBACK_LIBRARY_PATH', 'DYLD_INSERT_LIBRARIES'):
            environment.pop(key, None)
        environment.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
                           TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch))
        print(f'[Plugins Card Build] {interpreter} {source}', flush=True)
        return subprocess.run(command, cwd=WORKSPACE, env=environment, check=False).returncode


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
            print(f"[Plugins {phase}][FATAL] Missing producer source: {REPO / task['source']}", file=sys.stderr, flush=True)
            task['returncode'] = 127
        elif task['name'] == 'card-and-pack-assets':
            task['returncode'] = run_card_assets(builds, task['command'][2:])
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
