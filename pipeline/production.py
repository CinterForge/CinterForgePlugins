#!/usr/bin/env python3
"""Plugins-owned producer execution graph after the Beta 1 global cutover.

This is an intentional *structural* cutover. The moved producers retain their
original behavior and will need subsequent repair for paths, imports and external
inputs. No source is silently routed through Server --update-data/assets.

Run --plan to inspect the entire graph without performing acquisition or writes.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import platform
import shutil
import tempfile
import zipfile
import os
import json
import subprocess
import sys
from contextlib import contextmanager, ExitStack
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent

# Producers are ordered in one owner and one phase, not in a global maintainer
# command. Native CFOS, Converter, Steam and WebApp production is NOT invoked here.
GRAPH: dict[str, tuple[tuple[str, str, tuple[str, ...]], ...]] = {
    'setup': (
        ('database-dependencies', '../CinterForgeConverter/build.py', ('setup-databases',)),
        ('assistant-source', 'pipeline/setup/external/external_assistant_sources.py', ('--repo-root', '{workspace}')),
        ('template-source', 'pipeline/setup/external/external_template_sources.py', ('--repo-root', '{workspace}')),
        ('acquisition', 'pipeline/setup/acquisition/run_acquisition.py', ('--repo-root', '{workspace}')),
        # Creative Suite source-provider catalog generation is deferred with
        # the remaining Suite tools. Its authored CSV is retained; no shipping
        # Pack or RAG producer consumes the retired data_sources.json output.
        ('assistant-rags', 'RAG/build_assistant_rags.py', ('--repo-root', '{workspace}')),
        ('topic-rags', 'RAG/build_all_rags.py', ('--repo-root', '{workspace}', '--output-root', '{builds}/Intermediates/RAG', '--skip-registry-topics')),
        # Prepare standalone model products and the shared native Cinter Q4 model.
        ('card-model', 'pipeline/build/models/model_pipeline.py', ('prepare-catalog', '--builds', '{builds}')),
    ),
    'build': (
        ('database-products', '../CinterForgeConverter/build.py', ('databases', '--builds', '{builds}')),
        ('if-project-products', 'Tools/InteractiveFiction/build_projects.py', ('build', '--builds', '{builds}')),
        # The canonical generator owns SVG template rendering and its per-template
        # fingerprints. The old PSD adapter invoked it twice, and the separate
        # artwork selector's output was never passed to this full Build.
        # RAG production belongs to Setup, not a nested Build subprocess.
        ('card-and-pack-assets', 'pipeline/build/assets/generate_build_assets.py',
         ('--repo-root', '{workspace}', '--skip-rags')),
        ('content-pack-galleries', 'pipeline/build/assets/build_content_packs.py', ('--builds', '{builds}')),
    ),
    'stage': (
        ('if-project-stage', 'Tools/InteractiveFiction/build_projects.py', ('stage', '--builds', '{builds}')),
        ('pack-payloads', 'pipeline/stage/stage_steam_packs.py', ('prepare', '--builds-root', '{builds}')),
        ('installer-products', 'pipeline/payloads.py', ('stage', '--builds', '{builds}')),
    ),
    'test': (
        ('database-validation', '../CinterForgeConverter/build.py', ('test-databases', '--builds', '{builds}')),
        ('model-validation', 'pipeline/build/models/model_pipeline.py', ('test-catalog', '--builds', '{builds}')),
        ('if-project-test', 'Tools/InteractiveFiction/build_projects.py', ('test', '--builds', '{builds}')),
        ('asset-validation', 'pipeline/test/assets/verify_update_assets.py',
         ('--builds-root', '{builds}', '--repo-root', '{workspace}', '--full-build')),
        ('installer-validation', 'pipeline/payloads.py', ('test', '--builds', '{builds}')),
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
        runtime = ('Server CinterEnv' if name in {'assistant-source', 'template-source', 'acquisition', 'assistant-rags', 'topic-rags'}
                   else 'Server RuntimeEnv' if name in {'card-and-pack-assets', 'content-pack-galleries'} or name.startswith('if-project-') else 'host')
        result.append({'name': name, 'source': relative, 'owner': 'CinterForgeConverter' if name.startswith('database-') else 'CinterForgePlugins',
                       'phase': phase, 'exists': source.is_file(), 'runtime': runtime,
                       'command': [executable, str(source), *argv]})
    return result


def card_runtime(builds: Path, profile: str = "RuntimeEnv") -> tuple[Path, str]:
    """Select the verified native Server environment, not host Python."""
    if profile not in {"RuntimeEnv", "CinterEnv"}:
        raise ValueError(f"Unsupported Server environment: {profile}")
    target = {'Darwin': 'mac', 'Linux': 'linux', 'Windows': 'win'}.get(platform.system())
    arch = {'aarch64': 'arm64', 'arm64': 'arm64', 'x86_64': 'x64',
            'amd64': 'x64'}.get(platform.machine().lower())
    if (target, arch) not in {('mac', 'arm64'), ('linux', 'x64'), ('win', 'x64')}:
        raise RuntimeError(f'Unsupported native Card build target: {target}/{arch}')
    stage = builds / 'Applications/CinterForgeServer/Staged/0.1.0/Environments' / target / arch
    archive = stage / f'{profile}.zip'
    receipt_path = stage / f'{profile}.test.json'
    local_dev = os.environ.get('CINTERFORGE_LOCAL_DEV') == '1' and target == 'mac'
    if not archive.is_file() or (not local_dev and not receipt_path.is_file()):
        raise RuntimeError(f'Plugins producer requires the tested Server {profile}: {archive} '
                           f'and {receipt_path}; run Server ./Cinter all {target}')
    receipt = json.loads(receipt_path.read_text(encoding='utf-8')) if not local_dev else {}
    with archive.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    expected = {'schema': 'cinterforge.python-environment.test.v1', 'version': '0.1.0',
                'profile': profile, 'platform': target, 'arch': arch,
                'archive_sha256': digest, 'bytes': archive.stat().st_size, 'result': 'pass'}
    if not local_dev:
        mismatches = [key for key, value in expected.items() if receipt.get(key) != value]
        if 'bundled Cairo SVG' not in receipt.get('passed_probes', []):
            mismatches.append('passed_probes (bundled Cairo SVG)')
        if mismatches:
            owner = WORKSPACE / 'CinterForgeServer'
            target_args = f'runtimeenv {target}' if profile == 'RuntimeEnv' else target
            raise RuntimeError(f'Server {profile} Cairo Test receipt does not match archive: {receipt_path}\n'
                               f'  Mismatched fields: {", ".join(mismatches)}\n'
                               f'  Archive SHA-256: {digest}\n'
                               f'  Receipt SHA-256: {receipt.get("archive_sha256")}\n'
                               f'  Terminal dev may have refreshed Stage without running Server Test.\n'
                               f'  Run from {owner}: ./Cinter test {target_args}\n'
                               '  Then rerun Plugins; do not edit or bypass the receipt.')
    with zipfile.ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read('manifest.json'))
        entrypoint = ('python/python.exe' if target == 'win' else 'python/bin/cinter-python')
        if (manifest.get('schema') != 'cinterforge.python-environment.candidate.v1'
                or manifest.get('version') != '0.1.0' or manifest.get('profile') != profile
                or manifest.get('inputs', {}).get('platform') != target
                or manifest.get('inputs', {}).get('arch') != arch
                or entrypoint not in manifest['files']
                or (target != 'win' and manifest.get('entrypoint') != entrypoint)):
            raise RuntimeError(f'Unexpected Server {profile} manifest: {archive}')
        if local_dev:
            files = manifest['files']
            if len(bundle.namelist()) != len(set(bundle.namelist())) or set(bundle.namelist()) != set(files) | {'manifest.json'}:
                raise RuntimeError(f'Invalid local {profile} inventory: {archive}')
            for name, record in files.items():
                with bundle.open(name) as stream:
                    if (bundle.getinfo(name).file_size != record['size'] or
                            hashlib.file_digest(stream, 'sha256').hexdigest() != record['sha256']):
                        raise RuntimeError(f'Local {profile} member mismatch: {name}')
    return archive, entrypoint


def _extract_runtime(archive: Path, destination: Path) -> None:
    """Extract a receipt-verified RuntimeEnv without importing Server sources."""
    root = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            target = (root / info.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Unsafe RuntimeEnv archive path: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)
            mode = (info.external_attr >> 16) & 0xFFFF
            if mode:
                target.chmod(mode)


def _runtime_environment(scratch: Path) -> dict[str, str]:
    environment = os.environ.copy()
    for key in ('PYTHONHOME', 'PYTHONPATH', 'PYTHONUSERBASE', 'VIRTUAL_ENV',
                'LD_LIBRARY_PATH', 'LD_PRELOAD', 'DYLD_LIBRARY_PATH',
                'DYLD_FALLBACK_LIBRARY_PATH', 'DYLD_INSERT_LIBRARIES'):
        environment.pop(key, None)
    environment.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
                       TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch))
    return environment


def _remove_runtime_scratch(scratch: Path) -> None:
    """Delete producer scratch; disregard only late-arriving macOS metadata.

    A Finder/AppleDouble entry can appear between rmtree's directory scan and
    rmdir. Remove that metadata explicitly. Unexpected files or other errors
    remain fatal, with the surviving filenames in the diagnostic.
    """
    def remove_metadata(func, path, exc_info):
        error = exc_info[1]
        if func is not os.rmdir or error.errno != errno.ENOTEMPTY:
            raise error
        directory = Path(path)
        remaining = sorted(directory.iterdir(), key=lambda entry: entry.name)
        if not remaining or any(
                entry.name not in ('.DS_Store', '__MACOSX')
                and not entry.name.startswith('._') for entry in remaining):
            names = ', '.join(entry.name for entry in remaining) or '(none visible)'
            raise OSError(error.errno, f'RuntimeEnv scratch cleanup: remaining entries: {names}',
                          str(directory)) from error
        print(f'[Plugins] Removing late macOS metadata from {directory}: '
              + ', '.join(entry.name for entry in remaining), flush=True)
        for entry in remaining:
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry, onerror=remove_metadata)
            else:
                entry.unlink()
        directory.rmdir()

    shutil.rmtree(scratch, onerror=remove_metadata)


@contextmanager
def _runtime_session(builds: Path, profile: str = "RuntimeEnv"):
    archive, entrypoint = card_runtime(builds) if profile == "RuntimeEnv" else card_runtime(builds, profile)
    scratch_root = builds / 'Intermediates/Plugins'
    scratch_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='runtime-producer-', dir=scratch_root))
    try:
        print(f'[Plugins] Using local staged {archive}' if os.environ.get('CINTERFORGE_LOCAL_DEV') == '1' else f'[Plugins] Using tested {archive}', flush=True)
        _extract_runtime(archive, scratch)
        yield scratch / entrypoint, _runtime_environment(scratch)
    finally:
        _remove_runtime_scratch(scratch)


def _run_runtime_task(session, source: Path, arguments: list[str]) -> int:
    interpreter, environment = session
    command = [str(interpreter), '-B', '-I', str(source), *arguments]
    print(f'[Plugins Runtime Build] {interpreter} {source} {" ".join(arguments)}', flush=True)
    return subprocess.run(command, cwd=WORKSPACE, env=environment, check=False).returncode


def _run_setup_task(session, source: Path, arguments: list[str]) -> int:
    """Run acquisition/RAG with the full environment and explicit source imports.

    Isolated Python ignores PYTHONPATH and omits the script directory. Supply
    the owner paths explicitly; nested producer scripts inherit those paths.
    """
    interpreter, environment = session
    shared = [str(source.parent), str(REPO), str(REPO / 'pipeline'),
              str(REPO / 'pipeline/build'), str(WORKSPACE / 'CinterForgeServer'),
              str(WORKSPACE / 'CinterForgeServer/cf/build_cinterforge')]
    bootstrap = (
        "import os, runpy, sys; "
        f"paths = {shared!r}; sys.path[:0] = paths; "
        "os.environ['PYTHONPATH'] = os.pathsep.join(paths); "
        "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    command = [str(interpreter), '-B', '-I', '-c', bootstrap, str(source), *arguments]
    print(f'[Plugins CinterEnv Setup] {interpreter} {source} {" ".join(arguments)}', flush=True)
    return subprocess.run(command, cwd=WORKSPACE, env=environment, check=False).returncode


def run_card_assets(builds: Path, arguments: list[str]) -> int:
    """Run a standalone Card producer using the tested native RuntimeEnv."""
    with _runtime_session(builds) as session:
        return _run_runtime_task(session, REPO / 'pipeline/build/assets/generate_build_assets.py', arguments)


def execute(phase: str, builds: Path, topics: tuple[str, ...] = ()) -> dict:
    tasks = plan(phase, builds, topics)
    completed = []
    report_path = builds / 'Intermediates/Plugins/OwnerCutover' / f'{phase}.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # The moved producers remain repo-owned. Share only lightweight Server I/O
    # and existing read-only common libraries until the owner source can remove
    # those dependencies. Full document Setup uses CinterEnv; database/model
    # tasks remain host-owned, and IF/Card Build keeps the smaller RuntimeEnv.
    environment = os.environ.copy()
    shared = [str(REPO), str(REPO / 'pipeline'), str(REPO / 'pipeline/build'),
              str(WORKSPACE / 'CinterForgeServer'),
              str(WORKSPACE / 'CinterForgeServer/cf/build_cinterforge')]
    environment['PYTHONPATH'] = os.pathsep.join([*shared, environment.get('PYTHONPATH', '')])
    with ExitStack() as stack:
        session = None
        setup_session = None
        # Validate Server ownership before running any host/database producer.
        # Keep the verified session for all producers in this phase.
        if any(task['runtime'] == 'Server RuntimeEnv' for task in tasks):
            session = stack.enter_context(_runtime_session(builds))
        if any(task['runtime'] == 'Server CinterEnv' for task in tasks):
            setup_session = stack.enter_context(_runtime_session(builds, 'CinterEnv'))
        if phase == 'build':
            # The authored SVG must have arrived during Content setup. Check
            # before expensive database, Story and Card production.
            from pipeline.build.assets.build_content_packs import content_template
            content_template(builds)
        for task in tasks:
            if not task['exists']:
                print(f"[Plugins {phase}][FATAL] Missing producer source: {REPO / task['source']}", file=sys.stderr, flush=True)
                task['returncode'] = 127
            elif task['runtime'] == 'Server CinterEnv':
                if setup_session is None:
                    setup_session = stack.enter_context(_runtime_session(builds, 'CinterEnv'))
                task['executed_interpreter'] = str(setup_session[0])
                task['returncode'] = _run_setup_task(setup_session, REPO / task['source'], task['command'][2:])
            elif task['runtime'] == 'Server RuntimeEnv':
                if session is None:
                    session = stack.enter_context(_runtime_session(builds))
                task['returncode'] = _run_runtime_task(session, REPO / task['source'], task['command'][2:])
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
    sys.path.insert(0, str(REPO))
    raise SystemExit(main())
