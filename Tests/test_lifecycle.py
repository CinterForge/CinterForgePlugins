"""Offline source-to-stage acceptance tests for the Plugins-owned FAQ Pack slice."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest import mock
import tempfile
import unittest

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lifecycle


class PluginsLifecycleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='plugins-lifecycle-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / 'CinterForgePlugins'
        self.builds = self.root / 'Builds'
        self.faq('CONV-CINTER', 'public-review', 'starter-not-reviewed-against-rag')
        self.faq('CONV-HOPE', 'internal', 'starter-not-reviewed-against-rag')

    def faq(self, conv: str, visibility: str, review: str) -> Path:
        path = self.repo / f'Templates/{conv}/RAG/faq.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'schema': 'cinterforge.faq.browser.v1',
                                   'conv_type': conv, 'pack_id': conv + '.v1',
                                   'title': conv, 'visibility': visibility,
                                   'review_status': review,
                                   'entries': [{'id':'intro','questions':['hello'],'answer':'hello'}]}))
        return path

    def run_all(self):
        lifecycle.setup(self.repo, self.builds)
        lifecycle.build(self.repo, self.builds, scope='browser')
        lifecycle.stage(self.repo, self.builds, scope='browser')
        return lifecycle.test(self.repo, self.builds, scope='browser')

    def test_drafts_and_internal_never_ship(self):
        self.assertEqual(self.run_all()['verified_packs'], 0)
        self.assertTrue((self.builds / 'Packs/Plugins/Review/CONV-CINTER/RAG/faq.json').is_file())
        self.assertTrue((self.builds / 'Packs/Plugins/Review/CONV-HOPE/RAG/faq.json').is_file())
        self.assertFalse((self.builds / 'Packs/Plugins/Staged/Browser/CONV-HOPE').exists())
        self.assertFalse((self.builds / 'Packs/Plugins/Staged/Browser/CONV-CINTER').exists())

    def test_approved_pack_is_hashed_and_staged(self):
        source = self.faq('CONV-CINTER', 'public', 'approved')
        self.assertEqual(self.run_all()['verified_packs'], 1)
        stage = self.builds / 'Packs/Plugins/Staged/Browser'
        self.assertEqual(json.loads((stage / 'catalog.json').read_text())['packs'][0]['id'], 'CONV-CINTER')
        self.assertEqual((stage / 'CONV-CINTER/RAG/faq.json').read_bytes(), source.read_bytes())
        (stage / 'CONV-CINTER/RAG/faq.json').write_text('tampered')
        with self.assertRaisesRegex(RuntimeError, 'hash mismatch'):
            lifecycle.test(self.repo, self.builds, scope='browser')

    def test_renaming_staged_authorized_source_fails_closed(self):
        self.faq('CONV-CINTER', 'public', 'approved')
        self.run_all()
        self.faq('CONV-CINTER', 'internal', 'starter-not-reviewed-against-rag')
        with self.assertRaisesRegex(RuntimeError, 'private'):
            lifecycle.test(self.repo, self.builds, scope='browser')
        self.assertEqual(self.run_all()['verified_packs'], 0)

    def test_public_without_review_cannot_be_staged(self):
        self.faq('CONV-CINTER', 'public', 'starter-not-reviewed-against-rag')
        with self.assertRaisesRegex(RuntimeError, 'lacks explicit review approval'):
            lifecycle.setup(self.repo, self.builds)

    def test_invalid_authored_conv_identity_is_rejected(self):
        source = self.repo / 'Templates/CONV-CINTER/RAG/faq.json'
        data = json.loads(source.read_text())
        data['conv_type'] = 'CONV-HOPE'
        source.write_text(json.dumps(data))
        with self.assertRaisesRegex(RuntimeError, 'Invalid CONV FAQ identity'):
            lifecycle.setup(self.repo, self.builds)

    def test_full_setup_invokes_owner_rag_producer_with_workspace_and_builds(self):
        from pipeline import production
        report = {'ok': True, 'completed': [{'name': 'topic-rags'}]}
        with mock.patch.object(production, 'execute', return_value=report) as execute:
            result = lifecycle.setup(self.repo, self.builds, scope='all', rag_topics=('cinter',))
        execute.assert_called_once_with('setup', self.builds, ('cinter',))
        self.assertEqual(result['owner_cutover'], {'ok': True, 'stages': 1})

    def test_full_setup_failure_does_not_write_successful_input_index(self):
        from pipeline import production
        with mock.patch.object(production, 'execute', side_effect=RuntimeError('rag failed')):
            with self.assertRaisesRegex(RuntimeError, 'rag failed'):
                lifecycle.setup(self.repo, self.builds, scope='all')
        self.assertFalse((self.builds / 'Intermediates/Plugins/source_index.json').exists())

    def test_rag_build_paths_reject_non_workspace(self):
        from importlib.util import spec_from_file_location, module_from_spec
        module_file = Path(__file__).resolve().parents[1] / 'RAG/build_paths.py'
        spec = spec_from_file_location('plugins_rag_paths', module_file)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        workspace = module.workspace_root(Path(__file__).resolve().parents[1])
        self.assertEqual(workspace, Path(__file__).resolve().parents[2])
        self.assertEqual(module.builds_root(workspace), workspace / 'Builds')
        with self.assertRaises(ValueError):
            module.builds_root(self.root / 'unrelated')

    def test_build_python_is_builds_local_and_reused_without_cinterenv(self):
        env_python = self.builds / 'Dependencies/Python/Plugins/bin/python'
        env_python.parent.mkdir(parents=True)
        env_python.write_bytes(b'python fixture')
        with mock.patch.object(lifecycle.subprocess, 'run') as run:
            self.assertEqual(lifecycle._build_python(self.builds, ('cinter',)), env_python)
        run.assert_not_called()  # Stdlib-only Cinter topic does not pip-install.
        with mock.patch.object(lifecycle.subprocess, 'run', return_value=mock.Mock(returncode=0)) as run:
            self.assertEqual(lifecycle._build_python(self.builds, ('craftmaster',)), env_python)
        run.assert_called_once_with([str(env_python), '-c', 'import openpyxl'], capture_output=True)

    def test_build_python_installs_workbook_dependency_only_in_builds(self):
        env_python = self.builds / 'Dependencies/Python/Plugins/bin/python'
        env_python.parent.mkdir(parents=True)
        env_python.write_bytes(b'python fixture')
        with mock.patch.object(lifecycle.subprocess, 'run', side_effect=[mock.Mock(returncode=1), mock.Mock(returncode=0)]) as run:
            self.assertEqual(lifecycle._build_python(self.builds, ('craftmaster',)), env_python)
        self.assertEqual(run.call_args_list[0].args[0], [str(env_python), '-c', 'import openpyxl'])
        self.assertEqual(run.call_args_list[1].args[0][:4], [str(env_python), '-m', 'pip', 'install'])
        self.assertIn('openpyxl==3.1.5', run.call_args_list[1].args[0])

    def add_generated_rag(self, conv='CONV-CINTER', count=2, corrupt=False):
        import hashlib
        path = self.builds / 'Templates/RAG/cinter'
        path.mkdir(parents=True, exist_ok=True)
        records = path / 'records.jsonl'
        records.write_text(''.join(json.dumps({'id': i, 'text': f'private note {i}'}) + '\n' for i in range(count)))
        digest = hashlib.sha256(records.read_bytes()).hexdigest()
        (path / 'manifest.json').write_text(json.dumps({
            'schema': 'cinterforge.rag.manifest.v1', 'topic_id': 'cinter', 'template_id': conv,
            'stand_in': False, 'record_count': count, 'records_file': 'records.jsonl',
            'sources_file': 'sources.json', 'records_sha256': 'bad' if corrupt else digest,
        }))
        (path / 'sources.json').write_text(json.dumps({'topic_id': 'cinter'}))
        return path

    def test_generated_rag_joins_review_pack_never_browser_stage(self):
        self.add_generated_rag(count=3)
        self.assertEqual(self.run_all()['verified_review_rags'], 1)
        review = self.builds / 'Packs/Plugins/Review/CONV-CINTER/RAG'
        self.assertTrue((review / 'records.jsonl').is_file())
        self.assertEqual(json.loads((self.builds / 'Packs/Plugins/Review/review-rags.json').read_text())['rags'][0]['record_count'], 3)
        self.assertFalse((self.builds / 'Packs/Plugins/Staged/Browser/CONV-CINTER').exists())
        (review / 'records.jsonl').write_text('tampered')
        with self.assertRaisesRegex(RuntimeError, 'review hash mismatch'):
            lifecycle.test(self.repo, self.builds, scope='browser')

    def test_build_report_names_review_sources_instead_of_only_total(self):
        first = self.add_generated_rag(count=3)
        second = self.builds / 'Templates/RAG/hope'
        second.mkdir(parents=True)
        for name in ('records.jsonl', 'manifest.json', 'sources.json'):
            (second / name).write_bytes((first / name).read_bytes())
        records = second / 'records.jsonl'
        records.write_text(''.join(json.dumps({'id': i, 'text': f'internal {i}'}) + '\n' for i in range(5)))
        import hashlib
        manifest_file = second / 'manifest.json'
        manifest = json.loads(manifest_file.read_text())
        manifest.update(topic_id='hope', template_id='CONV-HOPE', record_count=5,
                        records_sha256=hashlib.sha256(records.read_bytes()).hexdigest())
        manifest_file.write_text(json.dumps(manifest))
        (second / 'sources.json').write_text(json.dumps({'topic_id': 'hope'}))
        report = lifecycle.build(self.repo, self.builds, scope='browser')
        self.assertEqual(report['rag_review_candidates'], 2)
        self.assertEqual(report['rag_records_for_review'], 8)
        self.assertEqual(report['rag_review_sources'], [
            {'id': 'CONV-CINTER', 'topic_id': 'cinter', 'record_count': 3},
            {'id': 'CONV-HOPE', 'topic_id': 'hope', 'record_count': 5},
        ])
        lifecycle.stage(self.repo, self.builds, scope='browser')
        self.assertEqual(lifecycle.test(self.repo, self.builds, scope='browser')['verified_review_rags'], 2)
        self.assertEqual(json.loads((self.builds / 'Packs/Plugins/Staged/Browser/catalog.json').read_text())['packs'], [])

    def test_faq_approval_does_not_publish_unreviewed_rag(self):
        self.faq('CONV-CINTER', 'public', 'approved')
        self.add_generated_rag()
        result = self.run_all()
        self.assertEqual(result['verified_packs'], 1)
        self.assertEqual(result['verified_review_rags'], 1)
        self.assertFalse((self.builds / 'Packs/Plugins/Built/CONV-CINTER/RAG/records.jsonl').exists())
        self.assertFalse((self.builds / 'Packs/Plugins/Staged/Browser/CONV-CINTER/RAG/records.jsonl').exists())
        self.assertTrue((self.builds / 'Packs/Plugins/Review/CONV-CINTER/RAG/records.jsonl').is_file())

    def test_corrupt_generated_rag_is_rejected_before_build(self):
        self.add_generated_rag(corrupt=True)
        with self.assertRaisesRegex(RuntimeError, 'hash mismatch'):
            lifecycle.build(self.repo, self.builds, scope='browser')

    def test_rag_review_output_is_reconciled_when_source_disappears(self):
        self.add_generated_rag()
        self.run_all()
        self.assertTrue((self.builds / 'Packs/Plugins/Review/CONV-CINTER/RAG/records.jsonl').exists())
        shutil.rmtree(self.builds / 'Templates/RAG/cinter')
        self.assertEqual(self.run_all()['verified_review_rags'], 0)
        self.assertFalse((self.builds / 'Packs/Plugins/Review/CONV-CINTER/RAG/records.jsonl').exists())

    def test_repeat_build_has_no_stale_packs(self):
        self.faq('CONV-CINTER', 'public', 'approved')
        self.run_all()
        self.faq('CONV-CINTER', 'public-review', 'starter-not-reviewed-against-rag')
        self.run_all()
        self.assertFalse((self.builds / 'Packs/Plugins/Built/CONV-CINTER').exists())
        self.assertFalse((self.builds / 'Packs/Plugins/Staged/Browser/CONV-CINTER').exists())
        self.assertTrue((self.builds / 'Packs/Plugins/Review/CONV-CINTER').exists())




# Owner pipeline and RAG source acceptance.
PLUGIN_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = PLUGIN_ROOT.parent
sys.path.insert(0, str(PLUGIN_ROOT / 'RAG'))
from agatha import build_agatha_rag as agatha

def load_production():
    file = PLUGIN_ROOT / 'pipeline/production.py'
    spec = importlib.util.spec_from_file_location('cutover_plugins_production', file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class OwnerCutoverTest(unittest.TestCase):
    def test_every_declared_plugins_producer_has_moved(self):
        production = load_production()
        seen = set()
        for phase in production.GRAPH:
            tasks = production.plan(phase, WORKSPACE/'Builds')
            self.assertTrue(tasks)
            for task in tasks:
                self.assertTrue(task['exists'], task['source'])
                self.assertNotIn(task['source'], seen)
                seen.add(task['source'])
                self.assertFalse('CinterForgeServer/cf/build_cinterforge' in task['source'])

    def test_setup_does_not_require_deferred_creative_suite_source_catalog(self):
        production = load_production()
        tasks = production.plan('setup', WORKSPACE / 'Builds')
        self.assertNotIn('data-sources', [task['name'] for task in tasks])
        self.assertIn('registry', [task['name'] for task in tasks])
        self.assertTrue((PLUGIN_ROOT / 'pipeline/setup/dataSources/data_sources.csv').is_file())

    def test_build_calls_canonical_asset_owner_once_without_nested_setup(self):
        production = load_production()
        tasks = production.plan('build', WORKSPACE / 'Builds')
        self.assertEqual([task['name'] for task in tasks], ['card-and-pack-assets'])
        self.assertIn('--skip-rags', tasks[0]['command'])
        self.assertNotIn('--skip-packs', tasks[0]['command'])
        self.assertNotIn('--skip-mods', tasks[0]['command'])

    def test_explicit_svg_entrypoint_loads_without_retired_psd_imports(self):
        import subprocess
        import sys

        script = PLUGIN_ROOT / 'Tools/generate_assistant_assets.py'
        result = subprocess.run(
            [sys.executable, '-B', str(script), '--help'],
            cwd=WORKSPACE, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--templates-only', result.stdout)

    def test_templates_only_does_not_run_pack_or_setup_producers(self):
        import sys
        from unittest.mock import patch

        sys.path.insert(0, str(PLUGIN_ROOT / 'pipeline' / 'build'))
        from assets import generate_build_assets as assets

        with patch.object(assets, 'generate_template_cards') as render, \
             patch.object(assets, 'validate_canonical_svg_templates') as validate, \
             patch.object(assets, 'stage_assistant_game_catalogs') as games, \
             patch.object(assets, 'generate_packs') as packs, \
             patch.object(assets, 'generate_mod_cards') as mods:
            self.assertEqual(assets.main(['--repo-root', str(WORKSPACE), '--templates-only']), 0)
            render.assert_called_once_with(WORKSPACE, only_templates=set(), force_templates=set())
            validate.assert_called_once_with(WORKSPACE)
            games.assert_not_called()
            packs.assert_not_called()
            mods.assert_not_called()

    def test_registry_entrypoint_resolves_real_sibling_owners(self):
        import subprocess
        import sys

        script = PLUGIN_ROOT / 'pipeline/setup/registry/create_registry.py'
        result = subprocess.run(
            [sys.executable, '-B', str(script), '--help'],
            cwd=WORKSPACE, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--no-upload', result.stdout)
        self.assertIn('--source-root', result.stdout)

    def test_rag_cache_uses_actual_server_transport(self):
        import subprocess
        import sys
        from unittest.mock import patch

        script = PLUGIN_ROOT / 'pipeline/setup/provenance/generated_product_cache.py'
        spec = importlib.util.spec_from_file_location('plugins_generated_product_cache', script)
        cache = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cache)
        helper = cache._sync_script(WORKSPACE)
        self.assertEqual(helper, WORKSPACE / 'CinterForgeServer/cf/build_cinterforge/publishing/cloudflare_r2_sync.py')
        result = subprocess.run([sys.executable, '-B', str(helper), '--help'],
                                cwd=WORKSPACE, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('download-sync', result.stdout)
        with patch.object(cache.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, ['sync'])) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                cache._run_sync(repo_root=WORKSPACE, mode='download-sync',
                                local=WORKSPACE / 'Builds', product='rag-test', fingerprint='test')
            command = run.call_args.args[0]
            self.assertEqual(command[1], str(helper))
            self.assertTrue(run.call_args.kwargs['check'])
            self.assertNotIn('--allow-upload', command)

    def test_retired_monolith_is_not_present(self):
        self.assertFalse((WORKSPACE/'CinterForgeServer/cf/build_cinterforge/orchestration/update_data_pipeline.py').exists())
        for name in ('update-data', 'update-assets'):
            dispatcher = (WORKSPACE/'CinterForgeServer/cf/dispatch/Cinter.lifecycle.sh').read_text()
            self.assertIn('--'+name, dispatcher)
            self.assertIn('RETIRED', dispatcher)

    def test_rags_are_plugin_owned(self):
        source = (PLUGIN_ROOT/'RAG/build_all_rags.py').read_text()
        self.assertIn('"pipeline" / "setup" / "provenance"', source)
        self.assertNotIn('BUILD_ROOT / "orchestration" / "generated_product_cache.py"', source)



def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def mixed_catalog(tmp_path):
    (tmp_path / 'CinterForgePlugins').mkdir()
    catalog = agatha.story_catalog(tmp_path)
    catalog.parent.mkdir(parents=True)
    graph = catalog.parent / 'Graphs' / 'STORY-Legacy' / 'canonical_graph.json'
    graph.parent.mkdir(parents=True)
    graph.write_text(json.dumps({'zmachine': {'version': 3}, 'nodes': [
        {'id': 'obj-1', 'type': 'object', 'name': 'Lamp', 'object_number': 1}], 'edges': []}))
    items = [{'story_id': 'STORY-Legacy', 'title': 'Legacy',
              'canonical_graph_relative_path': graph.relative_to(catalog.parent).as_posix()}]
    for sid in ('STORY-CraftMaster-University', 'STORY-Dracula', 'STORY-Lets-All-Go-to-the-Lobby'):
        # Exercise the real sealed Story payloads shipped in the uploaded Projects.
        source = WORKSPACE / 'Builds' / 'InteractiveFiction' / 'Projects' / sid / 'Game' / 'Story'
        receipt = json.loads((source / 'candidate.json').read_text())
        identity = digest(source / 'candidate.json')
        item = {'story_id': sid, 'title': sid, 'runtime_format': '.ulx',
                'source_candidate': identity, 'source_sha256': receipt['source_sha256'],
                'sha256': receipt['files']['reference.ulx']}
        for path in agatha.story_inputs(tmp_path, item):
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / path.name, path)
        items.append(item)
    catalog.write_text(json.dumps({'items': items}))
    return tmp_path, items


def test_mixed_catalog_produces_all_story_records(mixed_catalog):
    repo, items = mixed_catalog
    out = repo / 'output'
    assert agatha.main(['--repo-root', str(repo), '--out-root', str(out)]) == 0
    rows = [json.loads(line) for line in (out / 'records.jsonl').read_text().splitlines()]
    assert {row['story_id'] for row in rows if 'story_id' in row} == {item['story_id'] for item in items}
    assert any(row['id'] == 'STORY-Legacy:node:obj-1' for row in rows)
    assert any(row['id'] == 'STORY-Lets-All-Go-to-the-Lobby:entity:room:lobby' for row in rows)
    assert any(row['id'].startswith('STORY-CraftMaster-University:rule:') for row in rows)
    sources = json.loads((out / 'sources.json').read_text())['stories']
    assert len(sources) == 4
    assert len({row['id'] for row in rows}) == len(rows)
    assert all('source_candidate' in row for row in rows if row.get('story_id') in {item['story_id'] for item in items[1:]})


def test_fingerprint_includes_exact_evidence(mixed_catalog):
    repo, items = mixed_catalog
    paths = agatha.fingerprint_inputs(repo)
    assert len(paths) == 8
    assert set(paths) == {agatha.story_catalog(repo), *(p for item in items for p in agatha.story_inputs(repo, item))}
    assert all(path.is_file() for path in paths)
    from build_all_rags import _topic_source_paths, _load_topic_catalog
    from unittest.mock import patch
    rag_root = PLUGIN_ROOT / 'RAG'
    mapping = _load_topic_catalog(rag_root)['agatha']
    with patch('build_all_rags._repo_root_from', return_value=repo):
        selected = _topic_source_paths(rag_root, 'agatha', mapping)
    assert set(paths).issubset(selected)
    assert not any('DLC/Models' in str(path) for path in selected)


def test_corrupt_semantic_fails(mixed_catalog):
    repo, items = mixed_catalog
    _, semantic = agatha.story_inputs(repo, items[1])
    semantic.write_text('{}')
    with pytest.raises(RuntimeError, match='semantic integrity mismatch'):
        agatha.main(['--repo-root', str(repo), '--out-root', str(repo / 'output')])
    assert not (repo / 'output').exists()


def test_no_glulx_graph_fallback(mixed_catalog):
    repo, items = mixed_catalog
    bad = dict(items[1], source_candidate=None, canonical_graph_relative_path='Graphs/legacy.json')
    with pytest.raises(RuntimeError, match='invalid Glulx source candidate'):
        agatha.story_inputs(repo, bad)


if __name__ == '__main__':
    unittest.main()
