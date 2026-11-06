"""Offline source-to-stage acceptance tests for the Plugins-owned FAQ Pack slice."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest import mock
import tempfile
import unittest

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
        lifecycle.build(self.repo, self.builds)
        lifecycle.stage(self.repo, self.builds)
        return lifecycle.test(self.repo, self.builds)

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
            lifecycle.test(self.repo, self.builds)

    def test_renaming_staged_authorized_source_fails_closed(self):
        self.faq('CONV-CINTER', 'public', 'approved')
        self.run_all()
        self.faq('CONV-CINTER', 'internal', 'starter-not-reviewed-against-rag')
        with self.assertRaisesRegex(RuntimeError, 'private'):
            lifecycle.test(self.repo, self.builds)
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
        report_path = self.builds / 'Intermediates/RAG/build_all_report.json'
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps({'ok': True, 'topics': [{'topic_id': 'cinter'}]}))
        rag_builder = self.repo / 'RAG/build_all_rags.py'
        rag_builder.parent.mkdir(parents=True, exist_ok=True)
        rag_builder.write_text('# owned source')
        with mock.patch.object(lifecycle.subprocess, 'run') as run:
            result = lifecycle.setup(self.repo, self.builds, scope='all', rag_topics=('cinter',))
        run.assert_called_once_with([
            sys.executable, str(rag_builder), '--repo-root', str(self.root),
            '--output-root', str(self.builds / 'Intermediates/RAG'), '--topics', 'cinter',
        ], cwd=self.repo, check=True)
        self.assertEqual(result['rags']['topics'], ['cinter'])

    def test_full_setup_failure_does_not_write_successful_input_index(self):
        rag_builder = self.repo / 'RAG/build_all_rags.py'
        rag_builder.parent.mkdir(parents=True, exist_ok=True)
        rag_builder.write_text('# owned source')
        with mock.patch.object(lifecycle.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'rag')):
            with self.assertRaises(subprocess.CalledProcessError):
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

    def test_repeat_build_has_no_stale_packs(self):
        self.faq('CONV-CINTER', 'public', 'approved')
        self.run_all()
        self.faq('CONV-CINTER', 'public-review', 'starter-not-reviewed-against-rag')
        self.run_all()
        self.assertFalse((self.builds / 'Packs/Plugins/Built/CONV-CINTER').exists())
        self.assertFalse((self.builds / 'Packs/Plugins/Staged/Browser/CONV-CINTER').exists())
        self.assertTrue((self.builds / 'Packs/Plugins/Review/CONV-CINTER').exists())


if __name__ == '__main__':
    unittest.main()
