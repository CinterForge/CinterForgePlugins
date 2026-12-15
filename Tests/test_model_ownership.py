"""Verify model ownership and the loaded Cinter Card's actual input contract."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = PLUGIN_ROOT.parent
sys.path.insert(0, str(PLUGIN_ROOT))
sys.path.insert(0, str(PLUGIN_ROOT / "pipeline" / "build"))

from pipeline.build.models import model_pipeline
from pipeline.build.models import lifecycle as model_lifecycle
from pipeline import production
from assets import generate_build_assets as producer


class CinterModelCatalogTest(unittest.TestCase):
    def test_actual_catalog_preserved(self):
        self.assertEqual(model_pipeline.CATALOG, PLUGIN_ROOT / "pipeline/build/models/input/HuggingFace.csv")
        entries = model_pipeline.entries()
        self.assertEqual(len(entries), 7)
        self.assertEqual([row["ID"] for row in entries if row["Card Payload"] == "Cinter"],
                         ["pleias-rag-1b-q4_k_m"])
        self.assertEqual({row["ID"] for row in entries if row["ID"] not in {
            "pleias-rag-1b-q4_k_m", "pleias-rag-1b-q8_0"}}, {
                "pleias-rag-1b-f16", "mitsua-diffusion-one", "depth-anything-v2-small",
                "realesrgan-x4plus", "rembg",
            })

    def test_catalog_readers_share_owner_input(self):
        from pipeline.build.models import model_catalog as build_catalog
        from pipeline.setup.models import model_catalog as setup_catalog
        self.assertEqual(build_catalog.CATALOG, model_pipeline.CATALOG)
        self.assertEqual(setup_catalog.CATALOG, model_pipeline.CATALOG)
        self.assertEqual(build_catalog.read_catalog(), model_pipeline.entries())
        self.assertEqual(setup_catalog.read_catalog(), model_pipeline.entries())

    def test_card_reads_real_catalog_and_validates_prepared_file(self):
        row = next(row for row in model_pipeline.entries() if row["Card Payload"] == "Cinter")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "Models/Catalog/pleias-rag-1b/q4_k_m"
            folder.mkdir(parents=True)
            model = folder / row["File Name"]
            model.write_bytes(b"fixture, not a real model")
            manifest = folder / "cinterforge-model.json"
            metadata = {"precision": "q4_k_m", "filename": model.name, "size": model.stat().st_size}
            manifest.write_text(json.dumps(metadata))
            with patch.object(producer, "builds_root", return_value=root):
                self.assertEqual(producer._cinter_card_model_source(WORKSPACE), (model, metadata))
                model.write_bytes(b"wrong size")
                with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                    producer._cinter_card_model_source(WORKSPACE)
                model.unlink()
                with self.assertRaisesRegex(RuntimeError, "model_pipeline.py prepare"):
                    producer._cinter_card_model_source(WORKSPACE)

    def test_model_selection_owner_and_setup_commands(self):
        selector = model_pipeline.model_installer()
        self.assertEqual(Path(selector.__file__), PLUGIN_ROOT / "pipeline/setup/models/model_selection.py")
        self.assertTrue(callable(selector.inspect))
        self.assertTrue(callable(selector.install))
        tasks = production.plan("setup", WORKSPACE / "Builds")
        card = next(task for task in tasks if task["name"] == "card-model")
        self.assertTrue(card["exists"])
        self.assertEqual(card["command"][2:], ["prepare", "--builds", str(WORKSPACE / "Builds")])
        self.assertNotIn("prepare-builtins", [arg for task in tasks for arg in task["command"]])
        explicit = model_lifecycle.plan("setup", WORKSPACE / "Builds")
        self.assertTrue(all(Path(task["path"]).is_file() for task in explicit))
        self.assertEqual([task["argv"][2] for task in explicit], ["prepare-builtins", "prepare"])


    def test_hf_assets_owned_by_plugins(self):
        source = PLUGIN_ROOT / 'pipeline/build/models'
        for item in ('input/HuggingFace.csv', 'model_catalog.py',
                     'download_cinterforge_models_v4.py', 'compute_dlc_state.py',
                     'model_pipeline.py', 'lifecycle.py'):
            self.assertTrue((source / item).is_file(), item)
        osroot = WORKSPACE / 'CinterForgeOS'
        for relative in ('build/models/model_catalog.py', 'build/models/input/HuggingFace.csv',
                         'build/creativeSuite/shared/model_pipeline.py'):
            self.assertFalse((osroot / relative).exists(), relative)
        for extension in ('sh', 'ps1'):
            name = f'legacy_native_model_functions.{extension}'
            self.assertTrue((PLUGIN_ROOT / 'pipeline/setup/models' / name).is_file())
            self.assertFalse((osroot / 'build/models' / name).exists())

    def test_explicit_models_plan_does_not_download(self):
        with patch.object(model_lifecycle.subprocess, 'run') as run:
            report = model_lifecycle.execute('setup', WORKSPACE / 'Builds', dry_run=True)
        run.assert_not_called()
        self.assertTrue(report['dry_run'])
        self.assertEqual(len(report['tasks']), 2)
        self.assertTrue(all(Path(task['path']).is_file() for task in report['tasks']))

    def test_cfos_has_consumption_gate_not_downloader(self):
        import importlib.util
        path = WORKSPACE / 'CinterForgeOS/build/models/lifecycle.py'
        if not path.is_file():
            self.skipTest('Optional retired CFOS checkout is not present')
        spec = importlib.util.spec_from_file_location('native_owner_model_test', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for phase in module.GRAPH:
            for task in module.plan(phase, WORKSPACE / 'Builds'):
                self.assertTrue(Path(task['path']).is_file())


if __name__ == '__main__':
    unittest.main()
