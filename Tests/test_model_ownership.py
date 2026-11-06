from pathlib import Path
import importlib.util
import unittest

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parent

class ModelOwnershipTest(unittest.TestCase):
    def test_hf_assets_owned_by_plugins(self):
        source=ROOT/'pipeline/setup/models'
        for item in ('input/HuggingFace.csv','model_catalog.py',
                     'download_cinterforge_models_v4.py','compute_dlc_state.py',
                     'model_pipeline.py','lifecycle.py'):
            self.assertTrue((source/item).is_file(), item)
        osroot=WORKSPACE/'CinterForgeOS'
        self.assertFalse((osroot/'build/models/model_catalog.py').exists())
        self.assertFalse((osroot/'build/models/input/HuggingFace.csv').exists())
        self.assertFalse((osroot/'build/creativeSuite/shared/model_pipeline.py').exists())
    def test_explicit_models_plan_does_not_download(self):
        from pipeline.setup.models.lifecycle import plan
        tasks=plan('setup',WORKSPACE/'Builds')
        self.assertEqual(len(tasks),4)
        self.assertTrue(all(task['exists'] for task in tasks))
    def test_cfos_has_consumption_gate_not_downloader(self):
        path=WORKSPACE/'CinterForgeOS/build/models/lifecycle.py'
        spec=importlib.util.spec_from_file_location('native_owner_model_test',path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for phase in module.GRAPH:
            for task in module.plan(phase,WORKSPACE/'Builds'):
                self.assertTrue(Path(task['path']).is_file())

if __name__=='__main__':unittest.main()
