from pathlib import Path
import importlib.util
import unittest

ROOT=Path(__file__).resolve().parents[2]

class CFOSModelCutoverTest(unittest.TestCase):
    def test_model_entrypoint_is_cfos_owned(self):
        p=ROOT/'build/models/lifecycle.py'
        spec=importlib.util.spec_from_file_location('cutover_cfos_models',p)
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for phase in mod.GRAPH:
            for task in mod.plan(phase,ROOT.parent/'Builds'):
                self.assertTrue(Path(task['path']).is_file(),task['path'])

if __name__=='__main__': unittest.main()
