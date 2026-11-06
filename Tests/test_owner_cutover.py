"""Structural guard: every Plugins producer has one owning lifecycle source."""
from pathlib import Path
import importlib.util
import unittest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = PLUGIN_ROOT.parent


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

if __name__=='__main__':
    unittest.main()
