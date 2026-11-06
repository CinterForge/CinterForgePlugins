"""Legacy CFOS model shell producers belong to Plugins Setup."""
from pathlib import Path

def test_model_shell_owners():
    root=Path(__file__).resolve().parents[2]
    for ext in ("sh","ps1"):
        assert (root/"CinterForgePlugins/pipeline/setup/models"/f"legacy_native_model_functions.{ext}").is_file()
        assert not (root/"CinterForgeOS/build/models"/f"legacy_native_model_functions.{ext}").exists()
    for name in ("download_cinterforge_models_v4.py","model_catalog.py","compute_dlc_state.py","input/HuggingFace.csv"):
        assert (root/"CinterForgePlugins/pipeline/setup/models"/name).is_file()
        assert not (root/"CinterForgeOS/build/models"/name).exists()
