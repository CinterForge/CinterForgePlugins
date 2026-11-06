"""Contract tests for Steam DLC identity embedded in authored Pack folders."""

from pathlib import Path
import sys

import pytest

BUILD_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUILD_ROOT))
from dlc.pack_discovery import discover_packs


def test_discovers_ids_from_pack_names(tmp_path):
    folder = tmp_path / 'Assistants' / 'Example Assistant' / 'Packs (1)' / 'STORY-Frobozz-4720950'
    folder.mkdir(parents=True)
    packs = discover_packs(tmp_path)
    assert len(packs) == 1
    assert (packs[0].mode, packs[0].name, packs[0].app_id) == ('STORY', 'Frobozz', 4720950)


def test_rejects_duplicate_ids(tmp_path):
    for assistant in ('First', 'Second'):
        (tmp_path / 'Assistants' / assistant / 'Packs' / 'STORY-Test-4720950').mkdir(parents=True)
    with pytest.raises(ValueError, match='Duplicate Steam DLC App ID'):
        discover_packs(tmp_path)


def test_rejects_missing_id(tmp_path):
    (tmp_path / 'Assistants' / 'Example' / 'Packs' / 'STORY-Frobozz').mkdir(parents=True)
    with pytest.raises(ValueError, match='Pack folder must'):
        discover_packs(tmp_path)


def test_migration_scans_plugins_only(tmp_path):
    from dlc.pack_discovery import build_source_inventory

    plugins = tmp_path / "CinterForgePlugins"
    assistant = plugins / "Assistants" / "Demo Assistant"
    pack = assistant / "Packs" / "FORGE-Demo-4921450"
    pack.mkdir(parents=True)
    (pack / "PACK-Demo.psd").write_bytes(b"sample")
    (assistant / "knowledge.xlsx").write_bytes(b"sample")
    (pack / "downloads.csv").write_text("Name,Linux URL\nExample,\n")
    (assistant / "shared.CSV").write_text("Name\nExample\n")
    builds = tmp_path / "Builds"
    builds.mkdir()
    (builds / "Generated.PSD").write_bytes(b"sample")
    (builds / "registry.XLSX").write_bytes(b"sample")
    (builds / "registry.csv").write_text("id\n1\n")

    inventory = build_source_inventory(plugins)
    scans = inventory["migration_inputs"]
    assert scans["plugins"]["psd"] == [
        {"path": "Assistants/Demo Assistant/Packs/FORGE-Demo-4921450/PACK-Demo.psd", "owner": 4921450}
    ]
    assert scans["plugins"]["xlsx"] == [
        {"path": "Assistants/Demo Assistant/knowledge.xlsx"}
    ]
    assert scans["plugins"]["csv"] == [
        {"path": "Assistants/Demo Assistant/Packs/FORGE-Demo-4921450/downloads.csv", "owner": 4921450},
        {"path": "Assistants/Demo Assistant/shared.CSV"},
    ]
    assert inventory["totals"]["plugins_csv"] == 2
    assert "builds" not in scans
    assert not any("registry.csv" in item["path"] for item in scans["plugins"]["csv"])


def test_discovered_catalog_merges_by_identity_not_pack_master_path():
    from assets.generate_build_assets import _merge_discovered_pack_entries

    previous = [
        {"artifact_name": "Cinter-Keep", "pack_card_image": "Builds/Intermediates/DLC/PackMasters/Cinter-Keep.jpg", "version": "old"},
        {"artifact_name": "Cinter-Removed", "pack_card_image": "Builds/Intermediates/DLC/PackMasters/Cinter-Removed.jpg"},
        {"pack_card_image": "Builds/Intermediates/DLC/PackMasters/Cinter-Original.jpg"},
    ]
    rebuilt = [
        {"artifact_name": "Cinter-Keep", "pack_card_image": "Builds/Intermediates/Packs/PackMasters/Cinter-Keep.jpg", "version": "new"},
    ]
    merged = _merge_discovered_pack_entries(previous, rebuilt, {"Cinter-Keep", "Cinter-Original"})
    assert [row.get("artifact_name") or Path(row["pack_card_image"]).stem for row in merged] == ["Cinter-Keep", "Cinter-Original"]
    assert merged[0]["version"] == "new"
    assert merged[0]["pack_card_image"].startswith("Builds/Intermediates/Packs/")


def test_discovered_catalog_retains_unchanged_rows():
    from assets.generate_build_assets import _merge_discovered_pack_entries

    existing = [{"artifact_name": "Cinter-One", "status": "existing"}]
    assert _merge_discovered_pack_entries(existing, [], {"Cinter-One"}) == existing
    assert _merge_discovered_pack_entries(existing, [], set()) == []
