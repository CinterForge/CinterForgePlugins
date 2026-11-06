from __future__ import annotations

import json
from pathlib import Path

from openpyxl import load_workbook

from cf.build_cinterforge.assets.migrate_asset_library import inventory_assets, write_catalog


def test_inventory_records_top_level_blockify_and_stable_user_fields(tmp_path: Path) -> None:
    root = tmp_path / "Assets"
    folder = root / "Models" / "Furniture"
    folder.mkdir(parents=True)
    (folder / "chair.glb").write_bytes(b"glb-chair")
    (folder / "chair.blockify.json").write_text(
        json.dumps({"resolution": 24, "voxel_edits": {"removed": [], "upsert": []}}),
        encoding="utf-8",
    )
    (folder / "chair.mcaddon").write_bytes(b"addon")

    rows = inventory_assets(root, "20260927153045")
    assert len(rows) == 1
    row = rows[0]
    assert row["Legacy Asset Path"] == "Models/Furniture/chair.glb"
    assert row["Top Level Folder"] == "Models"
    assert row["Desired Block Size"] == 1
    assert row["UCI"] == "CINTERASST20260927153045#CHAIRen"

    xlsx = tmp_path / "AssetMigration.xlsx"
    write_catalog(rows, xlsx, source_root=root, migration_timestamp="20260927153045")
    workbook = load_workbook(xlsx)
    sheet = workbook["Assets"]
    assert [cell.value for cell in sheet[1]] == ["Asset Name", "Top Level Folder", "UCI", "Source Format", "Desired Block Size", "Notes"]
    sheet["E2"] = 7
    sheet["F2"] = "Pete assigned size"
    sheet["C2"] = "CINTERASST20260927DEADBEEF#12345en"
    workbook.save(xlsx)

    refreshed = inventory_assets(root, "20260928112233")
    write_catalog(refreshed, xlsx, source_root=root, migration_timestamp="20260928112233")
    workbook = load_workbook(xlsx, data_only=True)
    sheet = workbook["Assets"]
    assert [cell.value for cell in sheet[1]] == ["Asset Name", "Top Level Folder", "UCI", "Source Format", "Desired Block Size", "Notes"]
    assert sheet["C2"].value == "CINTERASST20260928112233#CHAIRen"
    assert sheet["E2"].value == 7
    assert sheet["F2"].value == "Pete assigned size"


def test_sync_missing_cloudflare_assets_never_overwrites_local_file(tmp_path: Path, monkeypatch) -> None:
    import cf.ifplayer.Server.assets.asset_management as asset_management
    from cf.build_cinterforge.assets.migrate_asset_library import sync_missing_cloudflare_assets

    root = tmp_path / "Assets"
    existing = root / "Models" / "existing.glb"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"local-authoritative")

    monkeypatch.setattr(
        asset_management,
        "_authenticated_cloudflare_asset_keys",
        lambda: ["Models/existing.glb", "Models/missing.glb"],
    )

    downloads = []
    def fake_download(relative: str, destination: Path) -> None:
        downloads.append(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"downloaded")

    monkeypatch.setattr(asset_management, "_cloudflare_download_to", fake_download)

    downloaded, already_local = sync_missing_cloudflare_assets(root)
    assert downloaded == 1
    assert already_local == 1
    assert downloads == ["Models/missing.glb"]
    assert existing.read_bytes() == b"local-authoritative"
    assert (root / "Models" / "missing.glb").read_bytes() == b"downloaded"
