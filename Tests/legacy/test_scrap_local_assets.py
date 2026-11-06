from pathlib import Path
from unittest import mock

from cf.build_cinterforge.assets import scrap_local_assets as migration
def _state(path: Path):
    return {"size": path.stat().st_size, "etag": migration.r2._md5_file(path)}


def test_scrape_checks_exact_keys_and_uploads_missing(tmp_path):
    root = tmp_path / "Assets"
    model = root / "Animated" / "Default" / "DefaultCharacter.glb"
    model.parent.mkdir(parents=True); model.write_bytes(b"glb")
    existing = root / "Objects" / "Door" / "Door.glb"
    existing.parent.mkdir(parents=True); existing.write_bytes(b"door")

    remote = {"Objects/Door/Door.glb": _state(existing)}
    uploaded_state = _state(model)
    def exact_state(_cfg, key):
        if key.endswith("Animated/Default/DefaultCharacter.glb"):
            # First exact model check is missing; post-upload verification is fresh.
            return None if not put.called else uploaded_state
        if key.endswith("Objects/Door/Door.glb"):
            return _state(existing)
        return None
    with mock.patch.object(migration.r2, "_list_remote", return_value=remote) as listing, \
         mock.patch.object(migration.r2, "_put_file") as put, \
         mock.patch.object(migration, "_exact_remote_state", side_effect=exact_state) as head:
        result = migration.scrape(cfg={"bucket": "b"}, local_root=root, prefix="assets")

    listing.assert_called_once_with({"bucket": "b"}, "assets")
    # 3D models are exact-HEAD verified in parallel, then uploaded models are
    # HEAD verified again after PUT.
    assert head.call_count == 3
    put.assert_called_once()
    assert put.call_args.args[1] == "assets/Animated/Default/DefaultCharacter.glb"
    assert result == {"local": 2, "existing": 1, "uploaded": 1, "missing": 0}


def test_scrape_reuploads_stale_same_key_instead_of_existence_only(tmp_path):
    root = tmp_path / "Assets"
    path = root / "Objects" / "Door" / "Door.glb"
    path.parent.mkdir(parents=True); path.write_bytes(b"new")
    stale = {"size": 3, "etag": "149603e6c03516362a8da23f624db945"}  # md5('old')
    fresh = _state(path)
    def exact_state(_cfg, _key):
        return fresh if put.called else stale
    with mock.patch.object(migration.r2, "_list_remote", return_value={"Objects/Door/Door.glb": stale}), \
         mock.patch.object(migration.r2, "_put_file") as put, \
         mock.patch.object(migration, "_exact_remote_state", side_effect=exact_state):
        result = migration.scrape(cfg={"bucket": "b"}, local_root=root, prefix="assets")
    put.assert_called_once()
    assert put.call_args.args[1] == "assets/Objects/Door/Door.glb"
    assert result == {"local": 1, "existing": 0, "uploaded": 1, "missing": 0}


def test_directory_scan_follows_asset_node_directory_symlink(tmp_path):
    root = tmp_path / "Assets"; root.mkdir()
    node_payload = tmp_path / "node-payload"
    model = node_payload / "Bride" / "Bride.glb"
    model.parent.mkdir(parents=True); model.write_bytes(b"bride")
    (root / "Objects").symlink_to(node_payload, target_is_directory=True)
    files = migration._directory_files(root)
    assert set(files) == {"Objects/Bride/Bride.glb"}
    assert files["Objects/Bride/Bride.glb"].read_bytes() == b"bride"
