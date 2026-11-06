"""Tests for Kevin's separate, non-destructive, dev-only source artwork library."""
import json

from cf.build_cinterforge.creativeSuite.shared.source import source_artwork
from cf.build_cinterforge.orchestration import builds_inventory
from cf.build_cinterforge.publishing import publish_expanded_assets


def test_source_artwork_copies_all_media_and_caches_without_touching_inspection(tmp_path):
    repo = tmp_path / 'CinterForgeVoxel'
    for name in ('icons/icon.svg', 'images/photo.jpg', 'images/rgb.png',
                 'models/mesh.glb', 'sounds/audio.wav', 'video/loop.mp4',
                 'assets/brush.xcf', 'assets/overlay.psd', 'assets/normal.exr',
                 'assets/icon.tga', 'docs/license.txt', 'build/generated.png', 'node_modules/pkg/logo.png'):
        file = repo / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(name.encode())
    output = tmp_path / 'Builds/CreativeSuite/CinterForgeArtwork'
    inputs = {'CinterForgeVoxel': repo}
    first = source_artwork.collect(inputs, output, extensions=source_artwork.BASE_EXTENSIONS)
    assert first['copied'] == 11
    assert not (output / 'CinterForgeVoxel/docs/license.txt').exists()
    assert not (output / 'CinterForgeVoxel/node_modules/pkg/logo.png').exists()
    assert (output / 'CinterForgeVoxel/build/generated.png').is_file()
    assert (output / 'CinterForgeVoxel/models/mesh.glb').read_bytes() == b'models/mesh.glb'
    assert not (tmp_path / 'Builds/CreativeSuite/Artwork').exists()
    assert not (tmp_path / 'Builds/CreativeSuite/Inspection/Sources/Artwork').exists()
    second = source_artwork.collect(inputs, output, extensions=source_artwork.BASE_EXTENSIONS)
    assert second['copied'] == 0 and second['updated'] == 0 and second['current'] == 11
    manifest = json.loads((output / 'Manifest.json').read_text())
    assert manifest['schemaVersion'] == 1
    assert all(not record['path'].startswith('/') for record in manifest['files'].values())
    assert all(str(tmp_path) not in json.dumps(record) for record in manifest['files'].values())


def test_source_artwork_updates_source_and_preserves_kevins_changes(tmp_path):
    repo = tmp_path / 'CinterForgeImage'
    (repo / 'assets').mkdir(parents=True)
    a = repo / 'assets' / 'logo.svg'
    b = repo / 'assets' / 'banner.png'
    a.write_bytes(b'old')
    b.write_bytes(b'old banner')
    dest = tmp_path / 'Builds/CreativeSuite/CinterForgeArtwork'
    inputs = {'CinterForgeImage': repo}
    source_artwork.collect(inputs, dest, extensions=source_artwork.BASE_EXTENSIONS)
    b_out = dest / 'CinterForgeImage/assets/banner.png'
    b_out.write_bytes(b'Kevin changed it')
    a.write_bytes(b'upstream')
    b.write_bytes(b'new upstream banner')
    result = source_artwork.collect(inputs, dest, extensions=source_artwork.BASE_EXTENSIONS)
    assert result['updated'] == 1
    assert result['preserved'] == 1
    assert (dest / 'CinterForgeImage/assets/logo.svg').read_bytes() == b'upstream'
    assert b_out.read_bytes() == b'Kevin changed it'
    manifest = json.loads((dest / 'Manifest.json').read_text())
    assert manifest['files']['CinterForgeImage/assets/banner.png']['status'] == 'preserved_local_edit'
    b.unlink()
    result = source_artwork.collect(inputs, dest, extensions=source_artwork.BASE_EXTENSIONS)
    assert result['orphaned'] == 1
    assert b_out.is_file()  # Never destroy Kevin's customizations.


def test_source_artwork_does_not_follow_symlinks(tmp_path):
    repo = tmp_path / 'CinterForgeCode'
    repo.mkdir()
    secret = tmp_path / 'Private'
    secret.mkdir()
    (secret / 'private.png').write_bytes(b'secret')
    (repo / 'escaping').symlink_to(secret, target_is_directory=True)
    (repo / 'leak.jpg').symlink_to(secret / 'private.png')
    output = tmp_path / 'CinterForgeArtwork'
    assert source_artwork.collect({'CinterForgeCode': repo}, output,
                                  extensions=source_artwork.BASE_EXTENSIONS)['copied'] == 0
    assert not (output / 'CinterForgeCode/leak.jpg').exists()


def test_cinterforge_artwork_dev_cdn_only_and_no_root_artwork():
    artwork = 'CreativeSuite/CinterForgeArtwork/CinterForge3D/icons/logo.svg'
    curated = 'CreativeSuite/Inspection/Sources/Artwork/CinterForge3D/icons/logo.svg'
    obsolete = 'CreativeSuite/Artwork/logo.svg'
    assert builds_inventory.is_reflected_builds_file(artwork)
    assert builds_inventory.classify_builds_path(artwork)['classification'] == 'development'
    assert builds_inventory.is_development_only_builds_path(artwork)
    assert builds_inventory.classify_builds_path(curated)['classification'] == 'internal'
    assert not builds_inventory.is_reflected_builds_path(obsolete)
    assert not builds_inventory.is_reflected_builds_file('CreativeSuite/CinterForgeArtwork/CinterForge3D/config.json')
    assert not builds_inventory.is_reflected_builds_file('CreativeSuite/CinterForgeArtwork/CinterForge3D/unsafe.py')
    manifest = 'CreativeSuite/CinterForgeArtwork/Manifest.json'
    assert builds_inventory.is_reflected_builds_file(manifest)
    records = {'files': [{'path': artwork, 'kind': 'cinterforge-artwork',
                          'classification': 'development', 'object_key': artwork, 'bytes': 5}]}
    assert publish_expanded_assets._select_published_files(
        records, scope='all', environment='dev', production_directories=(), internal_paths=set())
    assert not publish_expanded_assets._select_published_files(
        records, scope='all', environment='production',
        production_directories=(('CreativeSuite/', True),), internal_paths=set())


def test_dynamic_converter_formats_reject_source_code_and_text(monkeypatch):
    from cf.csRuntime import suite_formats
    # The installed ImageMagick engine can render text and C source files.
    # Their file extensions must never be treated as reusable artwork.
    monkeypatch.setattr(suite_formats, 'inventory', lambda: {'formats': [
        {'name': 'TXT', 'read': True, 'type': 'Images / Graphics'},
        {'name': 'C', 'read': True, 'type': 'Images / Graphics'},
        {'name': 'QOI', 'read': True, 'type': 'Images / Graphics'},
        {'name': 'PNG', 'read': True, 'type': 'Images / Graphics'},
        {'name': 'FAKE', 'read': False, 'type': 'Images / Graphics'},
    ], 'errors': {}})
    source_artwork.converter_extensions.cache_clear()
    try:
        ext, evidence = source_artwork.converter_extensions()
        assert 'qoi' in ext and 'png' in ext
        assert 'txt' not in ext and 'c' not in ext and 'fake' not in ext
        assert evidence['status'] == 'converter_probed'
    finally:
        source_artwork.converter_extensions.cache_clear()
