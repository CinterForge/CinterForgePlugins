#!/usr/bin/env python3
"""Build the existing Content Packs gallery and authored Card faces, without conversion."""
from __future__ import annotations
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import os
from datetime import datetime
import sys
import tempfile
import zipfile

WORKSPACE = Path(__file__).resolve().parents[4]
CONTENT_TEMPLATE = 'PACK-CONTENT-Template.svg'
sys.path[:0] = [str(WORKSPACE / 'CinterForgeTerminal/webapp'), str(WORKSPACE / 'CinterForgeServer')]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pack_counts(path):
    counts = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if 'Pack Name' not in (reader.fieldnames or []):
            raise ValueError(f'Missing Pack Name column: {path}')
        for row in reader:
            name = (row.get('Pack Name') or '').strip()
            if not name or name.casefold() == 'unassigned':
                continue
            if name in ('.', '..') or any(c in name for c in '/\\:\x00') or name.startswith('.'):
                raise ValueError(f'Invalid published pack name: {name!r}')
            if any(other.casefold() == name.casefold() and other != name for other in counts):
                raise ValueError(f'Case-conflicting pack name: {name}')
            counts[name] = counts.get(name, 0) + 1
    if not counts:
        raise ValueError(f'No assigned Content Packs in {path}')
    return counts


def render_card(template, thumbnail, output, name, count, previous_uci=None):
    from cf.imaging.svg_card_compositor import compose_svg
    from cf.io.CinterUCI import writeEXIF, UCI, get_embedded_asset_from_card, _read_embedded_payload_blocks_from_card
    from PIL import Image
    import cairosvg
    import io
    # Identity is stable for the authored name, independent of the order of CSV rows.
    identity = hashlib.sha256(name.encode('utf-8')).hexdigest()[:12]
    uci = UCI(previous_uci or '')
    if not previous_uci:
        uci.initialize_from_generated_card('CINTER', 'PACK', datetime.now().strftime('%Y%m%d'), identity[:8], '1', 'en')
    metadata = {'uci': uci.getCardUCIString(), 'title': name, 'card_type': 'CINTER-PACK', 'pack_name': name,
                'pack_section': 'Content', 'content_id': 'content-' + identity, 'asset_count': count,
                'description': f'{count} assigned assets', 'number': '', 'set_name': '',
                'input_image_name': '', 'input_image_date': '', 'machine_name': '', 'steam_name': '',
                'property_2': '', 'prop_erty_2': '', 'property_3': '', 'template_id': template.stem}
    # The supplied template includes two artwork controls; both receive the same authored thumb.
    uri = 'data:image/png;base64,' + base64.b64encode(thumbnail.read_bytes()).decode('ascii')
    composed = compose_svg(template.read_bytes(), {**metadata, 'card_type': 'Content Pack'}, {'input_image': uri, 'artwork_framed': uri})
    with tempfile.TemporaryDirectory(prefix='ContentPack-', dir=output.parent) as temp:
        temp = Path(temp)
        jpeg = temp / output.name
        with Image.open(io.BytesIO(cairosvg.svg2png(bytestring=composed, url=str(template)))) as image:
            rgba = image.convert('RGBA')
            rgb = Image.new('RGB', rgba.size, 'white')
            rgb.paste(rgba, mask=rgba.getchannel('A'))
            rgb.save(jpeg, format='JPEG', quality=95, subsampling=0)
        archive = temp / 'template.zip'
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
            z.write(template, template.name)
        writeEXIF(str(jpeg), json.dumps(metadata, ensure_ascii=False), str(thumbnail), str(archive))
        embedded = get_embedded_asset_from_card(str(jpeg), template.name)
        if not embedded or embedded[0] != template.read_bytes():
            raise RuntimeError(f'Card template embedding failed: {name}')
        blocks, version = _read_embedded_payload_blocks_from_card(str(jpeg))
        if not blocks or json.loads(blocks[0].decode('utf-8')).get('uci') != metadata['uci']:
            raise RuntimeError(f'Card metadata embedding failed: {name}')
        jpeg.replace(output)
    return metadata['uci']


def content_template(builds):
    """Find the single authored Content Pack SVG, including case-only renames."""
    root = builds / 'Templates/SVG'
    templates = sorted(p for p in root.rglob('*.svg')
                       if p.name.casefold() == CONTENT_TEMPLATE.casefold()
                       and p.is_file() and not p.is_symlink()
                       and not any(x.startswith('.') or x == '__MACOSX'
                                   for x in p.relative_to(root).parts))
    if not templates:
        raise RuntimeError(f'Missing authored {CONTENT_TEMPLATE} under {root}; '
                           'run Terminal ./Cinter setup content internal after the current SVGs are published')
    if len(templates) != 1:
        raise RuntimeError(f'Expected one authored {CONTENT_TEMPLATE}; case-conflicting or duplicate files: {templates}')
    return templates[0]


def build(builds):
    os.environ['CINTER_BUILDS_ROOT'] = str(builds)
    from runtime.assets.asset_migration_commands import generate_content_pack_galleries, _write_if_changed
    from runtime.CinterForgePaths import application_root
    assets = application_root() / 'Assets'
    if not assets.is_dir():
        raise FileNotFoundError(f'Published Content Packs require native Assets: {assets}')
    # The corrected published spreadsheet is canonical; older nested input is only
    # used when the published Assets tree still uses the original folder layout.
    csv_path = assets / 'ContentPacks.csv'
    if not csv_path.is_file():
        csv_path = assets / 'ContentPacks/assets/AssetMigration.csv'
    counts = pack_counts(csv_path)
    template = content_template(builds)
    vendor = WORKSPACE / 'CinterForgeServer/cf/ifserver/resources/Code/IFPlayer/Runtime/Libs/vendor/babylon/9.26.1'
    gallery = assets / 'MCAddons'
    if len({hashlib.sha256(name.encode()).hexdigest()[:8] for name in counts}) != len(counts):
        raise ValueError('Content Pack UCI identifier collision')
    # Artwork is required for authored Cards. Minecraft exports are optional:
    # a published pack may contain non-Minecraft assets or await assembly.
    if gallery.is_symlink() or (gallery.exists() and not gallery.is_dir()):
        raise ValueError(f'Unsafe Content Pack gallery: {gallery}')
    for name in counts:
        art = assets / 'ContentPacks' / name
        source = art / 'thumbnail.png'
        folder = gallery / name
        addon = folder / (name + '.mcaddon')
        if art.is_symlink() or source.is_symlink() or not source.is_file():
            raise FileNotFoundError(f'Content Pack artwork missing or unsafe: {source}')
        if folder.is_symlink() or addon.is_symlink() or (folder.exists() and not folder.is_dir()) or (addon.exists() and not addon.is_file()):
            raise ValueError(f'Unsafe Content Pack output: {folder}')
    gallery.mkdir(parents=True, exist_ok=True)
    for name in counts:
        (gallery / name).mkdir(exist_ok=True)
    catalog_path = gallery / 'content-packs.json'
    previous = {}
    if catalog_path.is_file():
        previous = {item['name']: item for item in json.loads(catalog_path.read_text())['packs']}
    rows = []
    from urllib.parse import quote
    producer = [sha(Path(__file__)), sha(WORKSPACE / 'CinterForgeServer/cf/imaging/svg_card_compositor.py'), sha(WORKSPACE / 'CinterForgeServer/cf/io/CinterUCI.py')]
    for name, count in counts.items():
        folder = gallery / name
        thumb = assets / 'ContentPacks' / name / 'thumbnail.png'
        output = folder / 'ContentPack.jpg'
        inputs = hashlib.sha256(json.dumps([producer, template.name, sha(template), sha(thumb), name, count]).encode()).hexdigest()
        old = previous.get(name, {})
        if output.is_file() and not output.is_symlink() and old.get('inputs') == inputs and old.get('sha256') == sha(output):
            uci = old['uci']
        else:
            if output.is_symlink():
                raise ValueError(f'Unsafe Card output: {output}')
            uci = render_card(template, thumb, output, name, count, old.get('uci'))
        prefix = quote(name, safe='') + '/'
        rows.append({'name': name, 'uci': uci, 'asset_count': count, 'card': prefix + output.name,
                     'gallery': prefix + 'index.html',
                     'minecraft_available': (folder / (name + '.mcaddon')).is_file(),
                     'inputs': inputs, 'sha256': sha(output)})
    result = generate_content_pack_galleries(assets, vendor, pack_names=counts)
    _write_if_changed(catalog_path, (json.dumps({'schema': 'cinterforge.content-packs.v1', 'packs': rows}, ensure_ascii=False, indent=2) + '\n').encode())
    for name in result['missing_addons']:
        print(f'[Content Packs] WARNING: {name}: Minecraft Add-On not built; Card and gallery available, download disabled', flush=True)
    print(f'[Content Packs] {len(rows)} Cards; {result["assets"]} gallery assets; {catalog_path}', flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--builds', type=Path, required=True)
    build(parser.parse_args().builds.resolve())
