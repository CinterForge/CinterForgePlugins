"""Focused source tests for the canonical SVG Pack/MOD producer.

These exercise real authored templates and the supplied Lobby Game closure;
loaded JPEG metadata and the full lifecycle require installed dependencies.
"""
import hashlib
import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image
PLUGIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN_ROOT))
sys.path.insert(0, str(PLUGIN_ROOT / "pipeline/build"))
from assets import generate_build_assets as producer
from pipeline import production

WORKSPACE = Path(__file__).resolve().parents[2]
LOBBY = "PACK-STORY-Welcome-To-The-Lobby"
MOD = "INSTALL-Mod-amd-realesrgan-x4plus"


class SvgProductPipelineTest(unittest.TestCase):
    def test_content_pack_gallery_reuses_assembled_assets_and_csv_names(self):
        from assets import build_content_packs as content
        from runtime.assets.asset_migration_commands import generate_content_pack_galleries
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            vendor = root / 'vendor'
            vendor.mkdir()
            for filename in ('babylon.js', 'babylonjs.loaders.min.js'):
                (vendor / filename).write_text('// test fixture')
            assets = root / 'Assets'
            assets.mkdir()
            csv_path = assets / 'ContentPacks.csv'
            csv_path.write_text('Pack Name\nNew Pack\nNew Pack\nOther Pack\nUnassigned\n')
            counts = content.pack_counts(csv_path)
            self.assertEqual(counts, {'New Pack': 2, 'Other Pack': 1})
            for name in (*counts, 'Unassigned'):
                art = assets / 'ContentPacks' / name
                art.mkdir(parents=True)
                (art / 'thumbnail.png').write_bytes(b'thumbnail')
                (art / 'banner.png').write_bytes(b'banner')
                folder = assets / 'MCAddons' / name
                folder.mkdir(parents=True)
                (folder / (name + '.mcaddon')).write_bytes(b'existing addon fixture')
                asset = folder / 'example'
                asset.mkdir()
                (asset / 'example.png').write_bytes(b'thumbnail')
                (asset / 'model.gltf').write_text('{"asset":{"version":"2.0"}}')
                (asset / 'asset.json').write_text(json.dumps({'command_name':'example', 'preview_model':'model.gltf','category':'object'}))
            result = generate_content_pack_galleries(assets, vendor, pack_names=counts)
            self.assertEqual((result['packs'], result['assets']), (2, 2))
            index = assets / 'MCAddons/New Pack/index.html'
            self.assertIn('Other%20Pack/index.html', index.read_text())
            self.assertNotIn('Unassigned/index.html', index.read_text())
            timestamp = index.stat().st_mtime_ns
            generate_content_pack_galleries(assets, vendor, pack_names=counts)
            self.assertEqual(index.stat().st_mtime_ns, timestamp)
            self.assertEqual((assets / 'MCAddons/New Pack/New Pack.mcaddon').read_bytes(), b'existing addon fixture')
            (assets / 'MCAddons/Other Pack/Other Pack.mcaddon').unlink()
            result = generate_content_pack_galleries(assets, vendor, pack_names=counts)
            self.assertEqual(result['missing_addons'], ['Other Pack'])
            self.assertEqual((result['packs'], result['assets']), (2, 2))
            page = (assets / 'MCAddons/Other Pack/index.html').read_text()
            self.assertIn('"mcaddon": ""', page)
            self.assertIn('Minecraft Pack not built', page)
            self.assertIn('"name": "example"', page)
            result = generate_content_pack_galleries(assets, vendor, pack_names=['Moves & Actions'])
            self.assertEqual(result['missing_addons'], ['Moves & Actions'])
            self.assertEqual(result['assets'], 0)
            self.assertTrue((assets / 'MCAddons/Moves & Actions/index.html').is_file())
            self.assertFalse((assets / 'MCAddons/Moves & Actions/Moves & Actions.mcaddon').exists())
            with self.assertRaisesRegex(ValueError, 'Invalid Content Pack name'):
                generate_content_pack_galleries(assets, vendor, pack_names=['../Escape'])

    def test_content_pack_template_case_rename(self):
        from assets import build_content_packs as content
        with tempfile.TemporaryDirectory() as temp:
            builds = Path(temp)
            folder = builds / 'Templates/SVG/Content'
            folder.mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, 'Missing authored PACK-CONTENT-Template.svg'):
                content.content_template(builds)
            legacy = folder / 'PACk-CONTENT-Template.svg'
            legacy.write_text('<svg/>')
            self.assertEqual(content.content_template(builds), legacy)
            canonical = folder / 'PACK-CONTENT-Template.svg'
            # Use a distinct intermediate name on case-insensitive volumes.
            interim = folder / 'rename.svg'
            legacy.rename(interim)
            interim.rename(canonical)
            self.assertEqual(content.content_template(builds), canonical)
            duplicate = folder / 'Duplicate' / legacy.name
            duplicate.parent.mkdir()
            duplicate.write_text('<svg/>')
            with self.assertRaisesRegex(RuntimeError, 'case-conflicting or duplicate'):
                content.content_template(builds)

    def test_generated_template_case_rename_is_rebuilt_before_pruning(self):
        # Exercise actual generator/cache/prune/validation logic while doubling
        # the renderer and EXIF writer; simulate case-insensitive path lookup
        # even when the test host uses a case-sensitive volume.
        import types
        from unittest.mock import MagicMock
        old, new = "PACk-CONTENT-Template", "PACK-CONTENT-Template"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            svg = root / "Templates/SVG/Content" / (old + ".svg")
            svg.parent.mkdir(parents=True)
            svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
            io = types.ModuleType("cf.io.CinterFileIO")
            io.infer_template_plugin_metadata = lambda *args: dict(pluginType="template", cardType="PACK", kind="template", workspaceRoles=[], aliases=[])
            io.cinterforge_safe_uci_identifier = lambda name, size: name[:size]
            uci = types.ModuleType("cf.io.CinterUCI")
            uci.UCI = MagicMock()
            uci.UCI.return_value.getCardUCIString.return_value = "test-uci"
            def write_card(jpeg, metadata, artwork, payload):
                with zipfile.ZipFile(payload) as archive:
                    Path(jpeg).write_bytes(json.dumps({"metadata": json.loads(metadata), "members": archive.namelist()}).encode())
            uci.writeEXIF = write_card
            def render_face(source, target):
                target.write_bytes(b"fixture")
            with patch.dict(sys.modules, {"cf.io.CinterFileIO": io, "cf.io.CinterUCI": uci}), \
                 patch.object(producer, "builds_root", return_value=root), \
                 patch.object(producer, "_svg_template_runtime_members", return_value={}), \
                 patch("pipeline.payloads.template_payload_reference", return_value=None), \
                 patch.object(producer, "_render_svg_card_face", side_effect=render_face) as render:
                producer.generate_template_cards(WORKSPACE)
                interim = svg.with_name("rename.svg")
                svg.rename(interim)
                canonical = svg.with_name(new + ".svg")
                interim.rename(canonical)
                # Make old cached files addressable by the new spelling, as
                # on APFS. Directory enumeration still returns actual names.
                real_is_file, real_open = Path.is_file, Path.open
                def actual(path):
                    if path.stem == new and path.suffix in (".jpg", ".sha256"):
                        legacy = path.with_name(old + path.suffix)
                        if real_is_file(legacy) and not any(p.name == path.name for p in path.parent.iterdir()):
                            return legacy
                    return path
                with patch.object(Path, "is_file", lambda path: real_is_file(actual(path))), \
                     patch.object(Path, "open", lambda path, *args, **kwargs: real_open(actual(path), *args, **kwargs)):
                    producer.generate_template_cards(WORKSPACE)
                self.assertEqual(render.call_count, 2)
                for folder in (root / "Templates/Output", root / "Templates/Installers"):
                    self.assertEqual({p.name for p in folder.iterdir()}, {new + ".jpg"})
                    card = json.loads((folder / (new + ".jpg")).read_text())
                    self.assertEqual(card["metadata"]["template_id"], new)
                    self.assertEqual(card["members"], [new + ".svg"])
                dirty = root / "Intermediates/Dirty/Templates"
                self.assertEqual({p.name for p in dirty.iterdir()}, {new + ".sha256"})
                producer.validate_canonical_svg_templates(WORKSPACE)
                producer.generate_template_cards(WORKSPACE)
                self.assertEqual(render.call_count, 2)
                # A mis-cased installer alone is repaired without rerendering.
                installer = root / "Templates/Installers" / (new + ".jpg")
                interim = installer.with_name("rename.jpg")
                installer.rename(interim)
                interim.rename(installer.with_name(old + ".jpg"))
                producer.generate_template_cards(WORKSPACE)
                self.assertEqual(render.call_count, 2)
                producer.validate_canonical_svg_templates(WORKSPACE)

    def test_content_pack_build_without_minecraft_export(self):
        from assets import build_content_packs as content
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            builds = root / 'Builds'
            template = builds / 'Templates/SVG/Content/PACK-CONTENT-Template.svg'
            template.parent.mkdir(parents=True)
            template.write_text('<svg/>')
            native = root / 'CinterForge'
            assets = native / 'Assets'
            art = assets / 'ContentPacks/Moves & Actions'
            art.mkdir(parents=True)
            (assets / 'ContentPacks.csv').write_text('Pack Name\nMoves & Actions\n')
            (art / 'thumbnail.png').write_bytes(b'authored artwork')
            def fake_render(template, thumb, output, name, count, previous_uci):
                output.write_bytes(b'test Card')
                return 'test-uci'
            with patch('runtime.CinterForgePaths.application_root', return_value=native), patch.dict('os.environ', {}), patch.object(content, 'render_card', side_effect=fake_render) as render:
                rows = content.build(builds)
                self.assertEqual(render.call_count, 1)
                self.assertFalse(rows[0]['minecraft_available'])
                folder = assets / 'MCAddons/Moves & Actions'
                self.assertTrue((folder / 'ContentPack.jpg').is_file())
                self.assertTrue((folder / 'index.html').is_file())
                self.assertFalse((folder / 'Moves & Actions.mcaddon').exists())
                content.build(builds)
                self.assertEqual(render.call_count, 1)
                (folder / 'Moves & Actions.mcaddon').write_bytes(b'assembled output')
                rows = content.build(builds)
                self.assertTrue(rows[0]['minecraft_available'])
                self.assertEqual(render.call_count, 1)
                self.assertIn('"mcaddon": "Moves & Actions.mcaddon"', (folder / 'index.html').read_text())

    def test_content_pack_build_requires_native_assets_not_builds(self):
        from assets import build_content_packs as content
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            builds = root / 'Builds'
            (builds / 'Assets').mkdir(parents=True)
            native = root / 'CinterForge'
            with patch('runtime.CinterForgePaths.application_root', return_value=native), patch.dict('os.environ', {}):
                with self.assertRaisesRegex(FileNotFoundError, 'native Assets') as caught:
                    content.build(builds)
            self.assertIn(str(native / 'Assets'), str(caught.exception))
            self.assertFalse(native.exists())

    def test_content_pack_names_reject_unsafe_paths(self):
        from assets import build_content_packs as content
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'packs.csv'
            path.write_text('Pack Name\n../Escape\n')
            with self.assertRaisesRegex(ValueError, 'Invalid published pack name'):
                content.pack_counts(path)


    def test_svg_runtime_payload_resolves_authored_family_and_rag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rag = root / "Templates/RAG/cinter"
            rag.mkdir(parents=True)
            for name in ("manifest.json", "records.jsonl", "sources.json", "faq.json"):
                (rag / name).write_text("{}")
            with patch.object(producer, "builds_root", return_value=root):
                gold = producer._svg_template_runtime_members(WORKSPACE, "AICTRL-Full-Gold")
                self.assertIn("AICTRL-Full.js", gold)
                self.assertIn('RegisterCinterForgePlugin("AICTRL-Full-Gold"',
                              gold["AICTRL-Full.js"].read_text())
                food = producer._svg_template_runtime_members(WORKSPACE, "EXPERIENCE-TCG-Food")
                self.assertIn("EXPERIENCE-TCG.js", food)
                self.assertIn('RegisterCinterForgePlugin("EXPERIENCE-TCG"',
                              food["EXPERIENCE-TCG.js"].read_text())
                cinter = producer._svg_template_runtime_members(WORKSPACE, "CONV-CINTER")
                self.assertIn("CONV-CINTER.js", cinter)
                self.assertEqual(cinter["RAG/faq.json"], rag / "faq.json")
                (rag / "records.jsonl").unlink()
                with self.assertRaisesRegex(RuntimeError, "Incomplete RAG"):
                    producer._svg_template_runtime_members(WORKSPACE, "CONV-CINTER")
                self.assertEqual(producer._svg_template_runtime_members(WORKSPACE, "No-Plugin"), {})

    def test_current_identifire_registry_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "Registry/Output"
            output.mkdir(parents=True)
            with patch.object(producer, "builds_root", return_value=root):
                for template, publisher, script in (("UCREG-MAGIC", "WIZCST", "UCREG-SCRY"),
                        ("UCREG-POKEMON", "POKEMN", "UCREG-PTCG"), ("UCREG-YUGIOH", "KONAMI", "UCREG-YGDB")):
                    archive = output / (publisher + ".zip")
                    without_registry = producer._svg_template_runtime_members(WORKSPACE, template)
                    self.assertIn(script + ".js", without_registry)
                    with zipfile.ZipFile(archive, "w") as z:
                        z.writestr(publisher + "/Cards.csv", "uci,name\nfixture,Card\n")
                    members = producer._svg_template_runtime_members(WORKSPACE, template)
                    self.assertEqual(members, without_registry)
                    self.assertFalse(any(n.startswith("Assets/Registry/") for n in members))
                    self.assertIn(script + ".js", members)
                    self.assertIn(f'RegisterCinterForgePlugin("{template}"', members[script + ".js"].read_text())

    def test_real_pack_and_mod_identity(self):
        face = producer._pack_template_svg_from_spec(
            WORKSPACE, {"pack_path": f"Retired/PSD/{LOBBY}.psd"}
        )
        self.assertEqual(face.suffix, ".svg")
        self.assertEqual(face.stem, LOBBY)
        mod = producer._mod_template_svgs_for_item(
            WORKSPACE, {"template_id": MOD}, {}
        )
        self.assertEqual(len(mod), 1)
        self.assertEqual(mod[0].stem, MOD)
        self.assertEqual(producer._pack_content_template_svg_from_spec(
            WORKSPACE, {"content_template_path": f"{MOD}.svg"}), mod[0])
        with self.assertRaises(SystemExit):
            producer._pack_template_svg_from_spec(WORKSPACE, {"template_path": face})

    def test_diagnostic_reports_use_native_logs_not_builds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            builds = root / "Builds"
            native = root / "Native"
            # Path-only fixture: no Card payloads are read by this test.
            from types import ModuleType
            uci = ModuleType("cf.io.CinterUCI")
            uci._read_embedded_payload_blocks_from_card = lambda *_: self.fail("Unexpected Card read")
            uci._v3_asset_manifest_from_blocks = lambda *_: self.fail("Unexpected Card manifest read")
            with (patch.dict("os.environ", {"CINTERFORGE_ROOT": str(native)}),
                  patch.object(producer, "builds_root", return_value=builds),
                  patch.dict(sys.modules, {"cf.io.CinterUCI": uci})):
                report = producer.write_build_asset_report(
                    root, {"templates": ["Example"]}, include_requirements=False)
                payload_report = producer.write_universal_payload_report(root, {})
                manifests = producer.build_manifests_root(root)
            logs = native / "Logs/CinterForgePlugins/Manifest"
            self.assertEqual(report, logs / "build_asset_report.md")
            self.assertEqual(payload_report, logs / "asset_payload_report.json")
            self.assertEqual(json.loads((logs / "build_asset_manifest.json").read_text())["outputs"],
                             {"templates": ["Example"]})
            self.assertEqual(json.loads(payload_report.read_text())["cards_total"], 0)
            self.assertEqual(manifests, builds / "Packs/Manifest")
            self.assertFalse((builds / "Manifest").exists())

    def test_resolution_rejects_missing_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = root / "Templates" / "SVG"
            for folder in ("A", "B", "__MACOSX"):
                (library / folder).mkdir(parents=True)
            (library / "A" / "Card.svg").write_text("<svg/>")
            (library / "__MACOSX" / "Card.svg").write_text("<svg/>")
            with patch.object(producer, "builds_root", return_value=root):
                self.assertEqual(producer._canonical_product_svg(root, "Card"),
                                 library / "A" / "Card.svg")
                with self.assertRaises(SystemExit):
                    producer._canonical_product_svg(root, "Missing")
                (library / "B" / "card.svg").write_text("<svg/>")
                with self.assertRaises(SystemExit):
                    producer._canonical_product_svg(root, "Card")

    def test_lobby_archive_and_raster(self):
        svg = producer._canonical_product_svg(WORKSPACE, LOBBY)
        from cf.ifserver.data.project_paths import story_root
        game = story_root() / "STORY-Lets-All-Go-to-the-Lobby/Game"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "Lobby.zip"
            metadata = {"Title": "Let's All Go to the Lobby"}
            payload = [("STORY-Lets-All-Go-to-the-Lobby", game)]
            self.assertTrue(producer._write_pack_zip_if_changed(
                archive, metadata, [], play_payloads=payload, template_svg=svg))
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            original_zip = zipfile.ZipFile
            def read_only_zip(path, mode="r", *args, **kwargs):
                self.assertEqual(mode, "r", "Clean Pack must not open a ZIP writer")
                return original_zip(path, mode, *args, **kwargs)
            with patch.object(producer.zipfile, "ZipFile", side_effect=read_only_zip):
                self.assertFalse(producer._write_pack_zip_if_changed(
                    archive, metadata, [], play_payloads=payload, template_svg=svg))
            self.assertEqual(digest, hashlib.sha256(archive.read_bytes()).hexdigest())
            producer._validate_pack_payload_archive(archive, svg, [])
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(z.read(f"SVG/{svg.name}"), svg.read_bytes())
                self.assertEqual(z.read(f"Play/{payload[0][0]}/index.html"),
                                 (game / "index.html").read_bytes())
            producer._apply_download_size_aliases(metadata, None, size_bytes=archive.stat().st_size)
            self.assertEqual(metadata["download_size_bytes"], archive.stat().st_size)
            jpeg = root / "Lobby.jpg"
            producer._render_product_svg(svg, jpeg, metadata)
            with Image.open(jpeg) as image:
                self.assertEqual(image.format, "JPEG")
                self.assertEqual(image.size, (750, 1189))
            with self.assertRaises(SystemExit):
                producer._write_pack_zip_if_changed(archive, metadata, [],
                    play_payloads=[("missing", root / "missing")], template_svg=svg)
            self.assertEqual(digest, hashlib.sha256(archive.read_bytes()).hexdigest())
            self.assertFalse(archive.with_suffix(".zip.tmp").exists())

    def test_content_discovery_without_retired_catalogs(self):
        from pipeline.stage.models.pack_discovery import discover_pack_folders
        from assets import select_dirty_asset_targets as dirty

        with patch.object(producer, "_find_pack_spreadsheet", side_effect=AssertionError("retired Pack catalog")), \
             patch.object(producer, "_find_dlc_spreadsheet", side_effect=AssertionError("retired DLC catalog")):
            specs = producer._discovered_pack_specs(WORKSPACE)
            by_id = {spec["content_id"]: spec for spec in specs}
            self.assertEqual(len(specs), 28)
            self.assertEqual(len(by_id), len(specs))
            self.assertEqual(by_id["PACK-STORY-Welcome-To-The-Lobby"]["cards"],
                             ["STORY-Lets-All-Go-to-the-Lobby"])
            self.assertEqual(by_id["PACK-BREWERY-Magic-The-Gathering-Assistant"]["cards"], ["CONV-MAGIC"])
            self.assertEqual(by_id["PACK-IDENTIFIRE-Magic-The-Gathering"]["cards"], ["UCREG-MAGIC"])
            self.assertEqual(by_id["PACK-IDENTIFIRE-Identifire"]["cards"],
                             ["UCREG-MAGIC", "UCREG-POKEMON", "UCREG-YUGIOH"])
            for spec in specs:
                if spec["kind"] in {"BREWERY", "IDENTIFIRE"}:
                    self.assertTrue(spec["cards"])
                    self.assertFalse(spec["unavailable_reason"])
            self.assertTrue(by_id["PACK-STORY-Candlewood-Manor"]["unavailable_reason"])
            self.assertEqual(by_id["PACK-COLLECTION-Lagomorph-1"]["legacy_steam_app_id"],
                             by_id["PACK-STORY-Lagomorph-2"]["legacy_steam_app_id"])
            self.assertEqual(by_id["PACK-STORY-CraftMaster-University"]["legacy_steam_app_id"], "")
            self.assertEqual(len(dirty.pack_rows(WORKSPACE)),
                             sum(not spec["unavailable_reason"] for spec in specs))
            assignments, catalog = producer._discovered_model_mods(WORKSPACE)
            self.assertEqual(len(assignments), 6)
            self.assertEqual(len(dirty.mod_targets(WORKSPACE)), 6)
            self.assertEqual(catalog.name, "HuggingFace.csv")
            self.assertTrue(all(item["content_id"].startswith("MOD-") for item, _ in assignments))
            self.assertEqual(len(producer._template_requirement_report(WORKSPACE)["exact"]), len(specs))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packs = root / "Assistant/Packs"
            for name in ("FORGE-One-4921999", "FORGE-Two-4921999", "FORGE-Three"):
                (packs / name).mkdir(parents=True)
            self.assertEqual({pack.content_id for pack in discover_pack_folders(root)},
                             {"PACK-FORGE-One", "PACK-FORGE-Two", "PACK-FORGE-Three"})
            (packs / "FORGE-One").mkdir()
            with self.assertRaisesRegex(ValueError, "Duplicate Pack content ID"):
                discover_pack_folders(root)

    def test_discovered_story_pack_build_renders_and_packages(self):
        # Native EXIF I/O requires the accepted Server RuntimeEnv. Here the
        # discovery, ZIP, SVG raster and generated catalog are real; the native
        # UCI/EXIF boundary is explicitly a fixture, not native acceptance.
        import shutil
        from contextlib import ExitStack

        class FixtureUCI:
            def __init__(self, value):
                self.value = value

            def initialize_from_generated_card(self, *args):
                self.value = "fixture-" + str(args[-2])

            def getCardUCIString(self):
                return self.value

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            builds = root / "Builds"
            source = producer._canonical_product_svg(WORKSPACE, LOBBY)
            face = builds / "Templates/SVG/IDE/Packs/STORY-Welcome-To-The-Lobby/Pack Card" / source.name
            face.parent.mkdir(parents=True)
            shutil.copyfile(source, face)
            template = builds / "Templates/Output" / (LOBBY + ".jpg")
            template.parent.mkdir(parents=True)
            Image.new("RGB", (10, 10), "white").save(template)
            game = root / "CinterForge/Projects/STORY-Lets-All-Go-to-the-Lobby/Game"
            env = patch.dict("os.environ", {"CINTERFORGE_ROOT": str(root / "CinterForge"),
                                             "CINTERFORGE_PROJECTS_ROOT": ""})
            env.start()
            self.addCleanup(env.stop)
            game.mkdir(parents=True)
            (game / "index.html").write_text("<html>Story fixture</html>")

            def fixture_payload(**kwargs):
                path = producer._pack_payload_card_path(kwargs["repo_root"], kwargs["spec"], kwargs["safe_name"])
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(kwargs["source_card_image"], path)
                return path

            boundaries = {
                "builds_root": lambda repo: builds,
                "_load_cinter_build_helpers": lambda: None,
                "UCI": FixtureUCI,
                "cinterforge_safe_uci_identifier": lambda text, length: text[:length],
                "_safe_mtime": lambda path: Path(path).stat().st_mtime if Path(path).exists() else 0,
                "_embed_product_svg": lambda *args: None,
                "_read_card_json": lambda *args: {"uci": "fixture-1"},
                "_write_pack_payload_card": fixture_payload,
            }
            snapshots = [root / 'CinterForgeWebApp' / rel for rel in (
                'data/cinterforge_packs.json',
                'static/Code/Workspaces/Collection/cinterforge_packs.json')]
            for snapshot in snapshots:
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                snapshot.write_bytes(b'{"packs": [], "source": "authored snapshot"}')
            snapshot_bytes = [p.read_bytes() for p in snapshots]
            snapshot_times = [p.stat().st_mtime_ns for p in snapshots]
            with ExitStack() as stack:
                for name, replacement in boundaries.items():
                    stack.enter_context(patch.object(producer, name, replacement))
                output = producer.generate_packs(root)
                products = output["zips"] + output["cards"] + output["payload_cards"]
                hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in products]
                with patch.object(producer, "_render_product_svg", side_effect=AssertionError("Clean Pack rerendered")), \
                     patch.object(producer, "_write_pack_payload_card", side_effect=AssertionError("Clean Pack re-embedded")):
                    producer.generate_packs(root)
                self.assertEqual(hashes, [hashlib.sha256(path.read_bytes()).hexdigest() for path in products])
                # Actual content change with the same length and unchanged mtime.
                import os
                index = game / "index.html"
                before = index.stat()
                index.write_text("<html>STORY fixture</html>")
                os.utime(index, ns=(before.st_atime_ns, before.st_mtime_ns))
                producer.generate_packs(root)
                self.assertNotEqual(hashes[0], hashlib.sha256(products[0].read_bytes()).hexdigest())
                with zipfile.ZipFile(products[0]) as archive:
                    self.assertEqual(archive.read("Play/STORY-Lets-All-Go-to-the-Lobby/index.html"), index.read_bytes())
            self.assertEqual(snapshot_bytes, [p.read_bytes() for p in snapshots])
            self.assertEqual(snapshot_times, [p.stat().st_mtime_ns for p in snapshots])
            manifest = json.loads(Path(output["manifest"]).read_text())
            self.assertEqual(manifest["count"], 1)
            self.assertEqual(manifest["packs"][0]["content_id"], LOBBY)
            self.assertEqual(manifest["packs"][0]["steam_app_id"], "")
            with zipfile.ZipFile(output["zips"][0]) as archive:
                self.assertEqual(archive.read("Play/STORY-Lets-All-Go-to-the-Lobby/index.html"),
                                 (game / "index.html").read_bytes())
                self.assertEqual(archive.read(f"SVG/{source.name}"), source.read_bytes())

    def test_full_build_verification_is_independent_of_artwork_handoff(self):
        from pipeline.test.assets.verify_update_assets import verify_template_selection

        with tempfile.TemporaryDirectory() as tmp:
            builds = Path(tmp)
            source = builds / "Templates/SVG/Identifire/CONV-MAGIC.svg"
            source.parent.mkdir(parents=True)
            source.write_text("<svg/>")
            (source.parent / "._retired.svg").write_text("macOS debris")
            output = builds / "Templates/Output/CONV-MAGIC.jpg"
            output.parent.mkdir(parents=True)
            Image.new("RGB", (8, 8), "blue").save(output)
            report = [{"template": source.stem, "source": str(source),
                       "output": str(output), "status": "unchanged"}]
            dirty = builds / "Intermediates/Dirty/Assets/dirty_targets.json"
            dirty.parent.mkdir(parents=True)
            dirty.write_text(json.dumps({"dirty_templates": ["CONV-SCRY"]}))
            before = dirty.read_bytes()
            self.assertEqual(verify_template_selection(builds, report, full_build=True), [])
            self.assertIn("CONV-SCRY", verify_template_selection(builds, report, full_build=False)[0])
            self.assertIn("CONV-MAGIC", verify_template_selection(builds, [], full_build=True)[0])
            self.assertTrue(verify_template_selection(builds, report + report, full_build=True))
            wrong = [dict(report[0], output=str(output.with_name("wrong.jpg")))]
            self.assertTrue(verify_template_selection(builds, wrong, full_build=True))
            self.assertEqual(before, dirty.read_bytes())
            tasks = production.plan("test", builds)
            self.assertIn("--full-build", next(task for task in tasks if task["name"] == "asset-validation")["command"])

    def test_dirty_rag_cannot_select_retired_template(self):
        from assets import select_dirty_asset_targets as dirty

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            current = root / "current.json"
            applied = root / "applied.json"
            output = root / "selection.json"
            current.write_text(json.dumps({"components": {
                "templates": {"CONV-MAGIC": "same"},
                "assistant_rags": {"CONV-MAGIC": "new", "CONV-SCRY": "new"},
            }}))
            applied.write_text(json.dumps({"components": {
                "templates": {"CONV-MAGIC": "same", "CONV-SCRY": "old"},
                "assistant_rags": {"CONV-MAGIC": "old", "CONV-SCRY": "old"},
            }}))
            args = ["select_dirty_asset_targets.py", "--repo-root", str(root),
                    "--current", str(current), "--applied", str(applied), "--output", str(output)]
            with patch.object(sys, "argv", args), patch.object(dirty, "pack_rows", return_value=[]), \
                 patch.object(dirty, "mod_targets", return_value=[]):
                self.assertEqual(dirty.main(), 0)
            result = json.loads(output.read_text())
            self.assertEqual(result["dirty_templates"], ["CONV-MAGIC"])
            self.assertEqual(result["retired_templates"], ["CONV-SCRY"])
            self.assertEqual(result["retired_rag_templates"], ["CONV-SCRY"])

    def test_content_stage_and_verification_without_steam(self):
        from pipeline.stage import stage_steam_packs
        from pipeline.test.assets.verify_update_assets import verify_staged_products

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            builds = root / "Builds"
            entries = []
            for identity in ("PACK-FORGE-One", "PACK-FORGE-Two"):
                source = builds / "Packs" / "Built" / identity / "Cards" / (identity + ".jpg")
                source.parent.mkdir(parents=True)
                Image.new("RGB", (8, 8), "blue").save(source, "JPEG")
                entries.append({"content_id": identity, "pack_name": identity,
                                "legacy_steam_app_id": "4921999",
                                "payload_cards": [source.relative_to(root).as_posix()]})
            unavailable = [{"content_id": "PACK-STORY-NotReady", "reason": "authoring"}]
            canonical = {"count": 2, "discovered_count": 3, "packs": entries,
                         "unavailable_packs": unavailable}
            paths = [builds / "Intermediates/Packs/manifest.json",
                     root / "CinterForgeWebApp/static/Code/Workspaces/Collection/cinterforge_packs.json",
                     root / "CinterForgeWebApp/data/cinterforge_packs.json"]
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(canonical))
            for snapshot in paths[1:]:
                snapshot.write_text('{"packs": [], "source": "authored snapshot"}')
            distribution = builds / "Packs/Manifest/pack_dlc_manifest.json"
            distribution.parent.mkdir(parents=True)
            distribution.write_text(json.dumps({"schema": "cinterforge.pack_dlc_manifest.v1",
                                                "packs": entries, "unavailable_packs": unavailable}))
            with patch.object(sys, "argv", ["stage_steam_packs.py", "prepare", "--builds-root", str(builds)]), \
                 patch.object(stage_steam_packs, "application_install", side_effect=AssertionError("Install root lookup")):
                stage_steam_packs.main()
            self.assertTrue(verify_staged_products(builds, root)["ok"])
            staged = builds / "Packs/Staged/PACK-FORGE-One.jpg"
            with staged.open("ab") as stream:
                stream.write(b"unexpected bytes")
            self.assertFalse(verify_staged_products(builds, root)["ok"])

    def test_card_runtime_receipt_and_native_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            builds = Path(tmp)
            for system, machine, target, arch, entry in (
                    ('Darwin', 'arm64', 'mac', 'arm64', 'python/bin/cinter-python'),
                    ('Linux', 'x86_64', 'linux', 'x64', 'python/bin/cinter-python'),
                    ('Windows', 'AMD64', 'win', 'x64', 'python/python.exe')):
                stage = builds / 'Applications/CinterForgeServer/Staged/0.1.0/Environments' / target / arch
                stage.mkdir(parents=True)
                archive = stage / 'RuntimeEnv.zip'
                manifest = {'schema': 'cinterforge.python-environment.candidate.v1',
                            'version': '0.1.0', 'profile': 'RuntimeEnv',
                            'inputs': {'platform': target, 'arch': arch},
                            'files': {entry: {}}, 'entrypoint': entry if target != 'win' else None}
                with zipfile.ZipFile(archive, 'w') as bundle:
                    bundle.writestr('manifest.json', json.dumps(manifest))
                    bundle.writestr(entry, 'test fixture, not a Python executable')
                receipt = {'schema': 'cinterforge.python-environment.test.v1',
                           'version': '0.1.0', 'profile': 'RuntimeEnv',
                           'platform': target, 'arch': arch, 'result': 'pass',
                           'bytes': archive.stat().st_size,
                           'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                           'passed_probes': ['bundled Cairo SVG']}
                path = stage / 'RuntimeEnv.test.json'
                path.write_text(json.dumps(receipt))
                with patch.object(production.platform, 'system', return_value=system), \
                     patch.object(production.platform, 'machine', return_value=machine):
                    self.assertEqual(production.card_runtime(builds), (archive, entry))
                    receipt['archive_sha256'] = 'wrong'
                    path.write_text(json.dumps(receipt))
                    with self.assertRaisesRegex(RuntimeError, 'receipt does not match'):
                        production.card_runtime(builds)

    def test_card_runtime_child_failure_cleans_scratch(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            builds = Path(tmp)
            archive = builds / 'RuntimeEnv.zip'
            entry = 'python/bin/cinter-python'
            with patch.object(production, 'card_runtime', return_value=(archive, entry)), \
                 patch.object(production, '_extract_runtime') as extract, \
                 patch.object(production.subprocess, 'run', return_value=subprocess.CompletedProcess([], 17)) as run:
                self.assertEqual(production.run_card_assets(builds, ['--templates-only']), 17)
                scratch = extract.call_args.args[1]
                self.assertEqual(run.call_args.args[0][0], str(scratch / entry))
                self.assertIn('--templates-only', run.call_args.args[0])
                self.assertFalse(scratch.exists())
