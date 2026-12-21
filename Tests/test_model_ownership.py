"""Verify model ownership and the loaded Cinter Card's actual input contract."""
import json
import struct
import zipfile
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = PLUGIN_ROOT.parent
sys.path.insert(0, str(PLUGIN_ROOT))
sys.path.insert(0, str(PLUGIN_ROOT / "pipeline" / "build"))

from pipeline.build.models import model_pipeline
from pipeline.build.models import lifecycle as model_lifecycle
from pipeline import production


class CinterModelCatalogTest(unittest.TestCase):
    def test_actual_catalog_preserved(self):
        self.assertEqual(model_pipeline.CATALOG, PLUGIN_ROOT / "pipeline/build/models/input/HuggingFace.csv")
        entries = model_pipeline.entries()
        self.assertEqual(len(entries), 7)
        self.assertEqual([row["ID"] for row in entries if row["BuiltIn Owner"] == "Cinter"],
                         ["pleias-rag-1b-q4_k_m"])
        self.assertEqual({row["ID"] for row in entries if row["ID"] not in {
            "pleias-rag-1b-q4_k_m", "pleias-rag-1b-q8_0"}}, {
                "pleias-rag-1b-f16", "mitsua-diffusion-one", "depth-anything-v2-small",
                "realesrgan-x4plus", "rembg",
            })

    def test_catalog_readers_share_owner_input(self):
        from pipeline.build.models import model_catalog as build_catalog
        from pipeline.setup.models import model_catalog as setup_catalog
        self.assertEqual(build_catalog.CATALOG, model_pipeline.CATALOG)
        self.assertEqual(setup_catalog.CATALOG, model_pipeline.CATALOG)
        self.assertEqual(build_catalog.read_catalog(), model_pipeline.entries())
        self.assertEqual(setup_catalog.read_catalog(), model_pipeline.entries())

    def test_cinter_model_stages_separately_and_reuses_verified_bytes(self):
        row = next(row for row in model_pipeline.entries() if row["BuiltIn Owner"] == "Cinter")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "Packs/Built/Catalog/pleias-rag-1b/q4_k_m"
            folder.mkdir(parents=True)
            model = folder / row["File Name"]
            model.write_bytes(b"GGUF fixture")
            manifest = folder / "cinterforge-model.json"
            manifest.write_text(json.dumps({"precision": "q4_k_m", "filename": model.name,
                                            "size": model.stat().st_size}))
            native = root / "Native"
            target = model_pipeline.stage_cinter_model(root, native)
            self.assertEqual(target, native / "Models/BuiltIn" / row["ID"] / model.name)
            self.assertEqual(target.read_bytes(), model.read_bytes())
            before = target.stat().st_mtime_ns
            model_pipeline.stage_cinter_model(root, native)
            self.assertEqual(target.stat().st_mtime_ns, before)
            target.write_bytes(b"bad")
            model_pipeline.stage_cinter_model(root, native)
            self.assertEqual(target.read_bytes(), model.read_bytes())
            model.write_bytes(b"wrong size")
            with self.assertRaisesRegex(RuntimeError, "incomplete model member"):
                model_pipeline.stage_cinter_model(root, native)

    def test_full_developer_installation_uses_prepared_inventory(self):
        from pipeline import development_install
        import sqlite3
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            builds, native = root / 'Builds', root / 'Native'
            native.mkdir()
            for row in model_pipeline.entries():
                folder = model_pipeline.catalog_model_folder(builds, row)
                folder.mkdir(parents=True, exist_ok=True)
                name = row['File Name'] if row['Precision'] or row['Download Mode'] == 'file' else 'model.safetensors'
                source = folder / name
                source.write_bytes(b'fixture weights')
                if row['Precision']:
                    receipt = {'filename': name, 'precision': row['Precision'], 'size': source.stat().st_size}
                else:
                    receipt = {'sizes': {name: source.stat().st_size}}
                (folder / 'cinterforge-model.json').write_text(json.dumps(receipt))
            providers = development_install.converter_sources(PLUGIN_ROOT)
            self.assertEqual(len(providers), 9)
            for relative in providers.values():
                target = builds / 'Databases' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with sqlite3.connect(target) as db:
                    db.execute('create table test (value text)')
            tokenizer = native / 'Models/BuiltIn/pleias-rag-1b-q4_k_m/tokenizer.json'
            tokenizer.parent.mkdir(parents=True)
            tokenizer.write_text('{}')
            tokenizer.with_name('tokenizer-receipt.json').write_text('{}')
            with patch.object(model_pipeline, 'install_pleias_tokenizer', return_value=tokenizer):
                first = development_install.install_prepared(PLUGIN_ROOT, builds, native)
                self.assertEqual(len(first['models']), 7)
                self.assertEqual(len(first['databases']), 9)
                self.assertFalse(first['inference_verified'])
                self.assertGreater(first['changed_files'], 0)
                self.assertEqual(development_install.install_prepared(PLUGIN_ROOT, builds, native)['changed_files'], 0)
                self.assertTrue((native / 'Models/Downloaded/mitsua-diffusion-one/cinterforge-model.json').is_file())
                self.assertTrue((native / 'Models/Downloaded/pleias-rag-1b-f16/tokenizer.json').is_file())
                relative = next(iter(providers.values()))
                (native / 'DataSources' / relative).unlink()
                self.assertEqual(development_install.install_prepared(PLUGIN_ROOT, builds, native)['changed_files'], 1)
                (builds / 'Databases' / relative).unlink()
                with self.assertRaisesRegex(RuntimeError, 'Missing prepared'):
                    development_install.install_prepared(PLUGIN_ROOT, builds, native)

    def test_legacy_distribution_cannot_restore_old_templates(self):
        from pipeline.publish import _catalog_reports
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "Legacy Template payload distribution"):
                _catalog_reports(Path(tmp), {"catalog": {}}, [])

    def test_full_template_build_reconciles_retired_generated_cards(self):
        from assets import generate_build_assets as producer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            svg = root / "Templates/SVG/Assistants/CONV-CINTER.svg"
            svg.parent.mkdir(parents=True)
            svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">'
                           '<rect width="32" height="32" fill="blue"/></svg>')
            rag = root / "Templates/RAG/cinter"
            rag.mkdir(parents=True)
            (rag / "manifest.json").write_text('{"rag_pack_id":"rag.cinter"}')
            (rag / "records.jsonl").write_text('{"text":"fixture"}\n')
            (rag / "sources.json").write_text('[]')
            for name in ("Output", "Installers"):
                folder = root / "Templates" / name
                folder.mkdir(parents=True)
                (folder / "LAGOMORPH-Retired.jpg").write_bytes(b"obsolete")
            item = next(row for row in model_pipeline.entries() if row["BuiltIn Owner"] == "Cinter")
            model_root = root / "Packs/Built/Catalog/pleias-rag-1b/q4_k_m"
            model_root.mkdir(parents=True)
            model = model_root / item["File Name"]
            model.write_bytes(b"GGUF fixture")
            (model_root / "cinterforge-model.json").write_text(json.dumps({
                "filename": model.name, "precision": "q4_k_m", "size": model.stat().st_size}))
            with patch.object(producer, "builds_root", return_value=root):
                generated = producer.generate_template_cards(WORKSPACE)
                self.assertEqual(len(generated), 1)
                self.assertLess(generated[0].stat().st_size, 1024 * 1024)
                from cf.io.CinterUCI import get_embedded_asset_from_card
                self.assertTrue(get_embedded_asset_from_card(str(generated[0]), "CONV-CINTER.js"))
                self.assertTrue(get_embedded_asset_from_card(str(generated[0]), "RAG/manifest.json"))
                for name in ("Output", "Installers"):
                    self.assertEqual({p.name for p in (root / "Templates" / name).glob("*.jpg")},
                                     {"CONV-CINTER.jpg"})
                producer.validate_canonical_svg_templates(WORKSPACE)
                before = generated[0].stat().st_mtime_ns
                producer.generate_template_cards(WORKSPACE)
                self.assertEqual(generated[0].stat().st_mtime_ns, before)

    def test_asset_verifier_distinguishes_geometry_from_weights(self):
        from pipeline.test.assets.verify_update_assets import verify

        # Small native v3 payload fixtures exercise the real offset, manifest,
        # block-size and SHA-256 reader without downloading inference weights.
        def write_card(path, assets, metadata=None):
            from PIL import Image
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), "white").save(path)
            jpeg = path.read_bytes()
            records = [dict(record, block=index + 2)
                       for index, (record, _) in enumerate(assets)]
            manifest = json.dumps({"format": "cinterforge.payload.assets",
                                   "assets": records}).encode()
            if metadata is None:
                metadata = {"uci": "fixture-uci", "template_id": path.stem,
                            "templatePlugin": {"kind": "template"},
                            "pluginType": "template", "cardType": "CONV",
                            "workspaceRoles": ["Cinter"]}
            blocks = [json.dumps(metadata).encode(), manifest] + [data for _, data in assets]
            table_size = (len(blocks) + 1) * 8
            offsets = [28 + table_size]
            for data in blocks:
                offsets.append(offsets[-1] + len(data))
            header = b"04200420" + struct.pack("<IIIII", 28, 3, 8, 8, table_size)
            marker = b"AI Control Data: "
            start = len(jpeg) + len(marker) + 16
            path.write_bytes(jpeg + marker + f"{start:016d}".encode()
                             + header + struct.pack("<" + "Q" * len(offsets), *offsets)
                             + b"".join(blocks))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = next(row for row in model_pipeline.entries() if row["BuiltIn Owner"] == "Cinter")
            folder = root / "Packs/Built/Catalog/pleias-rag-1b/q4_k_m"
            folder.mkdir(parents=True)
            model = folder / row["File Name"]
            weights = b"GGUF test fixture"
            model.write_bytes(weights)
            manifest = folder / "cinterforge-model.json"
            manifest.write_text(json.dumps({"filename": model.name, "precision": "q4_k_m",
                                            "size": len(weights)}))
            svg = root / "Templates/SVG/CONV-CINTER.svg"
            svg.parent.mkdir(parents=True)
            svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
            cinter = root / "Templates/Output/CONV-CINTER.jpg"
            template_assets = [({"path": svg.name, "type": "file"}, svg.read_bytes()),
                               ({"path": "cinterui.json", "type": "metadata"},
                                json.dumps({"source_files": [svg.name]}).encode()),
                               ({"path": "card/thumb_sm.jpg", "type": "card_thumbnail", "mime": "image/jpeg"}, b"\xff\xd8\xffthumbnail"),
                               ({"path": f"Models/{model.name}", "role": "model-weights"}, weights)]
            write_card(cinter, template_assets)
            reports = root / "Templates/Manifest"
            reports.mkdir()
            (reports / "template_generation_report.json").write_text(json.dumps({"templates": [
                {"template": svg.stem, "source": str(svg), "output": str(cinter), "status": "generated"}]}))
            (reports / "template_validation_report.json").write_text(json.dumps({"status": "valid"}))
            packs = root / "Intermediates/Packs"
            packs.mkdir(parents=True)
            (packs / "PACK-STORY-Test.json").write_text(json.dumps({"cards": []}))
            with zipfile.ZipFile(packs / "PACK-STORY-Test.zip", "w") as archive:
                archive.writestr("Play/STORY-Test/index.html", "<html/>")
            built = root / "Packs/Built/PACK-STORY-Test/Cards/PACK-STORY-Test.jpg"
            staged = root / "Packs/Staged/PACK-STORY-Test.jpg"
            geometry = [({"path": f"Play/STORY-Test/Story/world{suffix}", "type": "model", "role": "model"},
                         b"geometry fixture") for suffix in (".gltf", ".glb", ".usdz")]
            write_card(built, geometry)
            write_card(staged, geometry)
            result = verify(root, full_build=True)
            self.assertTrue(result["ok"], result["errors"])
            self.assertEqual(len(result["inspections"]["model_ownership"]["embedded_model_assets"]), 1)
            write_card(cinter, template_assets[:-1])
            result = verify(root, full_build=True)
            self.assertFalse(result["ok"])
            self.assertTrue(any("must contain its prepared Pleias Q4 model" in error for error in result["errors"]))
            write_card(cinter, template_assets + [
                ({"path": "payload.json", "type": "metadata"}, b"not JSON")])
            result = verify(root, full_build=True)
            self.assertFalse(result["ok"])
            self.assertTrue(any("invalid declared JSON asset" in error for error in result["errors"]))
            write_card(cinter, template_assets, metadata={})
            result = verify(root, full_build=True)
            self.assertFalse(result["ok"])
            self.assertTrue(any("missing or inconsistent template identity" in error for error in result["errors"]))
            write_card(cinter, template_assets)

            # A genuine unexpected weight file is still rejected, even if
            # it is located inside a Story's playable content.
            for record, expected in [
                ({"path": "Play/STORY-Test/model.onnx", "type": "file"}, "Unexpected embedded model"),
                ({"path": "Play/STORY-Test/world.gltf", "role": "weights"}, "Unexpected embedded model"),
                ({"path": "Play/STORY-Test/pleias-f16.gguf", "type": "file"}, "Disallowed embedded model"),
            ]:
                with self.subTest(record=record):
                    write_card(built, geometry + [(record, b"weight fixture")])
                    result = verify(root, full_build=True)
                    self.assertFalse(result["ok"])
                    self.assertTrue(any(expected in error for error in result["errors"]), result["errors"])
            write_card(built, geometry)
            self.assertTrue(verify(root, full_build=True)["ok"])

    def test_typed_reference_preserves_provider_and_exact_payload_identity(self):
        from pipeline.payloads import template_payload_reference, template_reference_member, converter_sources
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            builds = Path(tmp)
            item = next(row for row in model_pipeline.entries() if row["ID"] == "realesrgan-x4plus")
            folder = model_pipeline.catalog_model_folder(builds, item)
            folder.mkdir(parents=True)
            data = b"model test fixture"
            (folder / item["File Name"]).write_bytes(data)
            (folder / "cinterforge-model.json").write_text(json.dumps({
                "source": item["Original Download URL"], "sizes": {item["File Name"]: len(data)}}))
            model = template_payload_reference(PLUGIN_ROOT, builds, "INSTALL-Mod-amd-realesrgan-x4plus")
            self.assertEqual(model["source"], {"kind": "https", "url": item["Original Download URL"]})
            self.assertEqual(model["files"][0]["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(model["installer"], {"kind": "model", "id": item["ID"]})
            self.assertTrue(template_reference_member("unused", model).endswith(".reference.json"))
            relative = "Databases/" + converter_sources(PLUGIN_ROOT)["mixamo"]
            database = builds / relative
            database.parent.mkdir(parents=True)
            database.write_bytes(b"prepared database fixture")
            reference = template_payload_reference(PLUGIN_ROOT, builds, "INSTALL-DB-Mixamo")
            self.assertEqual(reference["files"][0]["path"], relative)
            self.assertEqual(reference["source"]["object"],
                             "Objects/" + hashlib.sha256(database.read_bytes()).hexdigest() + "/" + relative)
            self.assertIsNone(template_payload_reference(PLUGIN_ROOT, builds, "CONV-CINTER"))
            self.assertIsNone(template_payload_reference(PLUGIN_ROOT, builds, "EXPERIENCE-IF-Story"))

    def test_model_selection_owner_and_setup_commands(self):
        selector = model_pipeline.model_installer()
        self.assertEqual(Path(selector.__file__), PLUGIN_ROOT / "pipeline/setup/models/model_selection.py")
        self.assertTrue(callable(selector.inspect))
        self.assertTrue(callable(selector.install))
        tasks = production.plan("setup", WORKSPACE / "Builds")
        card = next(task for task in tasks if task["name"] == "card-model")
        self.assertTrue(card["exists"])
        self.assertEqual(card["command"][2:], ["prepare-catalog", "--builds", str(WORKSPACE / "Builds")])
        self.assertNotIn("prepare-builtins", [arg for task in tasks for arg in task["command"]])
        explicit = model_lifecycle.plan("setup", WORKSPACE / "Builds")
        self.assertTrue(all(Path(task["path"]).is_file() for task in explicit))
        self.assertEqual([task["argv"][2] for task in explicit], ["prepare-builtins", "prepare"])


    def test_explicit_forge_acquisition_is_native_and_atomic(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / 'Native'
            plan = dict(repo_id='Mitsua/mitsua-diffusion-one', sha='fixture', format='diffusers',
                        files=['weights.bin'], sizes={'weights.bin': 3}, bytes=3)
            def install(value, candidate):
                candidate.mkdir(parents=True)
                (candidate / 'weights.bin').write_bytes(b'123')
                (candidate / 'cinterforge-model.json').write_text(json.dumps(value))
            with patch.object(model_pipeline, 'model_installer', return_value=SimpleNamespace(
                    inspect=lambda *_: plan, install=install)):
                destination = model_pipeline.install_forge_model('mitsua-diffusion-one', root)
                self.assertEqual(destination, root / 'Models/Downloaded/mitsua-diffusion-one')
                self.assertEqual((destination / 'weights.bin').read_bytes(), b'123')
                self.assertEqual(model_pipeline.install_forge_model('mitsua-diffusion-one', root), destination)
                with self.assertRaises(ValueError):
                    model_pipeline.install_forge_model('unknown', root)
                (destination / 'weights.bin').write_bytes(b'bad size')
                with self.assertRaisesRegex(RuntimeError, 'differs'):
                    model_pipeline.install_forge_model('mitsua-diffusion-one', root)
                self.assertEqual((destination / 'weights.bin').read_bytes(), b'bad size')
            self.assertFalse((root / 'Builds').exists())

    def test_native_forge_streamed_byte_progress_and_failed_retry(self):
        import requests
        from pipeline.setup.models import model_selection as selector
        revision = next(row['Revision'] for row in model_pipeline.entries() if row['ID'] == 'mitsua-diffusion-one')
        files = {'model_index.json': b'{"fixture":true}', 'unet/weights.safetensors': b'123456789'}
        plan = dict(repo_id='Mitsua/mitsua-diffusion-one', sha=revision, format='diffusers',
                    files=list(files), sizes={name: len(data) for name, data in files.items()},
                    bytes=sum(map(len, files.values())))
        class Response:
            headers = {'Content-Type': 'application/octet-stream'}
            url = 'https://fixture.example/model'
            def __init__(self, data): self.data = data
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def raise_for_status(self): pass
            def iter_content(self, **kwargs):
                yield self.data[:3]
                yield self.data[3:]
        def response(url, **kwargs):
            assert url.startswith('https://huggingface.co/Mitsua/mitsua-diffusion-one/resolve/' + revision + '/')
            assert kwargs['stream']
            return Response(files[url.split('/resolve/' + revision + '/')[1]])
        progress = []
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / 'Native'
            destination = root / 'Models/Downloaded/mitsua-diffusion-one'
            with patch.object(model_pipeline, 'model_installer', return_value=selector), \
                    patch.object(selector, 'inspect', return_value=plan), \
                    patch.object(requests, 'get', side_effect=lambda *a, **k: Response(b'bad')):
                with self.assertRaisesRegex(RuntimeError, 'Incomplete model file'):
                    model_pipeline.install_forge_model('mitsua-diffusion-one', root, progress=lambda *x: progress.append(x))
                self.assertFalse(destination.exists())
                self.assertFalse(list((root / 'Intermediates').iterdir()))
            progress.clear()
            with patch.object(model_pipeline, 'model_installer', return_value=selector), \
                    patch.object(selector, 'inspect', return_value=plan), \
                    patch.object(requests, 'get', side_effect=response) as fetch:
                self.assertEqual(model_pipeline.install_forge_model('mitsua-diffusion-one', root, progress=lambda *x: progress.append(x)), destination)
                self.assertEqual(progress[0][:2], (0, plan['bytes']))
                self.assertEqual(progress[-1][:2], (plan['bytes'], plan['bytes']))
                self.assertEqual([step[0] for step in progress], sorted(step[0] for step in progress))
                for name, data in files.items(): self.assertEqual((destination / name).read_bytes(), data)
                self.assertEqual(fetch.call_count, 2)
                self.assertEqual(model_pipeline.install_forge_model('mitsua-diffusion-one', root, progress=lambda *x: progress.append(x)), destination)
                self.assertEqual(fetch.call_count, 2)
            self.assertFalse((root / 'Builds').exists())

    def test_public_forge_model_setup_dispatch(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('plugins_public_lifecycle', PLUGIN_ROOT / 'lifecycle.py')
        lifecycle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lifecycle)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / 'Native'
            with patch.object(model_pipeline, 'native_root', return_value=root), \
                    patch.object(model_pipeline, 'install_forge_model', return_value=root / 'Models/Downloaded/mitsua-diffusion-one') as acquire:
                self.assertEqual(lifecycle.main(['setup', 'models', '--model', 'mitsua-diffusion-one']), 0)
                acquire.assert_called_once_with('mitsua-diffusion-one', root)
                for args in (['build', 'models'], ['setup', 'plugins'], ['setup', 'models', 'beta'],
                             ['setup', 'models', '--builds', work], ['setup', 'models', '--dry-run']):
                    with self.assertRaises(SystemExit) as error:
                        lifecycle.main([*args, '--model', 'mitsua-diffusion-one'])
                    self.assertEqual(error.exception.code, 2)
                self.assertEqual(acquire.call_count, 1)

    def test_hf_assets_owned_by_plugins(self):
        source = PLUGIN_ROOT / 'pipeline/build/models'
        for item in ('input/HuggingFace.csv', 'model_catalog.py',
                     'download_cinterforge_models_v4.py', 'compute_dlc_state.py',
                     'model_pipeline.py', 'lifecycle.py'):
            self.assertTrue((source / item).is_file(), item)
        osroot = WORKSPACE / 'CinterForgeOS'
        for relative in ('build/models/model_catalog.py', 'build/models/input/HuggingFace.csv',
                         'build/creativeSuite/shared/model_pipeline.py'):
            self.assertFalse((osroot / relative).exists(), relative)
        for extension in ('sh', 'ps1'):
            name = f'legacy_native_model_functions.{extension}'
            self.assertTrue((PLUGIN_ROOT / 'pipeline/setup/models' / name).is_file())
            self.assertFalse((osroot / 'build/models' / name).exists())

    def test_explicit_models_plan_does_not_download(self):
        with patch.object(model_lifecycle.subprocess, 'run') as run:
            report = model_lifecycle.execute('setup', WORKSPACE / 'Builds', dry_run=True)
        run.assert_not_called()
        self.assertTrue(report['dry_run'])
        self.assertEqual(len(report['tasks']), 2)
        self.assertTrue(all(Path(task['path']).is_file() for task in report['tasks']))

    def test_cfos_has_consumption_gate_not_downloader(self):
        import importlib.util
        path = WORKSPACE / 'CinterForgeOS/build/models/lifecycle.py'
        if not path.is_file():
            self.skipTest('Optional retired CFOS checkout is not present')
        spec = importlib.util.spec_from_file_location('native_owner_model_test', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for phase in module.GRAPH:
            for task in module.plan(phase, WORKSPACE / 'Builds'):
                self.assertTrue(Path(task['path']).is_file())


if __name__ == '__main__':
    unittest.main()
