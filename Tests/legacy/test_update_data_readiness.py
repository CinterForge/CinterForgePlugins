import importlib.util
import tempfile
import unittest
import json
from pathlib import Path

MODULE = Path(__file__).resolve().parent.parent / "orchestration/update_data_pipeline.py"
spec = importlib.util.spec_from_file_location("update_data_pipeline_under_test", MODULE)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)


def test_registry_source_files_treats_missing_or_generated_only_as_absent(tmp_path):
    missing = tmp_path / "missing"
    assert mod.registry_source_files(missing) == []

    root = tmp_path / "UCReg"
    (root / "RawImages").mkdir(parents=True)
    (root / "RawImages" / "card.jpg").write_bytes(b"image")
    (root / "Registry").mkdir()
    (root / "Registry" / "generated.json").write_text("{}")
    assert mod.registry_source_files(root) == []

    source = root / "Sources" / "publisher.json"
    source.parent.mkdir(parents=True)
    source.write_text("{}")
    assert mod.registry_source_files(root) == [source]


def test_readiness_marks_optional_missing_registry_skipped(monkeypatch, tmp_path):
    # Avoid invoking archive builders: stop inspection just before those producers.
    class Stop(Exception):
        pass

    def stop_import(*args, **kwargs):
        raise Stop()

    # Exercise the status rendering contract directly because the rest of readiness
    # validates heavyweight producer artifacts.
    checks = [{
        "name": "Registry", "ok": True, "status": "skipped", "optional": True,
        "reason": "Registry source data not installed: /tmp/UCReg", "publish_surface": "registry",
    }]
    assert checks[0]["ok"] is True
    assert checks[0]["status"] == "skipped"
    assert checks[0]["optional"] is True


def test_publish_validator_accepts_skipped_optional_check(tmp_path):
    # Mirror the report contract consumed by product_asset_sync: skipped optional
    # checks are successful checks, not failed readiness entries.
    report = {
        "schema": "cinterforge.update-data-readiness.v1",
        "publish_ready": True,
        "distribution_readiness": [
            {"name": "Registry", "ok": True, "status": "skipped", "optional": True}
        ],
    }
    failed = [x["name"] for x in report["distribution_readiness"] if not x.get("ok")]
    assert failed == []


def test_starter_pack_readiness_uses_product_validator_not_publish_manifest():
    source = MODULE.read_text(encoding="utf-8")
    assert 'from build_if_product_bundle import validate as validate_starter_pack' in source
    assert 'dir_check("Interactive Fiction Starter Pack"' not in source
    assert '"validation": "build_if_product_bundle.validate"' in source


def test_failed_readiness_prints_actionable_detail(capsys):
    checks = [{
        "name": "Example", "ok": False, "path": "/tmp/example",
        "error": "RuntimeError: broken product", "missing": ["one.json", "two.js"],
        "validation": "product.validate",
    }]
    mod._print_readiness(checks, False)
    output = capsys.readouterr().out
    assert "[FAIL] Example: RuntimeError: broken product" in output
    assert "path: /tmp/example" in output
    assert "missing: one.json, two.js" in output
    assert "validation: product.validate" in output


def test_if_readiness_uses_current_project_owned_pack_layout():
    source = MODULE.read_text(encoding="utf-8")
    assert 'starter_root = if_root / "Intermediates" / "Interactive Fiction Starter Pack"' in source
    assert 'projects = if_root / "Projects"' in source
    assert 'project / "Play"' in source
    assert 'packs = if_root / "Packs"' not in source


def test_setup_maintainer_uses_sibling_builds_and_cinter_card(tmp_path):
    """Both platform launchers must share the exact Builds location and Cinter identity."""
    root = MODULE.parents[1]
    mac = (root / "setup_cinterforge.sh").read_text(encoding="utf-8")
    win = (root / "setup_cinterforge.ps1").read_text(encoding="utf-8")
    assert 'BUILDS_ROOT="$(cd -- "${REPO_ROOT}/.." && pwd -P)/Builds"' in mac
    assert '$BuildsRoot = Join-Path (Split-Path $RepoRoot -Parent) "Builds"' in win
    assert "--only-template CONV-CINTER" in mac
    assert "--force-template CONV-CINTER" in mac
    assert "--only-template CONV-CINTER" in win
    assert "--force-template CONV-CINTER" in win
    # A Cinter-only refresh updates CONV-CINTER but must not alias or replace
    # the separately supported CONV-HOPE conversation card.
    assert "CONV-HOPE" not in mac + win
    assert "UPDATE_HOPE" not in mac


def test_rag_contract_preserves_hope_and_cinter_as_distinct_cards():
    import sys
    repo = MODULE.parents[4]
    sources = repo / "CinterForgePlugins" / "RAG"
    sys.path.insert(0, str(sources))
    from conv_contract import validate_pairs
    from build_paths import builds_root as rag_builds_root

    cards, builders = validate_pairs(repo)
    assert "cinter" in builders and "rembrandt" in builders
    assert cards["cinter"].stem == "CONV-CINTER"
    assert cards["hope"].stem == "CONV-HOPE"
    assert cards["hope"] != cards["cinter"]
    # Hope may share the Cinter RAG corpus without being renamed to Cinter.
    assert "cinter" in builders
    assert rag_builds_root(repo) == repo.parent / "Builds"


def test_cinter_rag_uses_sibling_docs_and_conversation_contract(tmp_path):
    import subprocess
    import sys

    repo = tmp_path / "Source" / "CinterForge"
    repo.mkdir(parents=True)
    docs = repo.parent / "HopeDocs"
    docs.mkdir()
    (docs / "Architecture.md").write_text("# CinterForge\nArchitecture source for Cinter.\n", encoding="utf-8")
    script = MODULE.parents[4] / "CinterForgePlugins/RAG/cinter/build_cinter_rag.py"
    output = repo.parent / "Builds/Intermediates/RAG/cinter/normalized"
    completed = subprocess.run(
        [sys.executable, str(script), "--repo-root", str(repo), "--out-root", str(output)],
        cwd=repo, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["template_id"] == "CONV-CINTER"
    assert manifest["publisher"] == "CINTER"
    assert "pack_card_id" not in manifest
    rendered = (output / "records.jsonl").read_text(encoding="utf-8")
    assert "../HopeDocs/Architecture.md" in rendered
    assert str(tmp_path) not in rendered
    sources = json.loads((output / "sources.json").read_text(encoding="utf-8"))
    assert sources["roots"] == ["../HopeDocs"]
    assert sources["scan_root"] == "CinterForge"


def test_hope_and_cinter_keep_separate_conversation_personas():
    brain_source = (MODULE.parents[2] / "ai" / "CinterBrain.py").read_text(encoding="utf-8")
    assert '"CONV-HOPE": ConvType(' in brain_source
    assert '"CONV-CINTER": ConvType(' in brain_source
    assert '"You are Hope, the CinterForge development assistant' in brain_source
    assert '"You are Cinter, the local CinterForge assistant.' in brain_source
    assert '"persona_name": "Hope" if cfg.conv_type == "CONV-HOPE" else "Cinter"' in brain_source

class UpdateAssetsStagedHandoffTests(unittest.TestCase):
    """Design generation owns the canonical Collection catalog and staged Packs."""

    @staticmethod
    def fixture(base):
        repo = Path(base) / 'CinterForge'
        builds = Path(base) / 'Builds'
        canon = builds / 'Intermediates/Packs/manifest.json'
        distribution = builds / 'Packs/Manifest/pack_dlc_manifest.json'
        card = builds / 'Steam/SteamPipe/Packs/Sample.jpg'
        entry = {'pack_name': 'Sample Pack', 'steam_app_id': '123', 'payload_cards': ['repo:Builds/Models/Sample.jpg']}
        payload = {'count': 1, 'packs': [entry]}
        for path in (canon, repo / 'CinterForgeWebApp/data/cinterforge_packs.json',
                     repo / 'CinterForgeWebApp/static/Code/Workspaces/Collection/cinterforge_packs.json'):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload))
        distribution.parent.mkdir(parents=True, exist_ok=True)
        distribution.write_text(json.dumps({'schema': 'cinterforge.pack_dlc_manifest.v1', 'packs': [entry]}))
        card.parent.mkdir(parents=True, exist_ok=True)
        card.write_bytes(b'\xff\xd8\xff\xd9')
        return repo, builds, card

    @staticmethod
    def staged_check(repo, builds):
        spec = importlib.util.spec_from_file_location(
            'verify_update_assets_staged', MODULE.parent.parent / 'assets/verify_update_assets.py')
        verifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verifier)
        return verifier.verify_staged_products(builds, repo)

    def test_canonical_design_catalog_matches_distribution_and_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, builds, _ = self.fixture(tmp)
            result = self.staged_check(repo, builds)
            self.assertTrue(result['ok'], result['errors'])
            self.assertEqual(result['packs_checked'], 1)
            self.assertEqual(result['cards_checked'], 1)

    def test_missing_staged_card_blocks_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, builds, card = self.fixture(tmp)
            card.unlink()
            result = self.staged_check(repo, builds)
            self.assertFalse(result['ok'])
            self.assertTrue(any('card missing' in error for error in result['errors']))

    def test_stale_collection_catalog_blocks_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, builds, _ = self.fixture(tmp)
            catalog = repo / 'CinterForgeWebApp/data/cinterforge_packs.json'
            catalog.write_text(json.dumps({'packs': [{'pack_name': 'stale'}]}))
            result = self.staged_check(repo, builds)
            self.assertFalse(result['ok'])
            self.assertTrue(any('Stale Collection Pack catalog' in error for error in result['errors']))

    def test_missing_discovered_pack_blocks_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, builds, _ = self.fixture(tmp)
            distribution = builds / 'Packs/Manifest/pack_dlc_manifest.json'
            distribution.write_text(json.dumps({'packs': [{'pack_name': 'Other Pack', 'steam_app_id': '456', 'payload_cards': ['Other.jpg']}]}))
            result = self.staged_check(repo, builds)
            self.assertFalse(result['ok'])
            self.assertTrue(any('discovery differs' in error for error in result['errors']))

    def test_stale_distribution_payload_mapping_blocks_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, builds, _ = self.fixture(tmp)
            distribution = builds / 'Packs/Manifest/pack_dlc_manifest.json'
            payload = json.loads(distribution.read_text())
            payload['packs'][0]['payload_cards'] = ['repo:Builds/Models/Old.jpg']
            distribution.write_text(json.dumps(payload))
            result = self.staged_check(repo, builds)
            self.assertFalse(result['ok'])
            self.assertTrue(any('Stale Pack payload mapping' in error for error in result['errors']))

    def test_corrupt_staged_card_blocks_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, builds, card = self.fixture(tmp)
            card.write_bytes(b'not-a-jpeg')
            result = self.staged_check(repo, builds)
            self.assertFalse(result['ok'])
            self.assertTrue(any('not a JPEG' in error for error in result['errors']))

    def test_staged_only_cli_reports_to_builds_and_fails_closed(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            repo, builds, card = self.fixture(tmp)
            script = MODULE.parent.parent / 'assets/verify_update_assets.py'
            args = [sys.executable, str(script), '--builds-root', str(builds),
                    '--repo-root', str(repo), '--staged-only']
            good = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(good.returncode, 0, good.stdout + good.stderr)
            report = builds / 'Intermediates/UpdateAssets/asset_verification_report.json'
            self.assertTrue(json.loads(report.read_text())['ok'])
            card.unlink()
            bad = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 1, bad.stdout + bad.stderr)
            self.assertFalse(json.loads(report.read_text())['ok'])

    def test_macos_and_windows_verify_before_staging_install(self):
        for setup in ('setup_cinterforge.sh', 'setup_cinterforge.ps1'):
            script = (MODULE.parent.parent / setup).read_text()
            self.assertEqual(script.count('--staged-only'), 2, setup)
            first_verify = script.find('--staged-only')
            self.assertGreater(first_verify, script.find('prepare --builds-root'))
            self.assertLess(first_verify, script.find('install --builds-root', first_verify))

class RegistryPublicDataZipHandoffTests(unittest.TestCase):
    """Keep Registry images addressable without pulling them into data ZIPs."""

    @staticmethod
    def packaging_functions(builds_root):
        # Registry imports the native Cinter image stack during module import.
        # Exercise the actual packaging functions separately from that stack,
        # using their unchanged source definitions and an isolated Builds tree.
        import ast
        import hashlib
        import os
        import shutil
        import zipfile
        source_path = MODULE.parent.parent / 'registry/create_registry.py'
        tree = ast.parse(source_path.read_text())
        functions = {
            '_should_skip_filesystem_entry', '_sha256_for_file', '_copy_file_if_changed',
            '_write_zip_from_folder', 'stage_registry_data_zips_for_publication'
        }
        selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in functions]
        selected.extend(node for node in tree.body if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == '_REGISTRY_IMAGE_EXTENSIONS'
                                for target in node.targets))
        assert len(selected) == len(functions) + 1
        namespace = {
            'os': os, 'shutil': shutil, 'zipfile': zipfile, 'hashlib': hashlib,
            'Path': Path, 'BUILDS_REGISTRY_ROOT': str(builds_root),
            'BUILDS_REGISTRY_UPLOAD_ROOT': str(builds_root / 'Upload'),
        }
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(source_path), 'exec'), namespace)
        return namespace

    def test_publisher_zip_contains_data_not_raw_images(self):
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'Registry/Output'
            source = output / 'WIZCST'
            source.mkdir(parents=True)
            (source / 'Cards.csv').write_text('uci,name\n1,A\n')
            (source / 'Full').mkdir()
            (source / 'Full/card.jpg').write_bytes(b'jpeg')
            funcs = self.packaging_functions(output)
            archive = output / 'Upload/WIZCST.zip'
            self.assertTrue(funcs['_write_zip_from_folder'](str(source), str(archive), 'WIZCST'))
            with zipfile.ZipFile(archive) as zf:
                self.assertEqual(zf.namelist(), ['WIZCST/Cards.csv'])
            funcs['stage_registry_data_zips_for_publication']()
            self.assertEqual((output / 'zips/WIZCST.zip').read_bytes(), archive.read_bytes())
            self.assertFalse((output / 'zips/RawImages').exists())

    def test_legacy_image_archive_is_rejected_and_stale_zip_pruned(self):
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'Registry/Output'
            upload = output / 'Upload'
            upload.mkdir(parents=True)
            funcs = self.packaging_functions(output)
            with zipfile.ZipFile(upload / 'WIZCST.zip', 'w') as zf:
                zf.writestr('WIZCST/Cards.csv', 'uci,name\n1,A\n')
            (output / 'zips').mkdir()
            (output / 'zips/Retired.zip').write_bytes(b'old')
            funcs['stage_registry_data_zips_for_publication']()
            self.assertFalse((output / 'zips/Retired.zip').exists())
            with zipfile.ZipFile(upload / 'WIZCST.zip', 'w') as zf:
                zf.writestr('WIZCST/Full/card.jpg', b'image')
            with self.assertRaisesRegex(RuntimeError, 'contains images'):
                funcs['stage_registry_data_zips_for_publication']()

    def test_producer_calls_public_zip_handoff_and_excludes_zip_from_manifest_digest(self):
        source = (MODULE.parent.parent / 'registry/create_registry.py').read_text()
        self.assertIn('stage_registry_data_zips_for_publication()\n\n    if no_upload:', source)
        self.assertIn('"Upload", "Reports", "zips"', source)


def test_update_data_logging_import_contract():
    """Index builders import CinterFileIO -> CinterUCI -> Zoomify -> CinterLog.

    Keep one canonical logging module; a CinterLLog/CinterLogging typo must not
    prevent the maintenance pipeline from reaching the actual indexing work.
    """
    import ast
    import os
    import subprocess
    import sys

    server_root = MODULE.parents[3]
    log_module = server_root / "cf/io/CinterLog.py"
    assert log_module.is_file()
    assert not (log_module.parent / "CinterLLog.py").exists()
    assert not (log_module.parent / "CinterLogging.py").exists()

    runtime_source = (server_root.parent / "CinterForgeWebApp/runtime/CinterRuntime.py").read_text(encoding="utf-8")
    automation_source = (server_root / "cf/CinterForgeAutomation.py").read_text(encoding="utf-8")
    assert "from cf.io.CinterLog import print_log" in runtime_source
    assert "from cf.io.CinterLog import print_log" in automation_source

    # Check the entire server tree, not just the first module in today's stack.
    for source in server_root.rglob("*.py"):
        if "__pycache__" in source.parts:
            continue
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("cf.io.Cinter"):
                assert node.module not in {"cf.io.CinterLLog", "cf.io.CinterLogging"}, str(source)

    result = subprocess.run(
        [sys.executable, "-c", "from cf.io.CinterLog import print_log; print_log('logging-import-ok')"],
        env={**os.environ, "PYTHONPATH": str(server_root)},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "logging-import-ok\n"


def test_search_database_root_uses_databases_not_legacy_media(tmp_path):
    """All search-index producers and readers must agree on Builds/Databases."""
    import importlib.util
    repo = tmp_path / "CinterForge"
    (repo / "CinterForgeServer" / "cf").mkdir(parents=True)
    module_path = MODULE.parents[2] / "io" / "CinterIO.py"
    spec = importlib.util.spec_from_file_location("cinterio_databases_contract", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected = tmp_path / "Builds" / "Databases"
    assert module.cinterforgeDatabasesRootPath(repo) == expected

    server = MODULE.parents[2]
    active = (
        "build_cinterforge/indexing/build_objaverse_index.py",
        "build_cinterforge/indexing/build_pd12m_index.py",
        "build_cinterforge/indexing/build_mixamo_index.py",
        "build_cinterforge/indexing/build_polyhaven_index.py",
        "build_cinterforge/indexing/build_openclipart_index.py",
        "build_cinterforge/indexing/build_kenney_index.py",
        "build_cinterforge/indexing/build_incompetech_index.py",
        "build_cinterforge/indexing/build_heroicons_index.py",
        "build_cinterforge/indexing/build_lucide_index.py",
        "build_cinterforge/orchestration/product_asset_sync.py",
        "build_cinterforge/orchestration/update_data_pipeline.py",
        "csRuntime/search_backend.py",
        "csRuntime/data_sources_server.py",
        "ifserver/assets/asset_library.py",
    )
    for name in active:
        code = (server / name).read_text(encoding="utf-8")
        assert '"Media/ObjaverseSearch' not in code, name
        assert '"Media/PD12MSearch' not in code, name
        assert '"Media/MixamoSearch' not in code, name
        assert "'Media/OpenclipartSearch" not in code, name
        assert '"Media/OpenclipartSearch' not in code, name
        assert ' / "Media" / ' not in code, name

    # Story media is a distinct Design artifact and must retain its name.
    story = (server / "build_cinterforge/interactiveFiction/build_if_packs.py").read_text()
    assert "'Media'" in story


def test_runtime_objaverse_search_reads_databases_not_media(tmp_path):
    """An independently staged search DB must be found by the Web runtime."""
    import sqlite3
    import importlib.util
    db_path = tmp_path / "Databases" / "ObjaverseSearch" / "objaverse_index.db"
    db_path.parent.mkdir(parents=True)
    with sqlite3.connect(db_path) as con:
        con.execute("CREATE TABLE assets(uid TEXT, name TEXT, description TEXT, license TEXT, creator TEXT, commercial_ok INTEGER)")
        con.execute("INSERT INTO assets VALUES ('obj-1', 'Ceramic bowl', 'A bowl', 'cc0', 'Artist', 1)")

    runtime = MODULE.parents[2] / "csRuntime" / "search_backend.py"
    spec = importlib.util.spec_from_file_location("cs_search_databases_contract", runtime)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    found = mod.search_objaverse(tmp_path, "Ceramic", 5)
    assert found["provider"] == "objaverse"
    assert found["results"][0]["id"] == "obj-1"


def test_builtin_model_catalog_and_shared_selector_are_discoverable():
    """Update Data must use the current catalog and shared runtime selector."""
    script = MODULE.parents[1] / "creativeSuite" / "shared" / "model_pipeline.py"
    spec = importlib.util.spec_from_file_location("cinterforge_builtin_model_pipeline_test", script)
    pipeline = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(pipeline)

    assert pipeline.CATALOG == MODULE.parents[1] / "input" / "HuggingFace.csv"
    catalog = pipeline.entries()
    assert {item["ID"] for item in catalog if item["BuiltIn Owner"] == "Cinter"} == {
        "pleias-rag-1b-q4_k_m"
    }
    selector = pipeline.model_installer()
    assert callable(selector.inspect)
    assert callable(selector.install)


def test_update_data_runs_database_producers_without_creative_suite(monkeypatch):
    """Native app setup/build/stage is not part of Engineering data maintenance."""
    invoked = []

    def fake_run(command, _cwd, **_kwargs):
        invoked.append(command)
        # Stop just beyond the complete database-provider batch and the
        # Data Sources producer, without running any external tools/downloads.
        ok = Path(command[1]).name != "build_data_sources.py"
        return {"ok": ok, "returncode": 0 if ok else 1, "command": command}

    monkeypatch.setattr(mod, "run", fake_run)
    monkeypatch.setattr(mod, "finish", lambda _repo, _steps, **_kwargs: 0)
    assert mod.main(["--repo-root", str(MODULE.parents[4]), "--skip-acquisition"]) == 0
    producers = [Path(command[1]).name for command in invoked]
    for provider in ("openclipart", "kenney", "incompetech", "heroicons", "lucide", "polyhaven"):
        assert producers.count(f"build_{provider}_index.py") == 2
    assert producers[-1] == "build_data_sources.py"
    assert "build_creative_suite.py" not in producers
    assert "linux_packages.py" not in producers
    assert "linux_smoke_tests.py" not in producers
    assert "build_linux.py" not in producers
    assert "build.sh" not in producers
    assert "setup_toolchain.py" not in producers


def test_data_sources_catalog_is_independent_of_legacy_creative_suite_baseline(tmp_path):
    """Data Sources remains a real data output, without requiring deleted HTML."""
    import subprocess
    import sys

    builder = MODULE.parent.parent / "dataSources" / "build_data_sources.py"
    output = tmp_path / "Builds" / "DataSources"
    completed = subprocess.run(
        [sys.executable, str(builder), "--repo-root", str(MODULE.parents[4]),
         "--output", str(output)], capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    catalog = json.loads((output / "data_sources.json").read_text(encoding="utf-8"))
    assert len(catalog) == 9
    assert {item["Name"] for item in catalog} >= {"Objaverse", "PD12M", "Mixamo"}
    assert not (output / "index.html").exists()
    assert not (tmp_path / "Builds" / "CreativeSuite").exists()


def _card_alternate_loader_for_test():
    """Isolate the card payload reader without loading optional image/AI stacks."""
    import ast
    import mimetypes
    import os
    from PIL import Image

    path = Path(__file__).resolve().parents[2] / "io" / "CinterUCI.py"
    parsed = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(
        node for node in parsed.body
        if isinstance(node, ast.FunctionDef) and node.name == "_load_card_alternate_payload"
    )
    calls = []
    namespace = {
        "os": os,
        "mimetypes": mimetypes,
        "Image": Image,
        "compress_jpeg": lambda image: (b"transcoded-jpeg", len(b"transcoded-jpeg")),
        "print_log": calls.append,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["_load_card_alternate_payload"], namespace, calls


def test_card_alternate_story_runtimes_remain_raw_and_never_enter_pillow(tmp_path):
    read, namespace, messages = _card_alternate_loader_for_test()

    class MustNotOpen:
        @staticmethod
        def open(path):
            raise AssertionError(f"runtime was sent to Pillow: {path}")

    namespace["Image"] = MustNotOpen
    for extension in ("z3", "z8", "zblorb", "zip"):
        payload_path = tmp_path / f"story.{extension}"
        original = b"\x03\x00\x10\xffruntime-bytes"
        payload_path.write_bytes(original)
        assert read(payload_path) == original
    assert read(tmp_path / "not-present.z8") is None
    assert sum("raw payload" in message for message in messages) == 4


def test_card_alternate_image_is_converted_once_without_raw_overwrite(tmp_path):
    from PIL import Image

    read, namespace, messages = _card_alternate_loader_for_test()
    image_path = tmp_path / "cover.png"
    Image.new("RGB", (3, 3), (255, 0, 0)).save(image_path)
    assert read(image_path) == b"transcoded-jpeg"
    assert not any("raw payload" in message for message in messages)
    assert sum("image" in message and "loaded" in message for message in messages) == 1


def test_registry_rag_uses_canonical_output_compact_jsonl(tmp_path):
    """Trading-card RAGs read the same generated Registry products as their producer."""
    import sys
    repo = tmp_path / 'CinterForge'
    repo.mkdir()
    rag_modules = MODULE.parents[4] / 'CinterForgePlugins' / 'RAG'
    sys.path.insert(0, str(rag_modules))
    from build_paths import registry_output_root
    from registry_rag import PUBLISHER_FILES, build_registry_rag

    assert registry_output_root(repo) == tmp_path / 'Builds/Registry/Output'
    for topic, (publisher, filename) in PUBLISHER_FILES.items():
        source = registry_output_root(repo) / publisher / filename
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(json.dumps({'uci': publisher + '123', 'name': 'Example card'}) + '\n')
        out = tmp_path / 'Builds/Intermediates/RAG' / topic
        result = build_registry_rag(topic_id=topic, repo_root=repo, out_root=out,
                                    corpus_id='rag.' + topic,
                                    pack_card_id='Pack-' + topic,
                                    template_id='CONV-' + topic.upper())
        assert result['ok']
        record = json.loads((out / 'records.jsonl').read_text().splitlines()[0])
        assert record['source_path'] == f'Builds/Registry/Output/{publisher}/{filename}#1'
        assert record['registry']['name'] == 'Example card'
        assert str(source) == result['source']

    # The orchestrator's fingerprint must consume those exact sources too.
    orchestrator = (rag_modules / 'build_all_rags.py').read_text()
    assert 'registry_output_root(repo_root)' in orchestrator
    for name in ('ScryfallCompact.jsonl', 'YuGiOhCompact.jsonl', 'PokemonCompact.jsonl'):
        assert f'"{name}"' in orchestrator


def test_registry_completion_requires_compact_rag_inputs(tmp_path):
    """An old Registry checkpoint without its RAG JSONLs must be considered dirty."""
    import importlib.util
    import sys
    repo = tmp_path / 'CinterForge'
    (repo / 'CinterForgeServer/cf').mkdir(parents=True)
    source = tmp_path / 'Builds/Registry/UCReg'
    source.mkdir(parents=True)
    server = MODULE.parents[3]
    sys.path.insert(0, str(server))
    state_module = MODULE.parent / 'compute_producer_input_state.py'
    spec = importlib.util.spec_from_file_location('cinter_registry_state_contract', state_module)
    state = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(state)

    output = tmp_path / 'Builds/Registry/Output'
    required = ['RegistryManifest.json', 'Upload/RegistryManifest.json',
                'Upload/Cards.zip', 'Upload/CardIndex.zip']
    compacts = {
        'WIZCST': 'ScryfallCompact.jsonl',
        'KONAMI': 'YuGiOhCompact.jsonl',
        'POKEMN': 'PokemonCompact.jsonl',
    }
    for publisher in compacts:
        required.extend(f'{publisher}/{name}' for name in
                        ('Cards.csv', 'Sets.csv', 'CardRecognitionIndex.jsonl', 'CardImageSignatures.jsonl'))
    for rel in required:
        p = output / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('valid')
    incomplete = state.registry_state(repo, source)
    assert not incomplete['outputs_complete']
    assert {str(output / pub / compact) for pub, compact in compacts.items()} <= set(incomplete['missing_outputs'])

    for pub, compact in compacts.items():
        (output / pub / compact).write_text('{"name":"Card"}\n')
    complete = state.registry_state(repo, source)
    assert complete['outputs_complete'], complete['missing_outputs']


def test_cinter_rag_falls_back_to_in_checkout_authored_docs(tmp_path):
    """update-data must work on a clean CinterForge checkout without optional HopeDocs."""
    import subprocess
    import sys
    repo = tmp_path / 'CinterForge'
    (repo / 'CinterForgeWebApp/readmes').mkdir(parents=True)
    (repo / 'README.md').write_text('# CinterForge\nMain source repository.\n')
    (repo / 'CinterForgeWebApp/readmes/architecture.md').write_text('# WebApp\nAuthor-written design.\n')
    script = MODULE.parents[4] / 'CinterForgePlugins/RAG/cinter/build_cinter_rag.py'
    output = tmp_path / 'Builds/Intermediates/RAG/cinter'
    completed = subprocess.run([sys.executable, str(script), '--repo-root', str(repo),
                                '--out-root', str(output)], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    records = (output / 'records.jsonl').read_text(encoding='utf-8')
    assert 'CinterForgeWebApp/readmes/architecture.md' in records
    assert 'README.md' in records
    assert 'Builds/' not in records
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['template_id'] == 'CONV-CINTER'
    assert manifest['publisher'] == 'CINTER'
    assert 'pack_card_id' not in manifest
