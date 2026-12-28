"""Offline source-to-stage acceptance tests for the Plugins-owned FAQ Pack slice."""
from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest import mock
import tempfile
import unittest

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lifecycle


class PluginsLifecycleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='plugins-lifecycle-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / 'CinterForgePlugins'
        self.builds = self.root / 'Builds'
        self.native = self.root / 'Native'
        environment = mock.patch.dict(os.environ, {'CINTERFORGE_ROOT': str(self.native)})
        environment.start()
        self.addCleanup(environment.stop)
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'CinterForgeServer'))
        self.addCleanup(sys.path.pop, 0)
        self.faq('CONV-CINTER', 'public-review', 'starter-not-reviewed-against-rag')
        self.faq('CONV-HOPE', 'internal', 'starter-not-reviewed-against-rag')

    def test_repository_rag_uses_conversation_owner_publisher(self):
        from RAG.repo_rag import write_repo_rag
        docs = self.root / 'docs'
        docs.mkdir()
        (docs / 'guide.md').write_text('# Cinter documentation\nAn actual example of local content.\n')
        for template, publisher in (('CONV-CINTER', 'CFHELP'), ('CONV-HOPE', 'HOPE')):
            output = self.builds / template
            report = write_repo_rag(topic_id='cinter', corpus_id='rag.cinter',
                                    template_id=template, scan_root=docs, roots=[docs], out_root=output)
            self.assertTrue(report['ok'])
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(manifest['publisher'], publisher)
            self.assertEqual(manifest['owner_template'], template)
            self.assertEqual(manifest['rag_pack_id'], 'rag.cinter')

    def test_public_snapshot_uses_https_without_credentials_and_propagates_failure(self):
        from types import ModuleType
        from pipeline.setup.models import huggingface_snapshot_subset as snapshot

        hub = ModuleType('huggingface_hub')
        destination = self.builds / 'source'
        args = ['snapshot', '--repo-id', 'example/public', '--revision', 'a' * 40,
                '--local-dir', str(destination), '--allow', '*.fbx']

        def download(**kwargs):
            self.assertEqual(os.environ['HF_HUB_DISABLE_XET'], '1')
            self.assertIs(kwargs['token'], False)
            self.assertEqual(kwargs['max_workers'], 1)
            (destination / 'motion.fbx').write_bytes(b'fixture')

        hub.HfApi = mock.Mock()
        hub.snapshot_download = mock.Mock(side_effect=download)
        with (mock.patch.dict(sys.modules, {'huggingface_hub': hub}),
              mock.patch.dict(os.environ, {'HF_TOKEN': 'unused', 'HF_HUB_DISABLE_XET': '0'}),
              mock.patch.object(sys, 'argv', args)):
            self.assertEqual(snapshot.main(), 0)
            hub.snapshot_download.assert_called_once()
            hub.HfApi.assert_not_called()
            marker = destination / 'cinterforge_source.json'
            self.assertTrue(marker.is_file())
            marker.unlink()
            hub.snapshot_download.reset_mock(side_effect=True)
            hub.snapshot_download.side_effect = RuntimeError('HTTP 429')
            with self.assertRaisesRegex(RuntimeError, 'HTTP 429'):
                snapshot.main()
            hub.snapshot_download.assert_called_once()
            self.assertFalse(marker.exists())

    def test_mixamo_metadata_only_index(self):
        from types import ModuleType
        from pipeline.setup.models import huggingface_snapshot_subset as snapshot

        checkout = self.builds / 'mixamo-metadata'
        animations = [f'animation_motion/Walk_{i}.fbx' for i in range(2001)]
        characters = [f'character_refined_glb/Character_{i}.glb' for i in range(51)]
        revision = 'b' * 40
        hub = ModuleType('huggingface_hub')
        hub.HfApi = mock.Mock()
        hub.HfApi.return_value.list_repo_files.return_value = animations + characters

        def download(**kwargs):
            self.assertIs(kwargs['token'], False)
            self.assertEqual(set(kwargs['allow_patterns']), {
                'characters.csv', 'animation_motion_frames.json', 'animation_motion_prompts.json'})
            (checkout / 'characters.csv').write_text('name,uuid,file,bone_count,covers_animation_rig\n' + ''.join(
                f'Character {i},char-{i},Character_{i}.fbx,65,true\n' for i in range(51)))
            (checkout / 'animation_motion_frames.json').write_text(json.dumps({'Walk_0': 120}))
            (checkout / 'animation_motion_prompts.json').write_text(json.dumps({'Walk_0': 'Walking forward'}))

        hub.snapshot_download = mock.Mock(side_effect=download)
        args = ['snapshot', '--repo-id', 'Linzhan/Mixamo-Animations-Characters',
                '--revision', revision, '--local-dir', str(checkout), '--record-repo-files',
                '--allow', 'characters.csv', '--allow', 'animation_motion_frames.json',
                '--allow', 'animation_motion_prompts.json', '--min-files', '3']
        with mock.patch.dict(sys.modules, {'huggingface_hub': hub}), mock.patch.object(sys, 'argv', args):
            self.assertEqual(snapshot.main(), 0)
        hub.HfApi.return_value.list_repo_files.assert_called_once_with(
            repo_id='Linzhan/Mixamo-Animations-Characters', repo_type='dataset', revision=revision)
        path = Path(__file__).resolve().parents[2] / 'CinterForgeConverter/build/data/indexing/build_mixamo_index.py'
        spec = importlib.util.spec_from_file_location('mixamo_metadata_index', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        output = self.builds / 'Databases/MixamoSearch/mixamo_index.db'
        module.build(output, checkout, False)
        self.assertEqual(module.ready(output, checkout), (True, 2001, 51, revision))
        import sqlite3
        with sqlite3.connect(output) as db:
            self.assertEqual(db.execute('SELECT file,frames FROM animations WHERE motion_id=?', ('Walk_0',)).fetchone(), ('animation_motion/Walk_0.fbx', 120))
            self.assertEqual(db.execute('SELECT file FROM characters WHERE character_id=?', ('char-0',)).fetchone()[0], characters[0])
            self.assertIsNone(db.execute("SELECT value FROM meta WHERE key='asset_root'").fetchone())
        self.assertFalse(list(checkout.rglob('*.fbx')))
        self.assertFalse(list(checkout.rglob('*.glb')))

    def test_external_source_status_is_intermediate_not_root_manifest(self):
        # This test exercises status output, not the RuntimeEnv imaging imports.
        from types import ModuleType
        shared_io = ModuleType('cf.io.CinterFileIO')
        shared_io.cinterforgeBuildsRootPath = lambda _: self.builds
        common_root = str(Path(__file__).resolve().parents[2]/'CinterForgeServer/cf/build_cinterforge')
        with (mock.patch.dict(sys.modules, {'cf.io.CinterFileIO': shared_io}),
              mock.patch.object(sys, 'path', [common_root, *sys.path])):
            from pipeline.setup.external import external_template_sources as templates
            from pipeline.setup.external import external_assistant_sources as assistants
        config = self.repo/'Assistants/ExternalAssistantProjects.json'
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text('{"projects": []}')
        with (mock.patch.object(templates, '_external_builds_root', return_value=self.builds),
              mock.patch.object(templates, '_assistant_projects', return_value=[]),
              mock.patch.object(assistants, '_external_builds_root', return_value=self.builds)):
            self.assertEqual(templates.sync_external_template_sources(self.root), 0)
            self.assertEqual(assistants.sync_external_assistant_sources(self.root), 0)
        for kind in ('template', 'assistant'):
            status = self.builds/'Intermediates/Plugins/ExternalSources'/f'external_{kind}_sources_status.json'
            self.assertEqual(json.loads(status.read_text()), {'schema': 1, 'sources': []})
        self.assertFalse((self.builds/'Manifest').exists())

    def faq(self, conv: str, visibility: str, review: str) -> Path:
        path = self.repo / f'Templates/{conv}/RAG/faq.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'schema': 'cinterforge.faq.browser.v1',
                                   'conv_type': conv, 'pack_id': conv + '.v1',
                                   'title': conv, 'visibility': visibility,
                                   'review_status': review,
                                   'entries': [{'id':'intro','questions':['hello'],'answer':'hello'}]}))
        return path

    def run_all(self):
        lifecycle.setup(self.repo, self.builds, scope='browser')
        lifecycle.build(self.repo, self.builds, scope='browser')
        lifecycle.stage(self.repo, self.builds, scope='browser')
        return lifecycle.test(self.repo, self.builds, scope='browser')

    def native_publish_fixture(self):
        # These legacy transport tests isolate the Card-only publication slice.
        from pipeline import payloads
        patch = mock.patch.object(payloads, 'tested', return_value={'files': [], 'installers': [], 'models': {}, 'databases': {}, 'models_without_artwork': []})
        patch.start()
        self.addCleanup(patch.stop)
        identity = 'PACK-Test'
        payload = f'Packs/Built/{identity}/Cards/{identity}.jpg'
        files = {
            payload: b'\xff\xd8\xffpayload',
            f'Packs/Staged/{identity}.jpg': b'\xff\xd8\xffpayload',
            f'Intermediates/Packs/PackMasters/{identity}.jpg': b'\xff\xd8\xffface',
            'Templates/Output/Test.jpg': b'\xff\xd8\xfftemplate',
            'Templates/Installers/Test.jpg': b'\xff\xd8\xfftemplate-face',
            'Templates/SVG/Test.svg': b'<svg/>',
            'Packs/Built/Packages/optional-model.bin': b'model',
            'Packs/Built/Obsolete/Cards/Obsolete.jpg': b'old',
            'Templates/Output/Obsolete.jpg': b'old',
        }
        for relative, data in files.items():
            path = self.builds / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        entries = [{'content_id': identity, 'payload_cards': ['Builds/' + payload]}]
        canonical = {'packs': entries, 'count': 1, 'discovered_count': 1,
                     'unavailable_packs': []}
        records = {
            self.builds / 'Intermediates/UpdateAssets/asset_verification_report.json': {'ok': True},
            self.builds / 'Intermediates/Packs/manifest.json': canonical,
            self.root / 'CinterForgeWebApp/static/Code/Workspaces/Collection/cinterforge_packs.json': canonical,
            self.root / 'CinterForgeWebApp/data/cinterforge_packs.json': canonical,
            self.builds / 'Packs/Manifest/pack_dlc_manifest.json': {
                'schema': 'cinterforge.pack_dlc_manifest.v1', 'packs': entries,
                'unavailable_packs': []},
            self.builds / 'Templates/Manifest/template_generation_report.json': {
                'payload_format': 'template-svg-rendered-v3',
                'templates': [{'template': 'Test', 'status': 'generated',
                               'source': str(self.builds / 'Templates/SVG/Test.svg'),
                               'output': str(self.builds / 'Templates/Output/Test.jpg')}]},
            self.builds / 'Templates/Manifest/template_validation_report.json': {
                'status': 'valid', 'missing_outputs': []},
        }
        for path, data in records.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))

    def test_current_workspace_installers_are_independent_of_store_bundles(self):
        from pipeline import payloads
        names = ('Code', 'Publisher', 'Voxel', 'Media', 'Vault', 'Identifire')
        owner = Path(__file__).resolve().parents[1]
        svg = self.builds / 'Templates/SVG'
        output = self.builds / 'Templates/Output'
        svg.mkdir(parents=True, exist_ok=True)
        output.mkdir(parents=True, exist_ok=True)
        for name in (*names, 'Lagomorph1'):
            template = 'INSTALL-WebApp-' + ('CinterForge' + name if name in names else name)
            (svg / (template + '.svg')).write_text('<svg/>')
            (output / (template + '.jpg')).write_bytes(b'\xff\xd8\xfffixture')
        with mock.patch.object(payloads.model_pipeline, 'entries', return_value=[]), \
             mock.patch.object(payloads, 'converter_sources', return_value={}):
            inventory = payloads.inventory(owner, self.builds)
            features = {row['sku']: row for row in inventory['installers']
                        if row['payload_kind'] == 'feature'}
            self.assertEqual(set(features), {'CinterForge' + name for name in names})
            self.assertTrue(all(row['entitlement_required'] and not row['payload_files']
                                for row in features.values()))
            self.assertEqual(next(row for row in inventory['installers']
                                  if row['template_id'] == 'INSTALL-WebApp-Lagomorph1')['availability'],
                             'coming_soon')
            (svg / 'INSTALL-WebApp-CinterForgeMedia.svg').unlink()
            with self.assertRaisesRegex(RuntimeError, 'Missing authored feature installer Cards:.*CinterForgeMedia'):
                payloads.inventory(owner, self.builds)

    def test_prepared_database_and_direct_model_publication(self):
        from pipeline import payloads, publish
        import sqlite3
        self.run_all()
        self.native_publish_fixture()
        owner = Path(__file__).resolve().parents[1]
        for name in payloads.converter_sources(owner).values():
            target = self.builds / 'Databases' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(target) as db:
                db.execute('CREATE TABLE assets(id INTEGER PRIMARY KEY)')
                db.execute('INSERT INTO assets VALUES (1)')
        for model in payloads.model_pipeline.entries():
            folder = payloads.model_pipeline.catalog_model_folder(self.builds, model)
            folder.mkdir(parents=True, exist_ok=True)
            filename = model['File Name'] if model['Precision'] or model['Download Mode'] == 'file' else 'model.safetensors'
            content = b'test fixture only; not real weights'
            (folder / filename).write_bytes(content)
            receipt = {'filename': filename, 'precision': model['Precision'], 'size': len(content)} if model['Precision'] else {'sizes': {filename: len(content)}}
            (folder / 'cinterforge-model.json').write_text(json.dumps(receipt))
        generation = self.builds / 'Templates/Manifest/template_generation_report.json'
        report = json.loads(generation.read_text())
        for svg in (owner.parent / 'Builds/Templates/SVG').rglob('INSTALL-*.svg'):
            if not svg.stem.startswith(('INSTALL-DB-', 'INSTALL-Mod-', 'INSTALL-WebApp-', 'INSTALL-App-')):
                continue
            staged = self.builds / 'Templates/SVG' / svg.name
            shutil.copyfile(svg, staged)
            output = self.builds / 'Templates/Output' / (svg.stem + '.jpg')
            face = self.builds / 'Templates/Installers' / output.name
            output.write_bytes(b'\xff\xd8\xfftemplate')
            face.write_bytes(b'\xff\xd8\xffface')
            report['templates'].append({'template': svg.stem, 'source': str(staged), 'output': str(output), 'status': 'generated'})
        generation.write_text(json.dumps(report))
        # Use the real installer inventory instead of the Card-only fixture stub.
        result = payloads.stage(owner, self.builds)
        self.assertEqual(len(result['databases']), 9)
        self.assertEqual(len(result['models']), 7)
        self.assertEqual({row['sku'] for row in result['installers'] if row['payload_kind'] == 'feature'},
                         {'CinterForgeCode', 'CinterForgePublisher', 'CinterForgeVoxel',
                          'CinterForgeMedia', 'CinterForgeVault', 'CinterForgeIdentifire'})
        self.assertTrue(all(not row['payload_files'] for row in result['installers'] if row['payload_kind'] == 'feature'))
        payloads.test(owner, self.builds)
        r2, objects = self.fake_publish_transport()
        with mock.patch.object(payloads, 'tested', return_value=result), mock.patch.object(publish, '_transport', return_value=r2):
            publish.publish(self.repo, self.builds, channel='beta', scope='all')
            manifest = json.loads(objects['CinterForgePlugins/Distribution/beta/Native/manifest.json'])
            self.assertEqual(manifest['catalog']['third_party_delivery'], 'prepared-indexes')
            self.assertEqual(manifest['catalog']['models'], {})
            self.assertEqual(manifest['catalog']['databases'], result['databases'])
            direct = [row for row in manifest['catalog']['installers'] if row.get('acquisition') == 'direct']
            forge = manifest['catalog']['forge_models']
            self.assertEqual(set(forge), {key for key in result['models'] if not key.startswith('pleias-')})
            self.assertIn('mitsua-diffusion-one', forge)
            self.assertEqual(len(direct), sum(row['payload_kind'] == 'model' and row['model_id'] != 'pleias-rag-1b-q4_k_m' for row in result['installers']))
            self.assertTrue(all(row['owner'] == 'cinter' and row['built_in']
                                for row in manifest['catalog']['installers']
                                if row.get('model_id', '') == 'pleias-rag-1b-q4_k_m'))
            self.assertTrue(all(not row['payload_files'] and row['install_size_bytes'] > 0 for row in direct))
            self.assertIn({'kind': 'database', 'id': 'mixamo'}, [row['installer'] for row in manifest['catalog']['installers'] if row.get('acquisition') == 'prepared'])
            self.assertFalse(any('/Models/' in key or key.endswith(('.fbx', '.glb')) for key in objects))
            self.assertEqual(sum(key.endswith('.db') for key in objects), 9)
            from cf.io.CinterPluginCatalog import distribution_records
            invalid = json.loads(json.dumps(manifest))
            invalid['catalog']['collection'][next(i for i, row in enumerate(invalid['catalog']['collection']) if row.get('acquisition') == 'direct')]['installer']['id'] = '../escape'
            with self.assertRaisesRegex(RuntimeError, 'Invalid direct installer'):
                distribution_records(invalid)
            # Clean Setup consumes Cards, never provider data.
            recipient = self.root / 'RecipientBuilds'
            publish.install(self.repo, recipient, channel='beta', scope='all')
            for record in result['files']:
                target = payloads.source_path(recipient, record['path'])
                self.assertEqual(target.exists(), record['path'].startswith('Databases/'))
            # A previous raw-distribution receipt must not cause Setup to
            # delete local databases/models when switching to direct acquisition.
            old = json.loads(json.dumps(manifest))
            old['catalog'].pop('third_party_delivery')
            old['catalog'].pop('forge_models')
            old['catalog'].update(models=result['models'], databases=result['databases'],
                                  installers=result['installers'])
            old['catalog']['collection'] = [row for row in old['catalog']['collection'] if row.get('payload_kind') not in ('database', 'model')] + [row for row in result['installers'] if row['payload_kind'] in ('database', 'model')]
            for record in result['files']:
                if record['path'] not in {entry['path'] for entry in old['files']}:
                    old['files'].append(dict(record, key=f'CinterForgePlugins/Distribution/beta/Native/Objects/{record["sha256"]}/{record["path"]}'))
                target = payloads.source_path(recipient, record['path'])
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(payloads.source_path(self.builds, record['path']), target)
            receipt = recipient / 'Intermediates/Plugins/Setup/Native-manifest.json'
            receipt.write_text(json.dumps(old))
            publish.install(self.repo, recipient, channel='beta', scope='all')
            for record in result['files']:
                self.assertEqual(payloads.digest(payloads.source_path(recipient, record['path'])), record['sha256'])
            # The current direct manifest cannot be used to smuggle raw files.
            invalid = json.loads(json.dumps(manifest))
            invalid['files'].append(old['files'][-1])
            with self.assertRaisesRegex(RuntimeError, 'must not distribute model weights'):
                distribution_records(invalid)
            self.assertEqual(publish.install(self.repo, recipient, channel='beta', scope='all')['downloaded_objects'], 0)
        raw = payloads.source_path(self.builds, result['files'][0]['path'])
        raw.write_bytes(raw.read_bytes() + b'corruption')
        with self.assertRaisesRegex(RuntimeError, 'Stage is stale|incomplete'):
            payloads.test(owner, self.builds)

    def fake_publish_transport(self):
        objects = {}
        r2 = mock.Mock()
        r2._load_config.return_value = {'bucket': 'cdn-assets-dev'}
        r2._list_remote.side_effect = lambda cfg, prefix: {
            key[len(prefix) + 1:]: {'size': len(body)}
            for key, body in objects.items() if key.startswith(prefix + '/')}
        r2._put_file.side_effect = lambda cfg, key, path: objects.update({key: path.read_bytes()})
        r2._get_file.side_effect = lambda cfg, key, path, expected_size: path.write_bytes(objects[key])
        r2._request.side_effect = lambda cfg, method, key: (200, {}, objects[key])
        return r2, objects

    def test_publish_cli_only_dispatches_publication(self):
        from pipeline import publish
        for product in ('plugins', 'all'):
            with mock.patch.object(publish, 'publish', return_value={}) as run, \
                 mock.patch.object(lifecycle, 'setup', side_effect=AssertionError('Setup invoked')):
                self.assertEqual(lifecycle.main(['publish', product, 'beta', '--repo-root', str(self.repo),
                                                '--builds', str(self.builds)]), 0)
                run.assert_called_once_with(self.repo, self.builds, channel='beta', scope='all')

    def test_local_catalog_requires_no_release_test_or_transport(self):
        from pipeline import publish, payloads
        self.faq('CONV-CINTER', 'public', 'approved')
        self.run_all()
        self.native_publish_fixture()
        (self.builds / 'Intermediates/UpdateAssets/asset_verification_report.json').unlink()
        installer = self.builds / payloads.MANIFEST
        installer.parent.mkdir(parents=True, exist_ok=True)
        installer.write_text(json.dumps({'files': [], 'installers': [], 'models': {},
                                        'databases': {}, 'models_without_artwork': []}))
        # Preserve explicit Story-to-Pack relationships in the portable Catalog.
        canonical_path = self.builds / 'Intermediates/Packs/manifest.json'
        canonical = json.loads(canonical_path.read_text())
        relationship = {'kind': 'interactive-fiction-story-pack',
                        'story_id': 'STORY-Lets-All-Go-to-the-Lobby',
                        'source': 'Projects/STORY-Lets-All-Go-to-the-Lobby/Play'}
        canonical['packs'][0]['card_references'] = [relationship]
        canonical_path.write_text(json.dumps(canonical))
        destination = self.builds / 'Intermediates/Dev/plugins_local.json'
        with mock.patch.object(publish, '_transport', side_effect=AssertionError('network')):
            manifest = publish.local_catalog(self.repo, self.builds, destination)
        self.assertTrue(manifest['local_development'])
        self.assertEqual(manifest['catalog']['collection'][0]['card_references'], [relationship])
        self.assertEqual(json.loads(destination.read_text()), manifest)
        self.assertEqual({row['path'] for row in manifest['files']}, {
            'Packs/PACK-Test.jpg', 'Catalog/Packs/PACK-Test.jpg',
            'Catalog/Templates/Test.jpg', 'Templates/Test.jpg'})

    def test_publish_existing_native_and_browser_products_only(self):
        from pipeline import publish
        self.faq('CONV-CINTER', 'public', 'approved')
        self.run_all()
        self.native_publish_fixture()
        r2, objects = self.fake_publish_transport()
        with mock.patch.object(publish, '_transport', return_value=r2):
            result = publish.publish(self.repo, self.builds, channel='beta', scope='all')
            self.assertEqual(result['products'], {'Native': 4})
            self.assertEqual(r2._load_config.call_args.kwargs['required_bucket'], 'cdn-assets-dev')
            prefix = 'CinterForgePlugins/Distribution/beta/'
            native = json.loads(objects[prefix + 'Native/manifest.json'])
            self.assertEqual({row['path'] for row in native['files']}, {
                'Packs/PACK-Test.jpg', 'Catalog/Packs/PACK-Test.jpg',
                'Catalog/Templates/Test.jpg', 'Templates/Test.jpg'})
            self.assertTrue(all(row['sha256'] == hashlib.sha256(objects[row['key']]).hexdigest()
                                for row in native['files']))
            self.assertTrue(all('CONV-HOPE' not in key and 'Obsolete' not in key and '.bin' not in key
                                for key in objects))
            uploads = [call.args[1] for call in r2._put_file.call_args_list]
            self.assertTrue(uploads[-1].endswith('/manifest.json'))
            self.assertFalse(any('/Browser/' in key for key in uploads))
            self.assertEqual(native['catalog']['browser'][0]['id'], 'CONV-CINTER')
            r2._put_file.reset_mock()
            r2._get_file.reset_mock()
            publish.publish(self.repo, self.builds, channel='beta', scope='all')
            r2._put_file.assert_not_called()
            r2._get_file.assert_not_called()
            # Only a changed payload and its Native manifest are uploaded.
            for path in (self.builds / 'Packs/Built/PACK-Test/Cards/PACK-Test.jpg',
                         self.builds / 'Packs/Staged/PACK-Test.jpg'):
                path.write_bytes(b'\xff\xd8\xffchanged')
            changed = publish.publish(self.repo, self.builds, channel='beta', scope='all')
            self.assertEqual(changed['uploaded_objects'], 2)
            self.assertEqual(r2._put_file.call_count, 3)
            self.assertEqual(r2._get_file.call_count, 2)
            self.assertTrue(r2._put_file.call_args.args[1].endswith('Native/manifest.json'))
        self.assertEqual(list((self.builds / 'Intermediates/Plugins/Publish').iterdir()), [])

    def test_catalog_and_installed_payload_refresh(self):
        from cf.io.CinterPluginCatalog import sync_catalog, sync_installed
        root = self.root / 'Launch'
        records, objects = [], {}
        for path, data in [('Packs/PACK-Test.jpg', b'\xff\xd8\xffpayload'),
                           ('Catalog/Packs/PACK-Test.jpg', b'\xff\xd8\xffface'),
                           ('Packs/PACK-Other.jpg', b'\xff\xd8\xffother-payload'),
                           ('Catalog/Packs/PACK-Other.jpg', b'\xff\xd8\xffother-face'),
                           ('Templates/Test.jpg', b'\xff\xd8\xfftemplate'),
                           ('Catalog/Templates/Test.jpg', b'\xff\xd8\xfftemplate-face')]:
            checksum = hashlib.sha256(data).hexdigest()
            key = f'CinterForgePlugins/Distribution/beta/Native/Objects/{checksum}/{path}'
            records.append(dict(path=path, sha256=checksum, bytes=len(data), key=key))
            objects[key] = data
        manifest = dict(schema='cinterforge.plugins.distribution.v2', channel='beta', family='Native', files=records)
        installed = root / 'PlugIns/Packs/PACK-Test.jpg'
        installed.parent.mkdir(parents=True)
        installed.write_bytes(b'\xff\xd8\xffold-payload')
        fetch = mock.Mock(side_effect=lambda row, target: target.write_bytes(objects[row['key']]))
        metadata = lambda path: {'pack_title': 'Test'} if b'payload' in path.read_bytes() else {}
        def launch():
            sync_catalog(root, manifest, fetch)
            sync_installed(root, manifest, fetch, pack_metadata=metadata, extract_templates=lambda *args: [])
        launch()
        self.assertEqual(installed.read_bytes(), b'\xff\xd8\xffpayload')
        self.assertEqual((root / 'Catalog/Packs/PACK-Test.jpg').read_bytes(), b'\xff\xd8\xffface')
        self.assertTrue((root / 'Catalog/Packs/PACK-Other.jpg').is_file())
        self.assertFalse((installed.parent / 'PACK-Other.jpg').exists())
        self.assertFalse((root / 'PlugIns/Templates/Test.jpg').exists())
        fetch.reset_mock()
        launch()
        fetch.assert_not_called()
        record = records[0]
        data = b'\xff\xd8\xffupdated-payload'
        checksum = hashlib.sha256(data).hexdigest()
        record.update(sha256=checksum, bytes=len(data), key=f'CinterForgePlugins/Distribution/beta/Native/Objects/{checksum}/{record["path"]}')
        objects[record['key']] = b'corrupt'
        with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
            launch()
        self.assertEqual(installed.read_bytes(), b'\xff\xd8\xffpayload')
        objects[record['key']] = data
        launch()
        self.assertEqual(installed.read_bytes(), data)

    def test_all_publish_prepares_builds_stages_tests_then_publishes(self):
        from pipeline import production, publish
        calls = []

        def prepare(phase, builds, topics):
            calls.append(phase)
            self.assertEqual(builds, self.builds)
            self.assertEqual(topics, ())
            return {'ok': True, 'completed': production.plan(phase, builds)}

        with mock.patch.object(production, 'execute', side_effect=prepare), \
             mock.patch.object(lifecycle, 'build', side_effect=lambda *a, **k: calls.append('build') or {}), \
             mock.patch.object(lifecycle, 'stage', side_effect=lambda *a, **k: calls.append('stage') or {}), \
             mock.patch.object(lifecycle, 'test', side_effect=lambda *a, **k: calls.append('test') or {}), \
             mock.patch.object(publish, 'publish', side_effect=lambda *a, **k: calls.append('publish') or {}):
            for command in (['all', 'all', 'publish', 'beta'], ['all', 'publish', 'beta']):
                calls.clear()
                self.assertEqual(lifecycle.main([*command, '--repo-root', str(self.repo),
                                                 '--builds', str(self.builds)]), 0)
                self.assertEqual(calls, ['setup', 'build', 'stage', 'test', 'publish'])
        source_index = self.builds / 'Intermediates/Plugins/source_index.json'
        self.assertTrue(json.loads(source_index.read_text())['owner_cutover']['ok'])

    def test_all_publish_stops_at_first_failed_phase(self):
        from contextlib import ExitStack
        from pipeline import publish
        phases = ('setup', 'build', 'stage', 'test', 'publish')
        for failed in phases:
            with self.subTest(phase=failed), ExitStack() as stack:
                calls = []

                def run(phase):
                    def producer(*args, **kwargs):
                        calls.append(phase)
                        if phase == failed:
                            raise RuntimeError(f'{phase} failed')
                        return {}
                    return producer

                for phase in phases:
                    owner = publish if phase == 'publish' else lifecycle
                    stack.enter_context(mock.patch.object(owner, phase, side_effect=run(phase)))
                with self.assertRaisesRegex(RuntimeError, f'{failed} failed'):
                    lifecycle.main(['all', 'all', 'publish', 'beta', '--repo-root', str(self.repo),
                                    '--builds', str(self.builds)])
                self.assertEqual(calls, list(phases[:phases.index(failed) + 1]))

    def test_channel_setup_downloads_exact_stage_and_only_changed_files(self):
        from pipeline import publish
        self.faq('CONV-CINTER', 'public', 'approved')
        self.run_all()
        self.native_publish_fixture()
        r2, objects = self.fake_publish_transport()
        recipient = self.root / 'RecipientBuilds'
        with mock.patch.object(publish, '_transport', return_value=r2), \
             mock.patch.object(lifecycle, 'setup', side_effect=AssertionError('Acquisition invoked')):
            publish.publish(self.repo, self.builds, channel='beta', scope='all')
            self.assertEqual(lifecycle.main(['setup', 'all', 'beta', '--repo-root', str(self.repo),
                                             '--builds', str(recipient)]), 0)
            self.assertEqual((recipient / 'Packs/Staged/PACK-Test.jpg').read_bytes(), b'\xff\xd8\xffpayload')
            self.assertEqual((recipient / 'Intermediates/Packs/PackMasters/PACK-Test.jpg').read_bytes(), b'\xff\xd8\xffpayload')
            self.assertEqual((recipient / 'Templates/Output/Test.jpg').read_bytes(), b'\xff\xd8\xfftemplate')
            self.assertFalse((recipient / 'Packs/Plugins').exists())
            self.assertEqual((self.native / 'Catalog/Templates/Test.jpg').read_bytes(), b'\xff\xd8\xfftemplate')
            self.assertEqual((self.native / 'Catalog/Packs/PACK-Test.jpg').read_bytes(), b'\xff\xd8\xffpayload')
            self.assertFalse((self.native / 'PlugIns').exists())
            self.assertFalse((recipient / 'Packs/Built').exists())
            for name in ('pack_dlc_manifest.json', 'plugins_distribution.json'):
                self.assertTrue((recipient / 'Packs/Manifest' / name).is_file())
                self.assertTrue((self.builds / 'Packs/Manifest' / name).is_file())
            self.assertFalse((recipient / 'Manifest').exists())
            self.assertFalse((self.builds / 'Manifest').exists())
            # Content sync separately supplies the canonical authored SVGs.
            svg = recipient / 'Templates/SVG/Test.svg'
            svg.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.builds / 'Templates/SVG/Test.svg', svg)
            # Consume the received Stage through the real Terminal Card builder.
            terminal_source = Path(__file__).resolve().parents[2] / 'CinterForgeTerminal/host/lifecycle/card_service_dependency.py'
            spec = importlib.util.spec_from_file_location('received_card_catalog', terminal_source)
            terminal = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(terminal)
            policy = self.repo / 'Templates/Ownership.json'
            policy.write_text(json.dumps({'schema': 'cinterforge.template-ownership.v1',
                'templates': {'Test': {'kind': 'pack_member', 'owner': 'PACK-Test'}}}))
            terminal.stage_card_catalog(recipient, self.root / 'TerminalStage', ownership_path=policy)
            self.assertEqual((self.root / 'TerminalStage/Packs/PACK-Test.jpg').read_bytes(), b'\xff\xd8\xffpayload')
            self.assertEqual((self.root / 'TerminalStage/Templates/Test.jpg').read_bytes(), b'\xff\xd8\xfftemplate')
            r2._get_file.reset_mock()
            self.assertEqual(publish.install(self.repo, recipient, channel='beta', scope='all')['downloaded_objects'], 0)
            r2._get_file.assert_not_called()
            # A same-size byte change is still detected on the consumer.
            target = recipient / 'Packs/Staged/PACK-Test.jpg'
            target.write_bytes(b'\xff\xd8\xffPAYLOAD')
            self.assertEqual(publish.install(self.repo, recipient, channel='beta', scope='all')['downloaded_objects'], 1)
            self.assertEqual(target.read_bytes(), b'\xff\xd8\xffpayload')
            self.assertEqual(r2._get_file.call_count, 1)
            self.assertEqual(sorted(path.name for path in (recipient / 'Intermediates/Plugins/Setup').iterdir()),
                             ['Native-manifest.json'])

            # A producer that just published must be reused without contacting
            # R2, changing its Build reports or replacing unrelated local data.
            report = self.builds / 'Packs/Manifest/pack_dlc_manifest.json'
            original_report = report.read_bytes()
            r2.reset_mock()
            publish.prepare_release_catalog(self.repo, self.builds)
            r2.assert_not_called()
            r2._request.assert_not_called()
            r2._get_file.assert_not_called()
            self.assertEqual(report.read_bytes(), original_report)

            # Reproduce the failure at the real Terminal Card Stage, then
            # recover in the owning Setup boundary on the same invocation.
            output = self.builds / 'Templates/Output/Test.jpg'
            output.write_bytes(b'\xff\xd8\xffTEMPLATE')
            with self.assertRaisesRegex(RuntimeError, 'Generated Card differs from published Plugins manifest'):
                terminal.stage_card_catalog(self.builds, self.root / 'FailedStage', ownership_path=policy)
            r2.reset_mock()
            publish.prepare_release_catalog(self.repo, self.builds)
            self.assertEqual(output.read_bytes(), b'\xff\xd8\xfftemplate')
            self.assertEqual(r2._get_file.call_count, 1)
            self.assertEqual(report.read_bytes(), original_report)
            self.assertEqual((self.builds / 'Templates/Output/Obsolete.jpg').read_bytes(), b'old')
            terminal.stage_card_catalog(self.builds, self.root / 'RepairedStage', ownership_path=policy)
            self.assertEqual((self.root / 'RepairedStage/Templates/Test.jpg').read_bytes(), output.read_bytes())

            # The receiver's verified duplicate restores the same published
            # bytes without downloading the large Card again. Repair missing
            # generation metadata in the same preparation and keep the user
            # Catalog untouched. A subsequent invocation does no network I/O.
            target = recipient / 'Templates/Output/Test.jpg'
            target.unlink()
            (recipient / 'Templates/Manifest/template_generation_report.json').unlink()
            installed_face = self.native / 'Catalog/Templates/Test.jpg'
            installed_face.write_bytes(b'personal catalog fixture')
            r2.reset_mock()
            publish.prepare_release_catalog(self.repo, recipient)
            r2._get_file.assert_not_called()
            self.assertEqual(target.read_bytes(), b'\xff\xd8\xfftemplate')
            self.assertEqual(installed_face.read_bytes(), b'personal catalog fixture')
            terminal.stage_card_catalog(recipient, self.root / 'RestoredStage', ownership_path=policy)
            r2.reset_mock()
            publish.prepare_release_catalog(self.repo, recipient)
            r2._request.assert_not_called()
            r2._get_file.assert_not_called()

    def test_channel_setup_rejects_unsafe_manifest_and_bad_download(self):
        from pipeline import publish
        self.run_all()
        self.native_publish_fixture()
        r2, objects = self.fake_publish_transport()
        recipient = self.root / 'RecipientBuilds'
        key = 'CinterForgePlugins/Distribution/beta/Native/manifest.json'
        with mock.patch.object(publish, '_transport', return_value=r2):
            publish.publish(self.repo, self.builds, channel='beta', scope='all')
            saved = objects[key]
            manifest = json.loads(saved)
            manifest['files'][0]['path'] = 'Catalog/Templates/../../escape.jpg'
            objects[key] = json.dumps(manifest).encode()
            with self.assertRaisesRegex(RuntimeError, 'Unsafe Plugins distribution path'):
                publish.install(self.repo, recipient, channel='beta', scope='all')
            self.assertFalse((recipient / 'Steam').exists())
            self.assertFalse((recipient / 'Packs').exists())
            objects[key] = saved
            payload_key = json.loads(saved)['files'][-1]['key']
            objects[payload_key] = b'corrupt'
            with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
                publish.install(self.repo, recipient, channel='beta', scope='all')
            self.assertFalse((recipient / 'Steam').exists())
            self.assertFalse((recipient / 'Packs').exists())
            self.assertEqual(list((recipient / 'Intermediates/Plugins/Setup').iterdir()), [])

    def test_publish_rejects_legacy_template_format_before_network(self):
        from pipeline import publish
        self.run_all()
        self.native_publish_fixture()
        report = self.builds / 'Templates/Manifest/template_generation_report.json'
        old = json.loads(report.read_text())
        old.pop('payload_format')
        report.write_text(json.dumps(old))
        with mock.patch.object(publish, '_transport') as transport:
            with self.assertRaisesRegex(RuntimeError, 'Legacy Template payload format'):
                publish.publish(self.repo, self.builds, channel='beta', scope='all')
            transport.assert_not_called()

    def test_publish_rejects_bad_stage_before_network(self):
        from pipeline import publish
        self.run_all()
        self.native_publish_fixture()
        (self.builds / 'Packs/Staged/PACK-Test.jpg').write_bytes(b'\xff\xd8\xffchanged')
        with mock.patch.object(publish, '_transport') as transport:
            with self.assertRaisesRegex(RuntimeError, 'differs from Build'):
                publish.publish(self.repo, self.builds, channel='beta', scope='all')
            transport.assert_not_called()

    def test_publish_browser_rejects_unlisted_review_content(self):
        from pipeline import publish
        self.faq('CONV-CINTER', 'public', 'approved')
        self.run_all()
        self.native_publish_fixture()
        (self.builds / 'Intermediates/Plugins/FAQ/Approved/CONV-CINTER/RAG/records.jsonl').write_text('review only')
        with mock.patch.object(publish, '_transport') as transport:
            with self.assertRaisesRegex(RuntimeError, 'Unexpected files'):
                publish.publish(self.repo, self.builds, channel='beta', scope='all')
            transport.assert_not_called()

    def test_publish_failed_verification_does_not_advance_manifest(self):
        from pipeline import publish
        self.run_all()
        self.native_publish_fixture()
        r2, objects = self.fake_publish_transport()
        r2._get_file.side_effect = lambda cfg, key, path, expected_size: path.write_bytes(b'corrupt')
        with mock.patch.object(publish, '_transport', return_value=r2):
            with self.assertRaisesRegex(RuntimeError, 'remote SHA-256 mismatch'):
                publish.publish(self.repo, self.builds, channel='beta', scope='all')
        self.assertFalse(any(key.endswith('/manifest.json') for key in objects))
        self.assertEqual(list((self.builds / 'Intermediates/Plugins/Publish').iterdir()), [])

    def test_drafts_and_internal_never_ship(self):
        self.assertEqual(self.run_all()['verified_packs'], 0)
        self.assertTrue((self.builds / 'Intermediates/Plugins/FAQ/Review/CONV-CINTER/RAG/faq.json').is_file())
        self.assertTrue((self.builds / 'Intermediates/Plugins/FAQ/Review/CONV-HOPE/RAG/faq.json').is_file())
        self.assertFalse((self.builds / 'Intermediates/Plugins/FAQ/Approved/CONV-HOPE').exists())
        self.assertFalse((self.builds / 'Intermediates/Plugins/FAQ/Approved/CONV-CINTER').exists())

    def test_approved_pack_is_hashed_and_staged(self):
        source = self.faq('CONV-CINTER', 'public', 'approved')
        self.assertEqual(self.run_all()['verified_packs'], 1)
        stage = self.builds / 'Intermediates/Plugins/FAQ/Approved'
        self.assertEqual(json.loads((stage / 'catalog.json').read_text())['packs'][0]['id'], 'CONV-CINTER')
        self.assertEqual((stage / 'CONV-CINTER/RAG/faq.json').read_bytes(), source.read_bytes())
        (stage / 'CONV-CINTER/RAG/faq.json').write_text('tampered')
        with self.assertRaisesRegex(RuntimeError, 'hash mismatch'):
            lifecycle.test(self.repo, self.builds, scope='browser')

    def test_renaming_staged_authorized_source_fails_closed(self):
        self.faq('CONV-CINTER', 'public', 'approved')
        self.run_all()
        self.faq('CONV-CINTER', 'internal', 'starter-not-reviewed-against-rag')
        with self.assertRaisesRegex(RuntimeError, 'private'):
            lifecycle.test(self.repo, self.builds, scope='browser')
        self.assertEqual(self.run_all()['verified_packs'], 0)

    def test_public_without_review_cannot_be_staged(self):
        self.faq('CONV-CINTER', 'public', 'starter-not-reviewed-against-rag')
        with self.assertRaisesRegex(RuntimeError, 'lacks explicit review approval'):
            lifecycle.setup(self.repo, self.builds)

    def test_invalid_authored_conv_identity_is_rejected(self):
        source = self.repo / 'Templates/CONV-CINTER/RAG/faq.json'
        data = json.loads(source.read_text())
        data['conv_type'] = 'CONV-HOPE'
        source.write_text(json.dumps(data))
        with self.assertRaisesRegex(RuntimeError, 'Invalid CONV FAQ identity'):
            lifecycle.setup(self.repo, self.builds)

    def test_full_setup_invokes_owner_rag_producer_with_workspace_and_builds(self):
        from pipeline import production
        report = {'ok': True, 'completed': [{'name': 'topic-rags'}]}
        with mock.patch.object(production, 'execute', return_value=report) as execute:
            result = lifecycle.setup(self.repo, self.builds, scope='all', rag_topics=('cinter',))
        execute.assert_called_once_with('setup', self.builds, ('cinter',))
        self.assertEqual(result['owner_cutover'], {'ok': True, 'stages': 1})

    def test_full_setup_failure_does_not_write_successful_input_index(self):
        from pipeline import production
        with mock.patch.object(production, 'execute', side_effect=RuntimeError('rag failed')):
            with self.assertRaisesRegex(RuntimeError, 'rag failed'):
                lifecycle.setup(self.repo, self.builds, scope='all')
        self.assertFalse((self.builds / 'Intermediates/Plugins/source_index.json').exists())

    def test_rag_build_paths_reject_non_workspace(self):
        from importlib.util import spec_from_file_location, module_from_spec
        module_file = Path(__file__).resolve().parents[1] / 'RAG/build_paths.py'
        spec = spec_from_file_location('plugins_rag_paths', module_file)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        workspace = module.workspace_root(Path(__file__).resolve().parents[1])
        self.assertEqual(workspace, Path(__file__).resolve().parents[2])
        self.assertEqual(module.builds_root(workspace), workspace / 'Builds')
        with self.assertRaises(ValueError):
            module.builds_root(self.root / 'unrelated')

    def test_build_python_is_builds_local_and_reused_without_cinterenv(self):
        env_python = self.builds / 'Dependencies/Python/Plugins/bin/python'
        env_python.parent.mkdir(parents=True)
        env_python.write_bytes(b'python fixture')
        with mock.patch.object(lifecycle.subprocess, 'run') as run:
            self.assertEqual(lifecycle._build_python(self.builds, ('cinter',)), env_python)
        run.assert_not_called()  # Stdlib-only Cinter topic does not pip-install.
        with mock.patch.object(lifecycle.subprocess, 'run', return_value=mock.Mock(returncode=0)) as run:
            self.assertEqual(lifecycle._build_python(self.builds, ('craftmaster',)), env_python)
        run.assert_called_once_with([str(env_python), '-c', 'import openpyxl'], capture_output=True)

    def test_build_python_installs_workbook_dependency_only_in_builds(self):
        env_python = self.builds / 'Dependencies/Python/Plugins/bin/python'
        env_python.parent.mkdir(parents=True)
        env_python.write_bytes(b'python fixture')
        with mock.patch.object(lifecycle.subprocess, 'run', side_effect=[mock.Mock(returncode=1), mock.Mock(returncode=0)]) as run:
            self.assertEqual(lifecycle._build_python(self.builds, ('craftmaster',)), env_python)
        self.assertEqual(run.call_args_list[0].args[0], [str(env_python), '-c', 'import openpyxl'])
        self.assertEqual(run.call_args_list[1].args[0][:4], [str(env_python), '-m', 'pip', 'install'])
        self.assertIn('openpyxl==3.1.5', run.call_args_list[1].args[0])

    def add_generated_rag(self, conv='CONV-CINTER', count=2, corrupt=False):
        import hashlib
        path = self.builds / 'Templates/RAG/cinter'
        path.mkdir(parents=True, exist_ok=True)
        records = path / 'records.jsonl'
        records.write_text(''.join(json.dumps({'id': i, 'text': f'private note {i}'}) + '\n' for i in range(count)))
        digest = hashlib.sha256(records.read_bytes()).hexdigest()
        (path / 'manifest.json').write_text(json.dumps({
            'schema': 'cinterforge.rag.manifest.v1', 'topic_id': 'cinter', 'template_id': conv,
            'stand_in': False, 'record_count': count, 'records_file': 'records.jsonl',
            'sources_file': 'sources.json', 'records_sha256': 'bad' if corrupt else digest,
        }))
        (path / 'sources.json').write_text(json.dumps({'topic_id': 'cinter'}))
        return path

    def test_generated_rag_joins_review_pack_never_browser_stage(self):
        self.add_generated_rag(count=3)
        self.assertEqual(self.run_all()['verified_review_rags'], 1)
        review = self.builds / 'Intermediates/Plugins/FAQ/Review/CONV-CINTER/RAG'
        self.assertTrue((review / 'records.jsonl').is_file())
        self.assertEqual(json.loads((self.builds / 'Intermediates/Plugins/FAQ/Review/review-rags.json').read_text())['rags'][0]['record_count'], 3)
        self.assertFalse((self.builds / 'Intermediates/Plugins/FAQ/Approved/CONV-CINTER').exists())
        (review / 'records.jsonl').write_text('tampered')
        with self.assertRaisesRegex(RuntimeError, 'review hash mismatch'):
            lifecycle.test(self.repo, self.builds, scope='browser')

    def test_build_report_names_review_sources_instead_of_only_total(self):
        first = self.add_generated_rag(count=3)
        second = self.builds / 'Templates/RAG/hope'
        second.mkdir(parents=True)
        for name in ('records.jsonl', 'manifest.json', 'sources.json'):
            (second / name).write_bytes((first / name).read_bytes())
        records = second / 'records.jsonl'
        records.write_text(''.join(json.dumps({'id': i, 'text': f'internal {i}'}) + '\n' for i in range(5)))
        import hashlib
        manifest_file = second / 'manifest.json'
        manifest = json.loads(manifest_file.read_text())
        manifest.update(topic_id='hope', template_id='CONV-HOPE', record_count=5,
                        records_sha256=hashlib.sha256(records.read_bytes()).hexdigest())
        manifest_file.write_text(json.dumps(manifest))
        (second / 'sources.json').write_text(json.dumps({'topic_id': 'hope'}))
        report = lifecycle.build(self.repo, self.builds, scope='browser')
        self.assertEqual(report['rag_review_candidates'], 2)
        self.assertEqual(report['rag_records_for_review'], 8)
        self.assertEqual(report['rag_review_sources'], [
            {'id': 'CONV-CINTER', 'topic_id': 'cinter', 'record_count': 3},
            {'id': 'CONV-HOPE', 'topic_id': 'hope', 'record_count': 5},
        ])
        lifecycle.stage(self.repo, self.builds, scope='browser')
        self.assertEqual(lifecycle.test(self.repo, self.builds, scope='browser')['verified_review_rags'], 2)
        self.assertEqual(json.loads((self.builds / 'Intermediates/Plugins/FAQ/Approved/catalog.json').read_text())['packs'], [])

    def test_faq_approval_does_not_publish_unreviewed_rag(self):
        self.faq('CONV-CINTER', 'public', 'approved')
        self.add_generated_rag()
        result = self.run_all()
        self.assertEqual(result['verified_packs'], 1)
        self.assertEqual(result['verified_review_rags'], 1)
        self.assertFalse((self.builds / 'Intermediates/Plugins/FAQ/Built/CONV-CINTER/RAG/records.jsonl').exists())
        self.assertFalse((self.builds / 'Intermediates/Plugins/FAQ/Approved/CONV-CINTER/RAG/records.jsonl').exists())
        self.assertTrue((self.builds / 'Intermediates/Plugins/FAQ/Review/CONV-CINTER/RAG/records.jsonl').is_file())

    def test_corrupt_generated_rag_is_rejected_before_build(self):
        self.add_generated_rag(corrupt=True)
        with self.assertRaisesRegex(RuntimeError, 'hash mismatch'):
            lifecycle.build(self.repo, self.builds, scope='browser')

    def test_rag_review_output_is_reconciled_when_source_disappears(self):
        self.add_generated_rag()
        self.run_all()
        self.assertTrue((self.builds / 'Intermediates/Plugins/FAQ/Review/CONV-CINTER/RAG/records.jsonl').exists())
        shutil.rmtree(self.builds / 'Templates/RAG/cinter')
        self.assertEqual(self.run_all()['verified_review_rags'], 0)
        self.assertFalse((self.builds / 'Intermediates/Plugins/FAQ/Review/CONV-CINTER/RAG/records.jsonl').exists())

    def test_repeat_build_has_no_stale_packs(self):
        self.faq('CONV-CINTER', 'public', 'approved')
        self.run_all()
        self.faq('CONV-CINTER', 'public-review', 'starter-not-reviewed-against-rag')
        self.run_all()
        self.assertFalse((self.builds / 'Intermediates/Plugins/FAQ/Built/CONV-CINTER').exists())
        self.assertFalse((self.builds / 'Intermediates/Plugins/FAQ/Approved/CONV-CINTER').exists())
        self.assertTrue((self.builds / 'Intermediates/Plugins/FAQ/Review/CONV-CINTER').exists())




# Owner pipeline and RAG source acceptance.
PLUGIN_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = PLUGIN_ROOT.parent
sys.path.insert(0, str(PLUGIN_ROOT / 'RAG'))
from agatha import build_agatha_rag as agatha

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
                identity = (task['source'], phase)
                self.assertNotIn(identity, seen)
                seen.add(identity)
                self.assertFalse('CinterForgeServer/cf/build_cinterforge' in task['source'])

    def test_setup_does_not_require_deferred_creative_suite_source_catalog(self):
        production = load_production()
        tasks = production.plan('setup', WORKSPACE / 'Builds')
        self.assertNotIn('data-sources', [task['name'] for task in tasks])
        self.assertEqual([task['name'] for task in tasks], [
            'database-dependencies', 'assistant-source', 'template-source', 'acquisition',
            'assistant-rags', 'topic-rags', 'card-model',
        ])
        self.assertIn('--skip-registry-topics', tasks[5]['command'])
        self.assertEqual(tasks[0]['owner'], 'CinterForgeConverter')
        self.assertEqual(tasks[0]['command'][2], 'setup-databases')
        self.assertIn('prepare-catalog', tasks[-1]['command'])
        self.assertNotIn('prepare-builtins', tasks[-1]['command'])
        self.assertTrue((PLUGIN_ROOT / 'pipeline/setup/dataSources/data_sources.csv').is_file())

    def test_setup_routes_document_producers_to_verified_cinterenv(self):
        production = load_production()
        with tempfile.TemporaryDirectory() as tmp:
            builds = Path(tmp)
            archive = builds / 'CinterEnv.zip'
            tasks = production.plan('setup', builds)
            self.assertEqual([t['runtime'] for t in tasks],
                             ['host'] + ['Server CinterEnv'] * 5 + ['host'])
            with mock.patch.object(production.subprocess, 'run', return_value=mock.Mock(returncode=0)) as host, \
                 mock.patch.object(production, 'card_runtime', return_value=(archive, 'python/bin/cinter-python')) as select, \
                 mock.patch.object(production, '_extract_runtime') as extract, \
                 mock.patch.object(production, '_run_setup_task', return_value=0) as run:
                self.assertTrue(production.execute('setup', builds)['ok'])
                select.assert_called_once_with(builds, 'CinterEnv')
                self.assertEqual(extract.call_count, 1)
                self.assertEqual(host.call_count, 2)
                self.assertEqual([call.args[1].name for call in run.call_args_list],
                    ['external_assistant_sources.py', 'external_template_sources.py', 'run_acquisition.py',
                     'build_assistant_rags.py', 'build_all_rags.py'])
                self.assertTrue(all(call.args[0] == run.call_args_list[0].args[0] for call in run.call_args_list))
                self.assertFalse(extract.call_args.args[1].exists())

    def test_setup_isolated_python_resolves_owner_and_nested_imports(self):
        production = load_production()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'local_module.py').write_text('VALUE = 42\n')
            script = root / 'producer.py'
            script.write_text("import sys, subprocess, local_module\n"
                              "from cf.io.CinterIO import cinterforgeBuildsRootPath\n"
                              "assert local_module.VALUE == 42\n"
                              "assert sys.argv[1:] == ['--probe']\n"
                              "subprocess.run([sys.executable, '-B', '-c', 'import local_module; from cf.io import CinterIO; assert local_module.VALUE == 42'], check=True)\n")
            self.assertEqual(production._run_setup_task((Path(sys.executable), production._runtime_environment(root)), script, ['--probe']), 0)

    def test_build_calls_canonical_asset_owner_once_without_nested_setup(self):
        production = load_production()
        tasks = production.plan('build', WORKSPACE / 'Builds')
        self.assertEqual([task['name'] for task in tasks], ['database-products', 'if-project-products', 'card-and-pack-assets', 'content-pack-galleries'])
        self.assertEqual(tasks[0]['owner'], 'CinterForgeConverter')
        tasks = tasks[1:]
        self.assertEqual(tasks[0]['runtime'], 'Server RuntimeEnv')
        self.assertEqual(tasks[0]['command'][2], 'build')
        self.assertIn('Tools/InteractiveFiction/build_projects.py', tasks[0]['source'])
        tasks = tasks[1:]
        self.assertIn('--skip-rags', tasks[0]['command'])
        self.assertNotIn('--skip-packs', tasks[0]['command'])
        self.assertNotIn('--skip-mods', tasks[0]['command'])

    def test_stale_server_receipt_blocks_before_database_build(self):
        production = load_production()
        with tempfile.TemporaryDirectory() as tmp:
            builds = Path(tmp)
            with mock.patch.object(production, 'card_runtime', side_effect=RuntimeError('Stale Server Test receipt')), \
                 mock.patch.object(production.subprocess, 'run') as host:
                with self.assertRaisesRegex(RuntimeError, 'Stale Server Test receipt'):
                    production.execute('build', builds)
                host.assert_not_called()

    def test_missing_content_template_blocks_before_database_build(self):
        production = load_production()
        with tempfile.TemporaryDirectory() as tmp:
            builds = Path(tmp)
            with mock.patch.object(production, 'card_runtime', return_value=(builds / 'RuntimeEnv.zip', 'python/bin/cinter-python')), \
                 mock.patch.object(production, '_extract_runtime'), \
                 mock.patch.object(production.subprocess, 'run') as host, \
                 mock.patch.object(production, '_run_runtime_task') as runtime:
                with self.assertRaisesRegex(RuntimeError, 'Missing authored PACK-CONTENT-Template.svg'):
                    production.execute('build', builds)
                host.assert_not_called()
                runtime.assert_not_called()

    def test_if_project_failure_stops_card_build_and_cleans_runtime(self):
        production = load_production()
        with tempfile.TemporaryDirectory() as tmp:
            builds = Path(tmp)
            archive = builds / 'RuntimeEnv.zip'
            template = builds / 'Templates/SVG/Content/PACK-CONTENT-Template.svg'
            template.parent.mkdir(parents=True)
            template.write_text('<svg/>')
            with mock.patch.object(production.subprocess, 'run', return_value=mock.Mock(returncode=0)), \
                 mock.patch.object(production, 'card_runtime', return_value=(archive, 'python/bin/cinter-python')), \
                 mock.patch.object(production, '_extract_runtime') as extract, \
                 mock.patch.object(production, '_run_runtime_task', return_value=23) as run:
                with self.assertRaisesRegex(RuntimeError, "if-project-products.*23"):
                    production.execute('build', builds)
                self.assertEqual(run.call_count, 1)
                self.assertEqual(run.call_args.args[1].name, 'build_projects.py')
                self.assertFalse(extract.call_args.args[1].exists())
                report = json.loads((builds / 'Intermediates/Plugins/OwnerCutover/build.json').read_text())
                self.assertEqual(report['remaining'], ['card-and-pack-assets', 'content-pack-galleries'])

    def test_if_project_build_and_cards_share_one_runtime(self):
        production = load_production()
        with tempfile.TemporaryDirectory() as tmp:
            builds = Path(tmp)
            archive = builds / 'RuntimeEnv.zip'
            template = builds / 'Templates/SVG/Content/PACK-CONTENT-Template.svg'
            template.parent.mkdir(parents=True)
            template.write_text('<svg/>')
            with mock.patch.object(production.subprocess, 'run', return_value=mock.Mock(returncode=0)), \
                 mock.patch.object(production, 'card_runtime', return_value=(archive, 'python/bin/cinter-python')), \
                 mock.patch.object(production, '_extract_runtime') as extract, \
                 mock.patch.object(production, '_run_runtime_task', return_value=0) as run:
                result = production.execute('build', builds)
                self.assertTrue(result['ok'])
                self.assertEqual(extract.call_count, 1)
                self.assertEqual([call.args[1].name for call in run.call_args_list],
                                 ['build_projects.py', 'generate_build_assets.py', 'build_content_packs.py'])
                self.assertTrue(all(call.args[0] == run.call_args_list[0].args[0] for call in run.call_args_list))
                self.assertFalse(extract.call_args.args[1].exists())

    def test_runtime_cleanup_removes_late_macos_metadata(self):
        production = load_production()
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp) / 'runtime-producer-test'
            scratch.mkdir()
            (scratch / 'runtime.bin').write_bytes(b'runtime')
            original_rmdir = os.rmdir
            injected = False

            def rmdir(path, *args, **kwargs):
                nonlocal injected
                if Path(path) == scratch and not injected:
                    injected = True
                    (scratch / '.DS_Store').write_bytes(b'finder')
                    (scratch / '._runtime.bin').write_bytes(b'appledouble')
                    raise OSError(errno.ENOTEMPTY, 'Directory not empty', str(path))
                return original_rmdir(path, *args, **kwargs)

            with mock.patch.object(os, 'rmdir', side_effect=rmdir):
                production._remove_runtime_scratch(scratch)
            self.assertTrue(injected)
            self.assertFalse(scratch.exists())

    def test_runtime_cleanup_reports_unexpected_late_files(self):
        production = load_production()
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp) / 'runtime-producer-test'
            scratch.mkdir()
            original_rmdir = os.rmdir
            injected = False

            def rmdir(path, *args, **kwargs):
                nonlocal injected
                if Path(path) == scratch and not injected:
                    injected = True
                    (scratch / 'active-worker.log').write_text('unexpected writer')
                    raise OSError(errno.ENOTEMPTY, 'Directory not empty', str(path))
                return original_rmdir(path, *args, **kwargs)

            with mock.patch.object(os, 'rmdir', side_effect=rmdir):
                with self.assertRaisesRegex(OSError, 'remaining entries: active-worker.log'):
                    production._remove_runtime_scratch(scratch)
            self.assertTrue((scratch / 'active-worker.log').is_file())

    def test_if_producers_resolve_without_server_source_checkout(self):
        # Model the RuntimeEnv source payload (not a native executable archive).
        # Plugins owns only pack code, and the fixture contains no Server checkout.
        source = PLUGIN_ROOT / 'Tools/InteractiveFiction'
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            local = workspace / 'CinterForgePlugins/Tools/InteractiveFiction'
            shutil.copytree(source, local)
            self.assertFalse((local / 'cf').exists())
            self.assertFalse((local / 'ServerSDK').exists())
            self.assertFalse((workspace / 'CinterForgeServer').exists())
            builds = workspace / 'Builds'
            projects = workspace / 'Projects'
            projects.mkdir()
            toolchain = builds / 'Intermediates/Plugins/runtime-fixture/python/iftoolchain'
            server = toolchain / 'CinterForgeServer'
            original = WORKSPACE / 'CinterForgeServer'
            for sub in ('cf/ifserver', 'cf/io', 'cf/imaging',
                        'cf/build_cinterforge/interactiveFiction',
                        'cf/build_cinterforge/runtime', 'cf/build_cinterforge/common',
                        'cf/build_cinterforge/input', 'cf/build_cinterforge/publishing'):
                shutil.copytree(original / sub, server / sub,
                                ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.DS_Store', '.git'),
                                copy_function=os.link)
            for relative in ('cf/__init__.py', 'cf/runtime/if_runtime.py',
                             'ServerSDK/Common/InteractiveFiction/StoryEntities.py'):
                target = server / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original / relative, target)
            shutil.copy2(original / 'ServerSDK/Common/InteractiveFiction/if_titles.json',
                         server / 'cf/runtime/if_titles.json')
            (toolchain / 'Tools').mkdir()
            (toolchain / 'Tools/manifest.json').write_text('{}')
            code = """
import sys
from pathlib import Path
local, workspace, builds, projects, toolchain = map(Path, sys.argv[1:])
sys.path.insert(0, str(local))
import build_projects
server = build_projects.configure(builds, toolchain)
from cf.io.CinterIO import cinterforgeSourceRootPath, cinterforgeBuildsRootPath
from cf.ifserver.data.project_paths import story_root
from cf.build_cinterforge.interactiveFiction import lifecycle
from cf.ifserver.maintenance import update_data, solution_validation
from cf.build_cinterforge.common.input_csv import family_exists
from pack_producers import build_if_packs, stage_if_story_products, terminal_play
from pack_producers import build_if_story_pack_bundle, build_if_product_bundle, if_starter_resource_sync
from pack_producers.thumbnails import sync_authored_thumbnails
assert build_projects.WORKSPACE == workspace
assert cinterforgeSourceRootPath() == server
assert cinterforgeBuildsRootPath() == builds
assert story_root() == projects
assert build_if_packs._registry(workspace)
assert stage_if_story_products._registry(server)
assert family_exists(server / 'cf/build_cinterforge/input/Interactive Fiction.csv')
for module in (lifecycle, update_data, solution_validation):
    assert Path(module.__file__).is_relative_to(server), module.__file__
for module in (build_if_packs, stage_if_story_products, terminal_play, build_if_story_pack_bundle,
               build_if_product_bundle, if_starter_resource_sync):
    assert Path(module.__file__).is_relative_to(local / 'pack_producers'), module.__file__
# Use real local Pack archive generation and verify a changed authored asset
# changes the archive. This is not a compiler or native environment test.
project = projects / 'STORY-Fixture'
for name in ('Runtime', 'Story', 'Style', 'Media'):
    (project / 'Game' / name).mkdir(parents=True)
(project / 'Game/index.html').write_text('<html>Fixture</html>')
(project / 'Game/Story/story.json').write_text('{}')
art = workspace / 'CinterForgePlugins/Assistants/Agatha Assistant/Packs/STORY-Fixture/thumbnail.png'
art.parent.mkdir(parents=True)
art.write_bytes(b'original artwork')
assert sync_authored_thumbnails(workspace, projects) == [project / 'thumbnail.png']
assert (project / 'thumbnail.png').read_bytes() == b'original artwork'
starter = builds / 'Starter'; starter.mkdir(parents=True)
out = builds / 'Packs'
repository = project / 'Source/Repository/fixture'
(repository / '.git').mkdir(parents=True)
(repository / '.git/index').write_bytes(b'local checkout metadata')
(repository / 'story.inf').write_text('authored source')
worktree = repository.parent / 'worktree'
worktree.mkdir()
(worktree / '.git').write_text('gitdir: local-only')
# Preserve the complete, payload-bearing reward JPEG in the ordinary
# Project closure. A filename containing # is a literal archive member.
reward = project / 'Source/Media/Things/token/TEST01EXPC20261221THING#1en.jpg'
reward.parent.mkdir(parents=True)
reward.write_bytes(b'\\xff\\xd8\\xfffixture-jpeg-with-payload\\xff')
first = build_if_story_pack_bundle.build(projects, starter, out)
build_if_story_pack_bundle.validate_bundle(out)
import tarfile
with tarfile.open(out / 'STORY-Fixture.tar.gz') as archive:
    members = archive.getnames()
    assert not any('.git' in Path(name).parts for name in members)
    assert 'STORY-Fixture/Source/Repository/fixture/story.inf' in members
    reward_member = 'STORY-Fixture/' + reward.relative_to(project).as_posix()
    assert archive.extractfile(reward_member).read() == reward.read_bytes()
(repository / '.git/index').write_bytes(b'changed checkout metadata')
second = build_if_story_pack_bundle.build(projects, starter, out)
assert first['archives'][0]['sha256'] == second['archives'][0]['sha256']
(project / 'Game/Story/story.json').write_text('{"changed":true}')
third = build_if_story_pack_bundle.build(projects, starter, out)
assert first['archives'][0]['sha256'] != third['archives'][0]['sha256']
build_if_story_pack_bundle.validate_bundle(out)
"""
            env = os.environ.copy()
            env.update(CINTERFORGE_PROJECTS_ROOT=str(projects))
            result = subprocess.run([sys.executable, '-B', '-I', '-c', code, str(local),
                                     str(workspace), str(builds), str(projects), str(toolchain)],
                                    cwd=workspace, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            # Same sealed toolchain, but authoring Python must now be imported
            # from the real sibling in local dev. Do not resolve Tools from it.
            dev_server = workspace / 'CinterForgeServer'
            shutil.copytree(server, dev_server, copy_function=os.link)
            shutil.copy2(original / 'CinterCore.py', dev_server / 'CinterCore.py')
            dev_code = """
import sys, os
from pathlib import Path
from unittest.mock import patch
local, workspace, builds, toolchain = map(Path, sys.argv[1:])
sys.path.insert(0, str(local))
import build_projects
server = build_projects.configure(builds, toolchain)
from cf.io.CinterIO import cinterforgeSourceRootPath, cinterforgeBuildsRootPath
from cf.build_cinterforge.interactiveFiction import lifecycle, build_if_inform_toolchain
from pack_producers import build_if_story_pack_bundle
assert server == workspace / 'CinterForgeServer'
assert cinterforgeSourceRootPath() == server
assert cinterforgeBuildsRootPath() == builds
assert Path(lifecycle.__file__).is_relative_to(server)
assert Path(os.environ['CINTERFORGE_IF_BROWSER_CODE_ROOT']).is_relative_to(toolchain)
tools = toolchain / 'Tools'
with patch.object(lifecycle, 'native_target', return_value=('mac', 'arm64')), \
     patch.object(lifecycle, '_validate_tools', return_value={'home': tools / 'Inform7', 'dot': tools / 'bin/dot'}) as check, \
     patch.object(build_if_inform_toolchain, 'require_standalone_inform6', return_value=tools / 'bin/inform6') as inform6, \
     patch.object(lifecycle, '_validate_source_backed_release_readiness'), \
     patch.object(build_if_story_pack_bundle, 'validate_bundle'):
    build_projects.execute('stage', builds, server)
    check.assert_called_once_with(tools, 'mac', 'arm64')
    inform6.assert_called_once_with(tools, 'mac')
os.environ.pop('CINTERFORGE_LOCAL_DEV')
try:
    cinterforgeSourceRootPath()
except RuntimeError as exc:
    assert 'Invalid packaged IF toolchain root' in str(exc)
else:
    raise AssertionError('Release must reject mixed source/toolchain origins')
"""
            env['CINTERFORGE_LOCAL_DEV'] = '1'
            result = subprocess.run([sys.executable, '-B', '-I', '-c', dev_code, str(local),
                                     str(workspace), str(builds), str(toolchain)],
                                    cwd=workspace, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_local_if_build_reuses_server_production_and_plugins_pack_receipts(self):
        # Use the real receipt implementation and exact-content fingerprints,
        # but replace native compiler/packaging actions with controlled files.
        code = r"""
import sys, os
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
source, server, scratch = map(Path, sys.argv[1:])
sys.path[:0] = [str(source), str(server)]
import build_projects as b
from cf.build_cinterforge.interactiveFiction import lifecycle as i, build_if_inform_toolchain
from pack_producers import build_if_packs, stage_if_story_products, build_if_product_bundle, build_if_story_pack_bundle, if_starter_resource_sync
builds = scratch/'Builds'; root = builds/'InteractiveFiction'
starter = root/'Intermediates/Interactive Fiction Starter Pack'; starter.mkdir(parents=True)
workspace = scratch/'Source'; workspace.mkdir()
recipe = workspace/'IF'; recipe.mkdir(); (recipe/'build_projects.py').write_text('recipe')
product = root/'result.json'

def extracted(name, contents):
    runtime = scratch/name/'Tools'; browser = scratch/name/'Code'
    runtime.mkdir(parents=True); browser.mkdir(parents=True)
    (browser/'entry.html').write_text(contents)
    for component in ('Glulxe', 'Dialogue'):
        directory = runtime/component; directory.mkdir()
        (directory/'runtime.js').write_text(component)
    return runtime, browser

first, first_browser = extracted('extract-a', 'browser bytes')
second, second_browser = extracted('extract-b', 'browser bytes')
third, third_browser = extracted('extract-c', 'changed browser bytes')

def stage(*_):
    product.write_text('verified package')

with ExitStack() as stack:
    stack.enter_context(patch.object(b, 'SOURCE', recipe))
    stack.enter_context(patch.object(b, 'WORKSPACE', workspace))
    stack.enter_context(patch.object(i, 'native_target', return_value=('mac', 'arm64')))
    stack.enter_context(patch.object(i, '_validate_tools', side_effect=lambda path, *_: {'home': path/'Inform7', 'dot': path/'bin/dot'}))
    stack.enter_context(patch.object(build_if_inform_toolchain, 'require_standalone_inform6', side_effect=lambda path, *_: path/'bin/inform6'))
    shared = stack.enter_context(patch.object(i, 'ensure_story_production'))
    direct = stack.enter_context(patch.object(b, 'run_runtime'))
    stack.enter_context(patch.object(i, '_pack_signature', return_value=['same verified catalog', 'current recipes']))
    stack.enter_context(patch.object(i, '_pack_outputs', side_effect=lambda h: i.build_signature([product], h, required=True)))
    generate = stack.enter_context(patch.object(stage_if_story_products, 'stage', side_effect=stage))
    pack = stack.enter_context(patch.object(build_if_packs, 'build'))
    stack.enter_context(patch.object(b, 'stage_runtime'))
    stack.enter_context(patch.object(build_if_product_bundle, 'stage_shared_browser_runtime'))
    stack.enter_context(patch.object(build_if_product_bundle, 'validate', return_value={'verified': True}))
    stack.enter_context(patch.object(build_if_story_pack_bundle, 'build'))
    stack.enter_context(patch.object(build_if_story_pack_bundle, 'validate_bundle'))
    stack.enter_context(patch.object(if_starter_resource_sync, 'build'))
    stack.enter_context(patch.dict(os.environ, {'CINTERFORGE_LOCAL_DEV': '1', 'CINTERFORGE_ROOT': str(scratch/'Native')}))
    for tools, browser, count in [(first, first_browser, 1), (second, second_browser, 1), (third, third_browser, 2)]:
        os.environ.update(CINTERFORGE_IF_RUNTIME_ROOT=str(tools), CINTERFORGE_IF_BROWSER_CODE_ROOT=str(browser))
        b.execute('build', builds, server)
        assert generate.call_count == pack.call_count == count
    product.unlink()
    b.execute('build', builds, server)
    assert generate.call_count == pack.call_count == 3
    assert shared.call_count == 4
    direct.assert_not_called()
    # A distributed, sealed RuntimeEnv does not need the developer receipt API.
    os.environ.pop('CINTERFORGE_LOCAL_DEV')
    b.execute('build', builds, server)
    assert direct.call_count == 2
    assert shared.call_count == 4
    assert generate.call_count == pack.call_count == 4
"""
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, '-B', '-I', '-c', code,
                                     str(PLUGIN_ROOT/'Tools/InteractiveFiction'),
                                     str(WORKSPACE/'CinterForgeServer'), tmp],
                                    cwd=WORKSPACE, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_explicit_svg_entrypoint_loads_without_retired_psd_imports(self):
        import subprocess
        import sys

        script = PLUGIN_ROOT / 'Tools/generate_assistant_assets.py'
        result = subprocess.run(
            [sys.executable, '-B', str(script), '--help'],
            cwd=WORKSPACE, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--templates-only', result.stdout)

    def test_templates_only_does_not_run_pack_or_setup_producers(self):
        import sys
        from unittest.mock import patch

        sys.path.insert(0, str(PLUGIN_ROOT / 'pipeline' / 'build'))
        from assets import generate_build_assets as assets

        with patch.object(assets, 'generate_template_cards') as render, \
             patch.object(assets, 'validate_canonical_svg_templates') as validate, \
             patch.object(assets, 'stage_assistant_game_catalogs') as games, \
             patch.object(assets, 'generate_packs') as packs, \
             patch.object(assets, 'generate_mod_cards') as mods:
            self.assertEqual(assets.main(['--repo-root', str(WORKSPACE), '--templates-only']), 0)
            render.assert_called_once_with(WORKSPACE, only_templates=set(), force_templates=set())
            validate.assert_called_once_with(WORKSPACE)
            games.assert_not_called()
            packs.assert_not_called()
            mods.assert_not_called()

    def test_registry_entrypoint_resolves_real_sibling_owners(self):
        import subprocess
        import sys

        script = PLUGIN_ROOT / 'pipeline/setup/registry/create_registry.py'
        result = subprocess.run(
            [sys.executable, '-B', str(script), '--help'],
            cwd=WORKSPACE, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--no-upload', result.stdout)
        self.assertIn('--source-root', result.stdout)

    def test_pokemon_registry_generation_only_refreshes_prices_on_request(self):
        import asyncio
        import csv
        from types import ModuleType, SimpleNamespace
        from pipeline.setup.registry import create_registry

        # Isolate the actual Pokemon producer from unrelated image and Excel
        # dependencies: the test exercises the real CSV and cache reader.
        shared_uci = ModuleType('cf.io.CinterUCI')
        shared_uci.UCI = shared_uci.CardInfo = shared_uci.write_all_values = mock.Mock()
        spec = importlib.util.spec_from_file_location(
            'pokemon_price_acceptance', PLUGIN_ROOT / 'pipeline/setup/registry/pokemon.py')
        pokemon = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {'cf.io.CinterUCI': shared_uci,
                                            'dload': ModuleType('dload')}):
            spec.loader.exec_module(pokemon)

        parser = create_registry.build_parser()
        scheduled = parser.parse_args(['--scheduled_update', 'True'])
        create_registry.apply_scheduled_update_defaults(scheduled)
        cases = [
            ('setup', parser.parse_args(['--no-upload', 'True']), False, False),
            ('force-local', parser.parse_args(['--force', 'True']), False, False),
            ('explicit-false', parser.parse_args(['--update_pokemon_prices', 'False']), False, False),
            ('explicit-refresh', parser.parse_args(['--update_pokemon_prices']), True, False),
            ('scheduled', scheduled, True, True),
        ]
        with tempfile.TemporaryDirectory(prefix='pokemon-prices-') as temp:
            root = Path(temp)
            cache = root / 'prices.jsonl'
            cache.write_text(json.dumps({'id': 'base1-1', 'tcgplayer': {
                'updatedAt': '2026/12/01', 'prices': {'normal': {'low': 2.5}}}}) + '\n')
            sets = [{'id': 'base1', 'name': 'Base', 'releaseDate': '1999/01/09',
                     'cards': [{'id': 'base1-1', 'name': 'Test Card', 'number': '1'}]}]
            for name, args, refresh, force in cases:
                with self.subTest(name=name), \
                     mock.patch.object(pokemon, 'my_registry_folder', str(root)), \
                     mock.patch.object(pokemon, 'POKEMON_PRICE_CACHE_JSONL', str(cache)), \
                     mock.patch.object(pokemon, '_pokemon_source_sets_with_cards', return_value=sets), \
                     mock.patch.object(pokemon, 'parse_pokemon', new=mock.AsyncMock(return_value=[])), \
                     mock.patch.object(pokemon, '_write_pokemon_excel_files'), \
                     mock.patch.object(pokemon, 'update_pokemon_price_cache_from_api') as updater:
                    asyncio.run(pokemon.Pokemon(args).generate_excel(SimpleNamespace(machineName='test')))
                    if refresh:
                        updater.assert_called_once_with(force=force, page_size=250)
                    else:
                        updater.assert_not_called()
                    with (root / 'POKEMN/Prices.csv').open(newline='') as stream:
                        prices = list(csv.DictReader(stream))
                    self.assertEqual(len(prices), 1)
                    self.assertEqual(prices[0]['Price'], '2.50')
                    self.assertTrue((root / 'POKEMN/Cards.csv').is_file())

    def test_registry_cron_uses_native_logs_and_current_producer(self):
        import shlex
        with tempfile.TemporaryDirectory(prefix='registry-log-') as temp:
            native = Path(temp) / 'Application Support' / 'CinterForge'
            env = dict(os.environ, CINTERFORGE_ROOT=str(native),
                       PYTHONDONTWRITEBYTECODE='1')
            script = PLUGIN_ROOT / 'pipeline/setup/registry/create_registry.py'
            code = ('import sys; sys.path.insert(0, sys.argv[1]); '
                    'from pipeline.setup.registry.create_registry import _cron_line_for_registry_update; '
                    'print(_cron_line_for_registry_update())')
            result = subprocess.run([sys.executable, '-B', '-c', code, str(PLUGIN_ROOT)],
                                    env=env, cwd=WORKSPACE, capture_output=True, text=True, check=True)
            log = native / 'Logs/CinterForgePlugins/Registry/registry_cron.log'
            self.assertIn(str(script), result.stdout)
            self.assertIn(shlex.quote(str(log)), result.stdout)
            self.assertTrue(log.parent.is_dir())
            self.assertNotIn('CIIData', result.stdout)

    def test_minecraft_datagen_writes_logs_outside_builds(self):
        from craftmaster import build_minecraft_rag as minecraft
        import xml.etree.ElementTree as ET
        with tempfile.TemporaryDirectory(prefix='rag-log-') as temp:
            root = Path(temp)
            native = root / 'Application Support' / 'CinterForge'
            runtime = root / 'Builds/CraftMaster/Minecraft'
            output = root / 'Builds/RAG/minecraft/datagen'
            with mock.patch.dict(os.environ, {'CINTERFORGE_ROOT': str(native)}):
                log_dir = minecraft.logs_root(WORKSPACE) / 'Minecraft'
                def java(command, *, cwd, stdout, stderr, text):
                    self.assertEqual(cwd, runtime)
                    self.assertEqual(Path(stdout.name).parent, log_dir)
                    config = runtime / 'CinterForge-datagen-log4j2.xml'
                    self.assertIn('-Dlog4j.configurationFile=' + config.as_uri(), command)
                    self.assertEqual([app.tag for app in ET.parse(config).find('Appenders')], ['Console'])
                    stdout.write('native tool output')
                    (output / 'generated.json').write_text('{}')
                    return subprocess.CompletedProcess(command, 0)
                with mock.patch.object(minecraft.subprocess, 'run', side_effect=java):
                    self.assertTrue(minecraft.run_datagen('java', root/'server.jar', output,
                                                          runtime_root=runtime, log_dir=log_dir))
            self.assertEqual((log_dir/'datagen_attempt_1.log').read_text(), 'native tool output')
            self.assertFalse(list((root/'Builds').rglob('*.log')))

    def test_rag_cache_uses_actual_server_transport(self):
        import subprocess
        import sys
        from unittest.mock import patch

        script = PLUGIN_ROOT / 'pipeline/setup/provenance/generated_product_cache.py'
        spec = importlib.util.spec_from_file_location('plugins_generated_product_cache', script)
        cache = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cache)
        helper = cache._sync_script(WORKSPACE)
        self.assertEqual(helper, WORKSPACE / 'CinterForgeServer/cf/build_cinterforge/publishing/cloudflare_r2_sync.py')
        result = subprocess.run([sys.executable, '-B', str(helper), '--help'],
                                cwd=WORKSPACE, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('download-sync', result.stdout)
        with patch.object(cache.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, ['sync'])) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                cache._run_sync(repo_root=WORKSPACE, mode='download-sync',
                                local=WORKSPACE / 'Builds', product='rag-test', fingerprint='test')
            command = run.call_args.args[0]
            self.assertEqual(command[1], str(helper))
            self.assertTrue(run.call_args.kwargs['check'])
            self.assertNotIn('--allow-upload', command)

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



def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def mixed_catalog(tmp_path):
    (tmp_path / 'CinterForgePlugins').mkdir()
    catalog = agatha.story_catalog(tmp_path)
    catalog.parent.mkdir(parents=True)
    graph = catalog.parent / 'Graphs' / 'STORY-Legacy' / 'canonical_graph.json'
    graph.parent.mkdir(parents=True)
    graph.write_text(json.dumps({'zmachine': {'version': 3}, 'nodes': [
        {'id': 'obj-1', 'type': 'object', 'name': 'Lamp', 'object_number': 1}], 'edges': []}))
    items = [{'story_id': 'STORY-Legacy', 'title': 'Legacy',
              'canonical_graph_relative_path': graph.relative_to(catalog.parent).as_posix()}]
    for sid in ('STORY-CraftMaster-University', 'STORY-Dracula', 'STORY-Lets-All-Go-to-the-Lobby'):
        # Exercise the real sealed Story payloads shipped in the uploaded Projects.
        from cf.ifserver.data.project_paths import story_root
        source = story_root() / sid / 'Game' / 'Story'
        receipt = json.loads((source / 'candidate.json').read_text())
        identity = digest(source / 'candidate.json')
        item = {'story_id': sid, 'title': sid, 'runtime_format': '.ulx',
                'source_candidate': identity, 'source_sha256': receipt['source_sha256'],
                'sha256': receipt['files']['reference.ulx']}
        for path in agatha.story_inputs(tmp_path, item):
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / path.name, path)
        items.append(item)
    catalog.write_text(json.dumps({'items': items}))
    return tmp_path, items


def test_mixed_catalog_produces_all_story_records(mixed_catalog):
    repo, items = mixed_catalog
    out = repo / 'output'
    assert agatha.main(['--repo-root', str(repo), '--out-root', str(out)]) == 0
    rows = [json.loads(line) for line in (out / 'records.jsonl').read_text().splitlines()]
    assert {row['story_id'] for row in rows if 'story_id' in row} == {item['story_id'] for item in items}
    assert any(row['id'] == 'STORY-Legacy:node:obj-1' for row in rows)
    assert any(row['id'] == 'STORY-Lets-All-Go-to-the-Lobby:entity:room:lobby' for row in rows)
    assert any(row['id'].startswith('STORY-CraftMaster-University:rule:') for row in rows)
    sources = json.loads((out / 'sources.json').read_text())['stories']
    assert len(sources) == 4
    assert len({row['id'] for row in rows}) == len(rows)
    assert all('source_candidate' in row for row in rows if row.get('story_id') in {item['story_id'] for item in items[1:]})


def test_fingerprint_includes_exact_evidence(mixed_catalog):
    repo, items = mixed_catalog
    paths = agatha.fingerprint_inputs(repo)
    assert len(paths) == 8
    assert set(paths) == {agatha.story_catalog(repo), *(p for item in items for p in agatha.story_inputs(repo, item))}
    assert all(path.is_file() for path in paths)
    from build_all_rags import _topic_source_paths, _load_topic_catalog
    from unittest.mock import patch
    rag_root = PLUGIN_ROOT / 'RAG'
    mapping = _load_topic_catalog(rag_root)['agatha']
    with patch('build_all_rags._repo_root_from', return_value=repo):
        selected = _topic_source_paths(rag_root, 'agatha', mapping)
    assert set(paths).issubset(selected)
    assert not any('Models' in str(path) for path in selected)


def test_corrupt_semantic_fails(mixed_catalog):
    repo, items = mixed_catalog
    _, semantic = agatha.story_inputs(repo, items[1])
    semantic.write_text('{}')
    with pytest.raises(RuntimeError, match='semantic integrity mismatch'):
        agatha.main(['--repo-root', str(repo), '--out-root', str(repo / 'output')])
    assert not (repo / 'output').exists()


def test_no_glulx_graph_fallback(mixed_catalog):
    repo, items = mixed_catalog
    bad = dict(items[1], source_candidate=None, canonical_graph_relative_path='Graphs/legacy.json')
    with pytest.raises(RuntimeError, match='invalid Glulx source candidate'):
        agatha.story_inputs(repo, bad)


if __name__ == '__main__':
    unittest.main()
