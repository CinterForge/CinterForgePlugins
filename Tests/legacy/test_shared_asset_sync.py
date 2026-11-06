from __future__ import annotations
import hashlib, importlib.util, json, os, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

HERE=Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path: sys.path.insert(0,str(HERE))

spec=importlib.util.spec_from_file_location('product_asset_sync_tested',HERE/'orchestration/product_asset_sync.py')
product=importlib.util.module_from_spec(spec); spec.loader.exec_module(product)

update_data_spec=importlib.util.spec_from_file_location('update_data_pipeline_tested',HERE/'orchestration/update_data_pipeline.py')
update_data=importlib.util.module_from_spec(update_data_spec); update_data_spec.loader.exec_module(update_data)
update_artwork_spec=importlib.util.spec_from_file_location('update_artwork_pipeline_tested',HERE/'assets/update_artwork_pipeline.py')
update_artwork=importlib.util.module_from_spec(update_artwork_spec); update_artwork_spec.loader.exec_module(update_artwork)

class SharedAssetSetupTests(unittest.TestCase):
    def test_product_download_invokes_shared_python_sync(self):
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td)/'CinterForge'; script=repo/'CinterForgeServer/cf/build_cinterforge/assets/shared_asset_sync.py'; script.parent.mkdir(parents=True); script.write_text('# stub')
            config=Path(td)/'config.json'; config.write_text('{}')
            with patch.object(product,'_run',return_value=0) as run:
                product.download_shared_assets(repo,config)
            args=run.call_args.args[0]
            self.assertEqual(args[1],str(script)); self.assertIn('download',args); self.assertIn('--repo-root',args); self.assertIn('--config',args)

    def test_product_download_fails_loudly_when_shared_merge_fails(self):
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td)/'CinterForge'; script=repo/'CinterForgeServer/cf/build_cinterforge/assets/shared_asset_sync.py'; script.parent.mkdir(parents=True); script.write_text('# stub')
            config=Path(td)/'config.json'; config.write_text('{}')
            with patch.object(product,'_run',return_value=7):
                with self.assertRaises(RuntimeError): product.download_shared_assets(repo,config)


    def test_product_publish_invokes_shared_python_sync(self):
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td)/'CinterForge'; script=repo/'CinterForgeServer/cf/build_cinterforge/assets/shared_asset_sync.py'; script.parent.mkdir(parents=True); script.write_text('# stub')
            config=Path(td)/'config.json'; config.write_text('{}')
            publish_env={'CINTERFORGE_CLOUDFLARE_UPLOADS_ALLOWED':'1'}
            with patch.object(product,'_run',return_value=0) as run:
                product.publish_shared_assets(repo,config,no_publish=False,env=publish_env)
            args=run.call_args.args[0]
            self.assertEqual(args[1],str(script)); self.assertIn('publish',args); self.assertIn('--repo-root',args); self.assertIn('--config',args)
            self.assertEqual(run.call_args.kwargs.get('env'),publish_env)

    def test_product_assets_publish_uses_complete_shared_publish_command(self):
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td)/'CinterForge'; script=repo/'CinterForgeServer/cf/build_cinterforge/assets/shared_asset_sync.py'; script.parent.mkdir(parents=True); script.write_text('# stub')
            config=Path(td)/'config.json'; config.write_text('{}')
            publish_env={'CINTERFORGE_CLOUDFLARE_UPLOADS_ALLOWED':'1'}
            with patch.object(product,'_run',return_value=0) as run:
                product.publish_shared_assets(repo,config,no_publish=False,env=publish_env)
            args=run.call_args.args[0]
            self.assertEqual(args[1],str(script)); self.assertEqual(args[2],'publish')
            self.assertIn('--repo-root',args); self.assertIn('--config',args)


    def test_product_publish_no_publish_never_invokes_shared_sync(self):
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td)/'CinterForge'; config=Path(td)/'config.json'; config.write_text('{}')
            with patch.object(product,'_run') as run:
                product.publish_shared_assets(repo,config,no_publish=True,env={'CINTERFORGE_CLOUDFLARE_UPLOADS_ALLOWED':'1'})
            run.assert_not_called()


    def test_assets_only_publish_calls_only_shared_assets(self):
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td)/'CinterForge'; repo.mkdir()
            config=Path(td)/'config.json'; config.write_text('{}')
            blocked=[
                'publish_usdz',
                'publish_examples',
                'publish_source_templates',
                'publish_template_rags',
                'publish_generated_templates',
                'publish_pack_model_payload_cards',
            ]
            patches=[patch.object(product,name) for name in blocked]
            mocks=[cm.start() for cm in patches]
            try:
                with patch.object(product,'publish_shared_assets') as shared, patch.object(product,'_setup_uploads_disabled',return_value=False):
                    rc=product.main(['publish-assets','--repo-root',str(repo),'--config',str(config),'--allow-upload'])
                    self.assertEqual(rc,0)
                    shared.assert_called_once()
                for mock in mocks:
                    mock.assert_not_called()
            finally:
                for cm in reversed(patches): cm.stop()

    def test_assets_only_publish_still_requires_explicit_upload_permission(self):
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td)/'CinterForge'; repo.mkdir()
            config=Path(td)/'config.json'; config.write_text('{}')
            with patch.object(product,'publish_shared_assets') as shared, \
                 patch.object(product,'_setup_uploads_disabled',return_value=False), \
                 patch.dict(product.os.environ,{},clear=True):
                rc=product.main(['publish-assets','--repo-root',str(repo),'--config',str(config)])
            self.assertEqual(rc,2)
            shared.assert_not_called()


    def test_assets_only_publish_replaces_complete_remote_snapshot_without_reconcile(self):
        server_root=HERE.parents[1]
        if str(server_root) not in sys.path:
            sys.path.insert(0,str(server_root))
        from cf.ifplayer import asset_management as assets

        with tempfile.TemporaryDirectory() as td:
            td=Path(td)
            repo=td/'CinterForge'
            build_dir=repo/'CinterForgeServer/cf/build_cinterforge'
            ifplayer_dir=repo/'CinterForgeServer/cf/ifplayer'
            build_dir.mkdir(parents=True); ifplayer_dir.mkdir(parents=True)
            for package in [repo/'CinterForgeServer/cf/__init__.py', ifplayer_dir/'common/__init__.py']:
                package.parent.mkdir(parents=True,exist_ok=True); package.write_text('')
            shutil.copy2(HERE/'assets/shared_asset_sync.py',build_dir/'assets/shared_asset_sync.py')
            shutil.copy2(server_root/'cf/ifserver/assets/asset_management.py',ifplayer_dir/'asset_management.py')
            shutil.copy2(HERE/'publishing/cloudflare_r2_sync.py',build_dir/'publishing/cloudflare_r2_sync.py')

            local=repo/'Builds/InteractiveFiction/Assets'
            (local/'Objects/Thing').mkdir(parents=True)
            (local/'Objects/Thing/manifest.json').write_text('{"local":"authoritative"}\n')
            (local/'Objects/Thing/thing.glb').write_bytes(b'local-object')
            (local/'RPG/util').mkdir(parents=True)
            (local/'RPG/assets.json').write_text('{"version":"new"}\n')
            (local/'RPG/util/HPBar.glb').write_bytes(b'new-hpbar-test')

            remote_source=td/'RemoteSource'; remote_transport=td/'RemoteTransport'
            (remote_source/'Objects/Stale').mkdir(parents=True)
            (remote_source/'Objects/Stale/manifest.json').write_text('{"remote":"stale"}\n')
            (remote_source/'RPG').mkdir(parents=True)
            (remote_source/'RPG/assets.json').write_text('{"version":"old"}\n')
            assets._build_transport_bundles(remote_source,remote_transport)

            env=os.environ.copy()
            env['CINTERFORGE_ASSETS_SIMULATED_CLOUDFLARE_ROOT']=str(remote_transport)
            env.pop('CINTERFORGE_ASSETS_DISABLE_LINUX_CLOUDFLARE_SIM',None)
            completed=subprocess.run([sys.executable,str(HERE/'orchestration/product_asset_sync.py'),'publish-assets','--repo-root',str(repo),'--allow-upload'],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=False)
            self.assertEqual(completed.returncode,0,completed.stdout)
            self.assertNotIn('Shared asset sync conflict',completed.stdout)

            extracted=td/'Extracted'; extracted.mkdir()
            assets._extract_transport_bundles(remote_transport,extracted)
            self.assertEqual(assets._tree_snapshot(extracted),assets._tree_snapshot(local))
            self.assertFalse((extracted/'Objects/Stale/manifest.json').exists())
            self.assertEqual((extracted/'RPG/assets.json').read_text(),'{"version":"new"}\n')

    def test_legacy_contract_bit_does_not_reject_historical_asset_manifests(self):
        server_root=HERE.parents[1]
        if str(server_root) not in sys.path:
            sys.path.insert(0,str(server_root))
        from cf.ifplayer import asset_management as assets
        with tempfile.TemporaryDirectory() as td:
            td=Path(td); transport=td/'Transport'; transport.mkdir(); destination=td/'Assets'
            source=td/'Source'; folder=source/'Objects/Legacy'; folder.mkdir(parents=True)
            # Historical manifest/source pair with no newer runtime descriptor entry.
            (folder/'legacy.glb').write_bytes(b'legacy')
            (folder/'manifest.json').write_text(json.dumps({'versions':[{'file':'legacy.glb'}]})+'\n')
            archive=transport/'Objects-0001.zip'
            with __import__('zipfile').ZipFile(archive,'w') as zf:
                zf.write(folder/'legacy.glb','Objects/Legacy/legacy.glb'); zf.write(folder/'manifest.json','Objects/Legacy/manifest.json')
            digest=hashlib.sha256(archive.read_bytes()).hexdigest()
            final=transport/f'Objects-0001-{digest[:12]}.zip'; archive.replace(final)
            (transport/'index.json').write_text(json.dumps({
                'schema':'cinterforge.assets-bundles.v1','portable_contract_version':1,
                'bundles':[{'file':final.name,'sha256':digest,'size_bytes':final.stat().st_size}],
                'files':{}
            }))
            result=assets._extract_transport_bundles(transport,destination)
            self.assertTrue(result['legacy'])
            self.assertEqual((destination/'Objects/Legacy/legacy.glb').read_bytes(),b'legacy')



    def test_artwork_dirty_marker_lifecycle_is_explicit_and_overrides_matching_digest(self):
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td)/'CinterForge'; repo.mkdir()
            state_dir=repo/'Builds/Intermediates/Dirty/Assets'; state_dir.mkdir(parents=True)
            (state_dir/'applied_inputs.json').write_text(json.dumps({'digest':'same'})+'\n')

            update_data.mark_artwork_required(
                repo,
                '--update-data ran; Update Artwork is required before publishing Generated Templates or Packs',
            )
            marker_path=state_dir/'artwork_required.json'
            self.assertTrue(marker_path.is_file())

            import compute_asset_input_state
            with patch.object(compute_asset_input_state,'compute',return_value={'digest':'same'}):
                ready,reason=product._packs_are_fresh_for_publish(repo)
            self.assertFalse(ready)
            self.assertIn('--update-data ran',reason)

            def fake_run(command,cwd):
                if any(str(part).endswith('assets/compute_asset_input_state.py') for part in command):
                    output=Path(command[command.index('--output')+1])
                    output.parent.mkdir(parents=True,exist_ok=True)
                    output.write_text(json.dumps({'digest':'same'})+'\n')
                return {'ok':True,'returncode':0,'command':command,'stdout':'','stderr':''}

            with patch.object(update_artwork,'run',side_effect=fake_run):
                rc=update_artwork.main(['--repo-root',str(repo),'--phase','finalize'])
            self.assertEqual(rc,0)
            self.assertFalse(marker_path.exists())
            self.assertEqual(json.loads((state_dir/'applied_inputs.json').read_text())['digest'],'same')

            with patch.object(compute_asset_input_state,'compute',return_value={'digest':'same'}):
                ready,reason=product._packs_are_fresh_for_publish(repo)
            self.assertTrue(ready)
            self.assertIn('Update Artwork is current',reason)

    def test_setup_scripts_explicitly_mark_update_data_and_update_assets_dirty(self):
        sh=(HERE/'setup_cinterforge.sh').read_text(encoding='utf-8')
        ps=(HERE/'setup_cinterforge.ps1').read_text(encoding='utf-8')
        for text in (sh,ps):
            self.assertIn('artwork_required.json',text)
            self.assertIn('--update-data ran; Update Artwork is required before publishing Generated Templates or Packs',text)
            self.assertIn('--update-assets ran; Update Artwork is required before publishing Generated Templates or Packs',text)

    def test_full_publish_stale_packs_are_skipped_but_everything_else_continues(self):
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td)/'CinterForge'; repo.mkdir()
            config=Path(td)/'config.json'; config.write_text('{}')
            with patch.object(product,'_setup_uploads_disabled',return_value=False), \
                 patch.object(product,'_pack_publish_readiness',return_value=(False,'Update Artwork is stale')), \
                 patch.object(product,'publish_usdz') as usdz, \
                 patch.object(product,'publish_examples') as examples, \
                 patch.object(product,'publish_source_templates') as source_templates, \
                 patch.object(product,'publish_generated_templates') as generated_templates, \
                 patch.object(product,'publish_template_rags') as template_rags, \
                 patch.object(product,'publish_shared_assets') as shared, \
                 patch.object(product,'publish_third_party_web_tools') as web_tools, \
                 patch.object(product,'publish_interactive_fiction_product') as if_product, \
                 patch.object(product,'publish_pack_model_payload_cards') as packs:
                rc=product.main(['publish','--repo-root',str(repo),'--config',str(config),'--allow-upload'])
            self.assertEqual(rc,0)
            usdz.assert_called_once(); examples.assert_called_once()
            source_templates.assert_called_once(); generated_templates.assert_not_called()
            template_rags.assert_called_once(); shared.assert_not_called(); web_tools.assert_called_once(); if_product.assert_called_once(); packs.assert_not_called()

    def test_full_publish_clean_packs_publish_after_other_products(self):
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td)/'CinterForge'; repo.mkdir()
            config=Path(td)/'config.json'; config.write_text('{}')
            with patch.object(product,'_setup_uploads_disabled',return_value=False), \
                 patch.object(product,'_pack_publish_readiness',return_value=(True,'Update Artwork is current')), \
                 patch.object(product,'publish_usdz'), \
                 patch.object(product,'publish_examples'), \
                 patch.object(product,'publish_source_templates'), \
                 patch.object(product,'publish_generated_templates') as generated_templates, \
                 patch.object(product,'publish_template_rags'), \
                 patch.object(product,'publish_shared_assets'), \
                 patch.object(product,'publish_third_party_web_tools') as web_tools, \
                 patch.object(product,'publish_interactive_fiction_product'), \
                 patch.object(product,'publish_pack_model_payload_cards') as packs:
                rc=product.main(['publish','--repo-root',str(repo),'--config',str(config),'--allow-upload'])
            self.assertEqual(rc,0)
            generated_templates.assert_called_once(); web_tools.assert_called_once(); packs.assert_called_once()

    def test_full_publish_template_failure_does_not_abort_assets_or_clean_packs(self):
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td)/'CinterForge'; repo.mkdir()
            config=Path(td)/'config.json'; config.write_text('{}')
            with patch.object(product,'_setup_uploads_disabled',return_value=False), \
                 patch.object(product,'_pack_publish_readiness',return_value=(True,'Update Artwork is current')), \
                 patch.object(product,'publish_usdz'), \
                 patch.object(product,'publish_examples'), \
                 patch.object(product,'publish_source_templates',side_effect=RuntimeError('template upload failed')) as source_templates, \
                 patch.object(product,'publish_generated_templates') as generated_templates, \
                 patch.object(product,'publish_template_rags') as template_rags, \
                 patch.object(product,'publish_shared_assets') as shared, \
                 patch.object(product,'publish_third_party_web_tools') as web_tools, \
                 patch.object(product,'publish_interactive_fiction_product') as if_product, \
                 patch.object(product,'publish_pack_model_payload_cards') as packs:
                rc=product.main(['publish','--repo-root',str(repo),'--config',str(config),'--allow-upload'])
            self.assertEqual(rc,0)
            source_templates.assert_called_once(); generated_templates.assert_called_once()
            template_rags.assert_called_once(); shared.assert_not_called(); web_tools.assert_called_once(); if_product.assert_called_once(); packs.assert_called_once()

    def test_setup_sync_attempts_complete_published_product_surface(self):
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td)/'CinterForge'; repo.mkdir()
            config=Path(td)/'config.json'; config.write_text('{}')
            with patch.object(product,'_run_cloudflare_sync',return_value=False) as cloudflare, \
                 patch.object(product,'download_and_overlay_source_templates') as source_templates, \
                 patch.object(product,'download_template_rags') as template_rags, \
                 patch.object(product,'download_generated_templates') as generated_templates, \
                 patch.object(product,'download_third_party_web_tools') as web_tools, \
                 patch.object(product,'download_pack_model_payload_cards') as packs, \
                 patch.object(product,'download_shared_assets') as shared:
                rc=product.main(['setup-sync','--repo-root',str(repo),'--config',str(config)])
            self.assertEqual(rc,0)
            self.assertGreaterEqual(cloudflare.call_count,3)
            source_templates.assert_called_once_with(repo.resolve(),config.resolve())
            template_rags.assert_called_once_with(repo.resolve(),config.resolve())
            generated_templates.assert_called_once_with(repo.resolve(),config.resolve())
            web_tools.assert_called_once_with(repo.resolve(),config.resolve())
            packs.assert_called_once_with(repo.resolve(),config.resolve())
            shared.assert_not_called()

    def test_runtime_download_adds_collaborative_assets_on_all_platforms(self):
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td)/'CinterForge'; config=Path(td)/'config.json'; config.write_text('{}')
            common=[
                patch.object(product,'_run_cloudflare_sync',return_value=False),
                patch.object(product,'download_and_overlay_source_templates'),
                patch.object(product,'download_template_rags'),
                patch.object(product,'download_generated_templates'),
                patch.object(product,'download_third_party_web_tools'),
                patch.object(product,'download_pack_model_payload_cards'),
            ]
            for cm in common: cm.start()
            try:
                with patch.object(product,'download_shared_assets') as shared, patch.object(product.sys,'platform','linux'):
                    product.download_runtime_assets(repo,config)
                    shared.assert_not_called()
                with patch.object(product,'download_shared_assets') as shared, patch.object(product.sys,'platform','darwin'):
                    product.download_runtime_assets(repo,config)
                    shared.assert_not_called()
                with patch.object(product,'download_shared_assets') as shared, patch.object(product.sys,'platform','win32'):
                    product.download_runtime_assets(repo,config)
                    shared.assert_not_called()
            finally:
                for cm in reversed(common): cm.stop()

if __name__=='__main__': unittest.main(verbosity=2)
