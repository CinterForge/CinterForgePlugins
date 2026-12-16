#!/usr/bin/env python3
"""Stage per-story IFPlayer products from the organized source tree.

The source IFPlayer is the application. Staging copies it without changing client
code, then injects story-specific generated content into Story/ and writes the
per-story bootstrap into Runtime/Engine/. Pack publication later selects the Play closure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import argparse,base64,json,os,re,shutil,sys,time,tempfile
from contextlib import contextmanager
from pathlib import Path
from ServerSDK.Common.InteractiveFiction.StoryEntities import organized_source, resolve_catalog, GROUPS, semantic_directory
from cf.ifserver.data.project_paths import authored_member, authored_root
from cf.build_cinterforge.interactiveFiction.if_build_layout import product_staging_root
from cf.io.CinterIO import cinterforgeBuildsRootPath
Z_SUFFIXES={f'.z{i}' for i in range(1,9)}|{'.zblorb','.zlb'}
SOURCE_TREES=(('Runtime','Runtime'),('Style','Style'),('Media','Media'),('Authoring','Authoring'))
ROOT_HTML=('ifplayer.html','ifeditor.html')
PLAY_BOOTSTRAP='Runtime/Engine/Play/CIFPlayBootstrap.js'
PLAY_FILE_RESOURCES='Runtime/Engine/Play/CIFPlayFileResources.js'
PLAY_CATALOG='Runtime/projects.js'

def _is_runtime_file(path:Path)->bool:
    return path.is_file() and not any(part in {'.DS_Store','__MACOSX','__pycache__','Thumbs.db','desktop.ini'} or part.startswith('._') or part.endswith('.pyc') for part in path.parts)


from cf.ifserver.engine.build_layout import if_browser_code_root

def _remove_tree_retry(path:Path, *, attempts:int=8, delay:float=0.05) -> bool:
    """Remove generated staging output, tolerating transient macOS ENOTEMPTY races."""
    for attempt in range(attempts):
        if not path.exists(): return True
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if attempt + 1 >= attempts: return False
            time.sleep(delay * (attempt + 1))
    return not path.exists()

SITE_BUILD_DIRECTORY = 'SiteBuild'

@contextmanager
def site_build_workspace(project: Path):
    """Keep disposable Site generation and retirement under visible Intermediates."""
    project = Path(project).resolve()
    root = semantic_directory(project) / SITE_BUILD_DIRECTORY
    for path in (root.parent.parent, root.parent, root):
        if path.is_symlink():
            raise PermissionError(f'Unsafe Site build directory: {path}')
    root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='Site-build-', dir=root))
    try:
        yield scratch
    finally:
        # A late Finder metadata write must not turn a successful publication
        # into a failed Build. A retained workspace is never a game input.
        if not _remove_tree_retry(scratch):
            print(f'[if-product-stage] WARNING: retained Site build scratch: {scratch}', file=sys.stderr)

def _replace_generated_tree(staged:Path, destination:Path) -> None:
    """Atomically publish a freshly staged tree without deleting the live tree in place."""
    if not staged.is_dir():
        raise RuntimeError(f'Generated staging tree missing: {staged}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    # The selected Projects folder may be on a different filesystem from
    # the compiler's working storage. Stage locally before retiring outputs.
    if staged.stat().st_dev != destination.parent.stat().st_dev:
        with tempfile.TemporaryDirectory(prefix='_cf_stage_', dir=destination.parent) as scratch:
            local = Path(scratch) / 'candidate'
            _copytree(staged, local)
            _replace_generated_tree(local, destination)
        return
    retired=destination.parent/f'_cf_r_{os.getpid():x}'
    if retired.exists() and not _remove_tree_retry(retired):
        raise RuntimeError(f'Unable to clear prior retired generated tree: {retired}')
    if destination.exists():
        destination.rename(retired)
    try:
        staged.rename(destination)
    except Exception:
        if not destination.exists() and retired.exists():
            retired.rename(destination)
        raise
    if retired.exists() and not _remove_tree_retry(retired):
        print(f'[interactive_fiction] WARNING: published Products successfully but could not remove retired staging tree: {retired}', file=sys.stderr)

def _copytree(src:Path,dst:Path):
    if not src.is_dir(): raise RuntimeError(f'Required IFPlayer source directory missing: {src}')
    shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.DS_Store','__MACOSX','._*','Thumbs.db','desktop.ini'),dirs_exist_ok=True)

def _registry(server_root:Path):
    p=server_root/'cf/ifserver/data/story_registry.json'
    data=json.loads(p.read_text(encoding='utf-8'))
    return [r for r in data.get('stories',[]) if isinstance(r,dict) and r.get('story_id')]

def _effective_registry(server_root:Path, staging:Path):
    # The generated catalog is authoritative for workbook/acquired stories.
    # The checked-in registry contributes metadata for first-class local stories,
    # but a downloadable story must not be duplicated there merely to be buildable.
    by_id={str(r['story_id']):dict(r) for r in _registry(server_root)}
    generated=staging/'interactive_fiction.json'
    if generated.is_file():
        catalog=json.loads(generated.read_text(encoding='utf-8'))
        if catalog.get('schema') not in (None,'cinterforge.interactive_fiction.catalog.v2'):
            raise RuntimeError(f'Unsupported generated IF catalog schema: {catalog.get("schema")!r} in {generated}')
        items=catalog.get('items')
        if not isinstance(items,list):
            raise RuntimeError(f'Generated IF catalog is missing items[]: {generated}')
        for item in items:
            if not isinstance(item,dict):
                raise RuntimeError(f'Generated IF catalog contains a non-object story entry: {generated}')
            sid=str(item.get('story_id') or '').strip()
            if not sid:
                raise RuntimeError(f'Generated IF catalog story is missing story_id: {item!r}')
            merged=dict(by_id.get(sid,{})); merged.update(item)
            # Generated workbook stories are keyed canonically by story_id.
            # interactive_fiction.json does not promise an alias field, so derive
            # the normal Editor/runtime alias from that canonical ID only when the
            # checked-in registry has not supplied a first-class alias.
            if not str(merged.get('alias') or '').strip():
                merged['alias']=re.sub(r'[^a-z0-9]+','-',sid.casefold()).strip('-')
            by_id[sid]=merged
    return list(by_id.values())

# Only module source is transformed, never classic scripts or shared assets.
# Stable bare names allow native ES module cycles and shared module identity to
# survive opaque file:// origins without an HTTP server.
def _standalone_module_sources(root:Path)->dict:
    import posixpath
    modules={}
    declaration=re.compile(r'^\s*(?:import\s+(?!\()|export\s+)',re.M)
    static_ref=re.compile(r"""(?m)(^\s*(?:import|export)\b[^;\n]*?\bfrom\s*|^\s*import\s*|\bimport\(\s*)(["'])(\.{1,2}/[^"']+)\2""")
    candidates=[* (root/'Runtime/Engine').rglob('*.js'), * (root/'Runtime/Libs/ZMachine/dist').rglob('*.js'), root/'Runtime/Libs/HavokPhysics_wasm.js']
    for path in sorted(set(candidates)):
        if not _is_runtime_file(path) or path.name in {'CIFPlayFileResources.js','CIFPlayBootstrap.js'}: continue
        source=path.read_text(encoding='utf-8')
        if not declaration.search(source): continue
        key=path.relative_to(root).as_posix()
        def resolve(match):
            target=posixpath.normpath(posixpath.join(posixpath.dirname(key),match.group(3)))
            if not (root/target).is_file(): raise RuntimeError(f'Standalone module {key} references missing {target}')
            return match.group(1)+match.group(2)+'cinterforge-play/'+target+match.group(2)
        source=static_ref.sub(resolve,source)
        source=source.replace('import.meta.url',f'new URL({json.dumps(key)}, document.baseURI).href')
        modules[key]=base64.b64encode(source.encode('utf-8')).decode('ascii')
    for key,encoded in modules.items():
        text=base64.b64decode(encoded).decode('utf-8')
        for target in re.findall(r'''["']cinterforge-play/([^"']+)["']''',text):
            if target not in modules: raise RuntimeError(f'Standalone module {key} has no mapped dependency {target}')
    return modules


def _write_file_resource_bundle(root:Path, *, include_assets:bool=False):
    """Embed story-owned Player resources for direct file:// execution.

    Browsers intentionally restrict fetch() from local documents.  The shipped
    Player must not require an HTTP server, so publish the generated Story/
    closure as data in a normal script and let the Player resource adapter serve
    those bytes to existing fetch-based runtime consumers.
    """
    resources={}
    for top in (('Story','Assets') if include_assets else ('Story',)):
        owned=root/top
        if not owned.is_dir(): continue
        for path in sorted(p for p in owned.rglob('*') if _is_runtime_file(p)):
            rel=top+'/'+path.relative_to(owned).as_posix()
            resources[rel]=base64.b64encode(path.read_bytes()).decode('ascii')

    # Direct file:// Player still loads its authoritative input/presentation
    # configuration through fetch(). Safari does not permit ordinary fetch() of
    # sibling file:// JSON, so include the bounded Runtime/Engine/settings tree in the
    # same local-resource adapter. Without this, CIFPlayerInput never receives
    # its bindings and the published Player has no keyboard/mouse controls.
    settings_root=root/'Runtime'/'Engine'/'settings'
    if not settings_root.is_dir():
        raise RuntimeError(f'Standalone Player settings folder missing: {settings_root}')
    for path in sorted(p for p in settings_root.rglob('*') if _is_runtime_file(p)):
        rel='Runtime/Engine/settings/'+path.relative_to(settings_root).as_posix()
        resources[rel]=base64.b64encode(path.read_bytes()).decode('ascii')
    payload=json.dumps(resources,separators=(',',':'))
    # Bootstrap the authoritative settings synchronously before deferred Player
    # scripts execute.  Direct file:// must not depend on an asynchronous fetch
    # merely to discover its physical input bindings; Safari can otherwise reach
    # DOMContentLoaded with CIFPlayerInput still unconfigured.  This is the exact
    # Runtime/Engine/settings JSON already embedded below, not a fallback binding table.
    settings_payload=(settings_root/'ifplayer_settings.json').read_text(encoding='utf-8')
    json.loads(settings_payload)
    js=(
        "window.CINTERFORGE_IFPLAYER_SETTINGS="+settings_payload+";\n"
        "window.CINTERFORGE_IF_FILE_RESOURCES="+payload+";\n"
        "window.CINTERFORGE_IF_FILE_RESOURCE_URL=function(key){ key=String(key||'').replace(/^\\/+/, ''); const b64=window.CINTERFORGE_IF_FILE_RESOURCES[key]; if(b64===undefined)return ''; window.CINTERFORGE_IF_FILE_RESOURCE_URLS=window.CINTERFORGE_IF_FILE_RESOURCE_URLS||{}; if(window.CINTERFORGE_IF_FILE_RESOURCE_URLS[key])return window.CINTERFORGE_IF_FILE_RESOURCE_URLS[key]; const bin=atob(b64),bytes=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i); const url=URL.createObjectURL(new Blob([bytes])); window.CINTERFORGE_IF_FILE_RESOURCE_URLS[key]=url; return url; };\n"
        "window.CINTERFORGE_IF_INSTALL_FILE_FETCH=function(){\n"
        " if(location.protocol!=='file:')return; const nativeFetch=window.fetch.bind(window);\n"
        " window.fetch=async function(input,init){ const raw=typeof input==='string'?input:input instanceof URL?input.href:(input&&input.url)||''; let u; try{u=new URL(raw,document.baseURI);}catch(_){return nativeFetch(input,init); }\n"
        "  if(u.protocol==='file:'){ const root=new URL('.',document.baseURI); let key=''; try{key=decodeURIComponent(u.pathname.slice(root.pathname.length)).replace(/^\\/+/, '');}catch(_){} const b64=window.CINTERFORGE_IF_FILE_RESOURCES[key]; if(b64!==undefined){const bin=atob(b64),bytes=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);return new Response(bytes,{status:200});}} return nativeFetch(input,init); };\n"
        "}; window.CINTERFORGE_IF_INSTALL_FILE_FETCH();\n"
    )
    js += "window.CINTERFORGE_IF_FILE_MODULES="+json.dumps(_standalone_module_sources(root),separators=(',',':'))+";\n"
    js += "window.CINTERFORGE_IF_INSTALL_FILE_MODULES=function(){\n if(location.protocol!=='file:')return;\n const modules=window.CINTERFORGE_IF_FILE_MODULES, imports={};\n for(const [key,bytes] of Object.entries(modules)) imports['cinterforge-play/'+key]='data:text/javascript;base64,'+bytes;\n const map=document.createElement('script'); map.type='importmap'; map.textContent=JSON.stringify({imports}); document.head.appendChild(map);\n window.CINTERFORGE_IF_IMPORT_MODULE=function(value){\n  const url=new URL(value,document.baseURI),root=new URL('.',document.baseURI);\n  if(url.protocol==='file:' && url.pathname.startsWith(root.pathname)){\n   const key=decodeURIComponent(url.pathname.slice(root.pathname.length));\n   if(!Object.prototype.hasOwnProperty.call(modules,key))return Promise.reject(new Error('Pack module unavailable: '+key));\n   return import('cinterforge-play/'+key);\n  }\n  return import(url.href);\n };\n}; window.CINTERFORGE_IF_INSTALL_FILE_MODULES();\n"
    (root/PLAY_FILE_RESOURCES).write_text(js,encoding='utf-8')
    # Standalone Player must own the humanoid contract in the embedded file bundle;
    # otherwise OWB would escape the Pack as file:///Assets/... at runtime.
    humanoid_key='Assets/Default/humanoid_animation_manifest.json'
    if include_assets and humanoid_key not in resources:
        raise RuntimeError(f'Standalone Player file bundle missing required humanoid manifest: {humanoid_key}')
    # The bundle is exactly the physical staged Story/ + Assets/ closure.
    # Do not scan OWB source here and implicitly expand a story Pack into the
    # global shared Assets library.  Missing runtime assets must be fixed at the
    # explicit staging boundary, not by bulk mirroring shared Assets.


def _public_asset_base_url() -> str:
    """Use the same canonical managed-asset base as editor/recovery code."""
    explicit=os.environ.get('CINTERFORGE_IF_ASSETS_PUBLIC_BASE_URL','').strip().rstrip('/')
    if explicit:
        return explicit
    from cf.ifserver.assets.asset_management import public_asset_base_url
    value=public_asset_base_url().strip().rstrip('/')
    if not value:
        raise RuntimeError('IF Pack build requires the configured public Cloudflare Assets URL.')
    return value


def _drop_pending_assets(value, stats:dict|None=None):
    """Remove unresolved managed-Asset assignments from a *built* game only.

    Collaboration/source WorldData keeps these entries so a later Assets sync can
    satisfy them.  A standalone product cannot ship a URL we already know has no
    local authoritative file, so omit only entries explicitly marked pending by
    world_data reconciliation.  Source/authored state is never modified here.
    """
    if isinstance(value,list):
        out=[]
        for child in value:
            if isinstance(child,dict) and child.get('pending_asset') is True:
                if stats is not None: stats['pending_assets_dropped']=int(stats.get('pending_assets_dropped',0))+1
                continue
            out.append(_drop_pending_assets(child,stats))
        return out
    if isinstance(value,dict):
        return {k:_drop_pending_assets(v,stats) for k,v in value.items() if k!='pending_asset'}
    return value


def _portable_asset_references(value, stats:dict|None=None):
    """Normalize managed asset identities to bucket-independent relative paths.

    Product JSON must never capture the current Cloudflare hostname, bucket, or
    object prefix.  Runtime resolution belongs exclusively to requestAsset().
    """
    if isinstance(value,dict): return {k:_portable_asset_references(v,stats) for k,v in value.items()}
    if isinstance(value,list): return [_portable_asset_references(v,stats) for v in value]
    if isinstance(value,str):
        normalized=value.replace('\\','/')
        for prefix in ('<builds>/Assets/','Builds/Assets/','/Assets/','Assets/'):
            if normalized.startswith(prefix):
                relative=normalized[len(prefix):].lstrip('/')
                if not relative or '..' in relative.split('/'):
                    raise RuntimeError(f'Invalid shared Asset reference: {value}')
                if stats is not None: stats['asset_paths']=int(stats.get('asset_paths',0))+1
                return relative
    return value


def _known_missing_asset_paths(value, out:set[str]|None=None)->set[str]:
    """Collect relative managed paths explicitly known to be unavailable."""
    if out is None: out=set()
    if isinstance(value,dict):
        table=value.get('asset_provenance')
        if isinstance(table,dict):
            for ref,row in table.items():
                if not isinstance(row,dict) or row.get('canonical_asset_available') is not False: continue
                normalized=_portable_asset_references(str(ref or ''))
                if isinstance(normalized,str) and normalized and not normalized.startswith(('http://','https://')):
                    out.add(normalized)
        for child in value.values(): _known_missing_asset_paths(child,out)
    elif isinstance(value,list):
        for child in value: _known_missing_asset_paths(child,out)
    return out


def _standalone_catalog()->bytes:
    # Only the published Player needs this local script. Hosted authoring
    # retains the server-generated full catalog. Standalone startup skips it.
    return ('window.CINTERFORGE_IF_PROJECTS = '+json.dumps({'schema':'cinterforge.if.projects.v1','default':None,'projects':[]})+';\n').encode('utf-8')

def _write_bootstrap(root:Path,row:dict,story_name:str,*,authoring:bool,asset_base_url:str,known_missing_asset_urls=None):
    alias=str(row.get('alias') or row['story_id']); title=str(row.get('title') or alias); primary=str(row.get('primary_agent') or 'Player')
    lines=[
        "window.CINTERFORGE_IF_MODE = 'single';",
        "window.CINTERFORGE_IF_CONTROL_PORTS = null;",
        f"window.CINTERFORGE_IF_ACTIVE_GAME = {json.dumps(alias)};",
        f"window.CINTERFORGE_IF_CINTER_GAME = {json.dumps(alias)};",
        f"window.CINTERFORGE_IF_STORIES = {json.dumps({alias:{'title':title}})};",
        f"window.CINTERFORGE_IF_PRIMARY_AGENTS = {json.dumps({alias:primary})};",
        "window.CINTERFORGE_IF_CONTROL_PORT = 0;",
        "window.CINTERFORGE_IF_RESOURCE_ONLY = true;",
        "window.CINTERFORGE_IF_API_READY = false;",
        # A staged per-story Product is a complete single-game Player, not the
        # development catalog shell.  It must never ask /host/projects which is
        # intentionally absent on static Cloudflare hosting.
        "window.CINTERFORGE_IF_STANDALONE_GAME = true;",
        "window.CINTERFORGE_IF_AUTO_PLAY = true;",
        f"window.CINTERFORGE_IF_ASSETS_PUBLIC_BASE_URL = {json.dumps(asset_base_url.rstrip('/'))};",
        f"window.CINTERFORGE_IF_KNOWN_MISSING_ASSETS = {json.dumps(sorted(set(known_missing_asset_urls or [])))};",
        f"window.CINTERFORGE_IF_STORY_URL = {json.dumps('./Story/'+story_name)};",
        "window.CINTERFORGE_IF_PROGRAM_URL = './Story/program.json';",
        "window.CINTERFORGE_IF_ZMACHINE_BASE_URL = './Runtime/Libs/ZMachine/dist/';",
    ]
    if authoring: lines.append("window.CINTERFORGE_IF_AUTHORING_BASE = window.location.origin;")
    if not authoring:
        (root/PLAY_CATALOG).write_bytes(_standalone_catalog())
    (root/PLAY_BOOTSTRAP).write_text('\n'.join(lines)+'\n',encoding='utf-8')

def _stage_source_story(repo: Path, product: Path, row: dict, project: Path, ifp: Path) -> None:
    """Stage the exact Glulx reference and shared semantic outputs, not Z-code graphs."""
    from cf.ifserver.data.project_source import verified_source_candidate, verify_source_story_product
    identity = row.get('source_candidate')
    if not isinstance(identity, str) or not re.fullmatch(r'[a-f0-9]{64}', identity):
        raise RuntimeError(f"{project.name}: invalid source candidate identity")
    candidate = cinterforgeBuildsRootPath(repo) / 'InteractiveFiction/Intermediates/SourceStoryCandidates' / project.name / identity
    receipt = verified_source_candidate(project, candidate)
    if row.get('runtime_format') != '.ulx' or row.get('sha256') != receipt['files']['reference.ulx']:
        raise RuntimeError(f"{project.name}: source catalog/runtime mismatch")
    story = product / 'Story'
    story.mkdir(parents=True)
    for name in ('candidate.json', *receipt['files']):
        shutil.copy2(candidate / name, story / name)
    if (authored_root(project)).is_dir():
        # The normalized Source root also contains compiler and script inputs.
        # Publish only the authored data/resource projection, not generated trees.
        root = authored_root(project)
        if organized_source(root):
            destination = story / 'data'
            # Runtime catalog arrays stay at Story/data/*.json. Resolve portable
            # entity records into that generated projection, preserving literal
            # Media/... references; the authored catalogs remain untouched.
            _copytree(root / 'Story', destination)
            for group in GROUPS:
                member = destination / (group + '.json')
                if member.is_file():
                    rows = resolve_catalog(root, group, json.loads(member.read_text('utf-8-sig')))
                    member.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            for name in ('Media', 'UI'):
                if (root / name).is_dir():
                    _copytree(root / name, destination / name)
        elif root.name == 'Source':
            shutil.copytree(root, story/'data', ignore=shutil.ignore_patterns(
                'Intermediates', 'Build', 'Index', '*.inform', 'JavaScript', 'Dialogs',
                '__pycache__', '*.pyc', '.DS_Store', '__MACOSX', '._*', 'Thumbs.db', 'desktop.ini'), dirs_exist_ok=True)
        else:
            _copytree(root, story / 'data')
        # Only authored overlay copies are normalized. Never alter semantic or
        # reference bytes, since they are bound to the compiler receipt.
        for path in sorted((story / 'data').rglob('*.json')):
            value = _portable_asset_references(json.loads(path.read_text(encoding='utf-8')))
            path.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    (story / 'program.json').write_text(json.dumps({
        'interpreter': 'glulxe', 'random_seed': 1, 'source_candidate': identity,
        'verification': 'pending Test', 'commands': [], 'verified_flow': [],
    }, indent=2) + '\n', encoding='utf-8')
    (product / 'Media').mkdir()
    shutil.copy2(ifp / 'Media/cinterforge-logo.png', product / 'Media/cinterforge-logo.png')
    verify_source_story_product(story, identity=identity, project=project)
    print(f'[if-product-stage] {project.name}: source-backed Story ready ({identity})', flush=True)


def _stage_map_shell(authored_data: Path, story: Path) -> None:
    """Publish the saved map shell from the project's authored layout."""
    source = authored_member(authored_data, 'map_shell.json')
    destination = story / 'map_shell.json'
    if source.is_file():
        shutil.copy2(source, destination)
    elif not destination.exists():
        destination.write_text('{}\n', encoding='utf-8')


def stage(repo_root:Path,target_story:str|None=None)->dict:
    repo=Path(repo_root).resolve(); staging=product_staging_root(repo); products=staging/'Products'
    target=str(target_story or '').strip().casefold()
    temp=products.with_name('Products.story.tmp' if target else 'Products.tmp')
    from cf.io.CinterIO import cinterforgeSourceRootPath
    server_root=cinterforgeSourceRootPath()
    ifp=if_browser_code_root(repo)/'IFPlayer'
    if temp.exists() and not _remove_tree_retry(temp):
        raise RuntimeError(f'Unable to clear prior staging workspace: {temp}')
    temp.mkdir(parents=True)
    rows=_effective_registry(server_root,staging)
    asset_base_url=_public_asset_base_url()
    if target:
        rows=[row for row in rows if target in {str(row.get('story_id') or '').casefold(),str(row.get('alias') or '').casefold()}]
        if len(rows)!=1: raise RuntimeError(f'Expected exactly one IF story for scoped stage {target_story!r}, found {len(rows)}')
    for row in rows:
        sid=str(row['story_id']); root=temp/sid
        if row.get('source_candidate'):
            from cf.ifserver.data.project_paths import project_root_for_story_id
            _stage_source_story(repo, root, row, project_root_for_story_id(sid), ifp)
            continue
        for source_name,destination_name in SOURCE_TREES: _copytree(ifp/source_name,root/destination_name)
        for name in ROOT_HTML:
            src=ifp/name
            if not src.is_file(): raise RuntimeError(f'Required IFPlayer entry page missing: {src}')
            shutil.copy2(src,root/name)
        # Story/ is runtime state only. Authored source/media must not leak into
        # the Player closure. Shared Assets are never copied into a Game product;
        # the platform owns the Cloudflare-backed Assets library and serves the
        # canonical /Assets namespace from its verified local cache.
        story=root/'Story'; story.mkdir(parents=True,exist_ok=True)
        alias=str(row.get('alias') or sid)
        from cf.ifserver.data.project_paths import project_root_for_story_id
        authored_data=authored_root(project_root_for_story_id(sid))
        if authored_data.is_dir(): _copytree(authored_data,story/'data')
        graph=staging/'Graphs'/sid
        if not graph.is_dir(): raise RuntimeError(f'{sid}: staged graph product missing: {graph}')
        # Do not copy the maintainer Graphs/<story> tree into Player Story/.
        # Publish only runtime-consumed graph products; thumbnails, dashboards,
        # diagnostics and other producer artifacts stay in Intermediates.
        for name in ('canonical_graph.json','dungeon_map.json'):
            source=graph/name
            if not source.is_file(): raise RuntimeError(f'{sid}: generated graph artifact missing: {source}')
            if name == 'canonical_graph.json':
                payload=_portable_asset_references(json.loads(source.read_text(encoding='utf-8')))
                (story/name).write_text(json.dumps(payload,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf-8')
            else:
                shutil.copy2(source,story/name)
        # Preserve the existing neutral Minecraft plan in the published project.
        plan=staging/'MinecraftPlans'/f'{alias}.json'
        if plan.is_file(): shutil.copy2(plan,story/'minecraft_spatial_plan.json')
        graph_data=json.loads((story/'canonical_graph.json').read_text(encoding='utf-8'))
        # Validate references against the authoritative managed library without
        # materializing any shared asset bytes into this story product.
        # Built game data remains bucket-independent: every managed Asset identity is
        # a relative path resolved only by the runtime requestAsset() boundary.
        def validate_published_refs(value):
            if isinstance(value,dict):
                for child in value.values(): validate_published_refs(child)
            elif isinstance(value,list):
                for child in value: validate_published_refs(child)
            elif isinstance(value,str) and ('<builds>/Assets/' in value or value.startswith('Builds/Assets/')):
                raise RuntimeError(f'{alias}: unresolved <builds> Asset reference leaked into built game: {value}')
        validate_published_refs(graph_data)
        panel_source=graph/'SVG'/'ifplayer_panels.json'
        if not panel_source.is_file():
            raise RuntimeError(f'{sid}: generated Player panel data missing: {panel_source}')
        shutil.copy2(panel_source,story/'ifplayer_panels.json')
        # Presentation media is type-routed by the graph producer into SVG/.
        # publish_verified_replay_atlas() refreshes this same SVG/ifplayer.svg
        # after replay/topology enrichment, so this is the authoritative
        # graph-only Player surface for the freshly built story.
        frozen_svg=graph/'SVG'/'ifplayer.svg'
        if not frozen_svg.is_file(): raise RuntimeError(f'{sid}: verified graph-only 2D surface missing: {frozen_svg}')
        structural_edges = [edge for edge in graph_data.get('edges', []) if isinstance(edge, dict) and edge.get('type') in {'structural_exit', 'structural_procedural_bridge'}]
        if structural_edges:
            svg_text = frozen_svg.read_text(encoding='utf-8', errors='replace')
            if 'class=\"edge\"' not in svg_text and "class='edge'" not in svg_text:
                raise RuntimeError(f'{sid}: canonical graph contains {len(structural_edges)} structural connection(s) but verified graph SVG contains no Graphviz edge geometry: {frozen_svg}')
        shutil.copy2(frozen_svg,story/'world_svg.svg')
        # The graph producer's canonical 3D artifact is dungeon_map.gltf, while
        # the Player contract is Story/world_gltf.gltf. Publish that contract
        # explicitly here so ProductStaging and every derived Pack are complete.
        generated_world_gltf = graph / 'dungeon_map.gltf'
        if not generated_world_gltf.is_file():
            raise RuntimeError(f'{sid}: generated 3D world missing: {generated_world_gltf}')
        shutil.copy2(generated_world_gltf, story / 'world_gltf.gltf')
        # Browser-facing graph artifacts historically live under Graphs/<story>/SVG.
        # The organized Player owns a flat Story/ resource namespace, so publish
        # that generated browser surface at Story/ while retaining structural JSON.
        story_dir=staging/'Stories'/sid
        z=[p for p in story_dir.iterdir() if p.is_file() and p.suffix.lower() in Z_SUFFIXES] if story_dir.is_dir() else []
        if len(z)!=1: raise RuntimeError(f'{sid}: expected exactly one staged Z-machine story, found {len(z)}')
        story_name=f'story{z[0].suffix.lower()}'; shutil.copy2(z[0],story/story_name)
        from cf.ifserver.data.project_paths import project_validation_root
        replay=project_validation_root(project_root_for_story_id(sid))/'Solution'/'verified_replay.jsonl'; commands=[]; verified=[]
        if replay.is_file():
            from cf.ifserver.maintenance.solution_validation import baseline_program_from_verified_replay,literal_program_from_verified_replay
            commands=baseline_program_from_verified_replay(replay); verified=literal_program_from_verified_replay(replay)
            # Replay proof is part of the Play closure. Keep it beside the
            # story so both Editor launch and the serverless Pack can establish
            # Play availability without reaching back into maintainer staging.
            shutil.copy2(replay, story/'verified_replay.jsonl')
        (story/'program.json').write_text(json.dumps({'ok':True,'commands':commands,'verified_flow':verified,'random_seed':1,'interpreter':'javascript'},separators=(',',':'))+'\n')
        # Player-owned generated resources.  These used to be emitted beside the
        # old presentation HTML; in the organized product they belong in Story/.
        graph_json = story / 'canonical_graph.json'
        world_data = story / 'world_data.json'
        if not graph_json.is_file():
            raise RuntimeError(f'{sid}: canonical graph missing: {graph_json}')
        from cf.ifserver.data.world_data import normalize_with_authored
        graph_payload = json.loads(graph_json.read_text(encoding='utf-8'))
        if not isinstance(graph_payload, dict):
            raise RuntimeError(f'{sid}: canonical graph must be a JSON object: {graph_json}')
        world_payload = normalize_with_authored(graph_payload, write_canonical=False)
        # WorldData assignments are authoritative and remain relative/bucket-independent.
        # Build never bakes the current Cloudflare hostname or bucket into JSON.
        pending_stats={'pending_assets_dropped':0}
        world_data.write_text(json.dumps({'ok': True, 'world_data': world_payload}, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
        unified = staging / 'UnifiedScene' / 'unified_scene.json'
        if unified.is_file(): shutil.copy2(unified, story / 'unified_scene.json')
        elif not (story / 'unified_scene.json').exists():
            raise RuntimeError(f'{sid}: generated unified_scene.json missing: {unified}')
        # The published Play closure is also Test's remote story authority. Publish
        # the current saved authoring state here rather than placeholders, otherwise
        # Build -> Test can combine fresh Cloudflare Assets with stale/local story
        # placement data.
        _stage_map_shell(authored_data, story)
        from cf.ifserver.assets.asset_management import terrain_world_payload
        terrain_rows = terrain_world_payload(str(row.get('alias') or sid), sid, str(row.get('title') or sid))
        (story / 'terrain.json').write_text(json.dumps({'ok':True,'terrain':terrain_rows},ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf-8')
        for name,payload in {'learnings.json':{'ok':True,'learnings':[],'sources':[]},'vocabulary.json':{'ok':True,'groups':[]}}.items():
            q=story/name
            if not q.exists(): q.write_text(json.dumps(payload,separators=(',',':'))+'\n')
        # Story-owned JSON may come from authored Data as well as generated graph
        # products. Normalize every managed identity to a relative path. Runtime
        # requestAsset() is the sole public-URL resolution boundary.
        rewrite_stats={'asset_paths':0}
        for json_path in sorted(story.rglob('*.json')):
            try: payload=json.loads(json_path.read_text(encoding='utf-8'))
            except Exception as exc: raise RuntimeError(f'{sid}: invalid staged Story JSON {json_path}: {exc}') from exc
            resolved=_portable_asset_references(payload,rewrite_stats)
            json_path.write_text(json.dumps(resolved,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf-8')
        unresolved=[]
        for json_path in sorted(story.rglob('*.json')):
            text=json_path.read_text(encoding='utf-8')
            if '<builds>/Assets/' in text or 'Builds/Assets/' in text: unresolved.append(str(json_path.relative_to(root)))
        if unresolved: raise RuntimeError(f'{sid}: unresolved shared Asset references leaked into built game: {unresolved}')
        print(f'[if-product-stage] {sid}: portable asset paths={rewrite_stats["asset_paths"]} runtime-base={asset_base_url}',flush=True)
        known_missing=set()
        for json_path in sorted(story.rglob('*.json')):
            try: _known_missing_asset_paths(json.loads(json_path.read_text(encoding='utf-8')),known_missing)
            except Exception: pass
        if known_missing:
            print(f'[if-product-stage] {sid}: known missing assets={len(known_missing)}; Player will use Missing Asset model without HTTP 404',flush=True)
        _write_file_resource_bundle(root, include_assets=False)
        _write_bootstrap(root,row,story_name,authoring=True,asset_base_url=asset_base_url,known_missing_asset_urls=known_missing)
    if target:
        products.mkdir(parents=True,exist_ok=True)
        sid=str(rows[0]['story_id']); staged=temp/sid; destination=products/sid
        _replace_generated_tree(staged,destination)
        if temp.exists() and not _remove_tree_retry(temp):
            raise RuntimeError(f'Unable to clear targeted staging workspace: {temp}')
    else:
        _replace_generated_tree(temp,products)
    # ProductStaging is disposable packaging output. After a successful stage,
    # publish the exact generated Story closure into each Project/Story so the
    # working project contains Source + authored Data + current generated Story.
    # Packs remain downstream generated products and never outrank this Project.
    from cf.ifserver.data.project_paths import project_root_for_story_id, project_semantic_root
    for row in rows:
        sid = str(row['story_id'])
        generated_story = products / sid / 'Story'
        if not generated_story.is_dir():
            raise RuntimeError(f'{sid}: staged Story closure missing after successful build: {generated_story}')
        project = project_root_for_story_id(sid)
        source_backed = bool(row.get('source_candidate'))
        project_story = project_semantic_root(project, source_backed=source_backed)
        if source_backed:
            # Validation is generated evidence, not a sealed candidate member.
            # Preserve the independent Test receipts across atomic restaging.
            prior = project_story / 'Validation'
            current_evidence = prior / row['source_candidate']
            if current_evidence.is_dir():
                _copytree(current_evidence, generated_story / 'Validation' / current_evidence.name)
        _replace_generated_tree(generated_story, project_story)
        print(f'[if-product-stage] {sid}: Project semantics updated {project_story}', flush=True)
        if source_backed:
            from cf.ifserver.data.project_source import verify_source_story_product, read_inform7_candidate_member
            from cf.ifserver.engine.visualization import build_source_story_site
            from cf.ifserver.assets.asset_management import assets_root
            receipt = verify_source_story_product(project_story, identity=row['source_candidate'], project=project)
            semantic = json.loads(read_inform7_candidate_member(project_story, receipt, 'semantic.json'))
            profile = json.loads(read_inform7_candidate_member(project_story, receipt, 'native_game.json'))
            result = build_source_story_site(project, semantic, profile, assets_root=assets_root())
            print('[if-product-stage] SITE ' + json.dumps(result, ensure_ascii=False), flush=True)
    return {'products_root':str(products),'stories':len(rows),'target_story':str(rows[0]['story_id']) if target else None,'layout':['ifplayer.html','ifeditor.html',*(destination for _,destination in SOURCE_TREES),'Story'],'project_story_snapshots':True}

def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--repo-root',type=Path,required=True); ap.add_argument('--story'); a=ap.parse_args(argv); print(json.dumps(stage(a.repo_root,a.story),indent=2)); return 0
if __name__=='__main__': raise SystemExit(main())
