#!/usr/bin/env python3
"""Publish IF Packs by selecting the already-working Play closure."""
from __future__ import annotations

import sys
from pathlib import Path

import argparse,base64,fnmatch,hashlib,json,shutil,stat,sys,tarfile,re,os,time,tempfile
from pathlib import Path
from cf.build_cinterforge.interactiveFiction.if_build_layout import if_root,pack_build_root,starter_pack_root,product_staging_root,story_play_root,projects_root
SCHEMA='cinterforge.if.packs.v4'
PLAY_DIRS=('Runtime','Story','Style','Media')
STARTER_DIRS=('Runtime','Style','Media','Authoring')
STARTER_IGNORE=('__pycache__','*.pyc','.DS_Store','__MACOSX','._*','Thumbs.db','desktop.ini')
from .stage_if_story_products import PLAY_BOOTSTRAP, PLAY_FILE_RESOURCES, PLAY_CATALOG, _is_runtime_file, _standalone_catalog, _standalone_module_sources, SITE_BUILD_DIRECTORY, site_build_workspace


from cf.ifserver.engine.build_layout import if_browser_code_root

def _rmtree_strict(path:Path,*,attempts:int=20,delay:float=0.1)->None:
    """Remove a detached generated tree, retrying only macOS ENOTEMPTY races."""
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            if getattr(exc,'errno',None)!=66 or attempt+1>=attempts:
                raise
            time.sleep(delay)
    raise RuntimeError(f'Could not remove generated directory: {path}')


def _unique_sibling(path:Path,label:str)->Path:
    """Return a short, visible generated-work sibling.

    These directories are disposable publication/install scratch state. Keep the
    name readable and visible; a stale same-PID work tree is safe to remove.
    """
    candidate=path.parent/f'_cf_{label[:1]}_{os.getpid():x}'
    if candidate.exists():
        _rmtree_strict(candidate)
    return candidate


def _replace_directory(staged:Path,destination:Path)->None:
    """Atomically publish a staged directory without deleting the live tree in place.

    macOS can return ENOTEMPTY when shutil.rmtree() races a process still touching a
    generated tree.  Move the old tree out of the canonical path first, publish the
    replacement, then remove the detached old tree.  A cleanup failure remains loud.
    """
    destination.parent.mkdir(parents=True,exist_ok=True)
    if staged.stat().st_dev != destination.parent.stat().st_dev:
        # Copy to the destination filesystem before the atomic publication.
        # The original, verified candidate remains available if copying fails.
        with tempfile.TemporaryDirectory(prefix='_cf_pack_', dir=destination.parent) as scratch:
            local = Path(scratch) / 'candidate'
            shutil.copytree(staged, local, ignore=shutil.ignore_patterns(*STARTER_IGNORE))
            _replace_directory(local, destination)
        return
    retired=_unique_sibling(destination,'retired')
    if destination.exists():
        destination.rename(retired)
    try:
        staged.rename(destination)
    except Exception:
        if retired.exists() and not destination.exists():
            retired.rename(destination)
        raise
    if retired.exists():
        _rmtree_strict(retired)

def _attach_site_game(project:Path, game:Path, sid:str)->None:
    """Publish the exact validated portable Game closure inside the public Site."""
    site=project/'Site'
    play=site/'play.html'
    manifest=site/'site-manifest.json'
    if site.is_symlink() or not play.is_file() or not manifest.is_file():
        raise RuntimeError(f'{sid}: generated Site play page missing')
    _validate_pack(game,sid)
    value=json.loads(manifest.read_text(encoding='utf-8'))
    receipt=json.loads((game/'Story/candidate.json').read_text(encoding='utf-8'))
    if receipt.get('source_sha256') != value.get('source_sha256'):
        raise RuntimeError(f'{sid}: Site and Game source mismatch')
    destination=site/'Game'
    if destination.is_symlink():
        raise PermissionError('Site Game output cannot be a symbolic link')
    with site_build_workspace(project) as scratch:
        staged = scratch / 'Game'
        retired = scratch / 'previous-Game'
        shutil.copytree(game, staged, ignore=shutil.ignore_patterns(*STARTER_IGNORE))
        _validate_pack(staged, sid)
        if destination.exists():
            destination.rename(retired)
        try:
            staged.rename(destination)
        except BaseException:
            if retired.exists() and not destination.exists():
                retired.rename(destination)
            raise
    text=play.read_text(encoding='utf-8')
    pending='    <p data-game-pending>Game will be available after the playable pack is built.</p>'
    frame='    <iframe class="game-frame" title="Playable story" src="Game/index.html"></iframe>'
    if pending in text:
        play.write_text(text.replace(pending,frame),encoding='utf-8')
    elif frame not in text:
        raise RuntimeError(f'{sid}: unexpected generated Site play page')
    value['game_entry']='Game/index.html'
    manifest.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def _registry(repo:Path):
    from cf.ifserver.data.story_registry import REGISTRY_PATH
    data=json.loads(REGISTRY_PATH.read_text())
    return [r for r in data.get('stories',[]) if isinstance(r,dict) and r.get('story_id')]

def _effective_registry(repo:Path, staging:Path):
    # The generated catalog is authoritative for workbook/acquired stories.
    # The checked-in registry contributes metadata for first-class local stories,
    # but a downloadable story must not be duplicated there merely to be buildable.
    by_id={str(r['story_id']):dict(r) for r in _registry(repo)}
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

def _validate_product(p:Path,sid:str):
    # ProductStaging is the disposable editor/player shell. The successful Story
    # is Project-owned and is deliberately not required here. Pack assembly joins
    # this shell with Projects/<story>/Story below.
    required=('ifplayer.html','ifeditor.html','Runtime','Style','Media','Authoring',PLAY_BOOTSTRAP,PLAY_FILE_RESOURCES)
    missing=[x for x in required if not (p/x).exists()]
    if missing: raise RuntimeError(f'{sid}: staged IFPlayer product incomplete: {missing}')
    # Shared Assets are never part of a staged story product. Projects retain
    # portable <builds>/... references and standalone builds resolve them to the
    # authoritative Cloudflare Assets location. Catch any producer regression
    # here before the Pack is assembled.
    if (p/'Assets').exists():
        raise RuntimeError(f'{sid}: shared Assets leaked into staged IFPlayer product')

def _validate_pack(p:Path,sid:str):
    manifest=p/'manifest.json'
    if manifest.is_file() and json.loads(manifest.read_text(encoding='utf-8')).get('presentation')=='terminal':
        from . import terminal_play
        return terminal_play.validate(p,sid)
    required=('index.html',*PLAY_DIRS); missing=[x for x in required if not (p/x).exists()]
    if missing: raise RuntimeError(f'{sid}: Pack Play closure incomplete: {missing}')
    forbidden=('ifeditor.html','Authoring','Server')
    leaked=[x for x in forbidden if (p/x).exists()]
    if leaked: raise RuntimeError(f'{sid}: authoring/server content leaked into Pack: {leaked}')
    if list(p.rglob('*.py')): raise RuntimeError(f'{sid}: Python leaked into Pack')
    required_story_files=('world_gltf.gltf','world_svg.svg','canonical_graph.json','program.json','ifplayer_panels.json')
    missing_story=[name for name in required_story_files if not (p/'Story'/name).is_file()]
    if missing_story: raise RuntimeError(f'{sid}: Pack required Player artifacts missing: {missing_story}')
    # Shared Assets are deliberately absent from story Packs. The platform owns
    # the Cloudflare-backed Assets library and resolves every Assets/... request
    # through that verified shared cache. A Pack containing Assets is a build error.
    if (p/'Assets').exists():
        raise RuntimeError(f'{sid}: shared Assets leaked into story Pack')
    file_bundle=p/PLAY_FILE_RESOURCES
    if not file_bundle.is_file():
        raise RuntimeError(f'{sid}: Pack direct-file resource bundle missing: {file_bundle}')
    bundle_text=file_bundle.read_text(encoding='utf-8',errors='replace')
    if '"Assets/' in bundle_text:
        raise RuntimeError(f'{sid}: shared Assets leaked into direct-file resource bundle')
    bootstrap=p/PLAY_BOOTSTRAP
    if not bootstrap.is_file():
        raise RuntimeError(f'{sid}: Pack standalone bootstrap missing: {bootstrap}')
    boot=bootstrap.read_text(encoding='utf-8')
    for flag in ('STANDALONE_GAME', 'RESOURCE_ONLY', 'AUTO_PLAY'):
        if f'window.CINTERFORGE_IF_{flag} = true;' not in boot:
            raise RuntimeError(f'{sid}: Pack bootstrap missing {flag}')
    story_url=re.search(r'window\.CINTERFORGE_IF_STORY_URL = ("[^"\n]+");',boot)
    if not story_url or not (p/json.loads(story_url.group(1))).is_file():
        raise RuntimeError(f'{sid}: Pack bootstrap references a missing story runtime')
    if 'CINTERFORGE_IF_AUTHORING_BASE' in boot:
        raise RuntimeError(f'{sid}: authoring bootstrap leaked into standalone Pack')
    catalog=(p/PLAY_CATALOG)
    if not catalog.is_file() or 'window.CINTERFORGE_IF_PROJECTS' not in catalog.read_text(encoding='utf-8'):
        raise RuntimeError(f'{sid}: Pack local catalog bootstrap missing')
    prefix='window.CINTERFORGE_IF_FILE_RESOURCES='
    resource_line=next((line for line in bundle_text.splitlines() if line.startswith(prefix)),None)
    if not resource_line or 'window.CINTERFORGE_IF_INSTALL_FILE_FETCH();' not in bundle_text:
        raise RuntimeError(f'{sid}: Pack has an unconfigured file resource adapter')
    resources=json.loads(resource_line[len(prefix):].removesuffix(';'))
    expected_resources={path.relative_to(p).as_posix():path for top in ('Story','Runtime/Engine/settings') for path in (p/top).rglob('*') if _is_runtime_file(path)}
    if set(resources)!=set(expected_resources):
        raise RuntimeError(f'{sid}: Pack embedded resource inventory does not match its physical Story/settings closure')
    for key,path in expected_resources.items():
        if base64.b64decode(resources[key],validate=True)!=path.read_bytes():
            raise RuntimeError(f'{sid}: Pack embedded resource differs from physical file: {key}')
    module_prefix='window.CINTERFORGE_IF_FILE_MODULES='
    module_line=next((line for line in bundle_text.splitlines() if line.startswith(module_prefix)),None)
    if not module_line or json.loads(module_line[len(module_prefix):].removesuffix(';'))!=_standalone_module_sources(p):
        raise RuntimeError(f'{sid}: Pack direct-file module closure missing or stale')
    graph=json.loads((p/'Story/canonical_graph.json').read_text(encoding='utf-8'))
    structural_edges=[edge for edge in (graph.get('edges') or []) if isinstance(edge,dict) and edge.get('type') in {'structural_exit','structural_procedural_bridge'}]
    if structural_edges and 'class=\"edge\"' not in (p/'Story/world_svg.svg').read_text(encoding='utf-8'):
        raise RuntimeError(f'{sid}: Pack graph has {len(structural_edges)} structural connections but world_svg.svg has no rendered Graphviz edges')
    html=(p/'index.html').read_text(encoding='utf-8')
    from html.parser import HTMLParser
    from urllib.parse import urlsplit, unquote
    class EntryResources(HTMLParser):
        def __init__(self):
            super().__init__(); self.paths=[]
        def handle_starttag(self,tag,attrs):
            attrs=dict(attrs)
            ref=attrs.get('src') if tag=='script' else attrs.get('href') if tag=='link' and 'stylesheet' in (attrs.get('rel') or '').split() else None
            if ref:
                url=urlsplit(ref)
                if not url.scheme and not url.netloc: self.paths.append(unquote(url.path))
    refs=EntryResources(); refs.feed(html)
    for entry in (PLAY_BOOTSTRAP,PLAY_FILE_RESOURCES,PLAY_CATALOG):
        if entry not in refs.paths:
            raise RuntimeError(f'{sid}: Pack HTML does not load required entrypoint: {entry}')
    for entry in refs.paths:
        if not (p/entry).is_file():
            raise RuntimeError(f'{sid}: Pack HTML references missing resource: {entry}')
    if re.search(r'(?:src|href)=["\']/[^"\']+',html): raise RuntimeError(f'{sid}: Player HTML contains root-absolute resource URLs')

def _progress(message):
    print(f'[IF PACKS] {message}',flush=True)


class _PackHashes:
    """Disposable SHA-256 memo, never a substitute for the exact file inventory.

    On POSIX, inode + change time also detect same-size edits with restored mtime.
    Windows creation time is not a reliable change time, so hash there every run.
    Missing/invalid memo entries simply cause a fresh content read.
    """
    def __init__(self,path):
        self.path=path
        self.files={}
        try:
            value=json.loads(path.read_text(encoding='utf-8'))
            if value.get('schema')==1 and isinstance(value.get('files'),dict):
                self.files=value['files']
        except (OSError,ValueError,AttributeError):
            pass
        self.read_bytes=0
        self.last=time.monotonic()

    def digest(self,path):
        st=path.stat()
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f'Non-regular IF Pack input: {path}')
        stamp=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_mode]
        key=str(path)
        prior=self.files.get(key)
        if (os.name!='nt' and isinstance(prior,list) and len(prior)==2
                and prior[0]==stamp and isinstance(prior[1],str)
                and re.fullmatch(r'[0-9a-f]{64}',prior[1])):
            return st.st_size,prior[1],stat.S_IMODE(st.st_mode)
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):
                h.update(chunk); self.read_bytes+=len(chunk)
                now=time.monotonic()
                if now-self.last>=5:
                    _progress(f'Verifying content: {self.read_bytes/1048576:,.1f} MiB read')
                    self.last=now
        after=path.stat()
        if stamp!=[after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns,after.st_mode]:
            raise RuntimeError(f'IF Pack input changed during verification: {path}')
        self.files[key]=[stamp,h.hexdigest()]
        return st.st_size,h.hexdigest(),stat.S_IMODE(st.st_mode)

    def relocate(self,staged,destination):
        # The directory rename preserves file identities; the next stat still
        # checks the complete stamp before reusing any hash.
        for key in list(self.files):
            p=Path(key)
            if p.is_relative_to(staged):
                self.files[str(destination/p.relative_to(staged))]=self.files.pop(key)

    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        # Drop retired work paths and deleted members, keep other scoped packs.
        self.files={key:value for key,value in self.files.items() if Path(key).is_file()}
        tmp=self.path.with_name(f'{self.path.name}.{os.getpid()}.tmp')
        try:
            tmp.write_text(json.dumps({'schema':1,'files':self.files},separators=(',',':')),encoding='utf-8')
            tmp.replace(self.path)
        finally:
            tmp.unlink(missing_ok=True)


def _tree(root,hashes,*,prefix='',ignore=(),destination=False):
    """Inventory directories (including empty ones) and actual file contents."""
    files={}; dirs=set()
    def visit(path,rel,ancestors):
        if destination and path.is_symlink():
            raise RuntimeError(f'Unexpected link in existing IF Pack: {path}')
        if any(fnmatch.fnmatch(path.name,pattern) for pattern in ignore) and rel!=prefix:
            return
        if path.is_dir():
            st=path.stat(); identity=(st.st_dev,st.st_ino)
            if identity in ancestors:
                raise RuntimeError(f'Cyclic IF Pack input directory: {path}')
            if rel: dirs.add(rel)
            for child in sorted(path.iterdir(),key=lambda p:p.name):
                visit(child,f'{rel}/{child.name}' if rel else child.name,ancestors|{identity})
        else:
            files[rel]=hashes.digest(path)
    if not root.is_dir():
        raise RuntimeError(f'IF Pack tree missing: {root}')
    visit(root,prefix,set())
    return dirs,files


def _expected(sources,entries,hashes,*,generated=None,ignore=()):
    dirs=set(); files={}
    for name,source in sources.items():
        d,f=_tree(source,hashes,prefix=name,ignore=ignore)
        dirs.update(d); files.update(f)
    for name,source in entries.items():
        files[name]=hashes.digest(source)
    for name,content in (generated or {}).items():
        # Manifest is generated rather than copied. Bootstrap retains its source mode.
        mode=files[name][2] if name in files else None
        files[name]=(len(content),hashlib.sha256(content).hexdigest(),mode)
    return dirs,files


def _mismatch(destination,expected,hashes,*,starter=False):
    if not destination.is_dir() or destination.is_symlink():
        return 'missing or invalid destination'
    try:
        dirs,files=_tree(destination,hashes,ignore=STARTER_IGNORE,destination=True)
    except (OSError,RuntimeError) as exc:
        return str(exc)
    expected_dirs,expected_files=expected
    # The existing downstream product-bundle producer owns this generated file.
    # Keep it on a no-op; that producer still validates and refreshes it.
    if starter:
        files.pop('product_manifest.json',None)
    if dirs!=expected_dirs or files.keys()!=expected_files.keys():
        missing=sorted((expected_dirs-dirs)|(expected_files.keys()-files.keys()))
        extra=sorted((dirs-expected_dirs)|(files.keys()-expected_files.keys()))
        return f'inventory changed (missing={missing[:3]}, extra={extra[:3]})'
    for name,(size,digest,mode) in expected_files.items():
        actual=files[name]
        if actual[:2]!=(size,digest) or (mode is not None and actual[2]!=mode):
            return f'content or mode changed: {name}'
    return None


def _assemble(label,staged,destination,sources,entries,hashes,*,generated=None,ignore=(),starter=False,validate=None):
    started=time.monotonic()
    _progress(f'{label}: checking source and retained pack')
    expected=_expected(sources,entries,hashes,generated=generated,ignore=ignore)
    total=sum(value[0] for value in expected[1].values())
    reason=_mismatch(destination,expected,hashes,starter=starter)
    if reason is None:
        if validate: validate(destination)
        _progress(f'{label}: REUSE verified ({len(expected[1]):,} files, {total/1048576:,.1f} MiB, {time.monotonic()-started:.1f}s)')
        return False
    _progress(f'{label}: BUILD ({reason}; {total/1048576:,.1f} MiB)')
    staged.mkdir(parents=True)
    copied=0; last=time.monotonic()
    def copy(source,target):
        nonlocal copied,last
        result=shutil.copy2(source,target)
        copied+=Path(target).stat().st_size
        now=time.monotonic()
        if now-last>=2:
            _progress(f'{label}: copied {copied/1048576:,.1f} MiB ({now-started:.1f}s)')
            last=now
        return result
    for name,source in entries.items():
        copy(source,staged/name)
    for name,source in sources.items():
        shutil.copytree(source,staged/name,copy_function=copy,
                        ignore=shutil.ignore_patterns(*ignore) if ignore else None)
    for name,content in (generated or {}).items():
        (staged/name).write_bytes(content)
    reason=_mismatch(staged,expected,hashes,starter=starter)
    if reason is not None:
        raise RuntimeError(f'{label}: staged pack verification failed: {reason}')
    if validate: validate(staged)
    _progress(f'{label}: BUILT and verified ({copied/1048576:,.1f} MiB copied, {time.monotonic()-started:.1f}s)')
    return True


def build(repo_root:Path,target_story:str|None=None)->dict:
    repo=Path(repo_root).resolve(); staging=product_staging_root(repo); products=staging/'Products'; scratch=pack_build_root(repo)
    target=str(target_story or '').strip().casefold()
    temp=_unique_sibling(scratch,'story-build' if target else 'build')
    if not products.is_dir(): raise RuntimeError(f'Staged IF products missing: {products}')
    stories=[]
    _progress(f"Reading story catalog: {staging}")
    rows=_effective_registry(repo,staging)
    rows_by_id = {str(row.get('story_id') or ''): row for row in rows}

    if target:
        # A Project -> Build is transactional and scoped to the selected story.
        # Other launcher entries may intentionally have no ordinary story build
        # row (for example a metaproject), and must never block this Project's
        # successful Story/Play publication.
        rows=[
            row for row in rows
            if target in {
                str(row.get('story_id') or '').casefold(),
                str(row.get('alias') or '').casefold(),
            }
        ]
        if len(rows)!=1:
            raise RuntimeError(
                f'Expected exactly one IF story for scoped Pack build {target_story!r}, '
                f'found {len(rows)}'
            )
    else:
        # Whole-product/update-data packaging is intentionally stricter: every
        # launcher Project must have a build catalog row before publishing the
        # complete collection.
        from cf.ifserver.data.project_catalog import generate_projects_manifest
        from .thumbnails import sync_authored_thumbnails
        _progress("Checking authored Agatha thumbnail locations")
        refreshed_thumbnails = sync_authored_thumbnails(repo, projects_root(repo))
        _progress(f"Thumbnail sync complete: {len(refreshed_thumbnails)} refreshed")

        # The Editor launcher contains both runnable Story projects and authored
        # Series/metaprojects.  Series belong in the launcher, but they deliberately
        # have no standalone runtime/Play closure and therefore must not be required
        # to have a generated story-catalog row here.  Project metadata, rather than
        # the presence or absence of a runtime, makes that distinction.
        _progress("Reading installed Project launcher catalog")
        project_catalog = generate_projects_manifest(
            mode='editor',
            publish=False,
            include_files=False,
        )
        runnable_launcher_ids = {
            str(project.get('id') or '')
            for project in project_catalog.get('projects', [])
            if isinstance(project, dict)
            and str(project.get('id') or '')
            and project.get('project_type') != 'Series'
        }
        missing_catalog_rows = sorted(runnable_launcher_ids - set(rows_by_id), key=str.casefold)
        if missing_catalog_rows:
            raise RuntimeError(f'Runnable launcher projects are missing build catalog rows: {missing_catalog_rows}')
        rows = [rows_by_id[story_id] for story_id in sorted(runnable_launcher_ids, key=str.casefold)]
    _progress(f"Preparing {len(rows)} Story Pack(s)")
    # The Starter Pack is the generic editor-capable IFPlayer application template.
    # Story Packs below are Player-only closures.  Keep these products distinct.
    ifp=if_browser_code_root(repo)/'IFPlayer'
    hashes=_PackHashes(scratch/'verification.json')
    replacements=[]
    rebuilt=0; reused=0
    temp.mkdir(parents=True)
    try:
        if not target:
            starter=temp/'Interactive Fiction Starter Pack'
            destination=starter_pack_root(repo)
            if _assemble('Starter Pack',starter,destination,
                         {name:ifp/name for name in STARTER_DIRS},
                         {name:ifp/name for name in ('ifplayer.html','ifeditor.html')},
                         hashes,ignore=STARTER_IGNORE,starter=True):
                replacements.append((starter,destination))
                rebuilt+=1
            else:
                reused+=1

        for index,row in enumerate(rows,1):
            sid=str(row['story_id'])
            product=products/sid
            if row.get('source_candidate'):
                if not (product/'Media/cinterforge-logo.png').is_file():
                    raise RuntimeError(f'{sid}: source-backed product missing Terminal media')
            else:
                _validate_product(product,sid)
            # Project Story is authoritative; staging provides the player shell.
            from cf.ifserver.data.project_paths import project_semantic_root, project_game_root
            project=projects_root(repo)/sid
            project_story=project_semantic_root(project, source_backed=bool(row.get('source_candidate')))
            if not project_story.is_dir():
                raise RuntimeError(f'{sid}: successful Project Story is missing: {project_story}')
            pack=temp/sid
            destination=project_game_root(project, source_backed=bool(row.get('source_candidate')))
            from . import terminal_play
            shell=temp/(sid+'-TerminalShell')
            terminal_play.create_shell(shell,ifp,product,project_story,row)
            pack_metadata={'schema':SCHEMA,'kind':'playable-pack','presentation':'terminal','story_id':sid,'entry':'index.html'}
            for key in ('title', 'description', 'author', 'version'):
                if isinstance(row.get(key), (str, int)) and row[key]:
                    pack_metadata[key] = str(row[key])
            if row.get('source_candidate'):
                pack_metadata.update(interpreter='glulxe',source_candidate=row['source_candidate'])
            manifest=json.dumps(pack_metadata,indent=2,sort_keys=True)+'\n'
            generated={'manifest.json':manifest.encode('utf-8')}
            if _assemble(f'{index}/{len(rows)} {sid}',pack,destination,
                         {name:project_story if name=='Story' else shell/name for name in PLAY_DIRS},
                         {'index.html':shell/'index.html'},hashes,generated=generated,ignore=STARTER_IGNORE+('Validation',SITE_BUILD_DIRECTORY),
                         validate=lambda path:terminal_play.validate(path,sid)):
                replacements.append((pack,destination)); rebuilt+=1
            else:
                reused+=1
            stories.append(sid)
        # Do not replace any live pack until every selected candidate validates.
        for staged,destination in replacements:
            _progress(f'Publishing verified pack: {destination}')
            _replace_directory(staged,destination)
            hashes.relocate(staged,destination)
        hashes.save()
        for sid in stories:
            if not rows_by_id[sid].get('source_candidate'):
                continue
            project = projects_root(repo)/sid
            if not (project/'Site/index.html').is_file():
                raise RuntimeError(f'{sid}: generated Site missing; run Story stage')
            _attach_site_game(project, project/'Game', sid)
            # Only remove recognized generated legacy outputs. Unknown directories
            # may contain older authored content; report rather than delete them.
            for name, marker in (('Story','candidate.json'), ('Play','manifest.json')):
                old = project/name
                if old.is_dir() and not old.is_symlink() and (old/marker).is_file():
                    try:
                        value = json.loads((old/marker).read_text(encoding='utf-8'))
                    except (OSError, ValueError):
                        continue
                    schema = ('cinterforge.inform7.build-candidate.v1' if name=='Story' else SCHEMA)
                    if value.get('schema')==schema and value.get('story_id')==sid:
                        _rmtree_strict(old)
                        _progress(f'{sid}: retired generated legacy {name}')
                if old.exists():
                    _progress(f'{sid}: retained unrecognized legacy {name}; inspect before removing')
    finally:
        _rmtree_strict(temp)
    _progress(f'Complete: {rebuilt} rebuilt, {reused} reused (including Starter Pack when selected)')

    return {
        'projects_root': str(projects_root(repo)),
        'stories': len(stories),
        'target_story': stories[0] if target else None,
        'model': 'project-owned-play-closure',
        'rebuilt_packs': rebuilt,
        'reused_packs': reused,
    }

def archive_packs(repo_root:Path,archive_root:Path):
    projects=projects_root(repo_root); out=Path(archive_root).resolve(); out.mkdir(parents=True,exist_ok=True); result=[]
    for project in sorted((p for p in projects.glob('STORY-*') if p.is_dir()),key=lambda p:p.name.casefold()):
        from cf.ifserver.data.project_paths import project_game_root
        pack=project_game_root(project)
        if not pack.is_dir(): continue
        safe=re.sub(r'[^A-Za-z0-9._-]+','-',project.name).strip('-'); archive=out/f'{safe}.tar.gz'
        with tarfile.open(archive,'w:gz') as tf: tf.add(pack,arcname=project.name)
        result.append(archive)
    return result

def main(argv=None):
    ap=argparse.ArgumentParser();ap.add_argument('--repo-root',type=Path,required=True);ap.add_argument('--archive-root',type=Path);ap.add_argument('--story');a=ap.parse_args(argv);r=build(a.repo_root,a.story)
    if a.archive_root:r['archives']=[str(x) for x in archive_packs(a.repo_root,a.archive_root)]
    print(json.dumps(r,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
