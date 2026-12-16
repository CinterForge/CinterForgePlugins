#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import argparse, errno, gzip, hashlib, json, os, shutil, tarfile, tempfile, time, urllib.error, urllib.parse, urllib.request
from contextlib import contextmanager
from cf.ifserver.data.project_paths import project_game_root
from .stage_if_story_products import SITE_BUILD_DIRECTORY
from pathlib import Path
# v3 remains the distribution contract.  The optional 'series' collection is an
# additive extension; changing the schema for it would make an updated Setup unable
# to consume the already-published v3 manifest before the next Publish.
SCHEMA='cinterforge.if.story-pack-deltas.v3'
COMMON=('Runtime','Style','Media')
SHARED_TOP=COMMON


def _rmtree_strict(path, *, attempts=100, delay=0.1):
    """Remove a detached generated tree, including read-only Git files on Windows.

    Story Packs are product-owned snapshots, so replacement must remove the retired
    snapshot completely. Git object files can carry the Windows read-only attribute;
    clear that attribute when deletion itself reports access denied, then retry.
    Transient file locks are retried for the same bounded interval.
    """
    path=Path(path)

    def make_writable_and_retry(function, filename, error_info):
        error=error_info[1]
        if not isinstance(error, PermissionError):
            raise error
        target=Path(filename)
        try:
            target.chmod(target.stat().st_mode | 0o700)
        except FileNotFoundError:
            return
        function(filename)

    for attempt in range(attempts):
        try:
            shutil.rmtree(path, onerror=make_writable_and_retry)
            return
        except FileNotFoundError:
            if not path.exists():
                return
            if attempt + 1 >= attempts:
                raise
            time.sleep(delay)
        except (PermissionError, OSError) as exc:
            retryable=isinstance(exc, PermissionError) or exc.errno in (errno.ENOTEMPTY, errno.EACCES, errno.EPERM)
            if not retryable or attempt + 1 >= attempts:
                raise
            time.sleep(delay)


@contextmanager
def _packaging_stage(parent, prefix):
    """Keep packaging scratch in the generated output tree and retry transient cleanup."""
    work = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
    try:
        yield work
    except BaseException as error:
        try:
            _rmtree_strict(work)
        except OSError as cleanup_error:
            error.add_note(f"Could not remove packaging scratch {work}: {cleanup_error}")
        raise
    else:
        _rmtree_strict(work)


def _unique_sibling(path, label):
    """Return a new short, visible generated-work sibling without touching old recovery data."""
    path = Path(path)
    prefix = f'_cf_{label[:1]}_{os.getpid():x}'
    for sequence in range(1000):
        suffix = '' if sequence == 0 else f'_{sequence:x}'
        candidate = path.parent / f'{prefix}{suffix}'
        if not candidate.exists():
            return candidate
    raise RuntimeError(f'Could not allocate temporary sibling beside {path}')


def _replace_directory(staged, destination):
    """Publish a staged tree without deleting the live destination in place."""
    staged=Path(staged); destination=Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    retired=_unique_sibling(destination, 'retired')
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

def _pack_ids(root):
    root=Path(root); m=root/'manifest.json'; ids=[]
    if m.is_file(): ids=[str(x).strip() for x in json.loads(m.read_text()).get('packs') or [] if str(x).strip().startswith('STORY-')]
    if not ids: ids=[p.name for p in root.glob('STORY-*') if p.is_dir()]
    return sorted(set(ids),key=str.casefold)

def validate(root, expected_ids=None):
    root=Path(root); ids=_pack_ids(root)
    if not ids: raise RuntimeError(f'No Interactive Fiction story Packs found: {root}')
    if expected_ids is not None:
        expected=sorted({str(x).strip() for x in expected_ids if str(x).strip().startswith('STORY-')},key=str.casefold)
        missing=[sid for sid in expected if sid not in ids]
        if missing: raise RuntimeError(f'Interactive Fiction story Pack set is incomplete: missing {missing}')
        # The generated IF catalog names the runnable stories. Authored Series
        # projects (for example STORY-Frobozz) deliberately remain under Projects
        # without a standalone Play closure and must not enter the distribution.
        ids=expected
    for sid in ids:
        p=project_game_root(root/sid); missing=[x for x in ('index.html','Runtime','Story','Style','Media') if not (p/x).exists()]
        if missing: raise RuntimeError(f'{sid}: incomplete platform story Pack: {missing}')
        if (p/'Assets').exists(): raise RuntimeError(f'{sid}: shared Assets leaked into story Pack')
        if any(q.is_symlink() for q in p.rglob('*')): raise RuntimeError(f'{sid}: standalone story Pack contains symlink/alias')
    return ids

def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def _same(a,b):
    return b.is_file() and a.stat().st_size==b.stat().st_size and _sha(a)==_sha(b)

def _iter_distribution_files(pack: Path):
    """Yield project-owned files without entering generated top-level runtime state.

    Play/Runtime is intentional playable content.  Runtime at the project root is
    IFPlayer authoring/session output and can contain CodeWorkspace/Project views
    back into the repository, so it must be pruned before traversal.
    """
    # Git directories and worktree pointer files are checkout metadata, not
    # portable authored Project content. Keep the actual checked-out source.
    ignored_directories = {'__pycache__', '.pytest_cache', '__MACOSX', '.git'}
    ignored_files = {'.DS_Store', '.git'}

    for current_root, directory_names, file_names in os.walk(pack, topdown=True):
        current = Path(current_root)
        relative_root = current.relative_to(pack)

        directory_names[:] = [
            name for name in directory_names
            if name not in ignored_directories and not name.startswith('._')
            and not (relative_root == Path('.') and name == 'Runtime')
            and not (relative_root in (Path('Source/Intermediates'), Path('Intermediates')) and name == SITE_BUILD_DIRECTORY)
        ]

        for name in file_names:
            if name in ignored_files or name.startswith('._') or name.endswith('.pyc'):
                continue
            yield current / name

def _copy_delta(pack,starter,stage,progress=None):
    files=[]; omitted=0
    game=project_game_root(pack)
    play_manifest=game/'manifest.json'
    terminal=play_manifest.is_file() and json.loads(play_manifest.read_text(encoding='utf-8')).get('presentation')=='terminal'
    sources=sorted(_iter_distribution_files(pack),key=lambda p:p.as_posix().casefold())
    total=len(sources)
    for index,src in enumerate(sources,1):
        if progress and (index == 1 or index % 100 == 0 or index == total): progress(index,total,src)
        rel=src.relative_to(pack)

        # The distribution unit is the complete Project, not merely its Play
        # closure.  Only Play/Runtime, Play/Style, and Play/Media can be omitted
        # when they are byte-identical to the shared Starter Pack.  Source, Data,
        # Story, Project metadata, thumbnails, and every other project-owned file
        # must remain in the story archive so a fresh Mac/Windows install is an
        # editor-capable Project rather than a Play-only shell.
        play_relative = Path(*rel.parts[1:]) if rel.parts and rel.parts[0] == game.name else None
        common = bool(play_relative and play_relative.parts and play_relative.parts[0] in SHARED_TOP)
        if not terminal and common and _same(src, starter / play_relative):
            omitted += 1
            continue

        dst=stage/rel; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst); files.append(rel.as_posix())
    return files,omitted


def _stage_digest(stage: Path) -> str:
    digest=hashlib.sha256()
    for path in sorted((p for p in Path(stage).rglob('*') if p.is_file()), key=lambda p:p.relative_to(stage).as_posix().casefold()):
        rel=path.relative_to(stage).as_posix()
        digest.update(rel.encode('utf-8')); digest.update(b'\0')
        digest.update(_sha(path).encode('ascii')); digest.update(b'\0')
    return digest.hexdigest()


def _archive_matches_stage(archive: Path, sid: str, stage: Path) -> bool:
    """Content comparison used to preserve pre-fix archives without repacking/reuploading them."""
    if not archive.is_file(): return False
    expected={p.relative_to(stage).as_posix():_sha(p) for p in stage.rglob('*') if p.is_file()}
    seen={}
    try:
        with tarfile.open(archive,'r:gz') as tf:
            for member in tf.getmembers():
                if not member.isfile(): continue
                prefix=f'{sid}/'
                if not member.name.startswith(prefix): return False
                rel=member.name[len(prefix):]
                if rel not in expected: return False
                f=tf.extractfile(member)
                if f is None: return False
                h=hashlib.sha256()
                for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
                seen[rel]=h.hexdigest()
    except (OSError, tarfile.TarError):
        return False
    return seen==expected


def _write_deterministic_tar_gz(stage: Path, sid: str, archive: Path) -> None:
    """Write byte-stable story deltas: sorted paths and normalized tar/gzip metadata."""
    tmp=archive.with_suffix(archive.suffix+'.tmp')
    tmp.unlink(missing_ok=True)
    paths=[stage] + sorted(stage.rglob('*'), key=lambda p:p.relative_to(stage).as_posix().casefold())
    with tmp.open('wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=6, mtime=0) as gz, tarfile.open(fileobj=gz, mode='w') as tf:
        for path in paths:
            rel=Path(sid) if path==stage else Path(sid)/path.relative_to(stage)
            info=tf.gettarinfo(str(path), arcname=rel.as_posix())
            info.mtime=0; info.uid=0; info.gid=0; info.uname=''; info.gname=''
            if info.isfile():
                with path.open('rb') as f: tf.addfile(info,f)
            else:
                tf.addfile(info)
    tmp.replace(archive)


def _catalog_story_ids(catalog_path):
    catalog_path=Path(catalog_path)
    data=json.loads(catalog_path.read_text(encoding='utf-8'))
    items=data.get('items')
    if not isinstance(items,list):
        raise RuntimeError(f'Interactive Fiction catalog is missing items[]: {catalog_path}')
    ids=[]
    for item in items:
        if not isinstance(item,dict):
            raise RuntimeError(f'Interactive Fiction catalog contains a non-object story entry: {catalog_path}')
        sid=str(item.get('story_id') or '').strip()
        if sid.startswith('STORY-'):
            ids.append(sid)
    if not ids:
        raise RuntimeError(f'Interactive Fiction catalog contains no runnable stories: {catalog_path}')
    return sorted(set(ids),key=str.casefold)

def build(root,starter_root,output_root,catalog_path=None):
    root=Path(root).resolve(); starter=Path(starter_root).resolve(); out=Path(output_root).resolve()
    expected_ids=_catalog_story_ids(catalog_path) if catalog_path else None
    ids=validate(root,expected_ids) if expected_ids is not None else validate(root)
    if expected_ids is not None:
        ids=expected_ids
    if not starter.is_dir(): raise RuntimeError(f'Interactive Fiction Starter Pack missing: {starter}')
    out.mkdir(parents=True,exist_ok=True)
    previous_manifest={}
    previous_manifest_path=out/'manifest.json'
    if previous_manifest_path.is_file():
        try:
            previous_manifest={str(row.get('story_id')):row for row in (json.loads(previous_manifest_path.read_text()).get('packs') or [])}
        except Exception:
            previous_manifest={}
    rows=[]; keep_names={'manifest.json'}
    total_packs=len(ids)
    print(f'[if-story-pack] building {total_packs} story Pack deltas',flush=True)
    for pack_index,sid in enumerate(ids,1):
        archive=out/f'{sid}.tar.gz'
        print(f'[if-story-pack] {pack_index}/{total_packs} {sid}: scanning/comparing files...',flush=True)
        with _packaging_stage(out.parent, 'cinterforge-if-story-delta-') as td:
            stage=Path(td)/sid; stage.mkdir()
            def _progress(index,total,src):
                rel=src.relative_to(root/sid)
                print(f'[if-story-pack] {pack_index}/{total_packs} {sid}: compare {index}/{total} {rel}',flush=True)
            files,omitted=_copy_delta(root/sid,starter,stage,_progress)
            (stage/'story_pack_delta.json').write_text(json.dumps({'schema':SCHEMA,'story_id':sid,'files':files,'shared_files_omitted':omitted},indent=2)+'\n')
            semantic_sha256=_stage_digest(stage)
            previous=previous_manifest.get(sid) or {}
            reuse=(archive.is_file() and previous.get('semantic_sha256')==semantic_sha256 and previous.get('sha256')==_sha(archive))
            if not reuse and archive.is_file() and (not previous.get('semantic_sha256') or previous.get('sha256') != _sha(archive)):
                reuse=_archive_matches_stage(archive,sid,stage)
            if reuse:
                print(f'[if-story-pack] {pack_index}/{total_packs} {sid}: unchanged delta; preserving existing archive',flush=True)
            else:
                print(f'[if-story-pack] {pack_index}/{total_packs} {sid}: compressing delta files={len(files)} shared_omitted={omitted}...',flush=True)
                _write_deterministic_tar_gz(stage,sid,archive)
        keep_names.add(archive.name)
        archive_bytes=archive.stat().st_size
        print(f'[if-story-pack] {pack_index}/{total_packs} {sid}: done archive_bytes={archive_bytes}',flush=True)
        rows.append({'story_id':sid,'archive':archive.name,'bytes':archive_bytes,'sha256':_sha(archive),'semantic_sha256':semantic_sha256,'shared_files_omitted':omitted})
    # Series projects such as Frobozz are authored Projects in their own right.
    # They have no standalone Play closure, but their Source/Data/map/reference
    # content is required by the editor.  Distribute the complete Project tree;
    # shipping only metaproject.json creates the misleading three-file Frobozz
    # shell seen on clean Mac/Windows builders.
    series=[]
    for project in sorted(root.glob('STORY-*')):
        if not project.is_dir() or project.name in ids:
            continue

        metadata_path=project/'Project'/'metaproject.json'
        if not metadata_path.is_file():
            continue

        metadata=json.loads(metadata_path.read_text(encoding='utf-8'))
        if metadata.get('schema')!='cinterforge.if.project.v1' or metadata.get('project_type')!='Series':
            raise RuntimeError(f'Invalid IF Series metadata: {metadata_path}')

        archive_name=f'{project.name}.series.tar.gz'
        archive=out/archive_name
        with _packaging_stage(out.parent, 'cinterforge-if-series-') as td:
            staged=Path(td)/project.name
            # A Series is distributed as the complete authored Project tree.
            # Do not strip Play/: Frobozz can contain generated/runtime material
            # there that is still part of the project consumers must receive.
            # The previous Series packager removed Play entirely, which is why a
            # clean builder received only the small Source/Data/Project shell.
            def ignore_series_generated(path, names):
                ignored = set(shutil.ignore_patterns('__pycache__', '*.pyc', '.DS_Store', '.git')(path, names))
                # Runtime/ is an IFPlayer-generated authoring/session workspace.
                # It can contain Runtime/CodeWorkspace/Project pointing/copying back
                # into the project/repository, so packaging it recursively re-enters
                # the project and eventually the entire Cinter tree.  Series archives
                # contain authored project state plus the intentional Play closure,
                # never this generated top-level Runtime workspace.
                if Path(path).resolve() == project.resolve() and 'Runtime' in names:
                    ignored.add('Runtime')
                return ignored

            shutil.copytree(
                project,
                staged,
                ignore=ignore_series_generated,
            )
            _write_deterministic_tar_gz(staged,project.name,archive)

        keep_names.add(archive_name)
        series.append({
            'story_id':project.name,
            'archive':archive_name,
            'bytes':archive.stat().st_size,
            'sha256':_sha(archive),
        })
    for stale in out.iterdir():
        if stale.is_file() and stale.name not in keep_names:
            stale.unlink()
    manifest={'schema':SCHEMA,'packs':rows,'series':series}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'[if-story-pack] complete packs={len(rows)} output={out}',flush=True)
    return {'output_root':str(out),'packs':len(rows),'archives':rows}

def _extract_tar_data_compatible(tf, destination):
    """Python 3.11-compatible equivalent of extractall(filter='data') for our generated archives."""
    destination=Path(destination).resolve()
    members=tf.getmembers()
    for member in members:
        name=member.name.replace('\\','/')
        parts=Path(name).parts
        if member.issym() or member.islnk():
            raise RuntimeError(f'Interactive Fiction story Pack archive contains link: {member.name}')
        if Path(name).is_absolute() or '..' in parts:
            raise RuntimeError(f'Interactive Fiction story Pack archive contains unsafe path: {member.name}')
        target=(destination/name).resolve()
        try:
            target.relative_to(destination)
        except ValueError as exc:
            raise RuntimeError(f'Interactive Fiction story Pack archive escapes destination: {member.name}') from exc
    tf.extractall(destination, members=members)

def _series_distribution_rows(manifest):
    """Return only Series entries that actually describe downloadable archives.

    The v3 manifest existed before Series archives were added.  Older published
    manifests can therefore contain Series metadata rows without archive/hash
    fields.  Those rows are not distribution objects and must not be fetched or
    installed.  New publishers add archive-backed rows without changing the v3
    story-pack contract.
    """
    rows=[]
    for row in manifest.get('series',[]) or []:
        if not isinstance(row,dict):
            continue
        archive=str(row.get('archive') or '').strip()
        sha256=str(row.get('sha256') or '').strip().lower()
        if archive and len(sha256)==64:
            rows.append(row)
    return rows

def validate_bundle(bundle_root):
    bundle=Path(bundle_root).resolve()
    manifest_path=bundle/'manifest.json'
    if not manifest_path.is_file(): raise RuntimeError(f'Interactive Fiction story Pack delta manifest missing: {manifest_path}')
    manifest=json.loads(manifest_path.read_text()); rows=manifest.get('packs') or []
    if manifest.get('schema')!=SCHEMA or not rows: raise RuntimeError(f'Invalid Interactive Fiction story Pack delta manifest: {manifest_path}')
    for row in rows:
        sid=str(row.get('story_id') or '').strip(); archive=bundle/str(row.get('archive') or '')
        if not sid or not archive.is_file() or _sha(archive)!=row.get('sha256'):
            raise RuntimeError(f'{sid or "<unknown>"}: story Pack archive missing or hash mismatch: {archive}')
    for row in _series_distribution_rows(manifest):
        sid=str(row.get('story_id') or '')
        name=str(row.get('archive') or '')
        if not sid.startswith('STORY-') or name!=f'{sid}.series.tar.gz':
            raise RuntimeError(f'Invalid IF Series distribution entry: {row}')
        path=bundle/name
        if not path.is_file() or _sha(path)!=row.get('sha256'):
            raise RuntimeError(f'{sid}: IF Series archive missing or hash mismatch: {path}')
    return {'bundle_root':str(bundle),'packs':len(rows),'series':len(_series_distribution_rows(manifest))}

def _download_remote_file(url: str, destination: Path, expected_sha256: str = "") -> None:
    """Download a small story-pack distribution object with bounded retries."""
    destination=Path(destination); destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.is_file() and (not expected_sha256 or _sha(destination)==expected_sha256): return
    partial=destination.with_name(destination.name+'.part')
    for attempt in range(1,6):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'CinterForge-Setup/1'})
            with urllib.request.urlopen(req,timeout=120) as response, partial.open('wb') as output:
                while True:
                    chunk=response.read(1024*1024)
                    if not chunk: break
                    output.write(chunk)
            if expected_sha256 and _sha(partial)!=expected_sha256:
                raise RuntimeError(f'hash mismatch for {url}')
            os.replace(partial,destination); return
        except KeyboardInterrupt: raise
        except Exception as exc:
            if attempt==5: raise RuntimeError(f'Interactive Fiction story Pack download failed after 5 attempts: {url}: {exc}') from exc
            time.sleep(min(30,2**(attempt-1)))

def install_r2(config, provider, prefix, cache_root, root, starter_root, *, required_bucket=""):
    """Install story deltas from authenticated R2 using manifest-addressed GETs.

    Consumer credentials do not need bucket-list permission.  The signed manifest
    is the authoritative bundle index, matching the working IF resource installer.
    """
    try:
        from cf.build_cinterforge.publishing import cloudflare_r2_sync as r2
    except ModuleNotFoundError:
        from publishing import cloudflare_r2_sync as r2
    cfg=r2._load_config(Path(config),str(provider),required_bucket=required_bucket)
    base=str(prefix).strip('/')
    cache=Path(cache_root).resolve()
    cache.mkdir(parents=True,exist_ok=True)

    def fetch(rel, expected=''):
        rel=str(rel).strip()
        if not rel or '/' in rel or '\\' in rel:
            raise RuntimeError(f'Invalid Interactive Fiction story Pack object name: {rel!r}')
        key=f'{base}/{rel}' if base else rel
        dst=cache/rel
        if expected and dst.is_file() and _sha(dst)==expected:
            return dst
        _status,_headers,body=r2._request(cfg,'GET',key=key)
        pending=dst.with_name(dst.name+'.part')
        pending.write_bytes(body)
        if expected and _sha(pending)!=expected:
            pending.unlink(missing_ok=True)
            raise RuntimeError(f'Interactive Fiction story Pack hash mismatch: {key}')
        pending.replace(dst)
        return dst

    manifest_path=fetch('manifest.json')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    rows=manifest.get('packs') or []
    if manifest.get('schema')!=SCHEMA or not rows:
        raise RuntimeError(f'Invalid Interactive Fiction story Pack manifest from R2 prefix {base!r}')
    for row in rows:
        archive_name=str(row.get('archive') or '').strip()
        expected=str(row.get('sha256') or '').strip().lower()
        if not archive_name or '/' in archive_name or '\\' in archive_name or len(expected)!=64:
            raise RuntimeError(f'Invalid Interactive Fiction story Pack manifest row: {row}')
        fetch(archive_name,expected)
    for row in _series_distribution_rows(manifest):
        fetch(str(row['archive']),str(row['sha256']))
    validate_bundle(cache)
    return install(cache,root,starter_root)

def install_remote(base_url,cache_root,root,starter_root):
    """Install independently published story deltas from the public IF surface."""
    base=str(base_url).rstrip('/')
    cache=Path(cache_root).resolve(); cache.mkdir(parents=True,exist_ok=True)
    manifest_path=cache/'manifest.json'
    # The manifest is mutable at its stable distribution URL.  Never let an old
    # cached v2 manifest pin a consumer to the broken Play-only installer layout.
    manifest_path.unlink(missing_ok=True)
    _download_remote_file(base+'/manifest.json',manifest_path)
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema')!=SCHEMA or not (manifest.get('packs') or []):
        raise RuntimeError(f'Invalid Interactive Fiction story Pack manifest from {base}')
    for row in manifest['packs']:
        archive_name=str(row.get('archive') or '').strip()
        expected=str(row.get('sha256') or '').strip().lower()
        if not archive_name or '/' in archive_name or '\\' in archive_name or len(expected)!=64:
            raise RuntimeError(f'Invalid Interactive Fiction story Pack manifest row: {row}')
        _download_remote_file(base+'/'+urllib.parse.quote(archive_name),cache/archive_name,expected)
    for row in _series_distribution_rows(manifest):
        name=str(row['archive'])
        if name!=f"{row.get('story_id')}.series.tar.gz":
            raise RuntimeError(f'Invalid IF Series archive filename: {name}')
        _download_remote_file(base+'/'+urllib.parse.quote(name),cache/name,str(row['sha256']))
    validate_bundle(cache)
    return install(cache,root,starter_root)

def install(bundle_root,root,starter_root):
    bundle=Path(bundle_root).resolve(); root=Path(root).resolve(); starter=Path(starter_root).resolve()
    validate_bundle(bundle)
    manifest=json.loads((bundle/'manifest.json').read_text()); rows=manifest.get('packs') or []
    root.mkdir(parents=True,exist_ok=True); installed=[]
    for row in rows:
        sid=str(row['story_id']); archive=bundle/str(row['archive'])
        if not archive.is_file() or _sha(archive)!=row.get('sha256'): raise RuntimeError(f'{sid}: story Pack archive missing or hash mismatch: {archive}')
        dst=root/sid
        stage=_unique_sibling(dst, 'installing')
        stage.mkdir(parents=True)
        try:
            # Extract first: Terminal packs own their entire minimal closure and
            # must not inherit the full RPG Starter Pack on installation.
            with _packaging_stage(root,'terminal-install-') as td:
                with tarfile.open(archive,'r:gz') as tf: _extract_tar_data_compatible(tf,td)
                extracted=Path(td)/sid
                extracted_game=project_game_root(extracted)
                play=stage/extracted_game.name
                play.mkdir(parents=True)
                play_manifest=extracted_game/'manifest.json'
                terminal=play_manifest.is_file() and json.loads(play_manifest.read_text(encoding='utf-8')).get('presentation')=='terminal'
                if not terminal:
                    starter_html=starter/'ifplayer.html'
                    if not starter_html.is_file():
                        raise RuntimeError(f'{sid}: Starter Pack player entry is missing: {starter_html}')
                    shutil.copy2(starter_html,play/'index.html')
                    for name in COMMON:
                        src=starter/name
                        if not src.exists(): raise RuntimeError(f'{sid}: Starter Pack shared runtime missing: {src}')
                        shutil.copytree(src,play/name,ignore=shutil.ignore_patterns('.DS_Store','__MACOSX','._*')) if src.is_dir() else shutil.copy2(src,play/name)
                for src in extracted.rglob('*'):
                    if src.name=='story_pack_delta.json': continue
                    rel=src.relative_to(extracted)

                    # Archive paths are Project-relative.  Overlay them at the
                    # Project root.  The old installer incorrectly prefixed every
                    # archived path with Play/, turning Source into Play/Source,
                    # Data into Play/Data, and Play into Play/Play.  That left the
                    # installed Projects directory looking Play-only and made the
                    # editor catalog correctly report zero projects.
                    target=stage/rel
                    if src.is_dir(): target.mkdir(parents=True,exist_ok=True)
                    elif src.is_file(): target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,target)
            if terminal:
                from .terminal_play import validate as validate_terminal
                validate_terminal(play,sid)
            _replace_directory(stage,dst)
        except Exception:
            if stage.exists(): _rmtree_strict(stage)
            raise
        installed.append(sid)
    for row in _series_distribution_rows(manifest):
        sid=str(row['story_id'])
        archive=bundle/str(row['archive'])
        if not archive.is_file() or _sha(archive)!=row['sha256']:
            raise RuntimeError(f'{sid}: IF Series archive integrity failure')

        destination=root/sid
        stage=_unique_sibling(destination,'series-installing')
        try:
            with tempfile.TemporaryDirectory(prefix='cinterforge-if-series-install-') as td:
                with tarfile.open(archive,'r:gz') as tf:
                    _extract_tar_data_compatible(tf,td)
                extracted=Path(td)/sid
                if not (extracted/'Project'/'metaproject.json').is_file():
                    raise RuntimeError(f'{sid}: IF Series archive has no Project/metaproject.json')
                shutil.copytree(extracted,stage)
            _replace_directory(stage,destination)
        except Exception:
            if stage.exists():
                _rmtree_strict(stage)
            raise
    (root/'manifest.json').write_text(json.dumps({'schema':'cinterforge.if.packs.v4','model':'play-closure','packs':installed},indent=2)+'\n')
    validate(root,installed); return {'root':str(root),'packs':installed}

def main(argv=None):
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='cmd',required=True)
    b=sub.add_parser('build'); b.add_argument('--root',type=Path,required=True); b.add_argument('--starter-root',type=Path,required=True); b.add_argument('--output-root',type=Path,required=True); b.add_argument('--catalog',type=Path)
    i=sub.add_parser('install'); i.add_argument('--bundle-root',type=Path,required=True); i.add_argument('--root',type=Path,required=True); i.add_argument('--starter-root',type=Path,required=True)
    ir=sub.add_parser('install-remote'); ir.add_argument('--base-url',required=True); ir.add_argument('--cache-root',type=Path,required=True); ir.add_argument('--root',type=Path,required=True); ir.add_argument('--starter-root',type=Path,required=True)
    i2=sub.add_parser('install-r2'); i2.add_argument('--config',type=Path,required=True); i2.add_argument('--provider',required=True); i2.add_argument('--prefix',required=True); i2.add_argument('--cache-root',type=Path,required=True); i2.add_argument('--root',type=Path,required=True); i2.add_argument('--starter-root',type=Path,required=True)
    v=sub.add_parser('validate'); v.add_argument('--root',type=Path,required=True)
    vb=sub.add_parser('validate-bundle'); vb.add_argument('--bundle-root',type=Path,required=True)
    a=ap.parse_args(argv)
    r=build(a.root,a.starter_root,a.output_root,a.catalog) if a.cmd=='build' else install(a.bundle_root,a.root,a.starter_root) if a.cmd=='install' else install_remote(a.base_url,a.cache_root,a.root,a.starter_root) if a.cmd=='install-remote' else install_r2(a.config,a.provider,a.prefix,a.cache_root,a.root,a.starter_root) if a.cmd=='install-r2' else validate_bundle(a.bundle_root) if a.cmd=='validate-bundle' else {'root':str(a.root.resolve()),'packs':validate(a.root)}
    print(json.dumps(r,indent=2)); return 0
if __name__=='__main__': raise SystemExit(main())
