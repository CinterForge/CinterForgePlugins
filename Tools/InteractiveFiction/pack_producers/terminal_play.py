"""Compile a standalone Terminal presentation from the existing browser VM.

The Story tree remains intact for CraftMaster and other representations. The
hosted authoring IFPlayer remains unchanged. No RPG code is loaded by Terminal.
"""
from __future__ import annotations
from ServerSDK.Common.InteractiveFiction.StoryEntities import authored_member
from cf.ifserver.data.project_paths import authored_root
import base64, hashlib, html, json, re, shutil
from pathlib import Path
from .stage_if_story_products import _standalone_module_sources, _is_runtime_file

PRESENTATION='terminal'
ENGINE_FILES=('Runtime/Engine/Play/CIFBrowserHost.js','Runtime/Engine/Session/CinterIFSession.js','Runtime/Engine/Session/CinterZMachineRuntime.js')
PLAYER='Runtime/Terminal/TerminalPlay.js'
CSS='Style/TerminalPlay.css'
TEMPLATE='terminalplay.html'
STORY_SUFFIXES={'.z1','.z2','.z3','.z4','.z5','.z6','.z7','.z8','.zblorb','.ulx'}
IGNORE=shutil.ignore_patterns('.DS_Store','__MACOSX','._*','Thumbs.db','desktop.ini','__pycache__','*.pyc')

def story_file(story):
    files=[p for p in story.iterdir() if p.is_file() and p.suffix.casefold() in STORY_SUFFIXES]
    if len(files)!=1: raise RuntimeError(f'Terminal requires exactly one compiled story: {story}; found {len(files)}')
    return files[0]

def _json(value):
    return json.dumps(value,ensure_ascii=True,separators=(',',':')).replace('<','\\u003c')

def classic_module_bundle(root):
    """Package the pinned VM's named ES modules as ordinary script factories.

    This intentionally accepts only the single-line named-import/export forms
    used by this pinned upstream. Unsupported source changes fail Build rather
    than emitting a partially linked runtime. No eval, data URL, or network.
    """
    modules=_standalone_module_sources(root)
    factories=[]
    for key,encoded in modules.items():
        source=base64.b64decode(encoded).decode('utf-8')
        exports=[]
        def names(text):
            result=[n.strip() for n in text.split(',') if n.strip()]
            if any(not re.fullmatch(r'[A-Za-z_$][\w$]*',n) for n in result):
                raise RuntimeError(f'Unsupported Terminal module binding: {key}: {text}')
            return result
        def imp(m):
            return 'const {'+','.join(names(m[1]))+'}=require('+_json(m[2])+');'
        def reexport(m):
            return '{const mod=require('+_json(m[2])+');'+''.join('exports.'+n+'=mod.'+n+';' for n in names(m[1]))+'}'
        def declare(m):
            exports.append(m[2]); return m[1]+' '+m[2]
        source=re.sub(r"(?m)^\s*import\s*\{([^}\n]*)\}\s*from\s*['\"]([^'\"]+)['\"];?",imp,source)
        source=re.sub(r"(?m)^\s*export\s*\{([^}\n]*)\}\s*from\s*['\"]([^'\"]+)['\"];?",reexport,source)
        source=re.sub(r"(?m)^\s*export\s*\*\s*from\s*['\"]([^'\"]+)['\"];?",lambda m:'Object.assign(exports,require('+_json(m[1])+'));',source)
        source=re.sub(r'(?m)^\s*export\s+(class|const|function|var)\s+([A-Za-z_$][\w$]*)',declare,source)
        source=re.sub(r'(?m)^\s*export\s*\{\s*\};?','',source)
        if re.search(r'(?m)^\s*(?:import\s+(?!\()|export\s+)',source):
            raise RuntimeError(f'Unsupported Terminal module declaration: {key}')
        # Do not allow arbitrary JS to terminate its enclosing HTML script.
        if re.search(r'</script',source,re.I): raise RuntimeError(f'Unsafe script terminator: {key}')
        factories.append(_json('cinterforge-play/'+key)+':function(require,exports){\n'+source+'\n'+''.join('exports.'+n+'='+n+';\n' for n in exports)+'}')
    return "window.CINTERFORGE_TERMINAL_MODULE=(function(){const factories={"+','.join(factories)+"};const cache=Object.create(null);function require(key){if(Object.prototype.hasOwnProperty.call(cache,key))return cache[key];if(!Object.prototype.hasOwnProperty.call(factories,key))throw Error('Missing Terminal module: '+key);const exports=Object.create(null);cache[key]=exports;try{factories[key](require,exports);}catch(e){delete cache[key];throw e;}return exports;}return require;})();"

def _glulxe_modules(root):
    """Embed the pinned upstream VM and the shared Glk host, not a new interpreter."""
    from cf.runtime.if_runtime import prepare_glulxe_factory, GLULXE_HOST_JS
    from cf.ifserver.maintenance.install.glulxe_wasm_install import verify_local_runtime
    runtime = root/'Runtime/Libs/Glulxe'
    verify_local_runtime(runtime)
    factory = prepare_glulxe_factory((runtime/'glulxe.js').read_text(encoding='utf-8'))
    # The browser already provides the standard globals. Reuse the host class
    # only, without bare-V8 global polyfills or its process-global session slot.
    host = GLULXE_HOST_JS[GLULXE_HOST_JS.index('const cinterGlulxeSaveSlot='):GLULXE_HOST_JS.index('async function cinterGlulxeStart(')]
    wasm = base64.b64encode((runtime/'glulxe.wasm').read_bytes()).decode('ascii')
    result = factory+'\n'+host+'\nwindow.CINTERFORGE_GLULXE_WASM='+_json(wasm)+';'
    if re.search(r'</script', result, re.I):
        raise RuntimeError('Unsafe Glulxe script terminator')
    return result


def create_shell(shell, source, product, story, row):
    """Create the minimal reusable shell, then embed the exact compiled story."""
    shell.mkdir(parents=True)
    binary=story_file(story)
    glulx=binary.suffix.casefold()=='.ulx'
    engine_files = () if glulx else ENGINE_FILES
    for name in (*engine_files,PLAYER,CSS,TEMPLATE):
        origin=source/name
        dest=shell/name; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(origin,dest)
    # The authored project can customize its standalone presentation. Do not
    # edit generated Play/Style: Build replaces that output transactionally.
    project=story.parent.parent if story.name=='Intermediates' and story.parent.name=='Source' else story.parent
    override=authored_member(authored_root(project), 'GameTheme/TerminalPlay.css')
    if not override.is_file():
        override=project/CSS
    if override.is_file():
        if override.is_symlink() or not override.resolve().is_relative_to(project.resolve()):
            raise RuntimeError(f'Unsafe project Play stylesheet: {override}')
        custom=override.read_text(encoding='utf-8')
        if re.search(r'</style',custom,re.I):
            raise RuntimeError(f'Invalid project Play stylesheet: {override}')
        dest=shell/CSS
        dest.write_text(dest.read_text(encoding='utf-8')+'\n/* Project-authored overrides */\n'+custom+'\n',encoding='utf-8')
    if glulx:
        from cf.ifserver.data.project_source import verify_source_story_product
        from cf.ifserver.maintenance.install import glulxe_wasm_install as glulxe
        from cf.io.CinterIO import cinterforgeBuildsRootPath
        receipt=verify_source_story_product(story,identity=row['source_candidate'])
        if receipt.get('story_id')!=row['story_id'] or binary.name!='reference.ulx':
            raise RuntimeError('Source-backed Story runtime identity mismatch')
        runtime=glulxe.runtime_root(cinterforgeBuildsRootPath())
        members=glulxe.verify_local_runtime(runtime)
        destination=shell/'Runtime/Libs/Glulxe'
        destination.mkdir(parents=True)
        for name,path in members.items():
            shutil.copy2(path,destination/name)
    else:
        shutil.copytree(product/'Runtime/Libs/ZMachine',shell/'Runtime/Libs/ZMachine',ignore=IGNORE)
    (shell/'Media').mkdir(); shutil.copy2(product/'Media/cinterforge-logo.png',shell/'Media/cinterforge-logo.png')
    binary=story_file(story); data=binary.read_bytes()
    seed=json.loads((story/'program.json').read_text(encoding='utf-8')).get('random_seed',1)
    cfg={'story_id':str(row['story_id']),'title':str(row.get('title') or row['story_id']),'filename':binary.name,'sha256':hashlib.sha256(data).hexdigest(),'random_seed':seed,'story_base64':base64.b64encode(data).decode('ascii')}
    if glulx:
        cfg.update(interpreter="glulxe",source_candidate=row["source_candidate"])
    modules=_glulxe_modules(shell) if glulx else classic_module_bundle(shell)
    template=(shell/TEMPLATE).read_text(encoding='utf-8')
    replacements={'TITLE':html.escape(cfg['title']),'CSS':(shell/CSS).read_text(encoding='utf-8'),'MODULES':modules,'CONFIG':'window.CINTERFORGE_TERMINAL_GAME='+_json(cfg)+';','PLAYER':(shell/PLAYER).read_text(encoding='utf-8')}
    result=re.sub(r'%%([A-Z]+)%%',lambda m:replacements[m.group(1)],template)
    (shell/'index.html').write_text(result,encoding='utf-8'); (shell/TEMPLATE).unlink()
    return cfg

def validate(root,sid):
    binary=story_file(root/'Story')
    glulx=binary.suffix.casefold()=='.ulx'
    engine_files=('Runtime/Libs/Glulxe/LICENSE',) if glulx else (*ENGINE_FILES,'Runtime/Libs/ZMachine/LICENSE')
    for name in ('index.html','Story','Runtime','Style','Media',PLAYER,CSS,*engine_files):
        if not (root/name).exists(): raise RuntimeError(f'{sid}: missing Terminal Play member {name}')
    for name in ('Authoring','Assets','Server','Runtime/Engine/Play/CIFRPGRuntime.js','Runtime/Libs/HavokPhysics.wasm','Runtime/Libs/vendor'):
        if (root/name).exists(): raise RuntimeError(f'{sid}: non-Terminal runtime leaked into Play: {name}')
    page=(root/'index.html').read_text(encoding='utf-8')
    config=re.search(r'window\.CINTERFORGE_TERMINAL_GAME=(\{[^\n]*\});',page)
    if not config: raise RuntimeError(f'{sid}: missing Terminal bootstrap')
    cfg=json.loads(config.group(1)); binary=story_file(root/'Story')
    if cfg['story_id']!=sid or cfg['filename']!=binary.name or base64.b64decode(cfg['story_base64'],validate=True)!=binary.read_bytes() or cfg['sha256']!=hashlib.sha256(binary.read_bytes()).hexdigest(): raise RuntimeError(f'{sid}: stale embedded Terminal story')
    if glulx:
        from cf.ifserver.data.project_source import verify_source_story_product
        manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        if (cfg.get('interpreter')!='glulxe' or manifest.get('interpreter')!='glulxe'
                or manifest.get('story_id')!=sid or binary.name!='reference.ulx'
                or manifest.get('source_candidate')!=cfg.get('source_candidate')):
            raise RuntimeError(f'{sid}: inconsistent Glulx Terminal identity')
        receipt=verify_source_story_product(root/'Story',identity=cfg['source_candidate'])
        if receipt.get('story_id')!=sid:
            raise RuntimeError(f'{sid}: mismatched source-backed Story identity')
    if (_glulxe_modules(root) if glulx else classic_module_bundle(root)) not in page:
        raise RuntimeError(f'{sid}: stale embedded Terminal modules')
    if (root/PLAYER).read_text(encoding='utf-8') not in page or (root/CSS).read_text(encoding='utf-8') not in page: raise RuntimeError(f'{sid}: stale embedded Terminal presentation')
    if any((root/'Runtime/Engine'/name).exists() for name in ('Player','Test','Rendering','World')): raise RuntimeError(f'{sid}: RPG engine leaked into Terminal Play')
