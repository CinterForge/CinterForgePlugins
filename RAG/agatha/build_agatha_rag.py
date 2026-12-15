#!/usr/bin/env python3
"""Build Agatha RAG from legacy IF graphs and compiler-backed Story semantics."""
from __future__ import annotations
import argparse, hashlib, json, re
from datetime import datetime, timezone
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_paths import builds_root

TOPIC_ID='agatha'; CORPUS_ID='rag.agatha'; PACK_CARD_ID='Cinter-InteractiveFictionAssistantPack'; TEMPLATE_ID='CONV-AGATHA'

def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest()

def baseline_records():
    rows=[
      ('if:basics','Interactive fiction','Interactive fiction is a playable story whose world changes in response to player actions. Parser-based games accept commands such as LOOK, INVENTORY, movement directions, EXAMINE, TAKE, OPEN, and other game-defined verbs.'),
      ('if:zmachine','The Z-machine','The Z-machine is the virtual machine used by Infocom and later Inform-generated parser games. CinterForge uses canonical IF graphs for legacy Z-machine Stories and compiler-backed semantic outputs for authored Inform 7 / Glulx Stories.'),
      ('if:graph','CinterForge IF Graph','Agatha uses canonical IF graphs and compiler-backed Story semantics as distinct evidence sources; static source semantics are not observed traversal.'),
      ('if:session','Player session graph','A player session graph is an overlay on the canonical graph. It records only what that player has discovered or visited, the current state, inventory, and observed transitions. Undiscovered canonical knowledge must remain hidden to avoid spoilers.'),
      ('if:agatha','Agatha','Agatha is CinterForge\'s Interactive Fiction specialist. She should combine the persistent CinterForge RAG with this specialist RAG and the current player-session overlay when answering questions about an adventure.'),
    ]
    return [{'id':i,'topic_id':TOPIC_ID,'corpus_id':CORPUS_ID,'function':'interactive_fiction.reference','domain':'interactive_fiction','kind':'direct_answer','title':t,'text':x,'source':'CinterForge canonical IF architecture'} for i,t,x in rows]

def story_catalog(repo: Path) -> Path:
    return (builds_root(repo) / 'InteractiveFiction' / 'Intermediates'
            / 'ProductStaging' / 'Interactive Fiction Starter Pack' / 'interactive_fiction.json')


def catalog_items(repo: Path) -> list[dict]:
    catalog = story_catalog(repo)
    if not catalog.is_file():
        raise RuntimeError(f'Interactive Fiction catalog missing: {catalog}; build Server first')
    items = json.loads(catalog.read_text(encoding='utf-8'))['items']
    if not isinstance(items, list) or not items:
        raise RuntimeError(f'Empty or invalid Interactive Fiction catalog: {catalog}')
    return items


def story_inputs(repo: Path, item: dict) -> list[Path]:
    """Resolve the exact evidence selected by the Server catalog, never search old outputs."""
    sid = item.get('story_id')
    if not isinstance(sid, str) or not re.fullmatch(r'STORY-[A-Za-z0-9_-]+', sid):
        raise RuntimeError(f'Invalid STORY identity: {sid!r}')
    if item.get('source_candidate') or item.get('runtime_format') == '.ulx':
        identity = item.get('source_candidate')
        if (item.get('runtime_format') != '.ulx' or not isinstance(identity, str)
                or not re.fullmatch(r'[a-f0-9]{64}', identity)):
            raise RuntimeError(f'{sid}: invalid Glulx source candidate: {identity!r}')
        folder = (builds_root(repo) / 'InteractiveFiction' / 'Intermediates'
                  / 'SourceStoryCandidates' / sid / identity)
        return [folder / 'candidate.json', folder / 'semantic.json']
    rel = item.get('canonical_graph_relative_path')
    if not isinstance(rel, str) or not rel:
        raise RuntimeError(f'STORY is missing graph metadata: {sid}')
    payload = story_catalog(repo).parent.resolve()
    graph = (payload / rel).resolve()
    if not graph.is_relative_to(payload):
        raise RuntimeError(f'{sid}: graph path outside Starter Pack: {rel}')
    return [graph]


def fingerprint_inputs(repo: Path) -> list[Path]:
    return [story_catalog(repo), *(path for item in catalog_items(repo)
                                  for path in story_inputs(repo, item))]


def source_records(repo: Path, item: dict) -> tuple[list[dict], dict]:
    """Read only the sealed semantic output; no Glulx bytecode analysis or synthetic graph."""
    sid = item['story_id']
    title = str(item.get('title') or sid)
    receipt_path, semantic_path = story_inputs(repo, item)
    if sha256(receipt_path) != item['source_candidate']:
        raise RuntimeError(f'{sid}: source candidate receipt integrity mismatch: {receipt_path}')
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    if (receipt.get('schema') != 'cinterforge.inform7.build-candidate.v1'
            or receipt.get('story_id') != sid
            or receipt.get('source_sha256') != item.get('source_sha256')
            or receipt.get('files', {}).get('reference.ulx') != item.get('sha256')):
        raise RuntimeError(f'{sid}: source candidate does not match Story catalog')
    digest = sha256(semantic_path)
    if digest != receipt['files'].get('semantic.json'):
        raise RuntimeError(f'{sid}: semantic integrity mismatch: {semantic_path}')
    model = json.loads(semantic_path.read_text(encoding='utf-8'))
    world = model.get('compiler_world', {})
    if (model.get('schema') != 'cinterforge.inform7.source-outline.v1'
            or model.get('source_sha256') != receipt['source_sha256']
            or world.get('fresh_translation') is not True
            or receipt.get('compiler_world', {}).get('fresh_translation') is not True
            or world.get('index_sha256') != receipt['compiler_world'].get('index_sha256')):
        raise RuntimeError(f'{sid}: invalid compiler-backed semantic provenance')
    entities = world['entities']
    if not isinstance(entities, list) or not entities:
        raise RuntimeError(f'{sid}: empty compiler world')
    rel = semantic_path.relative_to(builds_root(repo)).as_posix()
    rows = []

    def add(identity: str, category: str, name: str, text: str) -> None:
        rows.append({
            'id': f'{sid}:{identity}', 'topic_id': TOPIC_ID, 'corpus_id': CORPUS_ID,
            'function': f'interactive_fiction.game.{category}', 'domain': f'story_{category}',
            'kind': 'reference', 'story_id': sid, 'title': f'{title}: {name}',
            'text': text, 'source_path': rel, 'source_candidate': item['source_candidate'],
        })

    add('overview', 'overview', 'overview',
        f'{title}. Inform 7 / Glulx Story. Compiler world contains {len(entities)} entities. '
        f'Maximum score: {model.get("metadata", {}).get("maximum_score", "not declared")}. '
        'Static compiler and authored semantics, not observed player traversal.')
    for entity in entities:
        name = entity['name']
        category = entity['category']
        key = entity.get('key') or name
        properties = entity.get('properties', {})
        details = [f'{category}: {name}. Kind: {entity.get("kind", category)}.']
        if entity.get('initial_location'):
            details.append(f'Initial location: {entity["initial_location"]}.')
        if properties.get('description'):
            details.append(str(properties['description']))
        exits = entity.get('exits', [])
        if exits:
            details.append('Exits: ' + '; '.join(f'{edge["direction"]} to {edge["target"]}' for edge in exits))
        add(f'entity:{category}:{key}', category, name, ' '.join(details))
    for category, field in [('action', 'actions'), ('rule', 'rules'), ('scene', 'scenes'),
                            ('grammar', 'grammar'), ('scene_transition', 'scene_transitions')]:
        for index, entry in enumerate(model.get(field, [])):
            name = str(entry.get('name') or entry.get('header') or entry.get('target')
                       or entry.get('scene') or category)
            details = {key: value for key, value in entry.items() if not key.endswith('span')}
            add(f'{category}:{index}', category, name,
                'Authored semantics: ' + json.dumps(details, ensure_ascii=False, sort_keys=True))
    return rows, {'story_id': sid, 'title': title, 'source_kind': 'inform7_semantics',
                  'semantic': rel, 'source_candidate': item['source_candidate'], 'sha256': digest}


def main(argv=None):
    ap=argparse.ArgumentParser(); here=Path(__file__).resolve(); repo_default=here.parents[3]
    ap.add_argument('--repo-root',type=Path,default=repo_default); ap.add_argument('--out-root',type=Path,default=None); a=ap.parse_args(argv)
    repo = a.repo_root.resolve()
    out = a.out_root.resolve() if a.out_root else builds_root(repo)/'Intermediates'/'RAG'/'interactive_fiction'/'normalized'
    catalog = story_catalog(repo)
    records = baseline_records()
    sources = []
    for item in catalog_items(repo):
        inputs = story_inputs(repo, item)
        if len(inputs) == 2:
            rows, source = source_records(repo, item)
            records.extend(rows)
            sources.append(source)
            continue
        sid = item['story_id']
        title = str(item.get('title') or sid)
        rel = item['canonical_graph_relative_path']
        gp = inputs[0]
        if not gp.is_file(): raise RuntimeError(f'canonical IF graph missing: {gp}')
        g=json.loads(gp.read_text(encoding='utf-8')); an=g.get('analysis') or {}; zm=g.get('zmachine') or {}
        records.append({'id':f'{sid}:overview','topic_id':TOPIC_ID,'corpus_id':CORPUS_ID,'function':'interactive_fiction.game.overview','domain':'story','kind':'direct_answer','story_id':sid,'title':title,'text':f"{title}. Z-machine version {zm.get('version')}. Canonical graph: {an.get('static_object_count',0)} static objects, {an.get('dictionary_word_count',0)} parser vocabulary words, {an.get('traversal_state_count',0)} traversed states, {an.get('traversal_transition_count',0)} observed transitions.",'source_path':rel})
        for node in g.get('nodes',[]):
            typ=str(node.get('type') or 'node'); nid=str(node.get('id') or ''); name=str(node.get('name') or nid)
            if typ=='state':
                text=str(node.get('observation') or name)
            elif typ=='object':
                text=f"Object: {name}. Object number {node.get('object_number')}. Parent {node.get('parent')}; child {node.get('child')}; sibling {node.get('sibling')}."
            elif typ=='vocabulary':
                words=[str(x) for x in node.get('words',[])];
                for n in range(0,len(words),200):
                    records.append({'id':f'{sid}:vocabulary:{n//200}','topic_id':TOPIC_ID,'corpus_id':CORPUS_ID,'function':'interactive_fiction.game.vocabulary','domain':'story_vocabulary','kind':'reference','story_id':sid,'title':f'{title} parser vocabulary','text':' '.join(words[n:n+200]),'source_path':rel})
                continue
            else: continue
            records.append({'id':f'{sid}:node:{nid}','topic_id':TOPIC_ID,'corpus_id':CORPUS_ID,'function':f'interactive_fiction.game.{typ}','domain':f'story_{typ}','kind':'reference','story_id':sid,'graph_node_id':nid,'title':f'{title}: {name}','text':text,'source_path':rel})
        transitions={}
        for edge in g.get('edges',[]):
            if edge.get('type')!='transition': continue
            transitions.setdefault(str(edge.get('from')),[]).append(edge)
        for source,eds in transitions.items():
            text='; '.join(f"{e.get('action')} -> {e.get('to')}" for e in eds)
            records.append({'id':f'{sid}:transitions:{source}','topic_id':TOPIC_ID,'corpus_id':CORPUS_ID,'function':'interactive_fiction.game.transitions','domain':'story_transition','kind':'reference','story_id':sid,'graph_node_id':source,'title':f'{title}: observed transitions from {source}','text':text,'source_path':rel})
        sources.append({'story_id':sid,'title':title,'graph':rel,'source_kind':'canonical_if_graph','sha256':sha256(gp)})
    # Stable unique IDs.  Canonical graph identity is the record identity: a
    # traversal graph can legitimately contain repeated serialized occurrences
    # of the same node ID after resume/merge.  Collapse those occurrences
    # deterministically instead of making RAG generation fail.  Prefer the
    # record carrying the richer text; JSON lexical order breaks exact ties.
    byid={}
    duplicate_ids=[]
    for r in records:
        rid=str(r['id'])
        previous=byid.get(rid)
        if previous is None:
            byid[rid]=r
            continue
        duplicate_ids.append(rid)
        candidates=[previous,r]
        candidates.sort(key=lambda item:(len(str(item.get('text') or '')), json.dumps(item,ensure_ascii=False,sort_keys=True)))
        byid[rid]=candidates[-1]
    if duplicate_ids:
        print(f"[agatha_rag] collapsed duplicate canonical graph identities count={len(duplicate_ids)} unique={len(set(duplicate_ids))}")
    ordered=[byid[k] for k in sorted(byid)]; out.mkdir(parents=True,exist_ok=True); rp=out/'records.jsonl'; rp.write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in ordered),encoding='utf-8')
    now=datetime.now(timezone.utc).isoformat(); manifest={'schema':'cinterforge.rag.manifest.v1','topic_id':TOPIC_ID,'corpus_id':CORPUS_ID,'pack_card_id':PACK_CARD_ID,'template_id':TEMPLATE_ID,'assistant_id':'agatha','record_count':len(ordered),'records_file':'records.jsonl','records_sha256':sha256(rp),'sources_file':'sources.json','generated_at':now}
    src={'schema':'cinterforge.rag.sources.v1','topic_id':TOPIC_ID,'corpus_id':CORPUS_ID,'source_kind':'cinterforge_story_semantics','catalog':str(catalog),'stories':sources}
    report={'ok':True,'topic_id':TOPIC_ID,'corpus_id':CORPUS_ID,'record_count':len(ordered),'story_count':len(sources),'output':str(out)}
    for name,payload_obj in [('manifest.json',manifest),('sources.json',src),('build_report.json',report)]: (out/name).write_text(json.dumps(payload_obj,indent=2,ensure_ascii=False,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2)); return 0
if __name__=='__main__': raise SystemExit(main())
