#!/usr/bin/env python3
"""Build Agatha's Interactive Fiction RAG from canonical IF Graphs."""
from __future__ import annotations
import argparse, hashlib, json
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
      ('if:zmachine','The Z-machine','The Z-machine is the virtual machine used by Infocom and later Inform-generated parser games. CinterForge treats a validated Z-machine runtime as playable story data and derives a canonical IF Graph from the runtime without requiring source code.'),
      ('if:graph','CinterForge IF Graph','The canonical IF Graph is the normalized game representation shared by Z-machine analysis, automated traversal, Agatha RAG, Graphviz rendering, future PDF/book parsing, and future graph-to-Inform generation.'),
      ('if:session','Player session graph','A player session graph is an overlay on the canonical graph. It records only what that player has discovered or visited, the current state, inventory, and observed transitions. Undiscovered canonical knowledge must remain hidden to avoid spoilers.'),
      ('if:agatha','Agatha','Agatha is CinterForge\'s Interactive Fiction specialist. She should combine the persistent CinterForge RAG with this specialist RAG and the current player-session overlay when answering questions about an adventure.'),
    ]
    return [{'id':i,'topic_id':TOPIC_ID,'corpus_id':CORPUS_ID,'function':'interactive_fiction.reference','domain':'interactive_fiction','kind':'direct_answer','title':t,'text':x,'source':'CinterForge canonical IF architecture'} for i,t,x in rows]

def main(argv=None):
    ap=argparse.ArgumentParser(); here=Path(__file__).resolve(); repo_default=here.parents[3]
    ap.add_argument('--repo-root',type=Path,default=repo_default); ap.add_argument('--out-root',type=Path,default=None); a=ap.parse_args(argv)
    repo=a.repo_root.resolve(); out=a.out_root.resolve() if a.out_root else builds_root(repo)/'Intermediates'/'RAG'/'interactive_fiction'/'normalized'; payload=builds_root(repo)/'InteractiveFiction'/'Intermediates'/'ProductStaging'/'Interactive Fiction Starter Pack'; catalog=payload/'interactive_fiction.json'
    if not catalog.is_file(): raise RuntimeError(f'Interactive Fiction catalog missing: {catalog}; run ./Cinter setup --update-data first')
    cat=json.loads(catalog.read_text(encoding='utf-8')); records=baseline_records(); sources=[]
    for item in cat.get('items',[]):
        sid=str(item.get('story_id') or ''); title=str(item.get('title') or sid); rel=str(item.get('canonical_graph_relative_path') or '')
        if not sid or not rel: raise RuntimeError(f'STORY is missing graph metadata: {sid or title}')
        gp=payload/rel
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
        sources.append({'story_id':sid,'title':title,'graph':rel,'sha256':sha256(gp)})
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
    src={'schema':'cinterforge.rag.sources.v1','topic_id':TOPIC_ID,'corpus_id':CORPUS_ID,'source_kind':'cinterforge_if_graph','catalog':str(catalog),'stories':sources}
    report={'ok':True,'topic_id':TOPIC_ID,'corpus_id':CORPUS_ID,'record_count':len(ordered),'story_count':len(sources),'output':str(out)}
    for name,payload_obj in [('manifest.json',manifest),('sources.json',src),('build_report.json',report)]: (out/name).write_text(json.dumps(payload_obj,indent=2,ensure_ascii=False,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2)); return 0
if __name__=='__main__': raise SystemExit(main())
