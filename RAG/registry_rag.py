#!/usr/bin/env python3
"""Build a topic RAG directly from committed UCReg compact registry data."""
from __future__ import annotations
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
from build_paths import registry_output_root

PUBLISHER_FILES = {
    "magic": ("WIZCST", "ScryfallCompact.jsonl"),
    "yugioh": ("KONAMI", "YuGiOhCompact.jsonl"),
    "pokemon": ("POKEMN", "PokemonCompact.jsonl"),
}

def _sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def _text_from_row(row: dict) -> str:
    preferred = ("name","title","printed_name","oracle_text","text","description","effect","type_line","card_type","set_name","rarity","artist","flavor_text")
    parts=[]
    seen=set()
    for key in preferred:
        value=row.get(key)
        if value in (None, "", [], {}): continue
        rendered=json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value,(dict,list)) else str(value)
        marker=(key,rendered)
        if marker in seen: continue
        seen.add(marker); parts.append(f"{key.replace('_',' ').title()}: {rendered}")
    if not parts:
        for key,value in row.items():
            if value in (None,"",[],{}): continue
            if key.lower() in {"image","image_url","image_uris","images","prices"}: continue
            rendered=json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value,(dict,list)) else str(value)
            parts.append(f"{key}: {rendered}")
            if len(parts)>=12: break
    return "\n".join(parts)

def build_registry_rag(*, topic_id: str, repo_root: Path, out_root: Path, corpus_id: str, pack_card_id: str, template_id: str) -> dict:
    publisher, filename=PUBLISHER_FILES[topic_id]
    source=registry_output_root(repo_root)/publisher/filename
    if not source.is_file():
        raise RuntimeError(f"registry RAG source missing: {source}; update-data must stage this Registry/Output compact JSONL before building RAGs")
    out_root.mkdir(parents=True, exist_ok=True)
    records_path=out_root/'records.jsonl'

    # UCReg compact rows are not guaranteed to have a globally unique card ID.
    # Yu-Gi-Oh, in particular, contains one row per set printing while card_id
    # identifies the underlying card.  The RAG merge stage keys records by ID, so
    # duplicate IDs would silently collapse 43,322 printing rows to roughly the
    # number of unique card names.  Count base IDs first, then add a stable row
    # content hash only where the registry ID is duplicated.
    base_id_counts: dict[str, int] = {}
    with source.open('r', encoding='utf-8') as src:
        for line_no, line in enumerate(src, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise RuntimeError(f"invalid registry row {source}:{line_no}")
            rid = str(row.get('uci') or row.get('id') or row.get('card_id') or f'{publisher}:{line_no}')
            base_id_counts[rid] = base_id_counts.get(rid, 0) + 1

    duplicate_occurrences: dict[tuple[str, str], int] = {}
    count=0
    with source.open('r', encoding='utf-8') as src, records_path.open('w', encoding='utf-8') as dst:
        for line_no,line in enumerate(src,1):
            if not line.strip(): continue
            row=json.loads(line)
            if not isinstance(row,dict): raise RuntimeError(f"invalid registry row {source}:{line_no}")
            rid=str(row.get('uci') or row.get('id') or row.get('card_id') or f'{publisher}:{line_no}')
            record_id = f'registry:{publisher}:{rid}'
            if base_id_counts.get(rid, 0) > 1:
                canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
                row_hash = hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]
                duplicate_key = (rid, row_hash)
                occurrence = duplicate_occurrences.get(duplicate_key, 0) + 1
                duplicate_occurrences[duplicate_key] = occurrence
                record_id = f'{record_id}:{row_hash}'
                if occurrence > 1:
                    record_id = f'{record_id}:{occurrence}'
            record={
                'id': record_id,
                'topic_id': topic_id,
                'corpus_id': corpus_id,
                'publisher': publisher,
                'function': f'{topic_id}.card.lookup',
                'domain': 'registry_card',
                'kind': 'direct_answer',
                'title': str(row.get('name') or row.get('title') or rid),
                'text': _text_from_row(row),
                'registry': row,
                'source_path': f'Builds/Registry/Output/{publisher}/{filename}#{line_no}',
            }
            dst.write(json.dumps(record, ensure_ascii=False, sort_keys=True)+'\n'); count+=1
    if count == 0: raise RuntimeError(f"registry RAG source produced no records: {source}")
    generated_at=datetime.now(timezone.utc).isoformat()
    manifest={'schema':'cinterforge.rag.manifest.v1','topic_id':topic_id,'corpus_id':corpus_id,'pack_card_id':pack_card_id,'template_id':template_id,'record_count':count,'records_file':'records.jsonl','records_sha256':_sha256(records_path),'sources_file':'sources.json','generated_at':generated_at,'registry_publisher':publisher}
    sources={'schema':'cinterforge.rag.sources.v1','topic_id':topic_id,'corpus_id':corpus_id,'source_kind':'ucreg_compact_registry','publisher':publisher,'source':str(source),'source_sha256':_sha256(source)}
    report={'ok':True,'topic_id':topic_id,'corpus_id':corpus_id,'record_count':count,'source':str(source),'output':str(out_root)}
    for name,payload in [('manifest.json',manifest),('sources.json',sources),('build_report.json',report)]:
        (out_root/name).write_text(json.dumps(payload,indent=2,ensure_ascii=False,sort_keys=True)+'\n',encoding='utf-8')
    return report
