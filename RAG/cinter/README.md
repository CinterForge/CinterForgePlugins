# Cinter RAG Builder

This folder is the complete build/runtime contract for the **Cinter** 1.0 RAG corpus.

## Files

- `Cinter_RAG.xlsx` — editable topic workbook. It currently contains the Minecraft/CraftMaster corpus as explicit stand-in/example data.
- `cinter_rag_workbook.py` — workbook-to-normalized-record adapter.
- `build_cinter_rag.py` — topic scraper/builder entry point.

## Current stand-in build

```bash
python3 build_cinter_rag.py
```

Outputs under `build/normalized/`:

- `records.jsonl`
- `sources.json`
- `manifest.json`
- `build_report.json`

The output is intentionally marked `stand_in: true`. Replace only
`scrape_cinter_source_records()` when the final Cinter source ingestion is ready.
The corpus ID, pack relationship, output manifest, and runtime loading contract stay stable.

## Runtime ownership

- Corpus ID: `rag.cinter`
- Owning pack: `Cinter-Smollm2Pack`
- Conversation template: `CONV-CINTER`
- Final source family: CinterForge source/docs/manifests
