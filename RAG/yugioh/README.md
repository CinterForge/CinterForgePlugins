# YuGiOh RAG Builder

This folder is the complete build/runtime contract for the **YuGiOh** 1.0 RAG corpus.

## Files

- `YuGiOh_RAG.xlsx` — editable topic workbook. It currently contains the Minecraft/CraftMaster corpus as explicit stand-in/example data.
- `yugioh_rag_workbook.py` — workbook-to-normalized-record adapter.
- `build_yugioh_rag.py` — topic scraper/builder entry point.

## Current stand-in build

```bash
python3 build_yugioh_rag.py
```

Outputs under `build/normalized/`:

- `records.jsonl`
- `sources.json`
- `manifest.json`
- `build_report.json`

The output is intentionally marked `stand_in: true`. Replace only
`scrape_yugioh_source_records()` when the final YuGiOh source ingestion is ready.
The corpus ID, pack relationship, output manifest, and runtime loading contract stay stable.

## Runtime ownership

- Corpus ID: `rag.yugioh`
- Owning pack: `Cinter-YuGiOhYGDBAssistantPack`
- Conversation template: `CONV-YGDB`
- Final source family: Yu-Gi-Oh rules/card database sources
