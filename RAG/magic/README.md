# Magic RAG Builder

This folder is the complete build/runtime contract for the **Magic** 1.0 RAG corpus.

## Files

- `Magic_RAG.xlsx` — editable topic workbook. It currently contains the Minecraft/CraftMaster corpus as explicit stand-in/example data.
- `magic_rag_workbook.py` — workbook-to-normalized-record adapter.
- `build_magic_rag.py` — topic scraper/builder entry point.

## Current stand-in build

```bash
python3 build_magic_rag.py
```

Outputs under `build/normalized/`:

- `records.jsonl`
- `sources.json`
- `manifest.json`
- `build_report.json`

The output is intentionally marked `stand_in: true`. Replace only
`scrape_magic_source_records()` when the final Magic source ingestion is ready.
The corpus ID, pack relationship, output manifest, and runtime loading contract stay stable.

## Runtime ownership

- Corpus ID: `rag.magic`
- Owning pack: `Cinter-MagicScryfallAssistantPack`
- Conversation template: `CONV-SCRY`
- Final source family: Magic rules/Scryfall sources
