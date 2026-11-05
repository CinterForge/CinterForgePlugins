# Pokemon RAG Builder

This folder is the complete build/runtime contract for the **Pokemon** 1.0 RAG corpus.

## Files

- `Pokemon_RAG.xlsx` — editable topic workbook. It currently contains the Minecraft/CraftMaster corpus as explicit stand-in/example data.
- `pokemon_rag_workbook.py` — workbook-to-normalized-record adapter.
- `build_pokemon_rag.py` — topic scraper/builder entry point.

## Current stand-in build

```bash
python3 build_pokemon_rag.py
```

Outputs under `build/normalized/`:

- `records.jsonl`
- `sources.json`
- `manifest.json`
- `build_report.json`

The output is intentionally marked `stand_in: true`. Replace only
`scrape_pokemon_source_records()` when the final Pokemon source ingestion is ready.
The corpus ID, pack relationship, output manifest, and runtime loading contract stay stable.

## Runtime ownership

- Corpus ID: `rag.pokemon`
- Owning pack: `Cinter-PokemonPTCGAssistantPack`
- Conversation template: `CONV-PTCG`
- Final source family: Pokemon TCG rules/card data sources
