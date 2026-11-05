# CinterForge 1.0 RAG Sources and Builders

`CinterForge RAGs.xlsx` is the catalog. Its **RAG Topics** sheet points to each topic-owned workbook, workbook adapter, scraper/builder, normalized output, source manifest, runtime manifest, owning Pack card, and conversation template.

| Topic | Workbook | Builder | Current content |
|---|---|---|---|
| Minecraft / CraftMaster | `minecraft/Minecraft_RAG.xlsx` | `minecraft/build_minecraft_rag.py` | Authoritative CraftMaster data |
| Magic | `magic/Magic_RAG.xlsx` | `magic/build_magic_rag.py` | Minecraft stand-in/example |
| Yu-Gi-Oh! | `yugioh/YuGiOh_RAG.xlsx` | `yugioh/build_yugioh_rag.py` | Minecraft stand-in/example |
| Pokémon | `pokemon/Pokemon_RAG.xlsx` | `pokemon/build_pokemon_rag.py` | Minecraft stand-in/example |
| CinterForge | `cinter/Cinter_RAG.xlsx` | `cinter/build_cinter_rag.py` | Minecraft stand-in/example |

Each topic builder produces the same runtime contract:

- `records.jsonl`
- `sources.json`
- `manifest.json`
- `build_report.json`

The four stand-in builders already execute end-to-end. Their outputs are explicitly marked `stand_in: true`. Replace each topic's `scrape_<topic>_source_records()` later; do not change corpus IDs, owning Pack IDs, template IDs, or runtime artifact names.

Use `build_all_rags.py --skip-minecraft-download` for a local contract test of all five builders without downloading Minecraft source data.
