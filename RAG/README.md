# CinterForge 1.0 RAG Sources and Builders

**Plan checkpoint: December 16, 2026 (Drop 83 delivered; Drop 84 unfinished).** The target contracts below supersede conflicting older design text. They are not release certification. Current native evidence: Terminal compiled on macOS; Stories published; Plugins built, staged and tested before R2 publication failed; Assets sync conflict, UCReg separation, end-to-end Plugins publication and installed Terminal launch remain open. Do not publish or expose unfinished features as available.

### Independent UCReg lifecycle (planned; candidate not accepted)

Run from `CinterForgePlugins`: `./Cinter setup UCReg`, `./Cinter build UCReg`, `./Cinter stage UCReg`, `./Cinter test UCReg`, `./Cinter publish UCReg`, or `./Cinter all UCReg`. The source warehouse `Builds/Registry/UCReg` and Registry inputs remain private. Publish only reviewed, validated public artifacts from `Builds/Registry/Output` through the existing live Registry destination; preserve the existing manifest, ZIP/index and public consumer contracts. No Registry files in private Content distribution, standard Plugins distribution, Terminal or Installer Card payloads. Registry-related Magic, Pokémon and Yu-Gi-Oh! RAG production must be opt-in with explicit inputs. Kevin must be able to run the entire ordinary Plugins lifecycle without `Builds/Registry`, with no implicit Registry downloads. Identifire is Coming Soon; when released, its authorized Packs install required Registry data on demand. Existing local Registry data is not deleted. Do not run the new UCReg commands against Drop 83 as though already implemented.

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
