# Minecraft / CraftMaster RAG Builder

Builds a version-pinned Minecraft Java Edition knowledge database for Cinter/CraftMaster.

The builder only emits records that have:

```json
{
  "game": "minecraft",
  "edition": "java",
  "version": "<exact Java Edition version>",
  "source": "<known source>",
  "source_path": "<file or archive path>",
  "confidence": "<source confidence>"
}
```

## Java 26.2 build

From the CinterForge repo root:

```bash
export JAVA_HOME="/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home"
export PATH="$JAVA_HOME/bin:$PATH"

python3 CinterForgeServer/cinter/build_cinterforge/rag/minecraft/build_minecraft_rag.py \
  --version 26.2 \
  --write-rag
```

Outputs:

```text
Builds/MinecraftData/java-26.2/records.jsonl
Builds/MinecraftData/java-26.2/minecraft_java_26.2.sqlite
Builds/MinecraftData/java-26.2/sources.json
Builds/MinecraftData/java-26.2/build_report.json
CinterForgePlugins/Templates/CONV-CRFT/RAG/java_official_26.2.jsonl
CinterForgePlugins/Templates/CONV-CRFT/RAG/sources.json
CinterForgePlugins/Templates/CONV-CRFT/RAG/manifest.json
```

The normal template/card asset build must still run afterward to embed the updated RAG files into `CONV-CRFT.jpg`.

## Source policy

This first Java pass uses:

1. Mojang Java version manifest metadata.
2. Mojang Java version JSON for the exact selected version.
3. The official Java server jar for the exact selected version.
4. Java data generator output from that server jar when the server jar exposes the data generator.
5. JSON extracted from the official server jar as a fallback/supplement.

No wiki or unversioned prose is ingested by this builder.


Editable topic workbook: `Minecraft_RAG.xlsx`. This is the authoritative CraftMaster RAG workbook.
