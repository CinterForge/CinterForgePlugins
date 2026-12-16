#!/usr/bin/env python3
"""
Build a version-pinned Java Edition Minecraft knowledge database for Cinter.

This builder intentionally ingests only records that can be tagged with a
specific Java Edition version, source, source path, and confidence level.  It
starts with Mojang's official launcher/version metadata and the matching server
jar, then derives normalized JSONL and SQLite records from generated/extracted
vanilla data.  Optional community sources can be layered in later, but every
record is still forced through the same metadata gate.

Outputs are written outside runtime source by default:
  Builds/MinecraftData/java-<version>/records.jsonl
  Builds/MinecraftData/java-<version>/minecraft_java_<version>.sqlite
  Builds/MinecraftData/java-<version>/sources.json

If --write-rag is set, the official/generated records are also copied into the
CraftMaster CONV RAG folder and the RAG manifest is updated.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import struct
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path

RAG_BUILD_ROOT = Path(__file__).resolve().parents[1]
if str(RAG_BUILD_ROOT) not in sys.path:
    sys.path.insert(0, str(RAG_BUILD_ROOT))

from build_paths import builds_root, logs_root
from sources import DownloadRequest, HTTPDownloader, JSONParser
from typing import Any, Iterable


# Capability JSONL files are generated from the authoritative CraftMaster RAG
# source folder during --write-rag.  They are intentionally produced by this
# builder instead of hand-edited into the generated output so setup, template
# packing, and verification all agree on the same data contract.
CAPABILITY_CHECKLISTS_JSONL = "capability_checklists.jsonl"
CAPABILITY_GLOSSARY_JSONL = "capability_glossary_entities.jsonl"
CAPABILITY_SCENARIOS_JSONL = "capability_scenarios.jsonl"
CAPABILITY_CRAFT_RECIPES_JSONL = "capability_craft_recipes.jsonl"
CAPABILITY_BREWING_RECIPES_JSONL = "capability_brewing_recipes.jsonl"
CAPABILITY_FIND_LOCATIONS_JSONL = "capability_find_locations.jsonl"
CAPABILITY_TABLE_LOOKUPS_JSONL = "capability_table_lookups.jsonl"
RAG_WORKBOOK_XLSX = "Minecraft_RAG.xlsx"  # Legacy single-workbook import path.
RAG_WORKBOOK_FOLDER = "Minecraft_RAG"
RAG_LEVELDB_IMPORT_JSONL = "leveldb_import.jsonl"
RAG_VECTOR_TEXT_JSONL = "vector_text.jsonl"
RAG_VECTOR_F32 = "vectors.f32"
RAG_VECTOR_INDEX_JSON = "vector_index.json"
RAG_VECTOR_MANIFEST_JSON = "vector_manifest.json"
RAG_RUNTIME_RECORDS_JSONL = "runtime_records.jsonl"
RAG_VECTOR_DIMENSION = 384
CAPABILITY_SOURCE = "craftmaster_capability_builder"
CAPABILITY_CONFIDENCE = "derived_from_local_rag_sources"

CHECKLIST_KEYWORDS = {
    "checklist", "prepare", "preparation", "prep", "bring", "before",
    "starter", "first", "setup", "safe", "safety", "materials", "gear",
}

SCENARIO_KEYWORDS = {
    "lost", "stuck", "rescue", "recovery", "emergency", "found", "raid",
    "portal", "over lava", "family", "two-player", "kid", "safe cave",
    "first blaze", "ancient city", "trial chamber", "village", "death",
}


def read_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                value = json.loads(text)
            except Exception as exc:
                log(f"skip malformed JSONL row {path.name}:{line_no}: {exc}")
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def slugify_id(value: Any) -> str:
    raw = str(value or "").strip().lower()
    raw = raw.replace("minecraft:", "")
    raw = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    return raw or "unknown"


def readable_from_id(value: Any) -> str:
    text = str(value or "")
    if ":" in text:
        text = text.split(":", 1)[1]
    text = re.sub(r"[_-]+", " ", text).strip()
    return text.title() if text else "Unknown"


def lower_words(value: Any) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", str(value or "").lower()) if w]


def dedupe_keep_order(values: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def aliases_for_title(title: str, *, extra: Iterable[str] = ()) -> list[str]:
    base = str(title or "").strip()
    stripped = re.sub(r"\b(checklist|guide|playbook|table)\b", "", base, flags=re.IGNORECASE).strip(" -:/")
    aliases = [base, stripped]
    low = stripped.lower()
    if low:
        aliases.extend([
            f"{low} checklist",
            f"{low} guide",
            f"what should i bring for {low}",
            f"how do i prepare for {low}",
            f"help me with {low}",
        ])
    aliases.extend(extra)
    return dedupe_keep_order(aliases)




def checklist_steps_from_text(text: str) -> list[str]:
    """Split curated Minecraft guidance into checklist-sized steps.

    The source rows are authored prose, not a separate step schema yet.  This
    keeps the transformation deterministic and plugin-owned: it only restructures
    local CraftMaster text so the generic retriever can route checklist requests
    without understanding Minecraft-specific wording.
    """
    raw = str(text or "").strip()
    if not raw:
        return []
    if ":" in raw:
        raw = raw.split(":", 1)[1]
    raw = re.sub(r"\b(Return this markdown table|Return as a markdown table|Common recipes)\b", "", raw, flags=re.IGNORECASE)
    pieces = re.split(r";|\n+|(?<=[.!?])\s+(?=[A-Z0-9])", raw)
    steps: list[str] = []
    for piece in pieces:
        step = re.sub(r"\s+", " ", piece).strip(" -•.\t")
        if not step:
            continue
        if len(step) < 3:
            continue
        steps.append(step)
    return dedupe_keep_order(steps)


def checklist_markdown(title: str, text: str, *, version: str, source_title: str | None = None) -> str:
    """Render deterministic checklist markdown from curated local text."""
    steps = checklist_steps_from_text(text)
    heading = str(title or source_title or "Minecraft Checklist").strip() or "Minecraft Checklist"
    lines = [f"## {heading}"]
    if version:
        lines.append(f"Minecraft Java {version} / CraftMaster local guidance.")
    if steps:
        lines.append("")
        for step in steps:
            lines.append(f"- {step}.")
    else:
        lines.append("")
        lines.append(str(text or "").strip())
    lines.append("\nThis answer is assembled from CraftMaster local RAG data.")
    return "\n".join(lines).strip()




CRAFTMASTER_BUILTIN_CURATED_SEEDS: list[dict[str, Any]] = [
    {
        "id": "minecraft:playbook:get_to_the_end",
        "game": "minecraft",
        "edition": "both",
        "domain": "curated_playbook",
        "category": "end",
        "title": "How To Get To The End",
        "format": "answer",
        "tags": [
            "end", "end dimension", "get to the end", "enter the end",
            "end portal", "stronghold", "eyes of ender", "ender eye",
            "portal room", "activate portal", "before dragon"
        ],
        "retrieval_priority": 125,
        "retrieval": {
            "kind": "direct_answer",
            "function": "minecraft.scenario.playbook",
            "intent_terms": ["get", "go", "enter", "reach", "find", "portal", "stronghold", "end"],
            "entity_terms": ["end", "end dimension", "end portal", "stronghold", "eye of ender", "eyes of ender"],
            "demote_when_terms": ["end city", "elytra", "shulker", "end ship", "after dragon"],
            "boost": 120,
            "direct_answer": "## How To Get To The End\nMinecraft Java 26.2 / CraftMaster local guidance.\n\n- Get Blaze Rods from Blazes in Nether Fortresses, then craft Blaze Powder.\n- Get Ender Pearls from Endermen, Piglin bartering, or other local sources.\n- Craft Eyes of Ender from Ender Pearl + Blaze Powder.\n- Throw Eyes of Ender in the Overworld and follow them toward the stronghold. Bring extras because some eyes break.\n- Dig down carefully near where the eyes sink, then search the stronghold for the End portal room.\n- Place Eyes of Ender into the empty End portal frames. When all frames are filled, the portal opens.\n- Set a spawn point nearby and prepare before jumping in: the Ender Dragon fight starts immediately.\n\nThis is about reaching the End dimension, not End Cities or Elytra hunting. End Cities come after the dragon."
        },
        "text": "To get to the End dimension: collect Blaze Rods, craft Blaze Powder, collect Ender Pearls, craft Eyes of Ender, throw Eyes of Ender in the Overworld to locate a stronghold, find the End portal room, fill empty portal frames with Eyes of Ender, and enter the portal. This is before the Ender Dragon fight. End Cities and Elytra are after the dragon."
    }
]


def ensure_builtin_curated_seed_records(rag_dir: Path) -> dict[str, Any]:
    """Ensure non-Mojang CraftMaster seed records survive spreadsheet rebuilds.

    Editable spreadsheets are authoritative when present, but setup must still be
    able to repair curated pack records that the runtime depends on.  Built-in
    seed records are plugin data, not generic backend facts; they are appended
    only when missing and then mirrored back into Editable/*.xlsx by the normal
    workbook sync pass.
    """
    path = rag_dir / "curated_playbooks.jsonl"
    rows = read_jsonl_dicts(path)
    by_id = {str(row.get("id") or ""): row for row in rows if isinstance(row, dict)}
    appended = 0
    changed = False
    for seed in CRAFTMASTER_BUILTIN_CURATED_SEEDS:
        seed_id = str(seed.get("id") or "")
        if not seed_id:
            continue
        if seed_id not in by_id:
            rows.append(seed)
            by_id[seed_id] = seed
            appended += 1
            changed = True
            continue
        existing = by_id[seed_id]
        # Keep hand-edited prose, but merge retrieval hints/tags that make the
        # runtime choose the intended record over close End City/Dragon records.
        for key in ("retrieval", "tags", "retrieval_priority"):
            if key not in existing or existing.get(key) in (None, "", [], {}):
                existing[key] = seed.get(key)
                changed = True
    if changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    if appended or changed:
        log(f"ensured built-in curated CraftMaster seed records: appended={appended} changed={changed} path={path}")
    return {"path": str(path), "appended": appended, "changed": changed}

def capability_source_rows(rag_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    """Return every curated CraftMaster source row that can become capability data."""
    rows: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    for name in ("curated_playbooks.jsonl", "curated_tables.jsonl", "strategy_chunks.jsonl"):
        for row in read_jsonl_dicts(rag_dir / name):
            row_id = str(row.get("id") or "")
            key = row_id or json.dumps(row, ensure_ascii=False, sort_keys=True)
            # strategy_chunks intentionally mirrors curated_playbooks today.  Keep
            # it as a source fallback, but do not duplicate capability records.
            if key in seen:
                continue
            seen.add(key)
            rows.append((name, row))
    return rows


def row_text(row: dict[str, Any]) -> str:
    return str(row.get("grounded_answer") or row.get("answer_markdown") or row.get("text") or "").strip()


def row_tags(row: dict[str, Any]) -> list[str]:
    return [str(t).lower() for t in row.get("tags") or []]


def row_entity_terms(row: dict[str, Any]) -> list[str]:
    title = str(row.get("title") or "")
    tags = row_tags(row)
    row_id = str(row.get("id") or "")
    category = str(row.get("category") or "")
    return dedupe_keep_order([*lower_words(title), *lower_words(" ".join(tags)), *lower_words(row_id), *lower_words(category)])


def curated_row_is_checklist_candidate(row: dict[str, Any]) -> bool:
    """Return true for rows that can answer a checklist/prep/function call.

    This is intentionally broad.  Combat, brewing, farming, animal, resource,
    location, table, and base-building rows can all be rendered as actionable
    checklists, while pure glossary rows are left to the glossary capability.
    Conversation capability/menu rows stay as their declared function so help
    prompts cannot be duplicated into checklist or scenario records.
    """
    title = str(row.get("title") or "").lower()
    fmt = str(row.get("format") or "").lower()
    category = str(row.get("category") or "").lower()
    function_name = str(row.get("function") or "").lower()
    if category == "conversation" or function_name == "conversation.capability":
        return False
    if category in {"mob_glossary", "glossary"}:
        return False
    if fmt in {"checklist", "markdown_table", "answer"}:
        return True
    combined = " ".join([title, category, " ".join(row_tags(row)), row_text(row).lower()[:500]])
    return any(term in combined for term in CHECKLIST_KEYWORDS | {"how to", "where to", "defeat", "grow", "brew", "tame", "breed"})


def curated_row_is_scenario_candidate(row: dict[str, Any]) -> bool:
    """Return true for rows that describe a player task/state/playbook."""
    fmt = str(row.get("format") or "").lower()
    category = str(row.get("category") or "").lower()
    function_name = str(row.get("function") or "").lower()
    if category == "conversation" or function_name == "conversation.capability":
        return False
    if category in {"mob_glossary", "glossary"}:
        return False
    if category in {"where_to_find"}:
        return False
    if category in {"survival", "nether", "end", "villagers", "structures", "combat", "base", "builds", "exploration", "mining", "redstone", "bedrock_creator", "conversion", "family", "playbook", "brewing", "farming", "animals", "enchanting"}:
        return True
    combined = " ".join([str(row.get("title") or "").lower(), category, fmt, " ".join(row_tags(row)), row_text(row).lower()[:700]])
    return any(term in combined for term in SCENARIO_KEYWORDS | {"defeat", "prepare", "first", "safe", "setup", "build", "farm", "brew", "grow", "tame", "breed"})


def entity_registry_entries_from_data(data: Any) -> dict[str, Any]:
    """Extract minecraft:entity_type registry entries when reports/registries is kept."""
    if not isinstance(data, dict):
        return {}
    candidates: list[Any] = []
    if "minecraft:entity_type" in data:
        candidates.append(data.get("minecraft:entity_type"))
    registries = data.get("registries")
    if isinstance(registries, dict):
        candidates.append(registries.get("minecraft:entity_type"))
    for candidate in candidates:
        if isinstance(candidate, dict):
            entries = candidate.get("entries")
            if isinstance(entries, dict):
                return entries
            # Some Mojang reports use the registry object itself as the mapping.
            if any(str(k).startswith("minecraft:") for k in candidate.keys()):
                return candidate
    return {}


def focused_large_json_data(value: Any, source_path: str) -> Any | None:
    """Keep small, high-value slices of large official reports before omission."""
    low = str(source_path or "").replace("\\", "/").lower()
    if not isinstance(value, dict):
        return None
    if low.endswith("/reports/registries.json") or low.endswith("reports/registries.json"):
        registries = value.get("registries") if isinstance(value.get("registries"), dict) else value
        if isinstance(registries, dict):
            kept: dict[str, Any] = {}
            # Keep the authoritative registry slices needed to build exhaustive
            # capability indexes.  The full registries report is intentionally
            # too large to inline in every RAG record, but entity and potion
            # registries are the source of truth for glossary and brewing coverage.
            for registry_name in ("minecraft:entity_type", "minecraft:potion"):
                registry_value = registries.get(registry_name)
                if registry_value is not None:
                    kept[registry_name] = registry_value
            if kept:
                return {"registries": kept}
    return None

def capability_record(
    *,
    version: str,
    capability_id: str,
    function_name: str,
    domain: str,
    title: str,
    text: str,
    tags: Iterable[str],
    data: dict[str, Any],
    retrieval: dict[str, Any],
    source_path: str,
) -> Record:
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True)
    return Record(
        id=f"minecraft:capability:{slugify_id(function_name)}:{slugify_id(capability_id)}",
        game=GAME,
        edition=EDITION,
        version=version,
        domain=domain,
        source=CAPABILITY_SOURCE,
        source_path=source_path,
        confidence=CAPABILITY_CONFIDENCE,
        title=title,
        text=text[:TEXT_LIMIT],
        tags=dedupe_keep_order([*tags, function_name, capability_id, domain]),
        data=data,
        retrieval=retrieval,
        answer_markdown=text,
        sha256=sha256_text(payload + text),
    )


def generate_checklist_capability_records(rag_dir: Path, *, version: str) -> list[Record]:
    records: list[Record] = []
    for source_name, row in capability_source_rows(rag_dir):
        title = str(row.get("title") or "").strip()
        text = row_text(row)
        if not title or not text:
            continue
        if not curated_row_is_checklist_candidate(row):
            continue
        category = str(row.get("category") or "general").lower()
        fmt = str(row.get("format") or "").lower()
        tags = row_tags(row)
        source_id = str(row.get("id") or slugify_id(title))
        topic_id = slugify_id(row.get("topic_id") or source_id or title)
        aliases = aliases_for_title(title, extra=[*tags, category])
        entity_terms = row_entity_terms(row)
        answer = checklist_markdown(title, text, version=version, source_title=title)
        retrieval = {
            "kind": "direct_answer",
            "function": "minecraft.checklist",
            "capability": "minecraft.checklist",
            "topic_id": topic_id,
            "intent_terms": sorted(CHECKLIST_KEYWORDS | {"how", "where", "defeat", "kill", "grow", "brew", "tame", "breed", "build", "farm"}),
            "entity_terms": entity_terms,
            "aliases": aliases,
            "direct_answer": answer,
            "source_record_id": row.get("id"),
            "source_file": source_name,
        }
        data = {
            "function": "minecraft.checklist",
            "topic_id": topic_id,
            "aliases": aliases,
            "steps": checklist_steps_from_text(text),
            "source_record_id": row.get("id"),
            "source_file": source_name,
            "source_title": title,
            "source_category": row.get("category"),
            "source_format": row.get("format"),
        }
        records.append(capability_record(
            version=version,
            capability_id=topic_id,
            function_name="minecraft.checklist",
            domain="capability_checklist",
            title=title,
            text=answer,
            tags=["checklist", category, fmt, *tags],
            data=data,
            retrieval=retrieval,
            source_path=f"{source_name}#{row.get('id') or topic_id}",
        ))
    return records

def generate_scenario_capability_records(rag_dir: Path, *, version: str) -> list[Record]:
    records: list[Record] = []
    for source_name, row in capability_source_rows(rag_dir):
        title = str(row.get("title") or "").strip()
        text = row_text(row)
        if not title or not text:
            continue
        if not curated_row_is_scenario_candidate(row):
            continue
        fmt = str(row.get("format") or "").lower()
        category = str(row.get("category") or "general").lower()
        tags = row_tags(row)
        source_id = str(row.get("id") or slugify_id(title))
        scenario_id = slugify_id(row.get("scenario_id") or source_id or title)
        aliases = aliases_for_title(title, extra=[*tags, category])
        entity_terms = row_entity_terms(row)
        answer = checklist_markdown(title, text, version=version, source_title=title) if fmt == "checklist" else text
        retrieval = {
            "kind": "direct_answer",
            "function": "minecraft.scenario.playbook",
            "capability": "minecraft.scenario.playbook",
            "scenario_id": scenario_id,
            "intent_terms": ["help", "stuck", "lost", "rescue", "recover", "prepare", "plan", "what", "how", "defeat", "build", "safe", "first"],
            "entity_terms": entity_terms,
            "aliases": aliases,
            "direct_answer": answer,
            "source_record_id": row.get("id"),
            "source_file": source_name,
        }
        data = {
            "function": "minecraft.scenario.playbook",
            "scenario_id": scenario_id,
            "aliases": aliases,
            "source_record_id": row.get("id"),
            "source_file": source_name,
            "source_title": title,
            "source_category": row.get("category"),
            "source_format": row.get("format"),
        }
        records.append(capability_record(
            version=version,
            capability_id=scenario_id,
            function_name="minecraft.scenario.playbook",
            domain="capability_scenario",
            title=title,
            text=answer,
            tags=["scenario", "playbook", category, fmt, *tags],
            data=data,
            retrieval=retrieval,
            source_path=f"{source_name}#{row.get('id') or scenario_id}",
        ))
    return records

def entity_ids_from_official_records(records: Iterable[Record]) -> dict[str, dict[str, Any]]:
    entities: dict[str, dict[str, Any]] = {}

    def ensure(entity_id: str) -> dict[str, Any]:
        key = slugify_id(entity_id)
        info = entities.setdefault(key, {"id": key, "title": readable_from_id(key), "evidence": set(), "tags": set(), "source_paths": set()})
        return info

    def add_entity(entity_id: str, evidence: str, rec: Record) -> None:
        if not entity_id:
            return
        info = ensure(entity_id)
        info["evidence"].add(evidence)
        info["tags"].update(rec.tags)
        info["source_paths"].add(rec.source_path)

    for rec in records:
        sp = rec.source_path.replace("\\", "/")
        low = sp.lower()

        # Primary authority when available: generated reports/registries.json.
        for raw_id, raw_info in entity_registry_entries_from_data(rec.data).items():
            if isinstance(raw_id, str) and raw_id.startswith("minecraft:"):
                add_entity(raw_id.split(":", 1)[1], "entity_type_registry", rec)
                if isinstance(raw_info, dict):
                    tags = raw_info.get("tags")
                    if isinstance(tags, list):
                        entities[slugify_id(raw_id)]["tags"].update(str(t).replace("minecraft:", "") for t in tags)

        # Entity loot tables cover mobs and several entity variants.  Nested loot
        # tables such as entities/sheep/black.json are evidence for sheep, not a
        # separate sheep_black entity type.
        match = re.search(r"/loot_table/entities/([a-z0-9_./-]+)\.json$", low)
        if match:
            entity_id = match.group(1).split("/", 1)[0]
            add_entity(entity_id, "entity_loot_table", rec)
            continue

        # Spawn egg component reports provide another official signal for many
        # spawnable entities.  These live under reports/minecraft/components/item.
        match = re.search(r"/item/([a-z0-9_]+)_spawn_egg\.json$", low)
        if match:
            add_entity(match.group(1), "spawn_egg_item", rec)
            continue

        if rec.domain == "tag" and "/tags/entity_type/" in low:
            tag_name = Path(low).stem
            data = rec.data
            values: list[Any] = []
            if isinstance(data, dict):
                raw_values = data.get("values")
                if isinstance(raw_values, list):
                    values = raw_values
            for value in values:
                if isinstance(value, str) and value.startswith("minecraft:"):
                    add_entity(value.split(":", 1)[1], f"entity_type_tag:{tag_name}", rec)
                    entities[slugify_id(value)]["tags"].add(tag_name)
    return entities

def generate_glossary_capability_records(official_records: Iterable[Record], *, version: str) -> list[Record]:
    records: list[Record] = []
    for entity_id, info in sorted(entity_ids_from_official_records(official_records).items()):
        title = readable_from_id(entity_id)
        evidence = sorted(str(x) for x in info.get("evidence", set()))
        aliases = dedupe_keep_order([title, title.lower(), entity_id.replace("_", " "), entity_id])
        evidence_text = "; ".join(evidence) if evidence else "official Java data"
        text = (
            f"{title} is an official Minecraft Java {version} entity in the local data. "
            f"Evidence in the source data: {evidence_text}. "
            "This glossary record is intentionally conservative; use specific combat, animal, or resource functions when a richer curated answer exists."
        )
        data = {
            "function": "minecraft.glossary.explain",
            "entity_id": entity_id,
            "aliases": aliases,
            "evidence": evidence,
        }
        retrieval = {
            "kind": "direct_answer",
            "function": "minecraft.glossary.explain",
            "capability": "minecraft.glossary.explain",
            "entity_id": entity_id,
            "intent_terms": ["what", "what is", "explain", "tell me about", "define"],
            "entity_terms": dedupe_keep_order([entity_id, *lower_words(title)]),
            "aliases": aliases,
            "direct_answer": text,
        }
        records.append(capability_record(
            version=version,
            capability_id=entity_id,
            function_name="minecraft.glossary.explain",
            domain="capability_glossary_entity",
            title=title,
            text=text,
            tags=["glossary", "entity", *sorted(str(t) for t in info.get("tags", set()))[:12]],
            data=data,
            retrieval=retrieval,
            source_path=f"java_official_{safe_name(version)}.jsonl#entity:{entity_id}",
        ))
    return records




def concrete_official_recipe_records(official_records: Iterable[Record]) -> list[Record]:
    """Return every concrete official recipe record, excluding unlock advancements.

    The large Java RAG file already contains these rows, but the assistant funnel
    needs a deterministic function target.  This capability file is therefore an
    exhaustive recipe index generated from the official datagen records, not a
    curated subset.
    """
    out: list[Record] = []
    for rec in official_records:
        path_l = rec.source_path.replace("\\", "/").lower()
        if rec.domain != "recipe":
            continue
        if "/advancement/recipes/" in path_l or "/advancements/recipes/" in path_l:
            continue
        if "/data/minecraft/recipe/" not in path_l:
            continue
        if not isinstance(rec.data, dict):
            continue
        if not (rec.answer_markdown or rec.retrieval):
            continue
        out.append(rec)
    return sorted(out, key=lambda r: r.source_path)


def recipe_result_terms(value: Any, *, fallback_title: str) -> list[str]:
    """Return searchable result/topic aliases for a recipe payload."""
    terms: list[str] = []
    if isinstance(value, dict):
        result = value.get("result")
        if isinstance(result, dict):
            terms.extend([str(result.get("item") or ""), str(result.get("id") or ""), str(result.get("tag") or "")])
            terms.append(recipe_item_text(result))
        elif result is not None:
            terms.extend([str(result), recipe_item_text(result)])
    terms.extend([fallback_title, fallback_title.lower(), fallback_title.replace("_", " ")])
    return dedupe_keep_order([t.replace("minecraft:", "") for t in terms if str(t or "").strip()])


def generate_craft_recipe_capability_records(official_records: Iterable[Record], *, version: str) -> list[Record]:
    """Emit one direct capability record for every concrete Java recipe."""
    records: list[Record] = []
    for rec in concrete_official_recipe_records(official_records):
        recipe_id = Path(rec.source_path.replace("\\", "/")).stem
        recipe_type = ""
        if isinstance(rec.data, dict):
            recipe_type = str(rec.data.get("type") or "").replace("minecraft:", "")
        title = rec.title or readable_from_id(recipe_id)
        answer = rec.answer_markdown or official_recipe_answer_markdown(rec.data, title=title, version=version)
        if not answer:
            continue
        entity_terms = recipe_entity_terms(rec.data, title=title, source_path=rec.source_path) if isinstance(rec.data, dict) else lower_words(title)
        result_terms = recipe_result_terms(rec.data, fallback_title=title)
        aliases = dedupe_keep_order([title, title.lower(), recipe_id, recipe_id.replace("_", " "), *result_terms])
        data = {
            "function": "minecraft.recipe.craft",
            "recipe_id": recipe_id,
            "recipe_type": recipe_type,
            "aliases": aliases,
            "result_terms": result_terms,
            "source_record_id": rec.id,
            "source_path": rec.source_path,
            "official_domain": rec.domain,
            "official_source": rec.source,
        }
        retrieval = {
            "kind": "direct_answer",
            "function": "minecraft.recipe.craft",
            "capability": "minecraft.recipe.craft",
            "recipe_id": recipe_id,
            "recipe_type": recipe_type,
            "intent_terms": ["craft", "crafting", "recipe", "recipes", "ingredient", "ingredients", "make", "makes", "making", "made"],
            "entity_terms": dedupe_keep_order([*entity_terms, *lower_words(" ".join(result_terms))]),
            "aliases": aliases,
            "direct_answer": answer,
            "source_record_id": rec.id,
            "source_path": rec.source_path,
        }
        records.append(capability_record(
            version=version,
            capability_id=recipe_id,
            function_name="minecraft.recipe.craft",
            domain="capability_craft_recipe",
            title=title,
            text=answer,
            tags=["recipe", "craft", recipe_type, *rec.tags],
            data=data,
            retrieval=retrieval,
            source_path=f"java_official_{safe_name(version)}.jsonl#{rec.id}",
        ))
    # Keep aggregate tables out of the single-recipe capability file.
    # Individual dye recipes are emitted above from official recipe JSON; the
    # all-dyes rollup belongs to capability_table_lookups so broad asks like
    # "all ways to make dyes" do not get clarified against one concrete recipe.
    return records




def _minecraft_id_slug(value: Any) -> str:
    text = str(value or "").strip()
    if text.startswith("#"):
        text = text[1:]
    if text.startswith("minecraft:"):
        text = text.split(":", 1)[1]
    text = text.replace("/", "_")
    return slugify_id(text)


def _walk_nested_values(value: Any) -> Iterable[Any]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _walk_nested_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_nested_values(child)
    else:
        yield value


def _collect_minecraft_ids(value: Any) -> list[str]:
    ids: list[str] = []
    for raw in _walk_nested_values(value):
        if not isinstance(raw, str):
            continue
        for match in re.findall(r"#?minecraft:([a-z0-9_./-]+)", raw.lower()):
            ids.append(match.split("/", 1)[0])
    return dedupe_keep_order(ids)


def _record_source_id(rec: Record) -> str:
    return rec.source_path.replace("\\", "/")


def _biome_records(official_records: Iterable[Record]) -> list[Record]:
    out: list[Record] = []
    for rec in official_records:
        path = _record_source_id(rec).lower()
        if "/worldgen/biome/" in path and path.endswith(".json") and isinstance(rec.data, dict):
            out.append(rec)
    return out


def _biome_id_from_record(rec: Record) -> str:
    return Path(_record_source_id(rec)).stem


def _feature_id_from_record(rec: Record, folder: str) -> str:
    path = _record_source_id(rec).lower()
    marker = f"/worldgen/{folder}/"
    if marker in path:
        return Path(path).stem
    return slugify_id(rec.title)


def _biome_feature_ids(data: Any) -> list[str]:
    if not isinstance(data, dict):
        return []
    return _collect_minecraft_ids(data.get("features"))


def _configured_feature_placed_blocks(data: Any) -> set[str]:
    """Return blocks that the configured feature actually places.

    Configured features also contain replacement predicates such as
    ``replaceable_blocks``.  Those are not produced by the feature, so they must
    not become flower-location evidence.  Limit extraction to the common vanilla
    placement providers under ``config.to_place`` or direct ``config.state``.
    """
    blocks: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            name = value.get("Name")
            if isinstance(name, str) and name.startswith("minecraft:"):
                blocks.add(_minecraft_id_slug(name))
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    if not isinstance(data, dict):
        return blocks
    config = data.get("config") if isinstance(data.get("config"), dict) else {}
    for key in ("to_place", "state", "state_provider"):
        if key in config:
            walk(config.get(key))
    return blocks


def _configured_feature_blocks(official_records: Iterable[Record]) -> dict[str, set[str]]:
    features: dict[str, set[str]] = {}
    for rec in official_records:
        path = _record_source_id(rec).lower()
        if "/worldgen/configured_feature/" not in path or not isinstance(rec.data, dict):
            continue
        feature_id = _feature_id_from_record(rec, "configured_feature")
        blocks = _configured_feature_placed_blocks(rec.data)
        if blocks:
            features.setdefault(feature_id, set()).update(blocks)
    return features


def _placed_feature_links(official_records: Iterable[Record]) -> dict[str, set[str]]:
    links: dict[str, set[str]] = {}
    for rec in official_records:
        path = _record_source_id(rec).lower()
        if "/worldgen/placed_feature/" not in path or not isinstance(rec.data, dict):
            continue
        placed_id = _feature_id_from_record(rec, "placed_feature")
        links.setdefault(placed_id, set()).update(_collect_minecraft_ids(rec.data))
    return links


def _expand_flower_tag_values(official_records: Iterable[Record]) -> set[str]:
    tag_values: dict[str, list[str]] = {}
    flowers: set[str] = set()
    for rec in official_records:
        path = _record_source_id(rec).lower()
        if rec.domain != "tag" or "/tags/block/" not in path or not isinstance(rec.data, dict):
            continue
        tag_name = Path(path).stem
        raw_values = rec.data.get("values")
        if not isinstance(raw_values, list):
            continue
        tag_values[tag_name] = [_minecraft_id_slug(v) for v in raw_values]
    pending = list(tag_values.get("flowers", [])) + list(tag_values.get("small_flowers", []))
    while pending:
        value = pending.pop(0)
        if value in tag_values:
            pending.extend(tag_values[value])
            continue
        if value and not value.startswith("potted_"):
            flowers.add(value)
    return flowers


def _flower_biome_sources(official_records: Iterable[Record]) -> dict[str, dict[str, set[str]]]:
    official_records = list(official_records)
    configured = _configured_feature_blocks(official_records)
    placed_links = _placed_feature_links(official_records)
    flower_ids = _expand_flower_tag_values(official_records)
    by_flower: dict[str, dict[str, set[str]]] = {fid: {"biomes": set(), "features": set(), "sources": set()} for fid in flower_ids}

    feature_to_blocks: dict[str, set[str]] = {k: set(v) for k, v in configured.items()}
    for placed, targets in placed_links.items():
        blocks: set[str] = set()
        for target in targets:
            blocks.update(configured.get(target, set()))
        if blocks:
            feature_to_blocks.setdefault(placed, set()).update(blocks)

    for feature_id, blocks in feature_to_blocks.items():
        for flower_id in flower_ids & blocks:
            by_flower.setdefault(flower_id, {"biomes": set(), "features": set(), "sources": set()})["features"].add(feature_id)

    for rec in _biome_records(official_records):
        biome = _biome_id_from_record(rec)
        for feature_id in _biome_feature_ids(rec.data):
            blocks = feature_to_blocks.get(feature_id, set())
            for flower_id in flower_ids & blocks:
                item = by_flower.setdefault(flower_id, {"biomes": set(), "features": set(), "sources": set()})
                item["biomes"].add(biome)
                item["sources"].add(_record_source_id(rec))

    for rec in official_records:
        path = _record_source_id(rec).lower()
        if rec.domain == "loot_table" and "/loot_table/blocks/" in path:
            block_id = Path(path).stem
            if block_id in by_flower:
                by_flower[block_id]["sources"].add(_record_source_id(rec))
        if rec.domain == "json_data" and "/villager_trade/wandering_trader/" in path and isinstance(rec.data, dict):
            for item_id in _collect_minecraft_ids(rec.data):
                if item_id in by_flower:
                    by_flower[item_id]["sources"].add(_record_source_id(rec))
    return by_flower


def _entity_spawn_biomes(official_records: Iterable[Record]) -> dict[str, dict[str, Any]]:
    entities: dict[str, dict[str, Any]] = {}
    for rec in _biome_records(official_records):
        biome = _biome_id_from_record(rec)
        spawners = rec.data.get("spawners") if isinstance(rec.data, dict) else None
        if not isinstance(spawners, dict):
            continue
        for group, entries in spawners.items():
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                raw_type = str(entry.get("type") or "")
                if not raw_type.startswith("minecraft:"):
                    continue
                entity_id = _minecraft_id_slug(raw_type)
                info = entities.setdefault(entity_id, {"biomes": set(), "groups": set(), "source_paths": set(), "weights": []})
                info["biomes"].add(biome)
                info["groups"].add(str(group))
                info["source_paths"].add(_record_source_id(rec))
                if entry.get("weight") is not None:
                    info["weights"].append({"biome": biome, "group": str(group), "weight": entry.get("weight"), "min": entry.get("minCount"), "max": entry.get("maxCount")})
    return entities


def _official_item_exists(official_records: Iterable[Record], item_id: str) -> bool:
    needle = f"/{item_id}.json"
    for rec in official_records:
        path = _record_source_id(rec).lower()
        if needle in path and ("/components/item/" in path or "/loot_table/blocks/" in path or "/recipe/" in path):
            return True
    return False


def _recipe_result_item_id(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    result = value.get("result")
    if isinstance(result, dict):
        raw = result.get("item") or result.get("id") or result.get("tag") or ""
    else:
        raw = result or ""
    return _minecraft_id_slug(raw)


def _recipe_ingredient_names(value: Any) -> list[str]:
    names: list[str] = []
    if not isinstance(value, dict):
        return names
    if isinstance(value.get("ingredients"), list):
        for ingredient in value.get("ingredients") or []:
            names.append(recipe_item_text(ingredient))
    if isinstance(value.get("ingredient"), (dict, list, str)):
        names.append(recipe_item_text(value.get("ingredient")))
    key = value.get("key")
    if isinstance(key, dict):
        for ingredient in key.values():
            names.append(recipe_item_text(ingredient))
    return dedupe_keep_order([n for n in names if n])


def _dye_recipe_sources(official_records: Iterable[Record]) -> dict[str, list[dict[str, str]]]:
    sources: dict[str, list[dict[str, str]]] = {}
    for rec in concrete_official_recipe_records(official_records):
        if not isinstance(rec.data, dict):
            continue
        result_id = _recipe_result_item_id(rec.data)
        if not result_id.endswith("_dye"):
            continue
        ingredients = _recipe_ingredient_names(rec.data)
        if not ingredients:
            continue
        item = {
            "dye_id": result_id,
            "dye": readable_from_id(result_id),
            "ingredients": ", ".join(ingredients),
            "recipe": Path(_record_source_id(rec)).stem,
            "source_path": _record_source_id(rec),
        }
        sources.setdefault(result_id, []).append(item)
    return sources


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return ""
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("\n", " ") for cell in row) + " |")
    return "\n".join(lines)


def _table_capability_record(*, version: str, capability_id: str, title: str, text: str, tags: Iterable[str], aliases: Iterable[str], entity_terms: Iterable[str], source_path: str, data: dict[str, Any], function_name: str = "minecraft.table.lookup") -> Record:
    retrieval = {
        "kind": "direct_answer",
        "function": function_name,
        "capability": function_name,
        "table_id": capability_id,
        "intent_terms": ["table", "lookup", "compare", "comparison", "list", "all", "show", "source", "sources", "where", "find", "recipe", "recipes", "make", "travel", "speed", "faster", "slower", "distance", "blocks"],
        "entity_terms": dedupe_keep_order(entity_terms),
        "aliases": dedupe_keep_order(aliases),
        "direct_answer": text,
    }
    return capability_record(
        version=version,
        capability_id=capability_id,
        function_name=function_name,
        domain="capability_table_lookup" if function_name == "minecraft.table.lookup" else "capability_craft_recipe",
        title=title,
        text=text,
        tags=dedupe_keep_order(["table", *tags]),
        data={"function": function_name, "table_id": capability_id, "aliases": dedupe_keep_order(aliases), **data},
        retrieval=retrieval,
        source_path=source_path,
    )


def generate_dye_source_table_record(official_records: Iterable[Record], *, version: str, function_name: str = "minecraft.table.lookup") -> Record | None:
    official_records = list(official_records)
    dye_sources = _dye_recipe_sources(official_records)
    if not dye_sources:
        return None
    rows: list[list[str]] = []
    entity_terms: list[str] = ["dye", "dyes", "color", "colors", "flower", "flowers"]
    row_data: list[dict[str, str]] = []
    for dye_id in sorted(dye_sources):
        entries = dye_sources[dye_id]
        sources_text = "; ".join(dedupe_keep_order(entry["ingredients"] for entry in entries))
        recipe_text = "; ".join(dedupe_keep_order(entry["recipe"] for entry in entries))
        rows.append([readable_from_id(dye_id), sources_text, recipe_text])
        row_data.extend(entries)
        entity_terms.extend([dye_id, readable_from_id(dye_id), sources_text])
    text = "\n".join([
        "## Flower / Dye Source Table",
        f"Minecraft Java {version}. Generated from official concrete dye recipe JSON in the downloaded Java data.",
        "",
        _markdown_table(["Dye", "Official recipe ingredients", "Recipe ids"], rows),
        "",
        "Only recipe paths present in the downloaded data are listed; no dye sources are invented in code.",
    ]).strip()
    aliases = ["Flower / Dye Source Table", "Dye Source Table", "all dye recipes", "all color dyes", "ways to make dyes", "flower dyes", "make all dyes"]
    return _table_capability_record(
        version=version,
        capability_id="dye_source_table",
        title="Flower / Dye Source Table",
        text=text,
        tags=["dye", "flower", "recipe", "generated_from_official_recipes"],
        aliases=aliases,
        entity_terms=entity_terms,
        source_path=f"java_official_{safe_name(version)}.jsonl#derived:dye_source_table",
        data={"rows": row_data, "derived_from": "official_concrete_recipe_json"},
        function_name=function_name,
    )


def generate_flower_find_records(official_records: Iterable[Record], *, version: str) -> list[Record]:
    official_records = list(official_records)
    records: list[Record] = []
    sources = _flower_biome_sources(official_records)
    for flower_id, info in sorted(sources.items()):
        title = f"Where To Find {readable_from_id(flower_id)}"
        biomes = sorted(info.get("biomes", set()))
        features = sorted(info.get("features", set()))
        source_paths = sorted(info.get("sources", set()))[:24]
        if not (biomes or features or source_paths):
            continue
        lines = [f"## {title}", f"Minecraft Java {version}. Generated from downloaded block tags, worldgen features, biome features, loot tables, and trade data.", ""]
        if biomes:
            lines.append("- Biomes: " + ", ".join(readable_from_id(b) for b in biomes[:16]) + ".")
        if features:
            lines.append("- Minecraft IDs: " + ", ".join(features[:12]) + ".")
        if _official_item_exists(official_records, flower_id):
            lines.append("- The item/block exists in the official generated item/block data.")
        lines.append("- No locations were invented outside the downloaded Java data.")
        text = "\n".join(lines).strip()
        aliases = dedupe_keep_order([title, flower_id, flower_id.replace("_", " "), f"find {flower_id.replace('_', ' ')}", "where to find flowers", "flowers"])
        retrieval = {
            "kind": "direct_answer",
            "function": "minecraft.resource.find",
            "capability": "minecraft.resource.find",
            "resource_id": flower_id,
            "intent_terms": ["where", "find", "get", "locate", "source", "sources", "flower", "flowers"],
            "entity_terms": dedupe_keep_order([flower_id, flower_id.replace("_", " "), *lower_words(title), *biomes, *features]),
            "aliases": aliases,
            "direct_answer": text,
        }
        data = {"function": "minecraft.resource.find", "resource_id": flower_id, "resource_type": "flower", "biomes": biomes, "features": features, "source_paths": source_paths, "aliases": aliases}
        records.append(capability_record(version=version, capability_id=f"flower:{flower_id}", function_name="minecraft.resource.find", domain="capability_find_location", title=title, text=text, tags=["where_to_find", "flower", flower_id], data=data, retrieval=retrieval, source_path=f"java_official_{safe_name(version)}.jsonl#derived:flower:{flower_id}"))
    return records


def generate_entity_find_records(official_records: Iterable[Record], *, version: str) -> list[Record]:
    official_records = list(official_records)
    records: list[Record] = []
    entity_spawns = _entity_spawn_biomes(official_records)
    entity_info = entity_ids_from_official_records(official_records)
    for entity_id, info in sorted(entity_spawns.items()):
        title_entity = readable_from_id(entity_id)
        title = f"Where To Find {title_entity}"
        biomes = sorted(info.get("biomes", set()))
        groups = sorted(info.get("groups", set()))
        weights = info.get("weights") if isinstance(info.get("weights"), list) else []
        source_paths = sorted(info.get("source_paths", set()))[:24]
        lines = [f"## {title}", f"Minecraft Java {version}. Generated from downloaded biome spawner data.", ""]
        if biomes:
            lines.append("- Biomes: " + ", ".join(readable_from_id(b) for b in biomes[:20]) + ".")
        if groups:
            lines.append("- Spawn groups in the downloaded biome data: " + ", ".join(groups) + ".")
        if weights:
            best = sorted(weights, key=lambda x: int(x.get("weight") or 0), reverse=True)[:5]
            weight_text = "; ".join(f"{readable_from_id(w.get('biome'))} weight {w.get('weight')}" for w in best)
            lines.append("- Highest listed spawn weights: " + weight_text + ".")
        lines.append("- No biome or spawn facts were invented outside the downloaded Java data.")
        text = "\n".join(lines).strip()
        entity_tags = sorted(str(t) for t in entity_info.get(entity_id, {}).get("tags", set())) if entity_id in entity_info else []
        aliases = dedupe_keep_order([title, entity_id, entity_id.replace("_", " "), f"find {entity_id.replace('_', ' ')}", f"where does {entity_id.replace('_', ' ')} spawn"])
        retrieval = {"kind": "direct_answer", "function": "minecraft.resource.find", "capability": "minecraft.resource.find", "resource_id": entity_id, "intent_terms": ["where", "find", "get", "locate", "spawn", "spawns", "biome", "biomes", "animal", "mob"], "entity_terms": dedupe_keep_order([entity_id, entity_id.replace("_", " "), *lower_words(title), *biomes, *entity_tags]), "aliases": aliases, "direct_answer": text}
        data = {"function": "minecraft.resource.find", "resource_id": entity_id, "resource_type": "entity", "biomes": biomes, "spawn_groups": groups, "spawn_weights": weights[:32], "source_paths": source_paths, "aliases": aliases}
        records.append(capability_record(version=version, capability_id=f"entity:{entity_id}", function_name="minecraft.resource.find", domain="capability_find_location", title=title, text=text, tags=["where_to_find", "entity", "mob", *entity_tags[:10]], data=data, retrieval=retrieval, source_path=f"java_official_{safe_name(version)}.jsonl#derived:entity:{entity_id}"))
    return records


def generate_find_location_capability_records(official_records: Iterable[Record], *, version: str) -> list[Record]:
    records = [*generate_entity_find_records(official_records, version=version), *generate_flower_find_records(official_records, version=version)]
    records.sort(key=lambda r: (r.title.lower(), r.id))
    return records


def generate_flower_location_table_record(official_records: Iterable[Record], *, version: str) -> Record | None:
    official_records = list(official_records)
    flower_sources = _flower_biome_sources(official_records)
    rows: list[list[str]] = []
    entity_terms = ["flower", "flowers", "biome", "where", "find"]
    row_data: list[dict[str, Any]] = []
    for flower_id, info in sorted(flower_sources.items()):
        biomes = sorted(info.get("biomes", set()))
        features = sorted(info.get("features", set()))
        if not (biomes or features):
            continue
        rows.append([readable_from_id(flower_id), ", ".join(readable_from_id(b) for b in biomes[:12]), ", ".join(features[:10])])
        row_data.append({"flower_id": flower_id, "biomes": biomes, "features": features})
        entity_terms.extend([flower_id, flower_id.replace("_", " "), *biomes, *features])
    if not rows:
        return None
    text = "\n".join(["## Where To Find Flowers Table", f"Minecraft Java {version}.", "", _markdown_table(["Flower", "Biome", "Minecraft IDs"], rows)]).strip()
    return _table_capability_record(version=version, capability_id="flower_locations_table", title="Where To Find Flowers Table", text=text, tags=["flower", "where_to_find", "biome", "generated_from_official_worldgen"], aliases=["Where To Find Flowers", "Where To Find Flowers Table", "flower locations", "find flowers", "where flowers spawn"], entity_terms=entity_terms, source_path=f"java_official_{safe_name(version)}.jsonl#derived:flower_locations_table", data={"rows": row_data, "derived_from": "official_block_tags_and_worldgen"})


def generate_travel_speed_table_record(official_records: Iterable[Record], *, version: str) -> Record | None:
    official_records = list(official_records)
    evidence_rows: list[list[str]] = []
    row_data: list[dict[str, Any]] = []
    for term in ("boat", "chest_boat", "horse", "skeleton_horse", "zombie_horse", "minecart", "strider", "camel", "player"):
        paths = []
        for rec in official_records:
            path = _record_source_id(rec).lower()
            title = rec.title.lower()
            if term in title or f"/{term}" in path or f"{term}_spawn_egg" in path:
                paths.append(_record_source_id(rec))
            if len(paths) >= 6:
                break
        if paths:
            evidence_rows.append([readable_from_id(term), "present in downloaded data", "numeric speed not present in normalized datagen", "; ".join(paths[:3])])
            row_data.append({"mode": term, "evidence_paths": paths[:6], "numeric_speed_status": "missing_from_normalized_datagen"})
    if not evidence_rows:
        return None
    text = "\n".join(["## Travel Speed Table", f"Minecraft Java {version}. Generated from downloaded Java data evidence.", "", _markdown_table(["Travel mode", "Official evidence", "Speed value", "Source evidence"], evidence_rows), "", "The downloaded/normalized datagen in this build does not expose the numeric travel-speed constants needed to calculate a 1000-block travel time. Add a curated editable row or a new official-data extractor if those constants are normalized later; this generator does not invent them."]).strip()
    return _table_capability_record(version=version, capability_id="travel_speed_table", title="Travel Speed Table", text=text, tags=["travel", "speed", "boat", "horse", "distance", "generated_from_official_data_evidence"], aliases=["Travel Speed Table", "boat or horse faster", "what is faster boat or horse", "how long does it take to travel 1000 blocks", "travel 1000 blocks", "speed comparison"], entity_terms=["travel", "speed", "speeds", "faster", "boat", "horse", "blocks", "distance", "1000"], source_path=f"java_official_{safe_name(version)}.jsonl#derived:travel_speed_table", data={"rows": row_data, "derived_from": "official_data_evidence_only", "numeric_speed_status": "missing_from_normalized_datagen"})


def generate_table_lookup_capability_records(official_records: Iterable[Record], *, version: str) -> list[Record]:
    official_records = list(official_records)
    records: list[Record] = []
    for rec in (generate_dye_source_table_record(official_records, version=version, function_name="minecraft.table.lookup"), generate_flower_location_table_record(official_records, version=version), generate_travel_speed_table_record(official_records, version=version)):
        if rec is not None:
            records.append(rec)
    return records

def potion_registry_entries_from_data(data: Any) -> dict[str, Any]:
    """Extract minecraft:potion registry entries from a focused registries record."""
    if not isinstance(data, dict):
        return {}
    candidates: list[Any] = []
    if "minecraft:potion" in data:
        candidates.append(data.get("minecraft:potion"))
    registries = data.get("registries")
    if isinstance(registries, dict):
        candidates.append(registries.get("minecraft:potion"))
    for candidate in candidates:
        if isinstance(candidate, dict):
            entries = candidate.get("entries")
            if isinstance(entries, dict):
                return entries
            if any(str(k).startswith("minecraft:") for k in candidate.keys()):
                return candidate
    return {}


# Vanilla brewing is not represented as ordinary recipe JSON in Java datagen.
# These mappings express the stable brewing stand transformations as plugin-owned
# data so the shared assistant can route to an exhaustive local capability file
# without hard-coding Minecraft facts in CinterBrain.
BREWING_BASE_RECIPES: dict[str, dict[str, str]] = {
    "awkward": {"base": "Water Bottle", "ingredient": "Nether Wart"},
    "mundane": {"base": "Water Bottle", "ingredient": "Redstone Dust or other mundane base ingredient"},
    "thick": {"base": "Water Bottle", "ingredient": "Glowstone Dust"},
    "weakness": {"base": "Water Bottle", "ingredient": "Fermented Spider Eye"},
    "night_vision": {"base": "Awkward Potion", "ingredient": "Golden Carrot"},
    "invisibility": {"base": "Night Vision Potion", "ingredient": "Fermented Spider Eye"},
    "leaping": {"base": "Awkward Potion", "ingredient": "Rabbit Foot"},
    "fire_resistance": {"base": "Awkward Potion", "ingredient": "Magma Cream"},
    "swiftness": {"base": "Awkward Potion", "ingredient": "Sugar"},
    "slowness": {"base": "Swiftness or Leaping Potion", "ingredient": "Fermented Spider Eye"},
    "water_breathing": {"base": "Awkward Potion", "ingredient": "Pufferfish"},
    "healing": {"base": "Awkward Potion", "ingredient": "Glistering Melon Slice"},
    "harming": {"base": "Healing or Poison Potion", "ingredient": "Fermented Spider Eye"},
    "poison": {"base": "Awkward Potion", "ingredient": "Spider Eye"},
    "regeneration": {"base": "Awkward Potion", "ingredient": "Ghast Tear"},
    "strength": {"base": "Awkward Potion", "ingredient": "Blaze Powder"},
    "slow_falling": {"base": "Awkward Potion", "ingredient": "Phantom Membrane"},
    "turtle_master": {"base": "Awkward Potion", "ingredient": "Turtle Helmet"},
    "wind_charged": {"base": "Awkward Potion", "ingredient": "Breeze Rod"},
    "weaving": {"base": "Awkward Potion", "ingredient": "Cobweb"},
    "oozing": {"base": "Awkward Potion", "ingredient": "Slime Block"},
    "infested": {"base": "Awkward Potion", "ingredient": "Stone"},
}

BREWING_GENERIC_TRANSFORMS: dict[str, dict[str, str]] = {
    "splash_conversion": {"title": "Splash Potion Conversion", "base": "Any drinkable potion", "ingredient": "Gunpowder", "result": "Splash Potion variant"},
    "lingering_conversion": {"title": "Lingering Potion Conversion", "base": "Any splash potion", "ingredient": "Dragon's Breath", "result": "Lingering Potion variant"},
    "extended_duration": {"title": "Extended Duration Potion", "base": "Most eligible potions", "ingredient": "Redstone Dust", "result": "Long-duration potion variant"},
    "increased_strength": {"title": "Increased Strength Potion", "base": "Most eligible potions", "ingredient": "Glowstone Dust", "result": "Strong potion variant"},
}


def potion_ids_from_official_records(official_records: Iterable[Record]) -> set[str]:
    potion_ids: set[str] = set()
    for rec in official_records:
        for raw_id in potion_registry_entries_from_data(rec.data).keys():
            if isinstance(raw_id, str) and raw_id.startswith("minecraft:"):
                potion_ids.add(raw_id.split(":", 1)[1])
    # Fallback keeps the file useful if Mojang changes/removes the focused
    # registry report path, while still logging complete coverage when present.
    if not potion_ids:
        potion_ids.update(BREWING_BASE_RECIPES.keys())
        potion_ids.update(f"long_{key}" for key in BREWING_BASE_RECIPES if key not in {"awkward"})
        potion_ids.update(f"strong_{key}" for key in BREWING_BASE_RECIPES if key not in {"awkward", "weakness", "night_vision", "invisibility", "fire_resistance", "water_breathing", "slow_falling"})
    return potion_ids



def brewing_components_for_potion_id(potion_id: str) -> dict[str, str] | None:
    """Return the single brewing transform that produces a potion registry id.

    The Java data generator exposes potion registry entries, but vanilla brewing
    transformations are not normal recipe JSON.  Keep the Minecraft-specific
    brewing graph in the CraftMaster data builder and emit records the generic
    assistant can route to deterministically.
    """
    if potion_id in BREWING_BASE_RECIPES:
        result = readable_from_id(potion_id)
        return {"title": f"Potion Of {result}", "base": BREWING_BASE_RECIPES[potion_id]["base"], "ingredient": BREWING_BASE_RECIPES[potion_id]["ingredient"], "result": f"Potion of {result}"}
    if potion_id.startswith("long_"):
        base_id = potion_id[len("long_"):]
        if base_id in BREWING_BASE_RECIPES:
            result = readable_from_id(base_id)
            return {"title": f"Long Potion Of {result}", "base": f"Potion of {result}", "ingredient": "Redstone Dust", "result": f"Long Potion of {result}"}
    if potion_id.startswith("strong_"):
        base_id = potion_id[len("strong_"):]
        if base_id in BREWING_BASE_RECIPES:
            result = readable_from_id(base_id)
            return {"title": f"Strong Potion Of {result}", "base": f"Potion of {result}", "ingredient": "Glowstone Dust", "result": f"Strong Potion of {result}"}
    return None


def brewing_chain_for_potion_id(potion_id: str) -> list[dict[str, str]]:
    """Build the ordered drinkable brewing chain for a registry potion id."""
    if potion_id in {"water", "empty"}:
        return []
    if potion_id in {"awkward", "mundane", "thick", "weakness"}:
        components = brewing_components_for_potion_id(potion_id)
        return [components] if components else []
    if potion_id.startswith("long_"):
        base_id = potion_id[len("long_"):]
        base_chain = brewing_chain_for_potion_id(base_id)
        components = brewing_components_for_potion_id(potion_id)
        return [*base_chain, components] if components else base_chain
    if potion_id.startswith("strong_"):
        base_id = potion_id[len("strong_"):]
        base_chain = brewing_chain_for_potion_id(base_id)
        components = brewing_components_for_potion_id(potion_id)
        return [*base_chain, components] if components else base_chain
    if potion_id in BREWING_BASE_RECIPES:
        awkward = brewing_components_for_potion_id("awkward")
        components = brewing_components_for_potion_id(potion_id)
        chain: list[dict[str, str]] = []
        if awkward and potion_id not in {"awkward", "mundane", "thick", "weakness"}:
            chain.append(awkward)
        if components:
            chain.append(components)
        return chain
    return []


def brewing_delivery_components(potion_id: str, delivery_type: str) -> list[dict[str, str]]:
    """Append splash/lingering conversion steps to a drinkable potion chain."""
    chain = brewing_chain_for_potion_id(potion_id)
    drinkable_name = potion_result_name(potion_id, "drinkable")
    if delivery_type == "drinkable":
        return chain
    splash_step = {
        "title": f"Splash {drinkable_name}",
        "base": drinkable_name,
        "ingredient": "Gunpowder",
        "result": potion_result_name(potion_id, "splash"),
    }
    if delivery_type == "splash":
        return [*chain, splash_step]
    lingering_step = {
        "title": f"Lingering {drinkable_name}",
        "base": potion_result_name(potion_id, "splash"),
        "ingredient": "Dragon's Breath",
        "result": potion_result_name(potion_id, "lingering"),
    }
    if delivery_type == "lingering":
        return [*chain, splash_step, lingering_step]
    return chain


def potion_result_name(potion_id: str, delivery_type: str) -> str:
    """Return a player-facing potion item name for a registry id and delivery."""
    if potion_id == "water":
        base = "Water Bottle"
    elif potion_id == "empty":
        base = "Empty Bottle"
    elif potion_id.startswith("long_"):
        base = f"Long Potion of {readable_from_id(potion_id[len('long_'):])}"
    elif potion_id.startswith("strong_"):
        base = f"Strong Potion of {readable_from_id(potion_id[len('strong_'):])}"
    else:
        base = f"Potion of {readable_from_id(potion_id)}"
    if delivery_type == "drinkable":
        return base
    if delivery_type == "splash":
        if base == "Water Bottle":
            return "Splash Water Bottle"
        return f"Splash {base}"
    if delivery_type == "lingering":
        if base == "Water Bottle":
            return "Lingering Water Bottle"
        return f"Lingering {base}"
    return base


def brewing_answer_markdown(title: str, *, base: str, ingredient: str, result: str, version: str, steps: Iterable[str] | None = None) -> str:
    lines = [
        f"## {title} — Java {version}",
        f"- Base: {base}.",
        f"- Ingredient: {ingredient}.",
        f"- Result: {result}.",
        "- Use a brewing stand with Blaze Powder fuel and water bottles/potions in the bottle slots.",
    ]
    step_list = list(steps or [])
    if step_list:
        lines.append("\n### Steps")
        lines.extend(f"{idx}. {step}" for idx, step in enumerate(step_list, start=1))
    lines.append("\nThis brewing capability is generated from CraftMaster local brewing rules plus the official Java potion registry when available.")
    return "\n".join(lines).strip()


def generate_brewing_recipe_capability_records(official_records: Iterable[Record], *, version: str) -> list[Record]:
    records: list[Record] = []
    potion_ids = potion_ids_from_official_records(official_records)
    seen_ids: set[str] = set()

    def add(recipe_id: str, *, title: str, base: str, ingredient: str, result: str, source_path: str, tags: Iterable[str], delivery_type: str = "drinkable", potion_id: str | None = None, steps: Iterable[str] | None = None) -> None:
        if recipe_id in seen_ids:
            return
        seen_ids.add(recipe_id)
        step_list = list(steps or [])
        aliases = dedupe_keep_order([
            title,
            title.lower(),
            recipe_id,
            recipe_id.replace("_", " "),
            result,
            result.lower(),
            result.replace("Potion of", "").strip(),
            result.replace("Potion of", "").strip().lower(),
            ingredient,
            base,
            *(step_list or []),
        ])
        answer = brewing_answer_markdown(title, base=base, ingredient=ingredient, result=result, version=version, steps=step_list)
        data = {
            "function": "minecraft.brewing.brew",
            "brewing_recipe_id": recipe_id,
            "potion_id": potion_id or recipe_id,
            "delivery_type": delivery_type,
            "base": base,
            "ingredient": ingredient,
            "result": result,
            "steps": step_list,
            "aliases": aliases,
        }
        retrieval = {
            "kind": "direct_answer",
            "function": "minecraft.brewing.brew",
            "capability": "minecraft.brewing.brew",
            "brewing_recipe_id": recipe_id,
            "potion_id": potion_id or recipe_id,
            "delivery_type": delivery_type,
            "intent_terms": ["brew", "brewing", "potion", "potions", "make", "recipe", "ingredient", "ingredients", "splash", "lingering", "drinkable", "redstone", "glowstone"],
            "entity_terms": dedupe_keep_order([recipe_id, delivery_type, *(lower_words(title)), *(lower_words(result)), *(lower_words(ingredient)), *(lower_words(base))]),
            "aliases": aliases,
            "direct_answer": answer,
        }
        records.append(capability_record(
            version=version,
            capability_id=recipe_id,
            function_name="minecraft.brewing.brew",
            domain="capability_brewing_recipe",
            title=title,
            text=answer,
            tags=["brewing", "brew", "potion", delivery_type, *tags],
            data=data,
            retrieval=retrieval,
            source_path=source_path,
        ))

    for potion_id in sorted(potion_ids):
        components = brewing_components_for_potion_id(potion_id)
        if components is None:
            continue
        for delivery_type in ("drinkable", "splash", "lingering"):
            chain = brewing_delivery_components(potion_id, delivery_type)
            if not chain:
                continue
            final_step = chain[-1]
            result = potion_result_name(potion_id, delivery_type)
            title = result
            recipe_id = potion_id if delivery_type == "drinkable" else f"{delivery_type}_{potion_id}"
            step_lines = [f"Brew {step['ingredient']} into {step['base']} to make {step['result']}." for step in chain]
            add(
                recipe_id,
                title=title,
                base=final_step["base"],
                ingredient=final_step["ingredient"],
                result=result,
                source_path=f"java_official_{safe_name(version)}.jsonl#potion:{potion_id}#{delivery_type}",
                tags=[potion_id, delivery_type],
                delivery_type=delivery_type,
                potion_id=potion_id,
                steps=step_lines,
            )

    for recipe_id, components in BREWING_GENERIC_TRANSFORMS.items():
        add(
            recipe_id,
            title=components["title"],
            base=components["base"],
            ingredient=components["ingredient"],
            result=components["result"],
            source_path=f"craftmaster_brewing_rules#{recipe_id}",
            tags=["modifier", recipe_id],
            steps=[f"Brew {components['ingredient']} into {components['base']} to make {components['result']}."]
        )
    return sorted(records, key=lambda r: r.id)


def _load_workbook_sync_helpers():
    """Import workbook sync helpers without making the core builder depend on Excel."""
    try:
        from minecraft_rag_workbook import export_editable_sheets_to_jsonl, update_workbook_from_rag_dir
    except Exception as exc:
        fail(f"CraftMaster RAG workbook sync failed to load: {exc}")
    return update_workbook_from_rag_dir, export_editable_sheets_to_jsonl


def sync_rag_workbook(rag_dir: Path, *, version: str, ingest_first: bool = True, update_after: bool = True) -> dict[str, Any]:
    """Non-destructively sync Minecraft_RAG spreadsheets with local JSONL data.

    New authoring uses a folder of focused spreadsheets, one workbook per JSONL
    source.  Existing spreadsheet cells are treated as hand-authored source and
    are not overwritten.  Missing columns and records are appended.  If the old
    single Minecraft_RAG.xlsx exists, it is ingested as a migration source
    before the folder-based spreadsheets are written.
    """
    update_workbook_from_rag_dir, export_editable_sheets_to_jsonl = _load_workbook_sync_helpers()
    # New authoring layout: a folder of focused spreadsheets, one per JSONL source.
    # The legacy Minecraft_RAG.xlsx path is still passed so the helper can
    # ingest existing edits once before writing the folder-based replacement.
    legacy_workbook_path = rag_dir / RAG_WORKBOOK_XLSX
    spreadsheet_folder = rag_dir / RAG_WORKBOOK_FOLDER
    summary: dict[str, Any] = {"spreadsheet_folder": str(spreadsheet_folder), "legacy_workbook": str(legacy_workbook_path), "ingested": {}, "updated": {}}
    if ingest_first and (spreadsheet_folder.exists() or legacy_workbook_path.exists()):
        summary["ingested"] = export_editable_sheets_to_jsonl(rag_dir, legacy_workbook_path)
        log(f"ingested editable RAG spreadsheets into JSONL: {summary['ingested']}")
    if update_after:
        summary["updated"] = update_workbook_from_rag_dir(rag_dir, legacy_workbook_path, version=version)
        log(f"updated RAG spreadsheet folder without stomping hand edits: {spreadsheet_folder}")
    return summary


def _json_loads_or_none(value: Any) -> Any | None:
    if isinstance(value, (dict, list)):
        return value
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        return None


def _record_from_jsonl_row(source_file: str, row: dict[str, Any]) -> dict[str, Any] | None:
    record_id = str(row.get("id") or row.get("record_id") or "").strip()
    title = str(row.get("title") or "").strip()
    text = str(row.get("answer_markdown") or row.get("grounded_answer") or row.get("text") or "").strip()
    if not record_id or not (title or text):
        return None
    retrieval = row.get("retrieval") if isinstance(row.get("retrieval"), dict) else {}
    data = row.get("data") if isinstance(row.get("data"), dict) else {}
    function_name = str(row.get("function") or retrieval.get("function") or data.get("function") or "").strip()
    aliases = row.get("aliases") or data.get("aliases") or retrieval.get("aliases") or []
    tags = row.get("tags") or []
    if isinstance(aliases, str):
        aliases = [x.strip() for x in re.split(r"\s*\|\s*|\s*,\s*", aliases) if x.strip()]
    if isinstance(tags, str):
        tags = [x.strip() for x in re.split(r"\s*\|\s*|\s*,\s*", tags) if x.strip()]
    intent_class = str(row.get("intent_class") or data.get("intent_class") or retrieval.get("intent_class") or "").strip()
    subject = str(row.get("subject") or data.get("subject") or retrieval.get("subject") or "").strip()
    subject_type = str(row.get("subject_type") or data.get("subject_type") or retrieval.get("subject_type") or "").strip()
    category = str(row.get("category") or data.get("source_category") or "").strip()
    source_path = str(row.get("source_path") or data.get("source_path") or f"{source_file}#{record_id}").strip()
    return {
        "id": record_id,
        "source_file": source_file,
        "source_path": source_path,
        "title": title,
        "function": function_name,
        "intent_class": intent_class,
        "subject": subject,
        "subject_type": subject_type,
        "category": category,
        "aliases": aliases if isinstance(aliases, list) else [],
        "tags": tags if isinstance(tags, list) else [],
        "text": text,
        "data": data,
        "retrieval": retrieval,
    }


def _load_runtime_rag_records(rag_dir: Path) -> list[dict[str, Any]]:
    sources = [
        CAPABILITY_SCENARIOS_JSONL,
        CAPABILITY_CHECKLISTS_JSONL,
        CAPABILITY_CRAFT_RECIPES_JSONL,
        CAPABILITY_BREWING_RECIPES_JSONL,
        CAPABILITY_GLOSSARY_JSONL,
        "curated_playbooks.jsonl",
        "curated_tables.jsonl",
        "correction_rules.jsonl",
    ]
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source_file in sources:
        for row in read_jsonl_dicts(rag_dir / source_file):
            rec = _record_from_jsonl_row(source_file, row)
            if not rec:
                continue
            if rec["id"] in seen:
                continue
            seen.add(rec["id"])
            records.append(rec)
    return records


def _norm_key(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9:._/-]+", "_", text).strip("_")
    return text


def _hashed_embedding(text: str, *, dim: int = RAG_VECTOR_DIMENSION) -> list[float]:
    """Return a deterministic local embedding vector for bundled RAG records.

    This intentionally avoids network/model downloads during setup.  It is a
    normalized hashed lexical vector: not as smart as a transformer embedding,
    but it is stable, cheap, fully local, and gives the runtime a complete
    vector artifact to load from the card.  A future transformer build can
    replace vectors.f32/vector_index.json without changing the manifest shape.
    """
    vec = [0.0] * dim
    raw_tokens = re.findall(r"[a-z0-9_./:-]+", str(text or "").lower())
    expanded: list[str] = []
    for token in raw_tokens:
        if len(token) < 2:
            continue
        expanded.append(token)
        if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
            expanded.append(token[:-1])
        if len(token) > 5:
            # Character trigrams help typo/compound matching without domain
            # hard-coding.  Prefix the feature so word and ngram spaces do not
            # collide too often.
            expanded.extend(f"tri:{token[i:i+3]}" for i in range(0, len(token) - 2))
    if not expanded:
        return vec
    for token in expanded:
        digest = hashlib.blake2b(token.encode("utf-8", errors="ignore"), digest_size=8).digest()
        raw = int.from_bytes(digest, "little", signed=False)
        idx = raw % dim
        sign = -1.0 if ((raw >> 63) & 1) else 1.0
        # Down-weight trigrams so exact words remain dominant.
        weight = 0.35 if token.startswith("tri:") else 1.0
        vec[idx] += sign * weight
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0:
        return vec
    return [float(v / norm) for v in vec]


def write_runtime_index_bundle(rag_dir: Path, *, version: str) -> dict[str, Any]:
    """Emit deterministic import/search artifacts for runtime indexing.

    Python remains the build-time owner for spreadsheet parsing and RAG data
    normalization.  C++ can import leveldb_import.jsonl using simple put/list
    operations, while vector_text.jsonl is the stable input to whichever local
    embedding/vector implementation is enabled for the target platform.
    """
    records = _load_runtime_rag_records(rag_dir)
    records_path = rag_dir / RAG_RUNTIME_RECORDS_JSONL
    import_path = rag_dir / RAG_LEVELDB_IMPORT_JSONL
    vector_text_path = rag_dir / RAG_VECTOR_TEXT_JSONL
    vector_manifest_path = rag_dir / RAG_VECTOR_MANIFEST_JSON
    vectors_path = rag_dir / RAG_VECTOR_F32
    vector_index_path = rag_dir / RAG_VECTOR_INDEX_JSON

    key_values: dict[str, list[str]] = {}
    vector_index: list[dict[str, Any]] = []

    def add_key(key: str, record_id: str) -> None:
        norm = _norm_key(key)
        if not norm or not record_id:
            return
        bucket = key_values.setdefault(norm, [])
        if record_id not in bucket:
            bucket.append(record_id)

    with records_path.open("w", encoding="utf-8") as out_records, vector_text_path.open("w", encoding="utf-8") as out_vectors, vectors_path.open("wb") as out_vector_bin:
        for vector_row, rec in enumerate(records):
            rid = rec["id"]
            out_records.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            function_name = rec.get("function") or ""
            intent_class = rec.get("intent_class") or ""
            subject = rec.get("subject") or ""
            subject_type = rec.get("subject_type") or ""
            category = rec.get("category") or ""
            add_key(f"record:{rid}", rid)
            if function_name:
                add_key(f"function:{function_name}", rid)
            if category:
                add_key(f"category:{category}", rid)
            if subject:
                add_key(f"subject:{subject}", rid)
            if subject_type and subject:
                add_key(f"subject_type:{subject_type}:{subject}", rid)
            if intent_class:
                add_key(f"intent:{intent_class}", rid)
            if intent_class and subject:
                add_key(f"intent:{intent_class}:{subject}", rid)
            if function_name and intent_class and subject:
                add_key(f"route:{function_name}:{intent_class}:{subject}", rid)
            for alias in rec.get("aliases") or []:
                add_key(f"alias:{alias}", rid)
            for tag in rec.get("tags") or []:
                add_key(f"tag:{tag}", rid)
            embedding_text = "\n".join(dedupe_keep_order([
                str(rec.get("title") or ""),
                str(function_name),
                str(intent_class),
                str(subject),
                str(subject_type),
                str(category),
                " ".join(str(a) for a in rec.get("aliases") or []),
                " ".join(str(t) for t in rec.get("tags") or []),
                str(rec.get("text") or ""),
            ]))[:6000]
            out_vectors.write(json.dumps({
                "record_id": rid,
                "function": function_name,
                "intent_class": intent_class,
                "subject": subject,
                "embedding_text": embedding_text,
            }, ensure_ascii=False, sort_keys=True) + "\n")
            vector = _hashed_embedding(embedding_text)
            out_vector_bin.write(struct.pack("<" + "f" * RAG_VECTOR_DIMENSION, *vector))
            vector_index.append({
                "row": vector_row,
                "record_id": rid,
                "source_file": rec.get("source_file") or "",
                "title": rec.get("title") or "",
                "function": function_name,
                "intent_class": intent_class,
                "subject": subject,
            })

    write_json(vector_index_path, {
        "version": version,
        "dimension": RAG_VECTOR_DIMENSION,
        "dtype": "float32_le",
        "metric": "cosine",
        "vectors": RAG_VECTOR_F32,
        "records_jsonl": RAG_RUNTIME_RECORDS_JSONL,
        "source_text_jsonl": RAG_VECTOR_TEXT_JSONL,
        "records": vector_index,
    })

    with import_path.open("w", encoding="utf-8") as out:
        for key, ids in sorted(key_values.items()):
            out.write(json.dumps({"op": "put", "key": key, "value": ids}, ensure_ascii=False, sort_keys=True) + "\n")

    manifest = {
        "artifact": "CraftMaster runtime RAG index bundle",
        "version": version,
        "records": len(records),
        "leveldb_import_rows": len(key_values),
        "records_jsonl": RAG_RUNTIME_RECORDS_JSONL,
        "leveldb_import_jsonl": RAG_LEVELDB_IMPORT_JSONL,
        "vector_text_jsonl": RAG_VECTOR_TEXT_JSONL,
        "vectors_f32": RAG_VECTOR_F32,
        "vector_index_json": RAG_VECTOR_INDEX_JSON,
        "embedding_status": "bundled_hashed_lexical_vectors",
        "embedding_model": {
            "id": "cinterforge.local.hashing-v1",
            "kind": "deterministic_hashed_lexical",
            "dimension": RAG_VECTOR_DIMENSION,
            "dtype": "float32_le",
            "metric": "cosine",
            "network_required": False,
        },
        "embedding_contract": {
            "input": RAG_VECTOR_TEXT_JSONL,
            "output": RAG_VECTOR_F32,
            "index": RAG_VECTOR_INDEX_JSON,
        },
        "built_at_unix": int(time.time()),
    }
    write_json(vector_manifest_path, manifest)
    log(f"wrote runtime RAG index bundle: records={len(records)} keys={len(key_values)} vectors={len(vector_index)} dim={RAG_VECTOR_DIMENSION}")
    return manifest

def write_capability_rag_files(rag_dir: Path, official_records: list[Record], *, version: str) -> dict[str, int]:
    outputs = {
        CAPABILITY_CHECKLISTS_JSONL: generate_checklist_capability_records(rag_dir, version=version),
        CAPABILITY_SCENARIOS_JSONL: generate_scenario_capability_records(rag_dir, version=version),
        CAPABILITY_GLOSSARY_JSONL: generate_glossary_capability_records(official_records, version=version),
        CAPABILITY_CRAFT_RECIPES_JSONL: generate_craft_recipe_capability_records(official_records, version=version),
        CAPABILITY_BREWING_RECIPES_JSONL: generate_brewing_recipe_capability_records(official_records, version=version),
        CAPABILITY_FIND_LOCATIONS_JSONL: generate_find_location_capability_records(official_records, version=version),
        CAPABILITY_TABLE_LOOKUPS_JSONL: generate_table_lookup_capability_records(official_records, version=version),
    }
    counts: dict[str, int] = {}
    for name, rows in outputs.items():
        path = rag_dir / name
        count = write_jsonl(path, rows)
        counts[name] = count
        log(f"wrote capability RAG records: {path} records={count}")
    return counts

MOJANG_VERSION_MANIFEST_V2 = "https://piston-meta.mojang.com/mc/game/version_manifest_v2.json"
LEGACY_VERSION_MANIFEST_V2 = "https://launchermeta.mojang.com/mc/game/version_manifest_v2.json"

GAME = "minecraft"
EDITION = "java"
SOURCE_MOJANG_MANIFEST = "mojang_version_manifest"
SOURCE_MOJANG_VERSION_JSON = "mojang_version_json"
SOURCE_MOJANG_SERVER_JAR = "mojang_server_jar"
SOURCE_JAVA_DATAGEN = "java_data_generator"
SOURCE_JAR_EXTRACT = "official_server_jar_data"

CONFIDENCE_OFFICIAL_METADATA = "official_metadata"
CONFIDENCE_GENERATED_OFFICIAL = "generated_from_official_server_jar"
CONFIDENCE_OFFICIAL_ARCHIVE = "official_server_jar"

# File families that are most useful for assistant lookup.  Unknown paths are
# still included, but these mappings produce cleaner domains and tags.
DOMAIN_PATTERNS: list[tuple[str, str]] = [
    ("/recipe/", "recipe"),
    ("/recipes/", "recipe"),
    ("/loot_table/", "loot_table"),
    ("/loot_tables/", "loot_table"),
    ("/advancement/", "advancement"),
    ("/advancements/", "advancement"),
    ("/tags/", "tag"),
    ("/worldgen/", "worldgen"),
    ("/dimension/", "dimension"),
    ("/dimension_type/", "dimension_type"),
    ("/datapacks/", "datapack"),
    ("/reports/", "generated_report"),
    ("reports/", "generated_report"),
    ("registries", "registry"),
    ("commands", "command"),
    ("blocks", "block"),
    ("items", "item"),
    ("biomes", "biome"),
    ("entities", "entity"),
    ("enchantments", "enchantment"),
    ("damage_type", "damage_type"),
    ("chat_type", "chat_type"),
]

TEXT_LIMIT = 1800
MAX_JSON_INLINE_CHARS = 20000


@dataclass(frozen=True)
class SourceInfo:
    id: str
    url: str | None
    local_path: str | None
    edition: str
    version: str
    confidence: str
    fetched_at_unix: int
    sha256: str | None = None
    notes: str | None = None


@dataclass(frozen=True)
class Record:
    id: str
    game: str
    edition: str
    version: str
    domain: str
    source: str
    source_path: str
    confidence: str
    title: str
    text: str
    tags: list[str]
    data: Any | None = None
    retrieval: dict[str, Any] | None = None
    answer_markdown: str | None = None
    sha256: str | None = None


def log(message: str) -> None:
    print(f"[MinecraftJavaRAG] {message}", flush=True)


def fail(message: str, code: int = 2) -> None:
    print(f"[MinecraftJavaRAG] ERROR: {message}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "unknown"


_JSON_PARSER = JSONParser()
_HTTP_DOWNLOADER = HTTPDownloader(user_agent="CinterForge Minecraft Java RAG Builder")


def load_json(path: Path) -> Any:
    return _JSON_PARSER.parse(path)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def download(url: str, dest: Path, *, force: bool = False, timeout: int = 60) -> Path:
    source_id = safe_name(dest.stem or dest.name)
    if dest.exists() and not force:
        log(f"cache hit: {dest}")
    else:
        log(f"download: {url}")
    try:
        result = _HTTP_DOWNLOADER.download(DownloadRequest(
            source_id=source_id,
            url=url,
            destination=dest,
            force=force,
            timeout_seconds=timeout,
        ))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if url == MOJANG_VERSION_MANIFEST_V2:
            log(f"primary manifest failed, will try legacy endpoint: {exc}")
            return download(LEGACY_VERSION_MANIFEST_V2, dest, force=force, timeout=timeout)
        fail(f"download failed for {url}: {exc}")
    if result.downloaded:
        log(f"downloaded {result.byte_count} bytes sha256={result.sha256[:12]} -> {dest}")
    return dest


def find_repo_root(start: Path) -> Path:
    cur = start.resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "CinterForgeServer").exists() and (candidate / "CinterForgePlugins").exists():
            return candidate
    return cur


def require_record(record: Record) -> Record | None:
    missing = []
    if record.game != GAME:
        missing.append("game")
    if record.edition != EDITION:
        missing.append("edition")
    if not record.version:
        missing.append("version")
    if not record.source:
        missing.append("source")
    if not record.source_path:
        missing.append("source_path")
    if not record.confidence:
        missing.append("confidence")
    if missing:
        log(f"skip invalid record {record.id}: missing {', '.join(missing)}")
        return None
    return record


def domain_from_path(path: str) -> str:
    low = path.replace("\\", "/").lower()
    for needle, domain in DOMAIN_PATTERNS:
        if needle in low:
            return domain
    if low.endswith(".json"):
        return "json_data"
    return "file"


def tags_from_path(path: str, domain: str) -> list[str]:
    normalized = path.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    tags = [domain, EDITION]
    for p in parts[-5:]:
        p = re.sub(r"\.json$", "", p)
        p = p.replace("_", "-")
        if p and p not in tags and len(p) <= 64:
            tags.append(p)
    return tags


def compact_json_text(value: Any, *, limit: int = TEXT_LIMIT) -> str:
    """Create searchable text from arbitrary JSON without hallucinating meaning."""
    fragments: list[str] = []

    def walk(v: Any, prefix: str = "") -> None:
        if len(" ".join(fragments)) >= limit:
            return
        if isinstance(v, dict):
            for k, sub in list(v.items())[:80]:
                key = str(k)
                if isinstance(sub, (str, int, float, bool)) or sub is None:
                    fragments.append(f"{prefix}{key}: {sub}")
                else:
                    fragments.append(f"{prefix}{key}")
                    walk(sub, prefix=f"{key}.")
        elif isinstance(v, list):
            for i, sub in enumerate(v[:80]):
                if isinstance(sub, (str, int, float, bool)) or sub is None:
                    fragments.append(str(sub))
                else:
                    walk(sub, prefix=prefix)
        else:
            fragments.append(str(v))

    walk(value)
    text = "; ".join(fragments)
    if len(text) > limit:
        return text[: limit - 1] + "…"
    return text


def title_from_path(path: str) -> str:
    base = Path(path.replace("\\", "/")).stem
    base = base.replace("_", " ").replace("-", " ").strip()
    return base.title() if base else path


def make_record_id(source: str, version: str, source_path: str) -> str:
    clean_path = source_path.replace("\\", "/").strip("/")
    readable = re.sub(r"[^A-Za-z0-9._/-]+", "_", clean_path)
    readable = readable.replace("/", ":")
    if len(readable) > 160:
        readable = readable[:120] + ":" + hashlib.sha1(clean_path.encode()).hexdigest()[:16]
    return f"minecraft:java:{safe_name(version)}:{source}:{readable}"


def minecraft_id_label(value: Any) -> str:
    """Render a namespaced Minecraft id as readable text without guessing."""
    text = str(value or "")
    if ":" in text:
        text = text.split(":", 1)[1]
    text = text.replace("_", " ").replace("-", " ").strip()
    return text.title() if text else "Unknown"


def recipe_item_text(value: Any) -> str:
    """Normalize common Minecraft recipe ingredient/result structures."""
    if isinstance(value, str):
        return minecraft_id_label(value)
    if isinstance(value, list):
        return " or ".join(recipe_item_text(v) for v in value if recipe_item_text(v))
    if isinstance(value, dict):
        item = value.get("item") or value.get("id") or value.get("items") or value.get("tag")
        label = minecraft_id_label(item)
        count = value.get("count")
        if count and str(count) not in {"1", "1.0"}:
            return f"{count} x {label}"
        return label
    return str(value or "")


def recipe_entity_terms(value: Any, *, title: str, source_path: str) -> list[str]:
    """Return plugin-owned entity/topic terms for a generated recipe record."""
    terms: set[str] = set()

    def add_text(text: Any) -> None:
        for token in re.findall(r"[A-Za-z0-9_]+", str(text or "").lower()):
            if token and not token.isdigit() and token not in {"minecraft", "recipe", "recipes", "json", "data", "x"}:
                terms.add(token)

    add_text(title)
    add_text(Path(str(source_path or "")).stem)
    if isinstance(value, dict):
        result = value.get("result")
        if isinstance(result, dict):
            add_text(result.get("item") or result.get("id") or result.get("tag"))
            add_text(recipe_item_text(result))
        elif result is not None:
            add_text(result)
            add_text(recipe_item_text(result))
    return sorted(terms)


def recipe_crafting_grid_rows(value: dict[str, Any]) -> list[list[str]]:
    """Return a readable shaped-crafting grid from plugin recipe data."""
    pattern = value.get("pattern")
    key = value.get("key") if isinstance(value.get("key"), dict) else {}
    if not isinstance(pattern, list) or not pattern:
        return []
    width = max(1, max(len(str(row)) for row in pattern))
    rows: list[list[str]] = []
    for raw_row in pattern:
        row_text = str(raw_row)
        cells: list[str] = []
        for symbol in row_text.ljust(width):
            if symbol == " ":
                cells.append("—")
            else:
                ingredient = recipe_item_text(key.get(symbol, symbol))
                cells.append(ingredient or symbol)
        rows.append(cells)
    return rows


def markdown_table_for_recipe_grid(rows: list[list[str]]) -> str:
    """Render a compact markdown table for a shaped recipe grid."""
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    headers = ["Row"] + [str(i) for i in range(1, width + 1)]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for idx, row in enumerate(rows, 1):
        padded = row + ["—"] * (width - len(row))
        lines.append("| " + " | ".join([str(idx)] + padded) + " |")
    return "\n".join(lines)


def official_recipe_summary(value: Any, *, title: str, version: str) -> str:
    """Return a concise deterministic summary for official Minecraft recipe JSON.

    The generic JSON flattener is useful for search, but recipe answers need the
    actual result, pattern, and key to be prominent so retrieval can beat nearby
    advancement/item-report records that merely mention the same item.
    """
    if not isinstance(value, dict):
        return ""
    if not (value.get("result") or value.get("ingredients") or value.get("key") or value.get("pattern")):
        return ""

    recipe_type = str(value.get("type") or "").replace("minecraft:", "")
    result = recipe_item_text(value.get("result")) if value.get("result") is not None else ""
    parts = [f"Minecraft Java {version}. recipe. {title}."]
    if recipe_type:
        parts.append(f"Recipe type: {recipe_type}.")
    if result:
        parts.append(f"Result: {result}.")

    pattern = value.get("pattern")
    if isinstance(pattern, list) and pattern:
        parts.append("Crafting pattern: " + " / ".join(str(row) for row in pattern) + ".")
    key = value.get("key")
    if isinstance(key, dict) and key:
        key_parts = [f"{symbol}={recipe_item_text(ingredient)}" for symbol, ingredient in key.items()]
        parts.append("Recipe key: " + "; ".join(key_parts) + ".")

    ingredients = value.get("ingredients")
    if isinstance(ingredients, list) and ingredients:
        parts.append("Ingredients: " + ", ".join(recipe_item_text(i) for i in ingredients) + ".")
    elif isinstance(ingredients, dict):
        parts.append("Ingredients: " + recipe_item_text(ingredients) + ".")
    return " ".join(parts)

def official_recipe_answer_markdown(value: Any, *, title: str, version: str) -> str:
    """Return plugin-owned markdown for an official recipe record.

    The generic Cinter retriever/renderer does not know Minecraft.  It only sees
    the `retrieval` profile and `answer_markdown` fields written by this plugin
    builder.  Keeping this markdown here prevents Minecraft-specific logic from
    leaking into the shared chat backend.
    """
    if not isinstance(value, dict):
        return ""
    if not (value.get("result") or value.get("ingredients") or value.get("key") or value.get("pattern")):
        return ""

    lines: list[str] = []
    heading = f"## {title}"
    if version:
        heading += f" — Java {version}"
    lines.append(heading)

    recipe_type = str(value.get("type") or "").replace("minecraft:", "")
    result_text = recipe_item_text(value.get("result")) if value.get("result") is not None else ""
    if recipe_type:
        lines.append(f"- Recipe type: `{recipe_type}`.")
    if result_text:
        lines.append(f"- Result: {result_text}.")

    pattern = value.get("pattern")
    key = value.get("key")
    if isinstance(pattern, list) and pattern:
        grid_rows = recipe_crafting_grid_rows(value)
        if grid_rows:
            lines.append("- Crafting grid:")
            lines.append(markdown_table_for_recipe_grid(grid_rows))
        else:
            lines.append("- Crafting pattern: " + " / ".join(str(row) for row in pattern) + ".")
        if isinstance(key, dict) and key:
            key_parts = [f"`{symbol}` = {recipe_item_text(ingredient)}" for symbol, ingredient in key.items()]
            lines.append("- Key: " + "; ".join(key_parts) + ".")
    else:
        ingredients = value.get("ingredients")
        if isinstance(ingredients, list) and ingredients:
            lines.append("- Ingredients: " + ", ".join(recipe_item_text(i) for i in ingredients) + ".")
        elif isinstance(ingredients, dict):
            lines.append("- Ingredients: " + recipe_item_text(ingredients) + ".")

    lines.append("\nThis is from the local official Java datagen records, not model memory.")
    return "\n".join(lines).strip()


def retrieval_profile_for_record(*, domain: str, source_path: str, value: Any, answer_markdown: str) -> dict[str, Any] | None:
    """Return plugin-owned retrieval hints for generated Minecraft records."""
    path_l = source_path.replace("\\", "/").lower()
    is_advancement_recipe = "/advancement/recipes/" in path_l or "/advancements/recipes/" in path_l
    is_concrete_recipe = domain == "recipe" and not is_advancement_recipe and "/data/minecraft/recipe/" in path_l
    recipe_terms = [
        "craft", "crafting", "crafted", "recipe", "recipes", "ingredient", "ingredients",
        "make", "makes", "making", "made",
    ]
    if is_concrete_recipe and isinstance(value, dict):
        return {
            "kind": "direct_answer",
            "intent_terms": recipe_terms,
            "boost": 96,
            "requires_payload_any": ["result", "ingredients", "key", "pattern"],
            "entity_terms": recipe_entity_terms(value, title=Path(source_path).stem if not source_path else minecraft_id_label(Path(source_path).stem), source_path=source_path),
            "direct_answer": answer_markdown,
        }
    if is_advancement_recipe:
        return {
            "kind": "related_unlock_record",
            "demote_when_terms": recipe_terms,
            "demote": 48,
        }
    if domain in {"generated_report", "loot_table", "advancement"}:
        return {
            "kind": "related_generated_record",
            "demote_when_terms": recipe_terms,
            "demote": 18,
        }
    return None


def record_from_json(
    *,
    version: str,
    source: str,
    source_path: str,
    confidence: str,
    value: Any,
    domain: str | None = None,
    title: str | None = None,
) -> Record:
    domain = domain or domain_from_path(source_path)
    title = title or title_from_path(source_path)
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True)
    focused = focused_large_json_data(value, source_path)
    if focused is not None:
        data: Any | None = focused
    elif len(payload) > MAX_JSON_INLINE_CHARS:
        data = {"_omitted_large_json_chars": len(payload), "summary": compact_json_text(value, limit=4000)}
    else:
        data = value
    recipe_text = ""
    answer_markdown = ""
    if domain == "recipe" and "/advancement/recipes/" not in source_path.replace("\\", "/").lower():
        recipe_text = official_recipe_summary(value, title=title, version=version)
        answer_markdown = official_recipe_answer_markdown(value, title=title, version=version)
    retrieval = retrieval_profile_for_record(
        domain=domain,
        source_path=source_path,
        value=value,
        answer_markdown=answer_markdown,
    )
    if recipe_text:
        text = f"{recipe_text} Source path: {source_path}. Raw fields: {compact_json_text(value)}"
    else:
        text = f"Minecraft Java {version}. {domain}. {title}. Source path: {source_path}. {compact_json_text(value)}"
    return Record(
        id=make_record_id(source, version, source_path),
        game=GAME,
        edition=EDITION,
        version=version,
        domain=domain,
        source=source,
        source_path=source_path,
        confidence=confidence,
        title=title,
        text=text[:TEXT_LIMIT],
        tags=tags_from_path(source_path, domain),
        data=data,
        retrieval=retrieval,
        answer_markdown=answer_markdown or None,
        sha256=sha256_text(payload),
    )


def write_jsonl(path: Path, records: Iterable[Record]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            valid = require_record(rec)
            if not valid:
                continue
            f.write(json.dumps(asdict(valid), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
            count += 1
    return count


def write_sqlite(path: Path, records: list[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute(
            """
            CREATE TABLE records (
                id TEXT PRIMARY KEY,
                game TEXT NOT NULL,
                edition TEXT NOT NULL,
                version TEXT NOT NULL,
                domain TEXT NOT NULL,
                source TEXT NOT NULL,
                source_path TEXT NOT NULL,
                confidence TEXT NOT NULL,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                data_json TEXT,
                sha256 TEXT
            )
            """
        )
        con.execute("CREATE INDEX idx_records_lookup ON records(edition, version, domain, source)")
        con.execute("CREATE INDEX idx_records_title ON records(title)")
        con.execute(
            "CREATE VIRTUAL TABLE records_fts USING fts5(id UNINDEXED, title, text, tags, content='')"
        )
        rows = []
        fts_rows = []
        for rec in records:
            valid = require_record(rec)
            if not valid:
                continue
            data_json = json.dumps(valid.data, ensure_ascii=False, sort_keys=True) if valid.data is not None else None
            tags_json = json.dumps(valid.tags, ensure_ascii=False, sort_keys=True)
            rows.append((
                valid.id,
                valid.game,
                valid.edition,
                valid.version,
                valid.domain,
                valid.source,
                valid.source_path,
                valid.confidence,
                valid.title,
                valid.text,
                tags_json,
                data_json,
                valid.sha256,
            ))
            fts_rows.append((valid.id, valid.title, valid.text, " ".join(valid.tags)))
        con.executemany(
            "INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        con.executemany("INSERT INTO records_fts(id,title,text,tags) VALUES (?,?,?,?)", fts_rows)
        con.commit()
    finally:
        con.close()


def resolve_version(manifest: dict[str, Any], requested: str) -> dict[str, Any]:
    if requested in {"latest", "latest-release", "release"}:
        requested = manifest.get("latest", {}).get("release", "")
    elif requested in {"latest-snapshot", "snapshot"}:
        requested = manifest.get("latest", {}).get("snapshot", "")
    if not requested:
        fail("could not resolve requested version")

    for entry in manifest.get("versions", []):
        if entry.get("id") == requested:
            return entry

    near = [v.get("id") for v in manifest.get("versions", []) if str(v.get("id", "")).startswith(requested.split("-")[0])]
    near_text = ", ".join([x for x in near[:25] if x])
    fail(f"version '{requested}' not found in Mojang manifest. Nearby/prefix matches: {near_text or 'none'}")


def collect_mojang_metadata_records(version: str, manifest: dict[str, Any], version_json: dict[str, Any]) -> list[Record]:
    return [
        record_from_json(
            version=version,
            source=SOURCE_MOJANG_MANIFEST,
            source_path="version_manifest_v2.json",
            confidence=CONFIDENCE_OFFICIAL_METADATA,
            domain="version_metadata",
            title="Mojang Java Version Manifest",
            value={
                "latest": manifest.get("latest"),
                "selected_version": version,
                "selected_entry": next((v for v in manifest.get("versions", []) if v.get("id") == version), None),
            },
        ),
        record_from_json(
            version=version,
            source=SOURCE_MOJANG_VERSION_JSON,
            source_path=f"versions/{version}/version.json",
            confidence=CONFIDENCE_OFFICIAL_METADATA,
            domain="version_metadata",
            title=f"Minecraft Java {version} Version JSON",
            value=version_json,
        ),
    ]


def run_datagen(
    java_cmd: str,
    server_jar: Path,
    out_dir: Path,
    *,
    runtime_root: Path,
    log_dir: Path,
    extra_args: list[str] | None = None,
) -> bool:
    if out_dir.exists() and any(out_dir.rglob("*.json")):
        log(f"datagen cache hit: {out_dir}")
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    # Keep native tool side effects in Builds, but send Java logging to the
    # captured console stream instead of Minecraft's default logs/latest.log.
    runtime_root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    logging_config = runtime_root / "CinterForge-datagen-log4j2.xml"
    logging_config.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<Configuration>
    <Appenders>
        <Console name="Console" target="SYSTEM_OUT">
            <PatternLayout pattern="[%d{HH:mm:ss} %level]: %msg%n"/>
        </Console>
    </Appenders>
    <Loggers>
        <Root level="info">
            <AppenderRef ref="Console"/>
        </Root>
    </Loggers>
</Configuration>
""",
        encoding="utf-8",
    )
    attempts = [
        [java_cmd, "-DbundlerMainClass=net.minecraft.data.Main", "-jar", str(server_jar), "--all", "--output", str(out_dir)],
        [java_cmd, "-DbundlerMainClass=net.minecraft.data.Main", "-jar", str(server_jar), "--reports", "--output", str(out_dir)],
        [java_cmd, "-cp", str(server_jar), "net.minecraft.data.Main", "--all", "--output", str(out_dir)],
    ]
    if extra_args:
        attempts.insert(0, [java_cmd, "-DbundlerMainClass=net.minecraft.data.Main", "-jar", str(server_jar), *extra_args])

    for idx, cmd in enumerate(attempts, start=1):
        cmd.insert(1, f"-Dlog4j.configurationFile={logging_config.resolve().as_uri()}")
        log(f"datagen attempt {idx}: {' '.join(cmd)}")
        log_path = log_dir / f"datagen_attempt_{idx}.log"
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.run(
                cmd,
                cwd=runtime_root,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
        if proc.returncode == 0 and any(out_dir.rglob("*.json")):
            log(f"datagen succeeded: {out_dir}")
            return True
        log(f"datagen attempt {idx} failed rc={proc.returncode}; see {log_path}")
    return False


def collect_json_tree_records(
    *,
    root: Path,
    version: str,
    source: str,
    confidence: str,
    source_prefix: str,
) -> list[Record]:
    records: list[Record] = []
    if not root.exists():
        return records
    for path in sorted(root.rglob("*.json")):
        rel = path.relative_to(root).as_posix()
        source_path = f"{source_prefix}/{rel}"
        try:
            value = load_json(path)
        except Exception as exc:
            log(f"skip unreadable JSON {path}: {exc}")
            continue
        records.append(
            record_from_json(
                version=version,
                source=source,
                source_path=source_path,
                confidence=confidence,
                value=value,
            )
        )
    return records


def extract_nested_jars(server_jar: Path, extract_root: Path) -> list[Path]:
    extract_root.mkdir(parents=True, exist_ok=True)
    jars: list[Path] = []
    with zipfile.ZipFile(server_jar) as z:
        for name in z.namelist():
            if not name.endswith(".jar"):
                continue
            dest = extract_root / safe_name(name)
            if not dest.exists():
                with z.open(name) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
            jars.append(dest)
    return jars


def collect_server_jar_data_records(version: str, server_jar: Path, extract_root: Path) -> list[Record]:
    records: list[Record] = []
    jar_paths = [server_jar]
    with contextlib.suppress(Exception):
        jar_paths.extend(extract_nested_jars(server_jar, extract_root))

    seen_payloads: set[str] = set()
    for jar_path in jar_paths:
        try:
            z = zipfile.ZipFile(jar_path)
        except zipfile.BadZipFile:
            continue
        with z:
            for name in sorted(z.namelist()):
                normalized = name.replace("\\", "/")
                if not normalized.endswith(".json"):
                    continue
                if not (normalized.startswith("data/") or "/data/" in normalized or normalized.startswith("reports/")):
                    continue
                try:
                    raw = z.read(name)
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest in seen_payloads:
                        continue
                    seen_payloads.add(digest)
                    value = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    log(f"skip jar JSON {jar_path.name}:{name}: {exc}")
                    continue
                records.append(
                    record_from_json(
                        version=version,
                        source=SOURCE_JAR_EXTRACT,
                        source_path=f"{jar_path.name}!/{normalized}",
                        confidence=CONFIDENCE_OFFICIAL_ARCHIVE,
                        value=value,
                    )
                )
    return records


def count_jsonl_records(path: Path) -> int:
    count = 0
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
    except Exception as exc:
        log(f"manifest count failed for {path}: {exc}")
    return count


def _normalized_manifest_file_entry(path_name: str, record_count: int, existing: Any | None = None) -> dict[str, Any]:
    entry = dict(existing) if isinstance(existing, dict) else {}
    entry["path"] = path_name
    entry["records"] = record_count
    if path_name.startswith("java_official_"):
        entry.setdefault("source", "minecraft_java_rag_builder")
        entry.setdefault("edition", EDITION)
    elif path_name in {
        CAPABILITY_CHECKLISTS_JSONL,
        CAPABILITY_GLOSSARY_JSONL,
        CAPABILITY_SCENARIOS_JSONL,
        CAPABILITY_CRAFT_RECIPES_JSONL,
        CAPABILITY_BREWING_RECIPES_JSONL,
        CAPABILITY_FIND_LOCATIONS_JSONL,
        CAPABILITY_TABLE_LOOKUPS_JSONL,
    }:
        entry.setdefault("source", CAPABILITY_SOURCE)
    elif path_name == "correction_rules.jsonl":
        entry.setdefault("source", "local_correction_rules")
    else:
        entry.setdefault("source", "curated_local_pack")
    return entry


def update_rag_manifest(rag_dir: Path, generated_jsonl_name: str, generated_count: int, *, version: str) -> None:
    manifest_path = rag_dir / "manifest.json"
    manifest: dict[str, Any]
    if manifest_path.exists():
        manifest = load_json(manifest_path)
        if not isinstance(manifest, dict):
            manifest = {}
    else:
        manifest = {"pack_id": "MOJANG.strategy.v1", "record_count": 0, "files": []}

    # Never replace the plugin's curated manifest file list with only the Java
    # generated file.  The source RAG folder is the build authority, so every
    # local JSONL file present beside manifest.json must remain advertised and
    # counted.  This preserves curated_playbooks, curated_tables,
    # strategy_chunks, correction_rules, and any future plugin-owned RAG files.
    existing_entries: dict[str, Any] = {}
    files = manifest.get("files")
    if isinstance(files, list):
        for item in files:
            if isinstance(item, dict):
                key = str(item.get("path") or "").replace("\\", "/").lstrip("/")
            else:
                key = str(item or "").replace("\\", "/").lstrip("/")
            if key:
                existing_entries[key] = item

    total = 0
    merged_files: list[dict[str, Any]] = []
    for jsonl in sorted(rag_dir.glob("*.jsonl"), key=lambda p: p.name.lower()):
        record_count = generated_count if jsonl.name == generated_jsonl_name else count_jsonl_records(jsonl)
        total += record_count
        entry = _normalized_manifest_file_entry(jsonl.name, record_count, existing_entries.get(jsonl.name))
        if jsonl.name == generated_jsonl_name:
            entry["source"] = "minecraft_java_rag_builder"
            entry["edition"] = EDITION
            entry["version"] = version
        merged_files.append(entry)
        log(f"RAG manifest include: {jsonl.name} records={record_count} source={entry.get('source')}")

    # Vector artifacts are part of the runtime pack, but they are not JSONL
    # knowledge records and must not inflate record_count.
    for asset_name in (RAG_VECTOR_MANIFEST_JSON, RAG_VECTOR_INDEX_JSON, RAG_VECTOR_F32):
        asset_path = rag_dir / asset_name
        if not asset_path.is_file():
            continue
        entry = dict(existing_entries.get(asset_name) if isinstance(existing_entries.get(asset_name), dict) else {})
        entry.update({
            "path": asset_name,
            "records": 0,
            "bytes": asset_path.stat().st_size,
            "source": "craftmaster_runtime_vector_builder",
            "runtime_artifact": True,
        })
        if asset_name == RAG_VECTOR_F32:
            entry["mime"] = "application/octet-stream"
        else:
            entry["mime"] = "application/json"
        merged_files.append(entry)
        log(f"RAG manifest include: {asset_name} runtime_artifact=true bytes={entry['bytes']}")

    manifest.setdefault("id", "MOJANG.strategy.v1")
    manifest.setdefault("rag_pack_id", manifest.get("id") or "MOJANG.strategy.v1")
    manifest.setdefault("game", GAME)
    manifest.setdefault("publisher", "MOJANG")
    manifest.setdefault("data", "CRFT")
    manifest["files"] = merged_files
    manifest["record_count"] = total
    manifest["minecraft_java_version"] = version
    manifest["updated_by"] = "build_minecraft_rag.py"
    write_json(manifest_path, manifest)
    log(f"RAG manifest ready: {manifest_path} files={len(merged_files)} record_count={total}")


def _java_major_from_output(text: str) -> int | None:
    match = re.search(r'version\s+"([0-9]+)', text)
    if not match:
        match = re.search(r'openjdk\s+([0-9]+)', text, flags=re.IGNORECASE)
    if not match:
        return None
    try:
        return int(match.group(1))
    except Exception:
        return None


def detect_java_major(java_cmd: str) -> int | None:
    try:
        proc = subprocess.run([java_cmd, "-version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=20)
    except Exception as exc:
        log(f"Java version check failed for {java_cmd}: {exc}")
        return None
    major = _java_major_from_output(proc.stdout or "")
    if major is not None:
        log(f"Java runtime major={major} cmd={java_cmd}")
    else:
        log(f"Java runtime version parse failed cmd={java_cmd} output={(proc.stdout or '').strip()}")
    return major


def require_java_for_datagen(java_cmd: str, requested_version: str, minimum_major: int) -> None:
    major = detect_java_major(java_cmd)
    if major is None:
        fail(f"Minecraft Java {requested_version} datagen requires Java {minimum_major}+; could not inspect Java runtime: {java_cmd}")
    if major < minimum_major:
        fail(
            f"Minecraft Java {requested_version} datagen requires Java {minimum_major}+; "
            f"active Java is {major}. Set JAVA_HOME to a Java {minimum_major}+ JDK before running setup/build."
        )


def verify_rag_source_folder(rag_dir: Path, *, version: str) -> dict[str, Any]:
    manifest_path = rag_dir / "manifest.json"
    if not manifest_path.is_file():
        fail(f"RAG manifest missing: {manifest_path}")
    manifest = load_json(manifest_path)
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, list) or len(files) == 0:
        fail(f"RAG manifest has no files list: {manifest_path}")

    listed: list[str] = []
    total = 0
    for item in files:
        path_name = str(item.get("path") if isinstance(item, dict) else item).replace("\\", "/").lstrip("/")
        if not path_name:
            continue
        listed.append(path_name)
        source_file = rag_dir / path_name
        if not source_file.is_file():
            fail(f"RAG manifest lists missing source file: {source_file}")
        count = count_jsonl_records(source_file) if source_file.suffix.lower() == ".jsonl" else 0
        total += count
        log(f"RAG source verified: {path_name} records={count} bytes={source_file.stat().st_size}")

    required = [
        "curated_playbooks.jsonl",
        "curated_tables.jsonl",
        "strategy_chunks.jsonl",
        "correction_rules.jsonl",
        f"java_official_{safe_name(version)}.jsonl",
        CAPABILITY_CHECKLISTS_JSONL,
        CAPABILITY_GLOSSARY_JSONL,
        CAPABILITY_SCENARIOS_JSONL,
        CAPABILITY_CRAFT_RECIPES_JSONL,
        CAPABILITY_BREWING_RECIPES_JSONL,
        RAG_VECTOR_MANIFEST_JSON,
        RAG_VECTOR_INDEX_JSON,
        RAG_VECTOR_F32,
    ]
    missing = [name for name in required if name not in listed]
    if missing:
        fail(f"RAG manifest missing required file(s): {', '.join(missing)}")

    manifest_count = int(manifest.get("record_count") or 0)
    if manifest_count != total:
        fail(f"RAG manifest record_count mismatch: manifest={manifest_count} actual={total} path={manifest_path}")
    log(f"RAG source manifest verified: files={len(listed)} record_count={total}")
    return {"files": listed, "record_count": total, "manifest": manifest}


def verify_template_card_payload(card_path: Path, rag_dir: Path, *, version: str, repo_root: Path) -> None:
    if not card_path.is_file():
        fail(f"template card missing after build asset generation: {card_path}")

    # Import lazily so the normal JSON/database build remains usable from a
    # minimal Python environment.  Build/setup already have the CinterForge venv.
    if str(repo_root / "CinterForgeServer") not in sys.path:
        sys.path.insert(0, str(repo_root / "CinterForgeServer"))
    from cf.io.CinterUCI import get_embedded_asset_from_card  # type: ignore

    source_summary = verify_rag_source_folder(rag_dir, version=version)
    manifest_asset = get_embedded_asset_from_card(str(card_path), "RAG/manifest.json")
    if not manifest_asset:
        fail(f"embedded RAG/manifest.json missing from template card: {card_path}")
    embedded_manifest = json.loads(manifest_asset[0].decode("utf-8"))
    embedded_files = embedded_manifest.get("files") if isinstance(embedded_manifest, dict) else None
    if not isinstance(embedded_files, list):
        fail(f"embedded RAG manifest has no files list: {card_path}")

    expected_files = source_summary["files"]
    embedded_listed: list[str] = []
    for item in embedded_files:
        path_name = str(item.get("path") if isinstance(item, dict) else item).replace("\\", "/").lstrip("/")
        if path_name:
            embedded_listed.append(path_name)

    missing_from_embedded_manifest = [name for name in expected_files if name not in embedded_listed]
    if missing_from_embedded_manifest:
        fail(f"embedded RAG manifest missing file(s): {', '.join(missing_from_embedded_manifest)}")

    for path_name in expected_files:
        asset_path = f"RAG/{path_name}"
        asset = get_embedded_asset_from_card(str(card_path), asset_path)
        if not asset:
            fail(f"embedded RAG asset missing from template card: {asset_path} card={card_path}")
        log(f"embedded RAG asset verified: {asset_path} bytes={len(asset[0])} mime={asset[1]}")

    if int(embedded_manifest.get("record_count") or 0) != int(source_summary["record_count"]):
        fail(
            f"embedded RAG record_count mismatch: embedded={embedded_manifest.get('record_count')} "
            f"source={source_summary['record_count']} card={card_path}"
        )
    log(f"embedded RAG verified: card={card_path} files={len(expected_files)} record_count={source_summary['record_count']}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Build Java Edition Minecraft version-pinned RAG records.")
    parser.add_argument("--version", default="26.2", help="Exact Minecraft Java version id, or latest/latest-snapshot.")
    parser.add_argument("--repo-root", type=Path, default=None, help="CinterForge repo root. Auto-detected by default.")
    parser.add_argument("--cache-root", type=Path, default=None, help="Download/build cache root.")
    parser.add_argument("--out-root", type=Path, default=None, help="Output database folder.")
    parser.add_argument("--java", default=os.environ.get("JAVA_HOME", ""), help="Java executable path or JAVA_HOME. Defaults to PATH java.")
    parser.add_argument("--force-download", action="store_true", help="Re-download Mojang metadata/server jar.")
    parser.add_argument("--skip-datagen", action="store_true", help="Do not run Java data generator; extract JSON from server jar only.")
    parser.add_argument("--min-java-major", type=int, default=25, help="Minimum Java major version required when datagen is enabled.")
    parser.add_argument("--write-rag", action="store_true", help="Write the complete generated CraftMaster corpus into Builds/RAG/craftmaster and update its manifest.")
    parser.add_argument("--sync-rag-workbook", action="store_true", default=True, help="Create/update the Minecraft_RAG spreadsheet folder non-destructively and ingest editable sheets before capability generation. Enabled by default whenever --write-rag is used; the flag is kept for older scripts and explicit calls. Legacy Minecraft_RAG.xlsx is imported if present.")
    parser.add_argument("--no-rag-runtime-index", action="store_true", help="Skip generated LevelDB import/vector text artifacts.")
    parser.add_argument("--rag-dir", type=Path, default=None, help="CraftMaster RAG staging directory. Defaults to Builds/RAG/craftmaster.")
    parser.add_argument("--verify-card", type=Path, default=None, help="Verify a built template card contains the RAG manifest and all listed RAG assets.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify source/embedded RAG assets; do not download/build Minecraft data.")
    args = parser.parse_args(argv)

    script_path = Path(__file__).resolve()
    repo_root = args.repo_root.resolve() if args.repo_root else find_repo_root(script_path)
    cache_root = args.cache_root.resolve() if args.cache_root else builds_root(repo_root) / "MinecraftDataCache"

    java_cmd = "java"
    if args.java:
        java_candidate = Path(args.java)
        if java_candidate.is_dir():
            java_cmd = str(java_candidate / "bin" / "java")
        else:
            java_cmd = str(java_candidate)

    rag_dir = args.rag_dir.resolve() if args.rag_dir else builds_root(repo_root) / "Templates" / "RAG" / "craftmaster"

    log(f"repo_root={repo_root}")
    log(f"cache_root={cache_root}")
    log(f"requested_version={args.version}")
    log(f"java={java_cmd}")

    if args.verify_only:
        verify_rag_source_folder(rag_dir, version=args.version)
        if args.verify_card:
            verify_template_card_payload(args.verify_card.resolve(), rag_dir, version=args.version, repo_root=repo_root)
        log("VERIFY DONE")
        return 0

    if not args.skip_datagen:
        require_java_for_datagen(java_cmd, args.version, args.min_java_major)

    manifest_path = download(MOJANG_VERSION_MANIFEST_V2, cache_root / "mojang" / "version_manifest_v2.json", force=args.force_download)
    manifest = load_json(manifest_path)
    selected = resolve_version(manifest, args.version)
    version = selected["id"]
    log(f"resolved_version={version}")

    version_dir = cache_root / "java" / safe_name(version)
    out_root = args.out_root.resolve() if args.out_root else builds_root(repo_root) / "MinecraftData" / f"java-{safe_name(version)}"
    out_root.mkdir(parents=True, exist_ok=True)

    version_json_url = selected.get("url")
    if not version_json_url:
        fail(f"manifest entry for {version} does not include version JSON URL")
    version_json_path = download(version_json_url, version_dir / "version.json", force=args.force_download)
    version_json = load_json(version_json_path)

    downloads = version_json.get("downloads", {})
    server_info = downloads.get("server") or {}
    server_url = server_info.get("url")
    if not server_url:
        fail(f"version {version} has no server jar URL in Mojang version JSON")
    server_jar = download(server_url, version_dir / f"minecraft_server_{safe_name(version)}.jar", force=args.force_download, timeout=180)
    server_sha = sha256_file(server_jar)
    log(f"server_jar={server_jar}")
    log(f"server_sha256={server_sha}")

    sources = [
        SourceInfo(
            id=SOURCE_MOJANG_MANIFEST,
            url=MOJANG_VERSION_MANIFEST_V2,
            local_path=str(manifest_path),
            edition=EDITION,
            version=version,
            confidence=CONFIDENCE_OFFICIAL_METADATA,
            fetched_at_unix=int(time.time()),
            sha256=sha256_file(manifest_path),
        ),
        SourceInfo(
            id=SOURCE_MOJANG_VERSION_JSON,
            url=version_json_url,
            local_path=str(version_json_path),
            edition=EDITION,
            version=version,
            confidence=CONFIDENCE_OFFICIAL_METADATA,
            fetched_at_unix=int(time.time()),
            sha256=sha256_file(version_json_path),
        ),
        SourceInfo(
            id=SOURCE_MOJANG_SERVER_JAR,
            url=server_url,
            local_path=str(server_jar),
            edition=EDITION,
            version=version,
            confidence=CONFIDENCE_OFFICIAL_ARCHIVE,
            fetched_at_unix=int(time.time()),
            sha256=server_sha,
        ),
    ]

    records: list[Record] = []
    records.extend(collect_mojang_metadata_records(version, manifest, version_json))

    datagen_dir = version_dir / "datagen"
    datagen_ok = False
    if not args.skip_datagen:
        datagen_ok = run_datagen(
            java_cmd,
            server_jar,
            datagen_dir,
            runtime_root=builds_root(repo_root) / "CraftMaster" / "Minecraft",
            log_dir=logs_root(repo_root) / "Minecraft",
        )
        if datagen_ok:
            datagen_records = collect_json_tree_records(
                root=datagen_dir,
                version=version,
                source=SOURCE_JAVA_DATAGEN,
                confidence=CONFIDENCE_GENERATED_OFFICIAL,
                source_prefix=f"datagen/{version}",
            )
            log(f"datagen_records={len(datagen_records)}")
            records.extend(datagen_records)
            sources.append(
                SourceInfo(
                    id=SOURCE_JAVA_DATAGEN,
                    url=None,
                    local_path=str(datagen_dir),
                    edition=EDITION,
                    version=version,
                    confidence=CONFIDENCE_GENERATED_OFFICIAL,
                    fetched_at_unix=int(time.time()),
                    notes="Generated from the official server jar with net.minecraft.data.Main when available.",
                )
            )
        else:
            log("datagen unavailable; falling back to JSON extracted from official server jar")

    jar_records = collect_server_jar_data_records(version, server_jar, version_dir / "nested_jars")
    log(f"server_jar_json_records={len(jar_records)}")
    records.extend(jar_records)

    # Deduplicate by id, preferring generated data over jar extraction when paths collide.
    preferred_source_rank = {
        SOURCE_MOJANG_MANIFEST: 0,
        SOURCE_MOJANG_VERSION_JSON: 0,
        SOURCE_JAVA_DATAGEN: 1,
        SOURCE_JAR_EXTRACT: 2,
    }
    by_hash: dict[tuple[str, str, str], Record] = {}
    for rec in records:
        key = (rec.domain, rec.title, rec.sha256 or rec.id)
        old = by_hash.get(key)
        if old is None or preferred_source_rank.get(rec.source, 99) < preferred_source_rank.get(old.source, 99):
            by_hash[key] = rec
    records = sorted(by_hash.values(), key=lambda r: (r.domain, r.source, r.source_path))
    log(f"deduped_records={len(records)}")

    records_jsonl = out_root / "records.jsonl"
    records_count = write_jsonl(records_jsonl, records)
    sqlite_path = out_root / f"minecraft_java_{safe_name(version)}.sqlite"
    write_sqlite(sqlite_path, records)
    sources_path = out_root / "sources.json"
    write_json(sources_path, [asdict(s) for s in sources])

    domain_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    for rec in records:
        domain_counts[rec.domain] = domain_counts.get(rec.domain, 0) + 1
        source_counts[rec.source] = source_counts.get(rec.source, 0) + 1
    report = {
        "game": GAME,
        "edition": EDITION,
        "version": version,
        "records": records_count,
        "records_jsonl": str(records_jsonl),
        "sqlite": str(sqlite_path),
        "sources_json": str(sources_path),
        "datagen_ok": datagen_ok,
        "domain_counts": dict(sorted(domain_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
    }
    write_json(out_root / "build_report.json", report)

    if args.write_rag:
        rag_dir.mkdir(parents=True, exist_ok=True)
        rag_name = f"java_official_{safe_name(version)}.jsonl"
        shutil.copyfile(records_jsonl, rag_dir / rag_name)
        shutil.copyfile(sources_path, rag_dir / "sources.json")
        workbook_summary = {}
        if args.sync_rag_workbook:
            # If a workbook already exists, ingest its editable sheets before
            # capability generation so hand-authored data remains authoritative.
            workbook_summary = sync_rag_workbook(rag_dir, version=version, ingest_first=True, update_after=False)
        seed_summary = ensure_builtin_curated_seed_records(rag_dir)
        capability_counts = write_capability_rag_files(rag_dir, records, version=version)
        runtime_index_manifest = {}
        if not args.no_rag_runtime_index:
            runtime_index_manifest = write_runtime_index_bundle(rag_dir, version=version)
        if args.sync_rag_workbook:
            # Re-open the workbook after generated files are rebuilt so reference
            # sheets reflect the latest capability and runtime build artifacts.
            workbook_summary = sync_rag_workbook(rag_dir, version=version, ingest_first=False, update_after=True)
        update_rag_manifest(rag_dir, rag_name, records_count, version=version)

        # build_all_rags.py consumes a normalized three-file topic contract from
        # Builds/Intermediates/RAG/<topic>.  The rich CraftMaster source manifest
        # above remains authoritative inside the template RAG folder, while this
        # small wrapper manifest identifies the corpus/pack/template relationship
        # used by the generic staging pipeline.
        normalized_manifest = {
            "schema": "cinterforge.rag.manifest.v1",
            "topic_id": "craftmaster",
            "corpus_id": "rag.minecraft",
            "pack_card_id": "Cinter-CraftMasterMinecraftAssistantPack",
            "template_id": "CONV-CRAFTMASTER",
            "record_count": records_count,
            "records_file": "records.jsonl",
            "records_sha256": sha256_file(records_jsonl),
            "sources_file": "sources.json",
            "source_manifest": str(rag_dir / "manifest.json"),
            "version": version,
            "generated_at_unix": int(time.time()),
        }
        write_json(out_root / "manifest.json", normalized_manifest)

        report["capability_rag_counts"] = capability_counts
        report["curated_seed_records"] = seed_summary
        report["rag_workbook"] = workbook_summary
        report["runtime_index_manifest"] = runtime_index_manifest
        report["rag_jsonl"] = str(rag_dir / rag_name)
        report["rag_manifest"] = str(rag_dir / "manifest.json")
        write_json(out_root / "build_report.json", report)
        log(f"wrote RAG records: {rag_dir / rag_name}")
        log(f"updated RAG manifest: {rag_dir / 'manifest.json'}")

    if args.verify_card:
        verify_template_card_payload(args.verify_card.resolve(), rag_dir, version=version, repo_root=repo_root)

    log("DONE")
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
