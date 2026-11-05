#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
craftmaster_minecraft_wiki_xlsx_builder_v6_official_first_filtered.py

Official-wiki-first Minecraft block data builder.

This version:
  - Uses minecraft.wiki first, with Fandom fallback; no Playwright/browser scraping.
  - Enumerates broadly from block-related categories.
  - Does NOT pre-filter by title words.
  - Downloads parsed article HTML for each page, cached locally.
  - Parses Data Values/Data values -> ID tables for Java/Bedrock identifiers.
  - Parses Data Values/Data values -> Block states tables for Java/Bedrock states.
  - Classifies AFTER parsing.
  - Prints every page missing BOTH Java and Bedrock IDs at the end.
  - Writes the same missing-both list to a workbook sheet.
  - Writes one XLSX per page and one combined XLSX.

Run:
  python craftmaster_minecraft_wiki_xlsx_builder_v6_official_first_filtered.py

Optional:
  python craftmaster_minecraft_wiki_xlsx_builder_v6_official_first_filtered.py --limit 50
  python craftmaster_minecraft_wiki_xlsx_builder_v6_official_first_filtered.py --force-refresh-html
"""

import argparse
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote, unquote
import json
import shutil

import pandas as pd
import requests
from bs4 import BeautifulSoup, Tag


BASE_URL = "https://minecraft.fandom.com"
API_URL = "https://minecraft.fandom.com/api.php"
OFFICIAL_WIKI_BASE_URL = "https://minecraft.wiki"
OFFICIAL_API_URL = "https://minecraft.wiki/api.php"

# Scraped HTML, workbooks and diagnostics are generated artifacts, not authored assets.
# Resolve the output location independently of the caller's working directory.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from build_paths import builds_root

REPO_ROOT = Path(__file__).resolve().parents[4]
ROOT_OUTPUT_DIR = builds_root(REPO_ROOT) / "MinecraftData" / "BlockMappings" / "wiki_xlsx_official_first_filtered"
HTML_CACHE_DIR = ROOT_OUTPUT_DIR / "_html_cache_api"
PAGE_XLSX_DIR = ROOT_OUTPUT_DIR / "pages"

COMBINED_XLSX_PATH = ROOT_OUTPUT_DIR / "minecraft_wiki_blocks_combined.xlsx"
PAGES_INDEX_XLSX_PATH = ROOT_OUTPUT_DIR / "minecraft_wiki_pages_index.xlsx"
IDS_FLAT_CSV_PATH = ROOT_OUTPUT_DIR / "minecraft_wiki_block_ids_flat.csv"
STATES_FLAT_CSV_PATH = ROOT_OUTPUT_DIR / "minecraft_wiki_block_states_flat.csv"
STATUS_CSV_PATH = ROOT_OUTPUT_DIR / "minecraft_wiki_parse_status.csv"
MISSING_BOTH_CSV_PATH = ROOT_OUTPUT_DIR / "minecraft_wiki_missing_both_ids.csv"
RESOLVED_MAPPINGS_XLSX_PATH = ROOT_OUTPUT_DIR / "minecraft_wiki_resolved_block_mappings.xlsx"

ROOT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
HTML_CACHE_DIR.mkdir(parents=True, exist_ok=True)
PAGE_XLSX_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_CATEGORIES = [
    "Category:Blocks",
    "Category:Block entities",
    "Category:Natural blocks",
    "Category:Manufactured blocks",
    "Category:Utility blocks",
    "Category:Interactable blocks",
    "Category:Redstone components",
    "Category:Technical blocks",
    "Category:Education Edition blocks",
    "Category:Bedrock Edition blocks",
    "Category:Minecraft Education blocks",
]



def _norm_id(value: str) -> str:
    value = str(value or "").strip()
    if not value or value.lower() == "nan" or value == "—":
        return ""
    return value if value.startswith("minecraft:") else f"minecraft:{value}"


def _short_id(value: str) -> str:
    value = _norm_id(value)
    return value.split("minecraft:", 1)[1] if value.startswith("minecraft:") else value


def _default_state_value(value: str) -> str:
    value = str(value or "").strip()
    if not value or value.lower() == "nan" or value == "—":
        return ""

    low = value.lower()
    if low in ("true", "false"):
        return low

    # Keep numeric/string state values as strings because Resources.json currently does.
    return value


def _split_allowed_values(value: str) -> str:
    value = str(value or "").strip()
    if not value or value.lower() == "nan":
        return ""
    return " ".join(value.split())


def _load_wiki_ids(combined_xlsx_path: str) -> pd.DataFrame:
    xlsx = pd.ExcelFile(combined_xlsx_path)

    if "LikelyBlockIDs" not in xlsx.sheet_names:
        raise RuntimeError("Expected sheet LikelyBlockIDs in combined workbook")

    df = pd.read_excel(combined_xlsx_path, sheet_name="LikelyBlockIDs")
    df = df.fillna("")

    required = {"PageTitle", "Edition", "FullIdentifier", "Identifier"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"LikelyBlockIDs missing columns: {sorted(missing)}")

    return df


def _load_wiki_states(states_csv_path: str) -> pd.DataFrame:
    path = Path(states_csv_path)

    if not path.exists():
        raise RuntimeError(f"States file does not exist: {path}")

    if path.suffix.lower() in [".xlsx", ".xlsm", ".xls"]:
        xlsx = pd.ExcelFile(path)
        sheet = "AllRawBlockStates" if "AllRawBlockStates" in xlsx.sheet_names else xlsx.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet)
    else:
        df = pd.read_csv(path)

    df = df.fillna("")

    # Normalize whitespace/BOM weirdness.
    df.columns = [
        str(c).replace("\ufeff", "").strip()
        for c in df.columns
    ]

    aliases = {
        "PageTitle": ["PageTitle", "Page Title", "page_title", "title"],
        "PageURL": ["PageURL", "Page URL", "page_url", "url"],
        "Edition": ["Edition", "edition"],
        "Property": ["Property", "State", "StateName", "state", "name"],
        "DefaultValue": ["DefaultValue", "Default Value", "default", "default_value"],
        "AllowedValue": ["AllowedValue", "Allowed Values", "AllowedValues", "allowed", "allowed_values"],
        "Description": ["Description", "description", "Notes", "notes"],
    }

    rename = {}
    existing = set(df.columns)

    for canonical, choices in aliases.items():
        if canonical in existing:
            continue

        for choice in choices:
            if choice in existing:
                rename[choice] = canonical
                break

    if rename:
        df = df.rename(columns=rename)

    required = {"PageTitle", "Edition", "Property", "DefaultValue", "AllowedValue", "Description"}
    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(
            "states file missing columns: "
            f"{sorted(missing)}\n"
            f"Actual columns: {list(df.columns)}\n"
            f"Path: {path}"
        )

    if "PageURL" not in df.columns:
        df["PageURL"] = ""

    return df


def _build_page_mapping(ids_df: pd.DataFrame) -> dict:
    """
    Returns:
      java_short_id -> {
        page_title,
        java_ids: [...],
        bedrock_ids: [...]
      }

    Uses the page as the join point. If a page has multiple Java IDs and multiple
    Bedrock IDs, same-name IDs are matched by short identifier first.
    """
    mappings = {}

    for page_title, page_df in ids_df.groupby("PageTitle"):
        java_ids = [
            _norm_id(v)
            for v in page_df[page_df["Edition"].str.lower() == "java"]["FullIdentifier"].tolist()
        ]
        bedrock_ids = [
            _norm_id(v)
            for v in page_df[page_df["Edition"].str.lower() == "bedrock"]["FullIdentifier"].tolist()
        ]

        java_ids = sorted(set(v for v in java_ids if v))
        bedrock_ids = sorted(set(v for v in bedrock_ids if v))

        bedrock_by_short = {_short_id(v): v for v in bedrock_ids}

        for java_id in java_ids:
            short = _short_id(java_id)
            matched_bedrock = bedrock_by_short.get(short, "")

            # If only one Bedrock ID exists for the page, use it as fallback.
            if not matched_bedrock and len(bedrock_ids) == 1:
                matched_bedrock = bedrock_ids[0]

            mappings[short] = {
                "page_title": page_title,
                "java_id": java_id,
                "bedrock_id": matched_bedrock,
                "java_ids_on_page": java_ids,
                "bedrock_ids_on_page": bedrock_ids,
            }

    return mappings


def _build_state_map(states_df: pd.DataFrame) -> dict:
    """
    Returns:
      page_title -> {
        java: [...],
        bedrock: [...]
      }
    """
    result = {}

    for page_title, page_df in states_df.groupby("PageTitle"):
        entry = {"java": [], "bedrock": []}

        for _, row in page_df.iterrows():
            edition = str(row.get("Edition", "")).lower().strip()
            prop = str(row.get("Property", "")).strip()

            if edition not in entry or not prop:
                continue

            state_info = {
                "name": prop,
                "type": "",
                "valid_values": _split_allowed_values(row.get("AllowedValue", "")),
                "description": str(row.get("Description", "") or "").strip(),
            }

            default_value = _default_state_value(row.get("DefaultValue", ""))
            if default_value:
                state_info["default"] = default_value

            entry[edition].append(state_info)

        result[page_title] = entry

    return result


def _bedrock_defaults_from_states(bedrock_states: list) -> dict:
    defaults = {}
    for state in bedrock_states:
        name = state.get("name", "")
        default = state.get("default", "")
        if name and default != "":
            defaults[name] = default
    return defaults


def _norm_id(value) -> str:
    value = str(value or "").strip()
    if not value or value.lower() == "nan" or value == "—":
        return ""
    return value if value.startswith("minecraft:") else f"minecraft:{value}"


def _short_id(value) -> str:
    value = _norm_id(value)
    return value.split("minecraft:", 1)[1] if value.startswith("minecraft:") else value


def _clean_string(value) -> str:
    value = str(value or "").strip()
    if value.lower() == "nan":
        return ""
    return value


def _compact_allowed(value) -> str:
    value = _clean_string(value)
    if not value:
        return ""
    return ", ".join([p.strip() for p in value.replace("\r", "\n").split("\n") if p.strip()])


def _default_state_value(value) -> str:
    value = _clean_string(value)
    if not value or value == "—":
        return ""
    low = value.lower()
    if low in ("true", "false"):
        return low
    return value


def _load_wiki_ids(combined_xlsx_path: str) -> pd.DataFrame:
    xlsx = pd.ExcelFile(combined_xlsx_path)

    if "LikelyBlockIDs" not in xlsx.sheet_names:
        raise RuntimeError(f"Expected sheet LikelyBlockIDs in {combined_xlsx_path}")

    df = pd.read_excel(combined_xlsx_path, sheet_name="LikelyBlockIDs").fillna("")

    required = {"PageTitle", "Edition", "FullIdentifier", "Identifier"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"LikelyBlockIDs missing columns: {sorted(missing)}")

    if "IsLikelyBlockID" in df.columns:
        df = df[df["IsLikelyBlockID"] == True].copy()

    # Drop empty IDs and any page summaries accidentally written into the ID sheet.
    df["FullIdentifier"] = df["FullIdentifier"].apply(_norm_id)
    df = df[df["FullIdentifier"] != ""].copy()

    return df


def _load_wiki_states(states_path: str) -> pd.DataFrame:
    path = Path(states_path)
    if not path.exists():
        raise RuntimeError(f"States file does not exist: {path}")

    if path.suffix.lower() in [".xlsx", ".xlsm", ".xls"]:
        xlsx = pd.ExcelFile(path)
        sheet = "AllRawBlockStates" if "AllRawBlockStates" in xlsx.sheet_names else xlsx.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet)
    else:
        df = pd.read_csv(path)

    df = df.fillna("")
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

    required = {"PageTitle", "Edition", "Property", "DefaultValue", "AllowedValue", "Description"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(
            f"states file missing columns: {sorted(missing)}\n"
            f"Actual columns: {list(df.columns)}\n"
            f"Path: {path}"
        )

    if "PageURL" not in df.columns:
        df["PageURL"] = ""

    return df


def _dedupe_keep_order(values):
    out = []
    seen = set()
    for v in values:
        v = _norm_id(v)
        if not v or v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def _build_state_map(states_df: pd.DataFrame) -> dict:
    result = {}

    for page_title, page_df in states_df.groupby("PageTitle", sort=False):
        entry = {"java": [], "bedrock": []}

        for _, row in page_df.iterrows():
            edition = str(row.get("Edition", "")).lower().strip()
            prop = _clean_string(row.get("Property", ""))

            if edition not in entry or not prop:
                continue

            state_info = {
                "name": prop,
                "type": "",
                "valid_values": _compact_allowed(row.get("AllowedValue", "")),
                "description": _clean_string(row.get("Description", "")),
            }

            default_value = _default_state_value(row.get("DefaultValue", ""))
            if default_value:
                state_info["default"] = default_value

            entry[edition].append(state_info)

        result[page_title] = entry

    return result


def _bedrock_defaults_from_states(bedrock_states: list) -> dict:
    defaults = {}
    for state in bedrock_states:
        name = state.get("name", "")
        default = state.get("default", "")
        if name and default != "":
            defaults[name] = default
    return defaults


def _make_wiki_record(page_title: str, java_id: str, bedrock_id: str, states_by_page: dict) -> dict:
    page_states = states_by_page.get(page_title, {})
    return {
        "page_title": page_title,
        "java_id": _norm_id(java_id),
        "java_short": _short_id(java_id),
        "bedrock_id": _norm_id(bedrock_id),
        "bedrock_short": _short_id(bedrock_id),
        "java_state_defs": page_states.get("java", []),
        "bedrock_state_defs": page_states.get("bedrock", []),
    }


def _build_unrolled_wiki_records(ids_df: pd.DataFrame, states_df: pd.DataFrame) -> list:
    states_by_page = _build_state_map(states_df)
    records = []

    for page_title, page_df in ids_df.groupby("PageTitle", sort=False):
        java_ids = _dedupe_keep_order(
            page_df[page_df["Edition"].astype(str).str.lower() == "java"]["FullIdentifier"].tolist()
        )
        bedrock_ids = _dedupe_keep_order(
            page_df[page_df["Edition"].astype(str).str.lower() == "bedrock"]["FullIdentifier"].tolist()
        )

        bedrock_by_short = {
            _short_id(v): v
            for v in bedrock_ids
            if _short_id(v)
        }

        matched_bedrock = set()

        # Java lookup entries.
        for java_id in java_ids:
            java_short = _short_id(java_id)
            bedrock_id = bedrock_by_short.get(java_short, "")

            if bedrock_id:
                matched_bedrock.add(bedrock_id)

            records.append(_make_wiki_record(
                page_title=page_title,
                java_id=java_id,
                bedrock_id=bedrock_id,
                states_by_page=states_by_page,
            ))

        # Bedrock-only lookup entries.
        for bedrock_id in bedrock_ids:
            if bedrock_id in matched_bedrock:
                continue

            bedrock_short = _short_id(bedrock_id)

            if any(_short_id(j) == bedrock_short for j in java_ids):
                continue

            records.append(_make_wiki_record(
                page_title=page_title,
                java_id="",
                bedrock_id=bedrock_id,
                states_by_page=states_by_page,
            ))

    return records


def _parse_blockindex(block: dict) -> int:
    try:
        return int(str(block.get("blockindex", "0")))
    except Exception:
        return 0


def _synthetic_color(index: int, used_colors: set) -> str:
    # Same deterministic family as the C++ safeguard.
    seed = max(1, index + 1)

    while True:
        n = (seed * 2654435761) & 0xFFFFFFFF
        r = 32 + (n & 0x7F)
        g = 32 + ((n >> 8) & 0x7F)
        b = 32 + ((n >> 16) & 0x7F)
        c = f"#{r:02x}{g:02x}{b:02x}"

        if c not in used_colors:
            used_colors.add(c)
            return c

        seed += 1


def _aliases_for(java_id: str, bedrock_id: str) -> list:
    values = []
    for v in [bedrock_id, _short_id(bedrock_id), java_id, _short_id(java_id)]:
        v = str(v or "").strip()
        if v and v not in values:
            values.append(v)
    return values


def _resource_new_block_for_record(
    wiki: dict,
    existing_block: dict | None,
    next_index: int,
    used_colors: set,
) -> tuple[dict, int]:
    java_id = wiki.get("java_id", "")
    bedrock_id = wiki.get("bedrock_id", "")
    minecraft_id = java_id or bedrock_id

    bedrock_state_defs = wiki.get("bedrock_state_defs", [])
    java_state_defs = wiki.get("java_state_defs", [])

    # Existing Resources entries keep index/color/path/visual fields in C++ merge.
    # ResourcesNew only needs augmentation data for those.
    if existing_block is not None:
        out = {
            "name": existing_block.get("name", _short_id(minecraft_id)),
            "minecraft_id": minecraft_id,
        }
    else:
        name_short = _short_id(java_id) if java_id else _short_id(bedrock_id)
        out = {
            "name": name_short,
            "color": _synthetic_color(next_index, used_colors),
            "alpha": 0,
            "path": "",
            "ground": 1,
            "template": "",
            "blockstate": "",
            "minecraft_id": minecraft_id,
            "blockindex": str(next_index),
            "aliases": [],
        }
        next_index += 1

    if bedrock_id:
        out["bedrock_id"] = bedrock_id
        out["bedrock_aliases"] = _aliases_for(java_id, bedrock_id)

    defaults = _bedrock_defaults_from_states(bedrock_state_defs)
    if defaults:
        out["bedrock_states"] = defaults

    # Keep export metadata per-block only. This is useful for debugging/conversion,
    # but it does not bloat the root Resources object.
    allowed = []
    for s in bedrock_state_defs:
        allowed.append({
            "name": s.get("name", ""),
            "type": s.get("type", ""),
            "valid_values": s.get("valid_values", ""),
            "description": s.get("description", ""),
        })

    out["export"] = {
        "defaults": defaults,
        "conversion_mode": "",
        "allowed_bedrock_states": allowed,
        "state_rules": [],
        "strip_java_states": [],
        "wiki_java_notes": "",
        "wiki_bedrock_notes": "",
        "wiki_notes": "",
        "aux_state_examples": [],
        "analysis": {
            "classification": "wiki_resourcesnew",
            "resolution_source": "wiki",
            "family_id": "",
            "family_signature": "",
            "manual_override": False,
        },
        "wiki_source": {
            "page_title": wiki.get("page_title", ""),
            "java_id": java_id,
            "bedrock_id": bedrock_id,
            "java_state_count": len(java_state_defs),
            "bedrock_state_count": len(bedrock_state_defs),
            "unrolled": True,
        },
    }

    return out, next_index



# ------------------------------------------------------------
# Resolved mapping audit workbook
# ------------------------------------------------------------

COLOR_PREFIXES = [
    "white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray",
    "light_gray", "cyan", "purple", "blue", "brown", "green", "red", "black"
]

WOOD_PREFIXES = [
    "oak", "spruce", "birch", "jungle", "acacia", "dark_oak",
    "mangrove", "cherry", "bamboo", "crimson", "warped", "pale_oak"
]

STONE_SLAB_TYPES = [
    "stone", "sandstone", "wood", "cobblestone", "brick", "stone_brick", "quartz",
    "nether_brick", "stone_bricks", "purpur", "prismarine", "dark_prismarine",
    "prismarine_bricks", "mossy_cobblestone", "smooth_sandstone", "red_sandstone",
    "smooth_red_sandstone", "polished_andesite", "andesite", "diorite", "polished_diorite",
    "granite", "polished_granite", "smooth_quartz", "normal_stone", "cut_sandstone",
    "cut_red_sandstone"
]


def _json_state_string(states: dict) -> str:
    if not states:
        return "{}"
    return json.dumps(states, sort_keys=True, ensure_ascii=False)


def _id_family_prefix(short_id: str) -> str:
    short_id = str(short_id or "")
    for color in COLOR_PREFIXES:
        if short_id == color or short_id.startswith(color + "_"):
            return color
    for wood in WOOD_PREFIXES:
        if short_id == wood or short_id.startswith(wood + "_"):
            return wood
    return ""


def _guess_grouped_bedrock_states(java_short: str, bedrock_short: str, page_title: str, bedrock_state_defs: list) -> Tuple[dict, str, bool, str]:
    """
    Best-effort resolver for common Bedrock legacy grouped block IDs.

    Returns:
      states, resolution_class, needs_manual_review, reason

    IMPORTANT:
      This is intentionally conservative. If we cannot name the exact state key
      and value with high confidence, we leave states empty and mark review.
    """
    java_short = str(java_short or "")
    bedrock_short = str(bedrock_short or "")
    page_title = str(page_title or "")

    state_names = {s.get("name", "") for s in bedrock_state_defs if isinstance(s, dict)}
    states = {}

    # Modern same-name blocks usually do not need selector states.
    if java_short and bedrock_short and java_short == bedrock_short:
        return states, "exact_short_name", False, ""

    color = ""
    for c in COLOR_PREFIXES:
        if java_short == c or java_short.startswith(c + "_"):
            color = c
            break

    wood = ""
    for w in WOOD_PREFIXES:
        if java_short == w or java_short.startswith(w + "_"):
            wood = w
            break

    # Known Bedrock legacy grouped-color IDs.
    if bedrock_short in {"concrete", "concrete_powder", "stained_glass", "stained_glass_pane", "stained_hardened_clay", "wool"}:
        if color:
            # Bedrock state key varies by family/version. If the wiki state table
            # contains color, prefer it. Otherwise flag review instead of guessing.
            if "color" in state_names:
                states["color"] = color
                return states, "grouped_bedrock_color_state", False, ""
            if bedrock_short == "stained_hardened_clay" and "color" in state_names:
                states["color"] = color
                return states, "grouped_bedrock_color_state", False, ""
            return {}, "grouped_bedrock_missing_color_state_key", True, f"Need color selector for {java_short}->{bedrock_short}"
        return {}, "grouped_bedrock_missing_color_token", True, f"Cannot infer color from {java_short}"

    # Known Bedrock legacy grouped wood IDs.
    if bedrock_short in {"planks", "wood", "log", "log2", "leaves", "leaves2", "sapling", "wooden_slab"}:
        if wood:
            candidate_keys = ["wood_type", "old_log_type", "new_log_type", "sapling_type", "old_leaf_type", "new_leaf_type"]
            found_key = ""
            for k in candidate_keys:
                if k in state_names:
                    found_key = k
                    break

            if found_key:
                states[found_key] = wood
                return states, "grouped_bedrock_wood_state", False, ""

            return {}, "grouped_bedrock_missing_wood_state_key", True, f"Need wood selector for {java_short}->{bedrock_short}"

        return {}, "grouped_bedrock_missing_wood_token", True, f"Cannot infer wood type from {java_short}"

    # Slabs often need both family selector and vertical half.
    if "slab" in java_short and "slab" in bedrock_short:
        if "minecraft:vertical_half" in state_names:
            states["minecraft:vertical_half"] = "bottom"
        elif "top_slot_bit" in state_names:
            states["top_slot_bit"] = "false"

        # If same-name slab, vertical half is enough.
        if java_short == bedrock_short:
            return states, "slab_exact_with_half_state", False, ""

        # Grouped slab IDs need a material selector too. Do not invent this unless
        # the relevant key exists in the wiki state table.
        for key in ["stone_slab_type", "stone_slab_type_2", "stone_slab_type_3", "stone_slab_type_4", "wood_type"]:
            if key in state_names:
                token = java_short
                if token.endswith("_slab"):
                    token = token[:-5]
                states[key] = token
                return states, "grouped_bedrock_slab_state", False, ""

        return states, "grouped_bedrock_slab_missing_material_selector", True, f"Need material selector for {java_short}->{bedrock_short}"

    # Walls frequently use grouped cobblestone_wall in older Bedrock IDs.
    if java_short.endswith("_wall") and bedrock_short in {"cobblestone_wall"}:
        if "wall_block_type" in state_names:
            token = java_short[:-5]
            states["wall_block_type"] = token
            return states, "grouped_bedrock_wall_state", False, ""
        return {}, "grouped_bedrock_wall_missing_selector", True, f"Need wall selector for {java_short}->{bedrock_short}"

    # Coral fan legacy groups.
    if "coral" in java_short and bedrock_short.startswith("coral_fan"):
        if "coral_direction" in state_names and "wall_fan" in java_short:
            states["coral_direction"] = "0"
        return states, "grouped_bedrock_coral_review", True, f"Confirm coral legacy mapping for {java_short}->{bedrock_short}"

    # Generic grouped Bedrock ID.
    if java_short and bedrock_short and java_short != bedrock_short:
        return {}, "grouped_bedrock_id_missing_selector", True, f"{java_short} maps to grouped Bedrock ID {bedrock_short}; selector state required"

    return states, "unclassified", True, "Unable to classify mapping"


def build_resolved_block_mappings_df(ids_df: pd.DataFrame, states_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build one row per unrolled Java/Bedrock block mapping.

    This is an audit sheet, not a silent conversion fix. It exposes where
    grouped Bedrock IDs require selector states that the raw page state table
    alone does not provide.
    """
    records = _build_unrolled_wiki_records(ids_df, states_df)
    rows = []

    for wiki in records:
        java_id = wiki.get("java_id", "")
        bedrock_id = wiki.get("bedrock_id", "")
        java_short = wiki.get("java_short", "")
        bedrock_short = wiki.get("bedrock_short", "")
        page_title = wiki.get("page_title", "")
        bedrock_state_defs = wiki.get("bedrock_state_defs", [])

        required_states, resolution_class, needs_review, reason = _guess_grouped_bedrock_states(
            java_short=java_short,
            bedrock_short=bedrock_short,
            page_title=page_title,
            bedrock_state_defs=bedrock_state_defs,
        )

        state_names = ", ".join([s.get("name", "") for s in bedrock_state_defs if isinstance(s, dict) and s.get("name", "")])

        rows.append({
            "JavaID": java_id,
            "JavaShortName": java_short,
            "BedrockID": bedrock_id,
            "BedrockShortName": bedrock_short,
            "RequiredBedrockStatesJSON": _json_state_string(required_states),
            "RawBedrockStateNamesOnPage": state_names,
            "SourcePage": page_title,
            "ResolutionClass": resolution_class,
            "NeedsManualReview": bool(needs_review),
            "Reason": reason,
        })

    return pd.DataFrame(rows)


def write_resolved_block_mappings_workbook(
    ids_df: pd.DataFrame,
    states_df: pd.DataFrame,
    output_path: Path = RESOLVED_MAPPINGS_XLSX_PATH,
):
    resolved_df = build_resolved_block_mappings_df(ids_df, states_df)

    if resolved_df.empty:
        resolved_good_df = pd.DataFrame()
        needs_review_df = pd.DataFrame()
        grouped_df = pd.DataFrame()
        grouped_summary_df = pd.DataFrame()
    else:
        resolved_good_df = resolved_df[resolved_df["NeedsManualReview"] == False].copy()
        needs_review_df = resolved_df[resolved_df["NeedsManualReview"] == True].copy()
        grouped_df = resolved_df[
            resolved_df["ResolutionClass"].astype(str).str.contains("grouped_bedrock", na=False)
        ].copy()

        grouped_summary_df = (
            grouped_df
            .groupby(["BedrockID", "BedrockShortName", "ResolutionClass"], dropna=False)
            .agg(
                JavaIDCount=("JavaID", "count"),
                SourcePages=("SourcePage", lambda s: "\n".join(sorted(set(str(v) for v in s if str(v)))))
            )
            .reset_index()
            .sort_values(["ResolutionClass", "BedrockID"])
        ) if not grouped_df.empty else pd.DataFrame()

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        resolved_df.to_excel(writer, sheet_name="ResolvedBlockMappings", index=False)
        resolved_good_df.to_excel(writer, sheet_name="ResolvedGood", index=False)
        needs_review_df.to_excel(writer, sheet_name="NeedsManualReview", index=False)
        grouped_df.to_excel(writer, sheet_name="GroupedBedrockIDs", index=False)
        grouped_summary_df.to_excel(writer, sheet_name="GroupedSummary", index=False)

    autosize_excel_columns(output_path)

    print(f"WROTE {output_path}")
    print(f"resolved_mappings={len(resolved_df)}")
    print(f"resolved_good={len(resolved_good_df)}")
    print(f"needs_manual_review={len(needs_review_df)}")
    print(f"grouped_bedrock_rows={len(grouped_df)}")

    return resolved_df

def build_resources_new_json_from_wiki_outputs(
    combined_xlsx_path: str,
    states_csv_path: str,
    current_resources_path: str,
    output_resources_new_path: str | None = None,
    comparison_report_path: str | None = None,
):
    current_path = Path(current_resources_path)

    if output_resources_new_path is None:
        output_resources_new_path = str(current_path.with_name("ResourcesNew.json"))

    if comparison_report_path is None:
        comparison_report_path = str(current_path.with_name("ResourcesNew.compare.json"))

    output_path = Path(output_resources_new_path)
    report_path = Path(comparison_report_path)

    ids_df = _load_wiki_ids(combined_xlsx_path)
    states_df = _load_wiki_states(states_csv_path)
    wiki_records = _build_unrolled_wiki_records(ids_df, states_df)

    with current_path.open("r", encoding="utf-8") as f:
        resources = json.load(f)

    old_blocks = resources.get("blocks", [])
    if not isinstance(old_blocks, list):
        raise RuntimeError("Resources.json does not contain blocks[]")

    old_by_java_short = {}
    old_by_bedrock_short = {}
    used_colors = set()
    max_index = -1

    for block in old_blocks:
        java_short = _short_id(block.get("minecraft_id", ""))
        bedrock_short = _short_id(block.get("bedrock_id", ""))

        if java_short:
            old_by_java_short[java_short] = block
        if bedrock_short:
            old_by_bedrock_short[bedrock_short] = block

        color = str(block.get("color", "")).strip()
        if color:
            used_colors.add(color)

        max_index = max(max_index, _parse_blockindex(block))

    next_index = max_index + 1

    out_blocks = []
    seen_minecraft_ids = set()

    report = {
        "current_resources_path": str(current_path),
        "output_resources_new_path": str(output_path),
        "old_block_count": len(old_blocks),
        "wiki_record_count": len(wiki_records),
        "resources_new_block_count": 0,
        "existing_augmented": [],
        "new_blocks": [],
        "java_only_records_skipped": [],
    }

    for wiki in wiki_records:
        java_short = wiki.get("java_short", "")
        bedrock_short = wiki.get("bedrock_short", "")
        java_id = wiki.get("java_id", "")
        bedrock_id = wiki.get("bedrock_id", "")
        minecraft_id = java_id or bedrock_id

        if not minecraft_id:
            continue

        # We cannot convert/export Java-only IDs to Bedrock without a Bedrock ID.
        # Keep them out of ResourcesNew so the merge does not create junk lookups.
        if java_id and not bedrock_id:
            report["java_only_records_skipped"].append({
                "page_title": wiki.get("page_title", ""),
                "java_id": java_id,
            })
            continue

        if minecraft_id in seen_minecraft_ids:
            continue

        existing = None
        if java_short and java_short in old_by_java_short:
            existing = old_by_java_short[java_short]
        elif bedrock_short and bedrock_short in old_by_bedrock_short:
            existing = old_by_bedrock_short[bedrock_short]

        block, next_index = _resource_new_block_for_record(
            wiki=wiki,
            existing_block=existing,
            next_index=next_index,
            used_colors=used_colors,
        )

        out_blocks.append(block)
        seen_minecraft_ids.add(minecraft_id)

        if existing is not None:
            report["existing_augmented"].append({
                "name": existing.get("name", ""),
                "minecraft_id": block.get("minecraft_id", ""),
                "bedrock_id": block.get("bedrock_id", ""),
                "page_title": wiki.get("page_title", ""),
            })
        else:
            report["new_blocks"].append({
                "name": block.get("name", ""),
                "minecraft_id": block.get("minecraft_id", ""),
                "bedrock_id": block.get("bedrock_id", ""),
                "blockindex": block.get("blockindex", ""),
                "color": block.get("color", ""),
                "page_title": wiki.get("page_title", ""),
            })

    output = {"blocks": out_blocks}
    report["resources_new_block_count"] = len(out_blocks)

    backup_path = output_path.with_suffix(output_path.suffix + ".bak")
    if output_path.exists() and not backup_path.exists():
        shutil.copy2(output_path, backup_path)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"WROTE {output_path}")
    print(f"WROTE {report_path}")
    if backup_path.exists():
        print(f"BACKUP {backup_path}")
    print(f"old_block_count={report['old_block_count']}")
    print(f"wiki_record_count={report['wiki_record_count']}")
    print(f"resources_new_block_count={report['resources_new_block_count']}")
    print(f"existing_augmented={len(report['existing_augmented'])}")
    print(f"new_blocks={len(report['new_blocks'])}")
    print(f"java_only_records_skipped={len(report['java_only_records_skipped'])}")

    return output, report
# ------------------------------------------------------------
# Text / file helpers
# ------------------------------------------------------------

def clean_text(value) -> str:
    if value is None:
        return ""
    text = str(value)
    text = text.replace("\xa0", " ")
    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*", "\n", text)
    return text.strip()

def is_useful_resource_page(row) -> bool:
    """
    UsefulResourcePages should be import/review candidates, not every page with a
    raw ID table.

    Keep:
      - pages with LikelyBlockIDRows > 0 unless title is obvious junk
      - remaining no_data_values parser/fetch suspects unless title is obvious junk

    Drop:
      - has_id_rows with likelyIDs == 0
      - id_section_no_identifier_rows
      - data_values_no_id_section
      - disambiguation/error
      - joke/user/test/concept pages by title
    """
    title = str(row.get("PageTitle", "")).strip()
    page_class = str(row.get("PageClass", "")).strip()
    likely_count = int(row.get("LikelyBlockIDRows", 0) or 0)

    if should_exclude_page_title(title):
        return False

    if page_class in {
        "id_section_no_identifier_rows",
        "data_values_no_id_section",
        "disambiguation",
        "error",
    }:
        return False

    if likely_count > 0:
        return True

    if page_class == "no_data_values":
        return True

    return False


def should_exclude_page_title(title: str) -> bool:
    """
    Deterministic page-title filter for category enumeration and final reports.

    This does NOT decide whether a block has IDs. It only removes obvious pages
    that are not valid vanilla resource pages for Resources.json:
      - User namespace / wiki project pages
      - April Fools / joke / potato update pages
      - concept/category/list pages
      - old placeholders/test/dev pages
    """
    t = str(title or "").strip().lower()

    if not t:
        return True

    exact_exclude = {
        "block",
        "block entity",
        "block variant",
        "fluid",
        "ore",
        "solid block",
        "technical blocks",
        "interactable blocks",
        "invisible blocks",
        "removed blocks",
        "unknown",
        "gear",
        "cursor",
        "element",
        "an ant",
        "big brain",
        "big sign",
        "bush",
        "copper chest",
        "copper golem statue",
        "copper lantern",
        "copper sink",
        "copper spleaves",
        "copper torch",
        "golden chest",
        "info update",
        "leftover",
        "mod ore",
        "paeonia",
        "potato bud",
        "potent sulfur",
        "seamless stone slab",
        "six-sided piston",
        "strong roots",
        "wart block",
        "weak roots",
        "weird piston",
        "xor block",
    }

    if t in exact_exclude:
        return True

    contains_exclude = [
        "user:",
        "minecraft wiki:",
        "/draft",
        "draft/",
        "drafts/",
        "april fools",
        "joke",
        "placeholder",
        "reserved",
        "how did we get here",
        "swaggiest",
        "usb charger",
        "potato",
        "taterstone",
        "potone",
        "peelgrass",
        "gravtater",
        "vicious potato",
        "terre de pomme",
        "corrupted peelgrass",
        "block of potato",
        "triple compressed poisonous potato",
        "mine crafter",
        "mine revisitor",
        "mine travelling block",
        "dimension control",
        "packed air",
        "shimmering door",
        "sky (block)",
        "test block",
        "test instance block",
        "trophy",
        "pickaxe block",
        "place block",
        "ring block",
        "number block",
        "home block",
        "spawn block",
        "teleport block",
        "information sign",
        "information block",
        ".name block",
        "client request",
    ]

    return any(x in t for x in contains_exclude)


def should_exclude_java_only_report_title(title: str) -> bool:
    """
    Java-only printout is useful only if it is not dominated by jokes/test pages.
    Reuse the same junk filter.
    """
    return should_exclude_page_title(title)

def normalize_header(value: str) -> str:
    value = clean_text(value).lower()
    value = re.sub(r"\[\s*\]", "", value)
    value = value.replace("\n", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def clean_filename(name: str) -> str:
    name = unquote(str(name or "UNKNOWN"))
    name = re.sub(r"[^a-zA-Z0-9_ \-().]", "", name).strip()
    name = re.sub(r"\s+", "_", name)
    return name or "UNKNOWN"


def page_url(title: str) -> str:
    return f"{BASE_URL}/wiki/{quote(title.replace(' ', '_'), safe='()_/:%')}"


def official_wiki_page_url(title: str) -> str:
    return f"{OFFICIAL_WIKI_BASE_URL}/w/{quote(title.replace(' ', '_'), safe='()_/:%')}"



def official_wiki_cache_name(title: str) -> str:
    return "official_html__" + clean_filename(title.replace("/", "_")) + ".html"


def official_api_cache_name(title: str) -> str:
    return "official_api__" + clean_filename(title.replace("/", "_")) + ".html"


def page_cache_name(title: str) -> str:
    return "fandom_api__" + clean_filename(title.replace("/", "_")) + ".html"

def full_id(identifier: str) -> str:
    s = clean_text(identifier)
    if not s or s == "—":
        return ""
    return s if s.startswith("minecraft:") else f"minecraft:{s}"


def dedupe_list(values: Iterable[str]) -> List[str]:
    out = []
    seen = set()
    for value in values:
        value = clean_text(value)
        if not value or value.lower() == "nan":
            continue
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def join_unique(values: Iterable[str]) -> str:
    return "\n".join(dedupe_list(values))


def soup_from_html(html: str) -> BeautifulSoup:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "iframe", "noscript", "svg"]):
        tag.decompose()
    return soup


def section_name(tag: Tag) -> str:
    span = tag.find(class_="mw-headline")
    text = span.get_text(" ", strip=True) if span else tag.get_text(" ", strip=True)
    return normalize_header(text)


def autosize_excel_columns(path: Path):
    from openpyxl import load_workbook

    if not path.exists():
        return

    wb = load_workbook(path)

    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

        for col_cells in ws.columns:
            col_letter = col_cells[0].column_letter
            max_len = 0
            for cell in col_cells:
                value = "" if cell.value is None else str(cell.value)
                parts = value.split("\n") if value else [""]
                max_len = max(max_len, min(90, max(len(part) for part in parts)))
            ws.column_dimensions[col_letter].width = max(10, min(90, max_len + 2))

    wb.save(path)


# ------------------------------------------------------------
# MediaWiki API
# ------------------------------------------------------------

class WikiAPI:
    def __init__(self, force_refresh_html: bool = False, sleep_seconds: float = 0.10):
        self.force_refresh_html = force_refresh_html
        self.sleep_seconds = sleep_seconds
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "CraftMasterBlockMapper/2.0 local data builder",
            "Accept": "application/json,text/html;q=0.9,*/*;q=0.8",
        })

    def get(self, params: Dict, api_url: str = API_URL) -> Dict:
        last_error = None

        for attempt in range(3):
            try:
                time.sleep(self.sleep_seconds)

                response = self.session.get(
                    api_url,
                    params=params,
                    timeout=(10, 25),  # connect timeout, read timeout
                )

                response.raise_for_status()
                data = response.json()

                if "error" in data:
                    raise RuntimeError(f"MediaWiki API error from {api_url}: {data['error']}")

                return data

            except KeyboardInterrupt:
                raise

            except Exception as e:
                last_error = e
                print(f"  WARN: API request failed attempt {attempt + 1}/3: {api_url} :: {e}")
                time.sleep(1.5)

        raise RuntimeError(f"API request failed after 3 attempts: {api_url} :: {last_error}")


    def fetch_category_members(self, category_title: str, api_url: str = OFFICIAL_API_URL) -> List[Dict]:
        results: List[Dict] = []
        cmcontinue = None

        while True:
            params = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": category_title,
                "cmlimit": "500",
                "cmtype": "page",
                # Namespace 0 only. This prevents User:, Minecraft Wiki:, etc.
                "cmnamespace": "0",
                "format": "json",
                "formatversion": "2",
            }
            if cmcontinue:
                params["cmcontinue"] = cmcontinue

            data = self.get(params, api_url=api_url)
            members = data.get("query", {}).get("categorymembers", [])

            for member in members:
                title = member.get("title", "")
                if should_exclude_page_title(title):
                    continue

                results.append({
                    "Category": category_title,
                    "PageID": member.get("pageid", ""),
                    "Title": title,
                    "Namespace": member.get("ns", ""),
                    "SourceWiki": "official" if api_url == OFFICIAL_API_URL else "fandom",
                })

            cmcontinue = data.get("continue", {}).get("cmcontinue")
            if not cmcontinue:
                break

        return results


    def fetch_official_api_page_html(self, title: str) -> Tuple[str, str]:
        cache_path = HTML_CACHE_DIR / official_api_cache_name(title)
        if cache_path.exists() and not self.force_refresh_html:
            html = cache_path.read_text(encoding="utf-8", errors="replace")
            if len(html) > 1000:
                return html, "OFFICIAL_API_CACHE"

        data = self.get({
            "action": "parse",
            "page": title,
            "prop": "text|categories|properties",
            "format": "json",
            "formatversion": "2",
            "redirects": "1",
        }, api_url=OFFICIAL_API_URL)

        parse = data.get("parse", {})
        body = parse.get("text", "")
        resolved_title = parse.get("title", title)

        html = f"""<!doctype html>
<html>
<head><title>{resolved_title}</title></head>
<body>
{body}
</body>
</html>
"""

        if len(html) < 1000:
            raise RuntimeError(f"Official API returned tiny page for {title}: len={len(html)}")

        cache_path.write_text(html, encoding="utf-8")
        return html, "OFFICIAL_API"

    def fetch_official_wiki_page_html(self, title: str) -> Tuple[str, str]:
        cache_path = HTML_CACHE_DIR / official_wiki_cache_name(title)

        if cache_path.exists() and not self.force_refresh_html:
            html = cache_path.read_text(encoding="utf-8", errors="replace")
            if len(html) > 1000:
                return html, "OFFICIAL_CACHE"

        url = official_wiki_page_url(title)
        print(f"OFFICIAL WIKI FETCH: {url}")

        time.sleep(self.sleep_seconds)
        response = self.session.get(url, timeout=60)
        response.raise_for_status()

        html = response.text

        if len(html) < 1000:
            raise RuntimeError(f"Official wiki returned tiny page for {title}: len={len(html)}")

        cache_path.write_text(html, encoding="utf-8")
        return html, "OFFICIAL_WIKI"

    def fetch_fandom_api_page_html(self, title: str) -> Tuple[str, str]:
        cache_path = HTML_CACHE_DIR / page_cache_name(title)

        if cache_path.exists() and not self.force_refresh_html:
            html = cache_path.read_text(encoding="utf-8", errors="replace")
            if len(html) > 1000 and "challenges.cloudflare.com" not in html and "Just a moment..." not in html:
                return html, "FANDOM_API_CACHE"

        data = self.get({
            "action": "parse",
            "page": title,
            "prop": "text|categories|properties",
            "format": "json",
            "formatversion": "2",
            "redirects": "1",
        }, api_url=API_URL)

        parse = data.get("parse", {})
        body = parse.get("text", "")
        resolved_title = parse.get("title", title)

        html = f"""<!doctype html>
<html>
<head><title>{resolved_title}</title></head>
<body>
{body}
</body>
</html>
"""

        if len(html) < 1000:
            raise RuntimeError(f"Fandom API returned tiny page for {title}: len={len(html)}")

        cache_path.write_text(html, encoding="utf-8")
        return html, "FANDOM_API"

    def fetch_page_html(self, title: str) -> Tuple[str, str]:
        """
        Official-first fetch:
          1. Try minecraft.wiki API parse.
          2. If API parse fails, try minecraft.wiki full HTML.
          3. If official fails entirely, fall back to Fandom API.
        """
        official_errors = []

        try:
            return self.fetch_official_api_page_html(title)
        except Exception as e:
            official_errors.append(f"official_api={e}")

        try:
            return self.fetch_official_wiki_page_html(title)
        except Exception as e:
            official_errors.append(f"official_html={e}")

        try:
            html, source = self.fetch_fandom_api_page_html(title)
            return html, source + "_AFTER_OFFICIAL_FAIL"
        except Exception as e:
            joined = " | ".join(official_errors)
            raise RuntimeError(f"All fetches failed for {title}: {joined} | fandom={e}")


# ------------------------------------------------------------
# Table parsing
# ------------------------------------------------------------

def clean_cell_text(cell: Tag) -> str:
    if cell is None:
        return ""

    # Actual IDs and state values are normally in <code>.
    codes = [clean_text(c.get_text("\n", strip=True)) for c in cell.find_all("code")]
    codes = [c for c in codes if c]
    if codes:
        return "\n".join(dedupe_list(codes))

    return clean_text(cell.get_text("\n", strip=True))


def parse_html_table_with_rowspans(table: Tag) -> Tuple[List[str], List[Dict[str, str]]]:
    trs = table.find_all("tr")
    if not trs:
        return [], []

    active_rowspans: Dict[int, List[object]] = {}
    grid: List[List[str]] = []

    for tr in trs:
        row_values: List[str] = []
        col = 0

        def consume_active_spans():
            nonlocal col
            while col in active_rowspans:
                remaining, value = active_rowspans[col]
                row_values.append(value)
                remaining = int(remaining) - 1
                if remaining <= 0:
                    del active_rowspans[col]
                else:
                    active_rowspans[col] = [remaining, value]
                col += 1

        consume_active_spans()

        for cell in tr.find_all(["th", "td"], recursive=False):
            consume_active_spans()
            value = clean_cell_text(cell)
            rowspan = int(cell.get("rowspan", "1") or "1")
            colspan = int(cell.get("colspan", "1") or "1")

            for _ in range(colspan):
                row_values.append(value)
                if rowspan > 1:
                    active_rowspans[col] = [rowspan - 1, value]
                col += 1

        consume_active_spans()

        if any(clean_text(v) for v in row_values):
            grid.append(row_values)

    if not grid:
        return [], []

    headers = [normalize_header(v) for v in grid[0]]
    rows: List[Dict[str, str]] = []

    for values in grid[1:]:
        row: Dict[str, str] = {}
        for i, header in enumerate(headers):
            row[header or f"col_{i}"] = clean_text(values[i]) if i < len(values) else ""
        rows.append(row)

    return headers, rows


def get_col(row: Dict[str, str], wanted: Iterable[str]) -> str:
    wanted = list(wanted)

    for w in wanted:
        if w in row:
            return clean_text(row[w])

    for w in wanted:
        for key, value in row.items():
            if w in key:
                return clean_text(value)

    return ""


def table_headers(table: Tag) -> List[str]:
    return [normalize_header(th.get_text(" ", strip=True)) for th in table.find_all("th")]


def is_identifier_table(table: Tag) -> bool:
    return "identifier" in " | ".join(table_headers(table))


def is_block_state_table(table: Tag) -> bool:
    headers = table_headers(table)
    blob = " | ".join(headers)
    return "name" in headers and "default value" in blob and "allowed values" in blob


# ------------------------------------------------------------
# Section traversal
# ------------------------------------------------------------

def find_section_header(soup: BeautifulSoup, name: str, levels=("h2", "h3", "h4")) -> Optional[Tag]:
    wanted = normalize_header(name)

    for h in soup.find_all(levels):
        if section_name(h) == wanted:
            return h

    # minecraft.wiki wraps section headings like:
    # <div class="mw-heading mw-heading2"><h2 id="Data_values">Data values</h2>...</div>
    for wrapper in soup.find_all(class_=lambda c: c and "mw-heading" in str(c)):
        h = wrapper.find(levels)
        if h and section_name(h) == wanted:
            return h

    return None


def heading_block(tag: Optional[Tag]) -> Optional[Tag]:
    """
    Return the DOM block that should be used for sibling traversal.

    Fandom API HTML often has:
        <h2><span class="mw-headline" id="Data_values">Data values</span>...</h2>

    minecraft.wiki HTML often has:
        <div class="mw-heading mw-heading2"><h2 id="Data_values">Data values</h2>...</div>

    If we traverse from the h2 itself in the second case, we only see siblings
    inside the wrapper div. We need to traverse from the wrapper div.
    """
    if tag is None:
        return None

    parent = tag.parent
    if isinstance(parent, Tag):
        classes = parent.get("class", [])
        if any(str(c).startswith("mw-heading") for c in classes):
            return parent

    return tag


def heading_level(tag_or_wrapper: Tag) -> Optional[int]:
    if tag_or_wrapper is None:
        return None

    tag = tag_or_wrapper

    if tag.name == "div":
        h = tag.find(["h2", "h3", "h4"], recursive=False)
        if h:
            tag = h

    if tag.name and re.fullmatch(r"h[1-6]", tag.name):
        return int(tag.name[1])

    return None


def heading_text(tag_or_wrapper: Tag) -> str:
    if tag_or_wrapper is None:
        return ""

    tag = tag_or_wrapper

    if tag.name == "div":
        h = tag.find(["h2", "h3", "h4"], recursive=False)
        if h:
            tag = h

    return section_name(tag)


def find_child_section_header(parent_header: Optional[Tag], name: str, levels=("h3", "h4")) -> Optional[Tag]:
    wanted = normalize_header(name)
    start = heading_block(parent_header)

    if start is None:
        return None

    parent_level = heading_level(start)

    for node in start.next_siblings:
        if not isinstance(node, Tag):
            continue

        node_level = heading_level(node)
        if node_level is not None:
            if parent_level is not None and node_level <= parent_level:
                break

            if node.name in levels or (node.name == "div" and node.find(levels, recursive=False)):
                if heading_text(node) == wanted:
                    if node.name == "div":
                        return node.find(levels, recursive=False)
                    return node

    return None


def iter_section_nodes(start_header: Optional[Tag], stop_headers: Tuple[str, ...]):
    if start_header is None:
        return

    start = heading_block(start_header)
    start_level = heading_level(start)

    node = start.next_sibling
    while node is not None:
        if isinstance(node, Tag):
            node_level = heading_level(node)

            if node_level is not None:
                if start_level is not None and node_level <= start_level:
                    break

                if node.name in stop_headers:
                    break

        yield node
        node = node.next_sibling


def detect_table_edition(table: Tag) -> str:
    """
    Detect Java/Bedrock by walking back from THIS table only.
    This avoids stale state bugs.
    """
    node = table.previous_sibling
    steps = 0

    while node is not None and steps < 60:
        steps += 1

        if isinstance(node, Tag):
            if node.name in ("h2", "h3"):
                break

            text = normalize_header(node.get_text(" ", strip=True))
            if "bedrock edition" in text:
                return "bedrock"
            if "java edition" in text:
                return "java"

        node = node.previous_sibling

    return ""


# ------------------------------------------------------------
# Page classification + parsing
# ------------------------------------------------------------

def classify_page_from_soup(soup: BeautifulSoup, id_df: pd.DataFrame) -> str:
    text = soup.get_text(" ", strip=True).lower()

    if len(id_df) > 0:
        return "has_id_rows"

    if "may refer to" in text:
        return "disambiguation"

    if find_section_header(soup, "data values", levels=("h2",)) is None:
        return "no_data_values"

    data_h2 = find_section_header(soup, "data values", levels=("h2",))
    if find_child_section_header(data_h2, "id", levels=("h3", "h4")) is None:
        return "data_values_no_id_section"

    return "id_section_no_identifier_rows"


def split_identifiers(identifier: str) -> List[str]:
    out = []
    for part in re.split(r"[\n,]+", identifier or ""):
        part = clean_text(part)
        if part and part != "—":
            out.append(part)
    return out


def parse_id_section(soup: BeautifulSoup, page_title: str, url: str) -> pd.DataFrame:
    data_h2 = find_section_header(soup, "data values", levels=("h2",))
    id_h = find_child_section_header(data_h2, "id", levels=("h3", "h4"))

    rows_out: List[Dict[str, object]] = []

    if id_h is None:
        return pd.DataFrame(columns=[
            "PageTitle", "PageURL", "Edition", "Identifier", "FullIdentifier", "Name",
            "Form", "ItemID", "TranslationKey", "IsBlockEntityRow", "IsLikelyBlockID",
            "TableIndex", "RowIndex"
        ])

    table_index = 0

    for node in iter_section_nodes(id_h, stop_headers=("h2", "h3")):
        if not isinstance(node, Tag):
            continue
        if node.name != "table" or not is_identifier_table(node):
            continue

        edition = detect_table_edition(node)
        headers, parsed_rows = parse_html_table_with_rowspans(node)

        for row_index, row in enumerate(parsed_rows):
            identifier = get_col(row, ["identifier"])
            if not identifier:
                continue

            name = get_col(row, ["name", page_title.lower()])
            form = get_col(row, ["form"])
            item_id = get_col(row, ["item id"])
            translation_key = get_col(row, ["translation key"])

            name_lower = name.lower()
            form_lower = form.lower()

            is_block_entity = "block entity" in name_lower
            is_block_form = (not form_lower) or ("block" in form_lower)

            for ident in split_identifiers(identifier):
                rows_out.append({
                    "PageTitle": page_title,
                    "PageURL": url,
                    "Edition": edition,
                    "Identifier": ident,
                    "FullIdentifier": full_id(ident),
                    "Name": name,
                    "Form": form,
                    "ItemID": item_id,
                    "TranslationKey": translation_key,
                    "IsBlockEntityRow": bool(is_block_entity),
                    "IsLikelyBlockID": bool(edition in ("java", "bedrock") and is_block_form and not is_block_entity),
                    "TableIndex": table_index,
                    "RowIndex": row_index,
                })

        table_index += 1

    return pd.DataFrame(rows_out)


def parse_block_states_section(soup: BeautifulSoup, page_title: str, url: str) -> pd.DataFrame:
    data_h2 = find_section_header(soup, "data values", levels=("h2",))
    states_h = find_child_section_header(data_h2, "block states", levels=("h3", "h4"))

    rows_out: List[Dict[str, str]] = []

    if states_h is None:
        return pd.DataFrame(columns=[
            "PageTitle", "PageURL", "Edition", "Property", "DefaultValue",
            "AllowedValue", "MetadataBits", "MetadataValues", "Description",
            "TableIndex", "RowIndex"
        ])

    table_index = 0

    for node in iter_section_nodes(states_h, stop_headers=("h2", "h3")):
        if not isinstance(node, Tag):
            continue
        if node.name != "table" or not is_block_state_table(node):
            continue

        edition = detect_table_edition(node)
        headers, parsed_rows = parse_html_table_with_rowspans(node)

        for row_index, row in enumerate(parsed_rows):
            prop = get_col(row, ["name"])
            if not prop:
                continue

            rows_out.append({
                "PageTitle": page_title,
                "PageURL": url,
                "Edition": edition,
                "Property": prop,
                "DefaultValue": get_col(row, ["default value"]),
                "AllowedValue": get_col(row, ["allowed values"]),
                "MetadataBits": get_col(row, ["metadata bits"]),
                "MetadataValues": get_col(row, ["values for metadata bits"]),
                "Description": get_col(row, ["description"]),
                "TableIndex": table_index,
                "RowIndex": row_index,
            })

        table_index += 1

    return pd.DataFrame(rows_out)


def parse_page(html: str, title: str, url: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    soup = soup_from_html(html)

    id_df = parse_id_section(soup, title, url)
    states_df = parse_block_states_section(soup, title, url)

    if "IsLikelyBlockID" in id_df.columns:
        likely_ids = id_df[id_df["IsLikelyBlockID"] == True].copy()
    else:
        likely_ids = pd.DataFrame()

    java_ids = likely_ids[likely_ids["Edition"] == "java"]["FullIdentifier"].tolist() if not likely_ids.empty else []
    bedrock_ids = likely_ids[likely_ids["Edition"] == "bedrock"]["FullIdentifier"].tolist() if not likely_ids.empty else []

    data_h2 = find_section_header(soup, "data values", levels=("h2",))

    summary = {
        "PageTitle": title,
        "PageURL": url,
        "JavaIDCount": len(dedupe_list(java_ids)),
        "BedrockIDCount": len(dedupe_list(bedrock_ids)),
        "RawIDRows": len(id_df),
        "LikelyBlockIDRows": len(likely_ids),
        "RawStateRows": len(states_df),
        "JavaBlockIDs": join_unique(java_ids),
        "BedrockBlockIDs": join_unique(bedrock_ids),
        "HasDataValues": data_h2 is not None,
        "HasIDSection": find_child_section_header(data_h2, "id", levels=("h3", "h4")) is not None if data_h2 else False,
        "HasBlockStatesSection": find_child_section_header(data_h2, "block states", levels=("h3", "h4")) is not None if data_h2 else False,
        "PageClass": classify_page_from_soup(soup, id_df),
        "Status": "OK",
    }

    return id_df, states_df, summary


# ------------------------------------------------------------
# Excel output
# ------------------------------------------------------------

def write_page_xlsx(title: str, id_df: pd.DataFrame, states_df: pd.DataFrame, summary: Dict[str, object]):
    path = PAGE_XLSX_DIR / (clean_filename(title) + ".xlsx")

    summary_df = pd.DataFrame([summary])
    likely_df = id_df[id_df["IsLikelyBlockID"] == True].copy() if "IsLikelyBlockID" in id_df.columns else pd.DataFrame()

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        likely_df.to_excel(writer, sheet_name="Likely_Block_IDs", index=False)
        id_df.to_excel(writer, sheet_name="Raw_ID_Tables", index=False)
        states_df.to_excel(writer, sheet_name="Raw_Block_States", index=False)

    autosize_excel_columns(path)

def get_missing_both_ids_df(summaries_df: pd.DataFrame) -> pd.DataFrame:
    if summaries_df.empty:
        return summaries_df.copy()

    missing = summaries_df[
        (summaries_df["JavaIDCount"].fillna(0).astype(int) == 0) &
        (summaries_df["BedrockIDCount"].fillna(0).astype(int) == 0)
    ].copy()

    # Drop raw-ID junk pages: has_id_rows but no likely block IDs.
    missing = missing[
        ~(
            (missing["PageClass"] == "has_id_rows") &
            (missing["LikelyBlockIDRows"].fillna(0).astype(int) == 0)
        )
    ].copy()

    # Drop known non-actionable classes.
    missing = missing[
        ~missing["PageClass"].isin([
            "id_section_no_identifier_rows",
            "data_values_no_id_section",
            "disambiguation",
            "error",
        ])
    ].copy()

    # At this point the only actionable parser/fetch suspects are no_data_values.
    missing = missing[missing["PageClass"] == "no_data_values"].copy()

    # Drop official-wiki broad-category noise.
    missing = missing[
        ~missing["PageTitle"].astype(str).apply(should_exclude_page_title)
    ].copy()

    cols = [
        "PageTitle", "PageURL", "PageClass",
        "RawIDRows", "LikelyBlockIDRows",
        "RawStateRows",
        "HasDataValues", "HasIDSection", "HasBlockStatesSection",
        "Status", "Categories"
    ]

    cols = [c for c in cols if c in missing.columns]
    sort_cols = [c for c in ["PageClass", "PageTitle"] if c in missing.columns]
    return missing[cols].sort_values(sort_cols)


def print_missing_both_ids(summaries_df: pd.DataFrame):
    missing = get_missing_both_ids_df(summaries_df)

    print("\n==============================")
    print("FILTERED REAL / PARSER-SUSPECT MISSING PAGES")
    print("==============================")

    for _, row in missing.iterrows():
        print(
            f"{row.get('PageTitle', '')} | {row.get('PageURL', '')} | "
            f"class={row.get('PageClass', '')} | "
            f"rawIDs={row.get('RawIDRows', '')} | "
            f"likelyIDs={row.get('LikelyBlockIDRows', '')} | "
            f"states={row.get('RawStateRows', '')}"
        )

    print(f"\nTOTAL FILTERED SUSPECTS: {len(missing)} / {len(summaries_df)}")


def try_fandom_for_missing_suspects(
    api: WikiAPI,
    summaries: List[Dict[str, object]],
    id_frames: List[pd.DataFrame],
    state_frames: List[pd.DataFrame],
):
    """
    Final-pass fallback for official-first mode:
      1. Look at the current filtered MissingBothIDs suspect list.
      2. For just those pages, try Fandom API parse.
      3. If it recovers IDs/states/data-values, update the summary.
    """
    summaries_df = pd.DataFrame(summaries)
    suspects = get_missing_both_ids_df(summaries_df)

    if suspects.empty:
        print("\nFANDOM FALLBACK: no suspects")
        return

    print("\n==============================")
    print("FANDOM FALLBACK FOR FILTERED SUSPECTS")
    print("==============================")

    summary_index_by_title = {
        str(s.get("PageTitle", "")): i
        for i, s in enumerate(summaries)
    }

    for _, suspect in suspects.iterrows():
        title = str(suspect.get("PageTitle", ""))
        if not title:
            continue

        try:
            html, source = api.fetch_fandom_api_page_html(title)
            url = page_url(title)

            id_df, states_df, recovered_summary = parse_page(html, title, url)
            original_index = summary_index_by_title.get(title)

            categories = ""
            if original_index is not None:
                categories = summaries[original_index].get("Categories", "")

            recovered_summary["FetchSource"] = source
            recovered_summary["Categories"] = categories
            recovered_summary["Status"] = "OK_FANDOM_FALLBACK"
            recovered_summary["OriginalOfficialPageURL"] = official_wiki_page_url(title)

            old_java = 0
            old_bedrock = 0
            if original_index is not None:
                old = summaries[original_index]
                old_java = int(old.get("JavaIDCount", 0) or 0)
                old_bedrock = int(old.get("BedrockIDCount", 0) or 0)

            new_java = int(recovered_summary.get("JavaIDCount", 0) or 0)
            new_bedrock = int(recovered_summary.get("BedrockIDCount", 0) or 0)

            if original_index is not None and (
                new_java > 0 or
                new_bedrock > 0 or
                recovered_summary.get("HasDataValues", False)
            ):
                summaries[original_index] = recovered_summary
                id_frames.append(id_df)
                state_frames.append(states_df)
                write_page_xlsx(title, id_df, states_df, recovered_summary)

                print(
                    f"FANDOM RECOVERED {title}: "
                    f"java {old_java}->{new_java} "
                    f"bedrock {old_bedrock}->{new_bedrock} "
                    f"rawID={recovered_summary.get('RawIDRows', 0)} "
                    f"state={recovered_summary.get('RawStateRows', 0)}"
                )
            else:
                print(f"NO FANDOM RECOVERY {title}: still no IDs/data values")

        except Exception as e:
            print(f"FANDOM FALLBACK FAILED {title}: {e}")

def write_combined_outputs(
    page_index_df: pd.DataFrame,
    summaries_df: pd.DataFrame,
    all_ids_df: pd.DataFrame,
    all_states_df: pd.DataFrame,
):
    missing_both_df = get_missing_both_ids_df(summaries_df)

    drop_titles = set(
        summaries_df[
            (
                (summaries_df["JavaIDCount"].fillna(0).astype(int) == 0) &
                (summaries_df["BedrockIDCount"].fillna(0).astype(int) == 0)
            )
            |
            (
                (summaries_df["JavaIDCount"].fillna(0).astype(int) > 0) &
                (summaries_df["BedrockIDCount"].fillna(0).astype(int) == 0)
            )
        ]["PageTitle"].astype(str)
    )

    final_summaries_df = summaries_df[
        ~summaries_df["PageTitle"].astype(str).isin(drop_titles)
    ].copy()

    dropped_pages_df = summaries_df[
        summaries_df["PageTitle"].astype(str).isin(drop_titles)
    ].copy()

    final_ids_df = all_ids_df[
        ~all_ids_df["PageTitle"].astype(str).isin(drop_titles)
    ].copy() if "PageTitle" in all_ids_df.columns else all_ids_df.copy()

    final_states_df = all_states_df[
        ~all_states_df["PageTitle"].astype(str).isin(drop_titles)
    ].copy() if "PageTitle" in all_states_df.columns else all_states_df.copy()

    likely_ids_df = (
        final_ids_df[final_ids_df["IsLikelyBlockID"] == True].copy()
        if "IsLikelyBlockID" in final_ids_df.columns
        else pd.DataFrame()
    )

    useful_summaries_df = final_summaries_df[
        final_summaries_df.apply(is_useful_resource_page, axis=1)
    ].copy() if not final_summaries_df.empty else pd.DataFrame()

    ignored_summaries_df = final_summaries_df[
        ~final_summaries_df.apply(is_useful_resource_page, axis=1)
    ].copy() if not final_summaries_df.empty else pd.DataFrame()

    bedrock_only_df = final_summaries_df[
        (final_summaries_df["JavaIDCount"].fillna(0).astype(int) == 0) &
        (final_summaries_df["BedrockIDCount"].fillna(0).astype(int) > 0)
    ].copy() if not final_summaries_df.empty else pd.DataFrame()

    page_index_df.to_excel(PAGES_INDEX_XLSX_PATH, index=False)

    with pd.ExcelWriter(COMBINED_XLSX_PATH, engine="openpyxl") as writer:
        final_summaries_df.to_excel(writer, sheet_name="PageSummaries", index=False)
        useful_summaries_df.to_excel(writer, sheet_name="UsefulResourcePages", index=False)
        ignored_summaries_df.to_excel(writer, sheet_name="IgnoredPages", index=False)
        dropped_pages_df.to_excel(writer, sheet_name="DroppedPages", index=False)
        missing_both_df.to_excel(writer, sheet_name="MissingBothIDs", index=False)
        bedrock_only_df.to_excel(writer, sheet_name="BedrockOnlyBlocks", index=False)
        page_index_df.to_excel(writer, sheet_name="PageIndex", index=False)
        likely_ids_df.to_excel(writer, sheet_name="LikelyBlockIDs", index=False)
        final_ids_df.to_excel(writer, sheet_name="AllRawIDTables", index=False)
        final_states_df.to_excel(writer, sheet_name="AllRawBlockStates", index=False)

    likely_ids_df.to_csv(IDS_FLAT_CSV_PATH, index=False)
    final_states_df.to_csv(STATES_FLAT_CSV_PATH, index=False)
    final_summaries_df.to_csv(STATUS_CSV_PATH, index=False)
    missing_both_df.to_csv(MISSING_BOTH_CSV_PATH, index=False)

    autosize_excel_columns(PAGES_INDEX_XLSX_PATH)
    autosize_excel_columns(COMBINED_XLSX_PATH)

    write_resolved_block_mappings_workbook(likely_ids_df, final_states_df)

def print_java_only_blocks(summaries_df: pd.DataFrame):
    java_only = summaries_df[
        (summaries_df["JavaIDCount"].fillna(0).astype(int) > 0) &
        (summaries_df["BedrockIDCount"].fillna(0).astype(int) == 0)
    ].copy()

    # Keep this report useful. Java-only joke/test/update pages are noise.
    java_only = java_only[
        ~java_only["PageTitle"].astype(str).apply(should_exclude_java_only_report_title)
    ].copy()

    print("\n==============================")
    print("BLOCKS WITH JAVA IDS BUT NO BEDROCK IDS")
    print("==============================")

    for _, row in java_only.iterrows():
        print(
            f"{row.get('PageTitle', '')} | {row.get('PageURL', '')} | "
            f"java={row.get('JavaIDCount', 0)} bedrock=0"
        )

    print(f"\nTOTAL JAVA-ONLY BLOCKS: {len(java_only)} / {len(summaries_df)}")


def build_page_index(api: WikiAPI, categories: List[str]) -> pd.DataFrame:
    rows = []

    for category in categories:
        print(f"FETCH OFFICIAL CATEGORY: {category}")
        try:
            rows.extend(api.fetch_category_members(category, api_url=OFFICIAL_API_URL))
        except Exception as e:
            print(f"  WARN: official category failed {category}: {e}")
            print(f"  FALLBACK FANDOM CATEGORY: {category}")
            try:
                rows.extend(api.fetch_category_members(category, api_url=API_URL))
            except Exception as e2:
                print(f"  WARN: fandom category failed {category}: {e2}")

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["Title", "PageURL", "Categories", "SourceCategoryCount", "SourceWikis"])

    # Belt-and-suspenders filter after concatenating categories.
    df = df[~df["Title"].astype(str).apply(should_exclude_page_title)].copy()

    grouped = []
    for title, subset in df.groupby("Title"):
        source_wikis = sorted(set(subset.get("SourceWiki", pd.Series(dtype=str)).astype(str).tolist()))
        primary_url = official_wiki_page_url(title) if "official" in source_wikis else page_url(title)

        grouped.append({
            "Title": title,
            "PageURL": primary_url,
            "Categories": "\n".join(sorted(set(subset["Category"].astype(str).tolist()))),
            "SourceCategoryCount": len(set(subset["Category"].astype(str).tolist())),
            "SourceWikis": "\n".join(source_wikis),
        })

    return pd.DataFrame(grouped).sort_values("Title").reset_index(drop=True)




# ------------------------------------------------------------
# Authoritative mapping rules pipeline
# ------------------------------------------------------------

RULES_JSON_PATH = ROOT_OUTPUT_DIR / "block_mapping_rules.json"
RULES_REPORT_XLSX_PATH = ROOT_OUTPUT_DIR / "block_mapping_rules_report.xlsx"

DEFAULT_BLOCK_MAPPINGS_CSV_PATH = ROOT_OUTPUT_DIR / "block_mappings.csv"


def _cm_norm_text(value) -> str:
    if value is None:
        return ""
    s = str(value).replace("\ufeff", "").strip()
    if s.lower() in {"nan", "none", "null"}:
        return ""
    return s


def _cm_norm_id(value) -> str:
    s = _cm_norm_text(value)
    if not s or s == "—":
        return ""
    return s if ":" in s else f"minecraft:{s}"


def _cm_short_id(value) -> str:
    s = _cm_norm_id(value)
    if s.startswith("minecraft:"):
        return s.split("minecraft:", 1)[1]
    return s


def _cm_parse_bool(value) -> bool:
    return _cm_norm_text(value).lower() in {"1", "true", "yes", "y"}


def _cm_parse_state_json(value) -> Dict[str, str]:
    """
    Spreadsheet-friendly state parser.

    Supports:
      {}
      {"color":"gray"}
      color=gray;foo=bar
      color: gray; foo: bar
    """
    s = _cm_norm_text(value)
    if not s or s in {"{}", "[]"}:
        return {}

    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return {
                _cm_norm_text(k): _cm_norm_text(v)
                for k, v in parsed.items()
                if _cm_norm_text(k)
            }
    except Exception:
        pass

    out: Dict[str, str] = {}
    for part in re.split(r"[;\n]+", s):
        part = part.strip().strip("{}")
        if not part:
            continue

        if "=" in part:
            k, v = part.split("=", 1)
        elif ":" in part:
            k, v = part.split(":", 1)
        else:
            continue

        k = _cm_norm_text(k).strip("\"'")
        v = _cm_norm_text(v).strip("\"'")
        if k:
            out[k] = v

    return out


def _cm_json_dumps(obj) -> str:
    return json.dumps(obj or {}, sort_keys=True, ensure_ascii=False)


def _cm_load_mapping_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"Mapping table does not exist: {path}")

    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        xlsx = pd.ExcelFile(path)
        sheet = "ResolvedBlockMappings" if "ResolvedBlockMappings" in xlsx.sheet_names else xlsx.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet)
    else:
        df = pd.read_csv(path)

    df = df.fillna("")
    df.columns = [_cm_norm_text(c) for c in df.columns]

    required = {
        "JavaID",
        "JavaShortName",
        "MappingType",
        "BedrockOverride",
        "BedrockID",
        "BedrockShortName",
        "RequiredBedrockStatesJSON",
    }

    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Mapping table missing required columns {sorted(missing)}. Actual columns: {list(df.columns)}")

    return df


def _cm_load_resolved_generated_sheet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"Generated resolved mappings workbook does not exist: {path}")

    xlsx = pd.ExcelFile(path)
    sheet = "ResolvedBlockMappings" if "ResolvedBlockMappings" in xlsx.sheet_names else xlsx.sheet_names[0]
    df = pd.read_excel(path, sheet_name=sheet).fillna("")
    df.columns = [_cm_norm_text(c) for c in df.columns]

    required = {
        "JavaID",
        "JavaShortName",
        "BedrockID",
        "BedrockShortName",
        "RequiredBedrockStatesJSON",
        "SourcePage",
    }

    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Generated resolved sheet missing required columns {sorted(missing)}. Actual columns: {list(df.columns)}")

    return df


def _cm_dedupe_list(values: Iterable[str]) -> List[str]:
    out = []
    seen = set()
    for v in values:
        v = _cm_norm_text(v)
        if not v or v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def _cm_extract_color(short_name: str) -> str:
    s = _cm_norm_text(short_name)
    for color in COLOR_PREFIXES:
        if s == color or s.startswith(color + "_"):
            return color
    return ""


def _cm_extract_wood(short_name: str) -> str:
    s = _cm_norm_text(short_name)
    for wood in WOOD_PREFIXES:
        if s == wood or s.startswith(wood + "_"):
            return wood
    return ""


def _cm_rule_token_from_row(row: Dict[str, object]) -> str:
    """
    Returns the rule source token used to group extra Bedrock rows back to a
    Java mapping family.

    In your edited CSV, rows that add Bedrock-only variants often leave JavaID
    blank and put the source short name in JavaShortName, e.g.
        JavaShortName=andesite_slab
        BedrockOverride=minecraft:andesite_double_slab
    """
    java_short = _cm_norm_text(row.get("JavaShortName", ""))
    java_id = _cm_norm_id(row.get("JavaID", ""))
    bedrock_override = _cm_norm_id(row.get("BedrockOverride", ""))
    bedrock_id = _cm_norm_id(row.get("BedrockID", ""))

    if java_short:
        return java_short
    if java_id:
        return _cm_short_id(java_id)
    if bedrock_override:
        return _cm_short_id(bedrock_override)
    if bedrock_id:
        return _cm_short_id(bedrock_id)
    return ""


def compile_block_mapping_rules(
    edited_mapping_table_path: str,
    output_rules_path: str | None = None,
    output_report_path: str | None = None,
):
    """
    Compile the manually edited ResolvedBlockMappings CSV/XLSX into a stable
    rules JSON artifact.

    The rules file intentionally stores both:
      - explicit mappings keyed by JavaID
      - mapping-type rows / BedrockOverride rows that create extra Bedrock variants
      - Bedrock-only rows keyed by BedrockID

    This means next scrape can regenerate the same raw sheet, and the same
    authored rules can be reapplied without redoing manual edits.
    """
    mapping_path = Path(edited_mapping_table_path)

    if output_rules_path is None:
        output_rules_path = str(RULES_JSON_PATH)
    if output_report_path is None:
        output_report_path = str(RULES_REPORT_XLSX_PATH)

    output_rules_path = Path(output_rules_path)
    output_report_path = Path(output_report_path)

    df = _cm_load_mapping_table(mapping_path)

    rules = {
        "version": 1,
        "source": str(mapping_path),
        "explicit_by_java_id": {},
        "bedrock_only_by_bedrock_id": {},
        "extras_by_source_java_short": {},
        "mapping_type_rows": [],
    }

    report_rows = []

    for index, row in df.iterrows():
        r = {c: row.get(c, "") for c in df.columns}

        java_id = _cm_norm_id(r.get("JavaID", ""))
        java_short = _cm_norm_text(r.get("JavaShortName", "")) or _cm_short_id(java_id)
        mapping_type = _cm_norm_text(r.get("MappingType", ""))
        bedrock_override = _cm_norm_id(r.get("BedrockOverride", ""))
        bedrock_id = _cm_norm_id(r.get("BedrockID", ""))
        bedrock_short = _cm_norm_text(r.get("BedrockShortName", "")) or _cm_short_id(bedrock_override or bedrock_id)
        states = _cm_parse_state_json(r.get("RequiredBedrockStatesJSON", ""))
        source_page = _cm_norm_text(r.get("SourcePage", ""))
        reason = _cm_norm_text(r.get("Reason", ""))
        needs_review = _cm_parse_bool(r.get("NeedsManualReview", ""))

        effective_bedrock_id = bedrock_override or bedrock_id
        source_token = _cm_rule_token_from_row(r)

        record = {
            "row_index": int(index),
            "java_id": java_id,
            "java_short": java_short,
            "mapping_type": mapping_type,
            "bedrock_override": bedrock_override,
            "bedrock_id": bedrock_id,
            "effective_bedrock_id": effective_bedrock_id,
            "bedrock_short": bedrock_short or _cm_short_id(effective_bedrock_id),
            "states": states,
            "source_page": source_page,
            "needs_review": needs_review,
            "reason": reason,
        }

        action = ""

        if java_id:
            # Primary explicit mapping row.
            rules["explicit_by_java_id"][java_id] = record
            action = "explicit_by_java_id"

        if effective_bedrock_id and not java_id:
            # Extra Bedrock rows or true Bedrock-only rows.
            if source_token:
                rules["extras_by_source_java_short"].setdefault(source_token, []).append(record)
                action = "extra_by_source_java_short"
            else:
                rules["bedrock_only_by_bedrock_id"][effective_bedrock_id] = record
                action = "bedrock_only_by_bedrock_id"

        if mapping_type:
            rules["mapping_type_rows"].append(record)
            if not action:
                action = "mapping_type_only"

        report_rows.append({
            "RowIndex": index,
            "Action": action,
            "JavaID": java_id,
            "JavaShortName": java_short,
            "MappingType": mapping_type,
            "BedrockOverride": bedrock_override,
            "BedrockID": bedrock_id,
            "EffectiveBedrockID": effective_bedrock_id,
            "RequiredBedrockStatesJSON": _cm_json_dumps(states),
            "SourceToken": source_token,
            "NeedsManualReview": needs_review,
            "Reason": reason,
        })

    output_rules_path.parent.mkdir(parents=True, exist_ok=True)
    with output_rules_path.open("w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2, ensure_ascii=False, sort_keys=True)

    report_df = pd.DataFrame(report_rows)
    with pd.ExcelWriter(output_report_path, engine="openpyxl") as writer:
        report_df.to_excel(writer, sheet_name="CompiledRules", index=False)
        pd.DataFrame([
            {"Metric": "explicit_by_java_id", "Value": len(rules["explicit_by_java_id"])},
            {"Metric": "bedrock_only_by_bedrock_id", "Value": len(rules["bedrock_only_by_bedrock_id"])},
            {"Metric": "extras_source_keys", "Value": len(rules["extras_by_source_java_short"])},
            {"Metric": "mapping_type_rows", "Value": len(rules["mapping_type_rows"])},
        ]).to_excel(writer, sheet_name="Summary", index=False)

    autosize_excel_columns(output_report_path)

    print(f"WROTE {output_rules_path}")
    print(f"WROTE {output_report_path}")
    print(f"explicit_by_java_id={len(rules['explicit_by_java_id'])}")
    print(f"bedrock_only_by_bedrock_id={len(rules['bedrock_only_by_bedrock_id'])}")
    print(f"extras_source_keys={len(rules['extras_by_source_java_short'])}")
    print(f"mapping_type_rows={len(rules['mapping_type_rows'])}")

    return rules


def _cm_load_rules(path: Path) -> Dict[str, object]:
    if not path.exists():
        raise RuntimeError(f"Rules file does not exist: {path}")

    with path.open("r", encoding="utf-8") as f:
        rules = json.load(f)

    for key in ["explicit_by_java_id", "bedrock_only_by_bedrock_id", "extras_by_source_java_short", "mapping_type_rows"]:
        rules.setdefault(key, {} if key != "mapping_type_rows" else [])

    return rules


def _cm_load_existing_resources(path: Path) -> Tuple[dict, List[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    blocks = data.get("blocks", [])
    if not isinstance(blocks, list):
        raise RuntimeError(f"{path} does not contain blocks[]")
    return data, blocks


def _cm_existing_indexes_and_colors(blocks: List[dict]) -> Tuple[set, set, int]:
    used_indexes = set()
    used_colors = set()
    max_index = -1

    for block in blocks:
        idx = None
        try:
            idx = int(str(block.get("blockindex", "")).strip())
        except Exception:
            idx = None

        if idx is not None and 0 <= idx < 65535:
            used_indexes.add(idx)
            max_index = max(max_index, idx)

        color = _cm_norm_text(block.get("color", ""))
        if color:
            used_colors.add(color)

    return used_indexes, used_colors, max_index


def _cm_transparent_blue_color(index: int, used_colors: set) -> str:
    """
    Generated fallback color for ResourcesNew-only blocks.
    Alpha stays 0; hue stays blue-ish. This should never replace artist colors.
    """
    seed = max(0, index)
    for attempt in range(65535):
        n = seed + attempt
        r = 0x10 + ((n >> 8) & 0x1F)
        g = 0x40 + (n & 0x3F)
        b = 0xFF
        color = f"#{r:02x}{g:02x}{b:02x}"
        if color not in used_colors:
            used_colors.add(color)
            return color
    return "#1040ff"


def _cm_next_index(start: int, used_indexes: set) -> int:
    idx = max(0, start)
    while idx in used_indexes and idx < 65535:
        idx += 1
    if idx >= 65535:
        raise RuntimeError("No free blockindex below 65535")
    used_indexes.add(idx)
    return idx


def _cm_aliases_for(java_id: str, bedrock_id: str) -> List[str]:
    return _cm_dedupe_list([
        bedrock_id,
        _cm_short_id(bedrock_id),
        java_id,
        _cm_short_id(java_id),
    ])


def _cm_state_defs_for_page(states_by_page: dict, source_page: str, edition: str) -> List[dict]:
    page = states_by_page.get(source_page, {})
    vals = page.get(edition, [])
    return vals if isinstance(vals, list) else []


def _cm_allowed_bedrock_states(states_by_page: dict, source_page: str) -> List[dict]:
    allowed = []
    for s in _cm_state_defs_for_page(states_by_page, source_page, "bedrock"):
        if not isinstance(s, dict):
            continue
        allowed.append({
            "name": _cm_norm_text(s.get("name", "")),
            "type": _cm_norm_text(s.get("type", "")),
            "valid_values": _cm_norm_text(s.get("valid_values", "")),
            "description": _cm_norm_text(s.get("description", "")),
        })
    return allowed


def _cm_make_resource_new_block(
    *,
    name: str,
    minecraft_id: str,
    bedrock_id: str,
    states: Dict[str, str],
    source_page: str,
    mapping_type: str,
    resolution_source: str,
    states_by_page: dict,
    existing_block: Optional[dict],
    used_indexes: set,
    used_colors: set,
    next_index_box: List[int],
) -> dict:
    minecraft_id = _cm_norm_id(minecraft_id)
    bedrock_id = _cm_norm_id(bedrock_id) or minecraft_id
    name = _cm_norm_text(name) or _cm_short_id(minecraft_id)

    if existing_block is not None:
        out = {
            "name": existing_block.get("name", name),
            "minecraft_id": minecraft_id,
        }
    else:
        idx = _cm_next_index(next_index_box[0], used_indexes)
        next_index_box[0] = idx + 1
        out = {
            "name": name,
            "color": _cm_transparent_blue_color(idx, used_colors),
            "alpha": 0,
            "path": "",
            "ground": 1,
            "template": "",
            "blockstate": "",
            "minecraft_id": minecraft_id,
            "blockindex": str(idx),
            "aliases": [],
        }

    out["bedrock_id"] = bedrock_id
    out["bedrock_aliases"] = _cm_aliases_for(minecraft_id, bedrock_id)

    if states:
        out["bedrock_states"] = states

    allowed = _cm_allowed_bedrock_states(states_by_page, source_page)

    out["export"] = {
        "defaults": states,
        "conversion_mode": "",
        "allowed_bedrock_states": allowed,
        "state_rules": [],
        "strip_java_states": [],
        "wiki_java_notes": "",
        "wiki_bedrock_notes": "",
        "wiki_notes": "",
        "aux_state_examples": [],
        "analysis": {
            "classification": "authoritative_block_mapping",
            "resolution_source": resolution_source,
            "family_id": mapping_type,
            "family_signature": "",
            "manual_override": True,
        },
        "wiki_source": {
            "page_title": source_page,
            "java_id": minecraft_id,
            "bedrock_id": bedrock_id,
            "unrolled": True,
        },
    }

    return out


def build_resources_new_from_rules(
    rules_path: str,
    generated_resolved_mappings_xlsx_path: str,
    states_csv_path: str,
    current_resources_path: str,
    output_resources_new_path: str | None = None,
    output_report_xlsx_path: str | None = None,
    output_report_json_path: str | None = None,
):
    """
    Final deterministic generator.

    Inputs:
      - compiled block_mapping_rules.json
      - generated minecraft_wiki_resolved_block_mappings.xlsx
      - generated minecraft_wiki_block_states_flat.csv
      - current Resources.json

    Output:
      - ResourcesNew.json, block-only augmentation file
    """
    rules_path = Path(rules_path)
    generated_path = Path(generated_resolved_mappings_xlsx_path)
    states_path = Path(states_csv_path)
    current_resources_path = Path(current_resources_path)

    if output_resources_new_path is None:
        output_resources_new_path = str(current_resources_path.with_name("ResourcesNew.json"))
    if output_report_xlsx_path is None:
        output_report_xlsx_path = str(current_resources_path.with_name("ResourcesNew.authoritative_report.xlsx"))
    if output_report_json_path is None:
        output_report_json_path = str(current_resources_path.with_name("ResourcesNew.authoritative_report.json"))

    output_resources_new_path = Path(output_resources_new_path)
    output_report_xlsx_path = Path(output_report_xlsx_path)
    output_report_json_path = Path(output_report_json_path)

    rules = _cm_load_rules(rules_path)
    generated_df = _cm_load_resolved_generated_sheet(generated_path)
    states_df = _load_wiki_states(str(states_path))
    states_by_page = _build_state_map(states_df)

    _, existing_blocks = _cm_load_existing_resources(current_resources_path)

    old_by_java_short = {}
    old_by_bedrock_short = {}
    for block in existing_blocks:
        java_short = _cm_short_id(block.get("minecraft_id", ""))
        bedrock_short = _cm_short_id(block.get("bedrock_id", ""))
        if java_short:
            old_by_java_short[java_short] = block
        if bedrock_short:
            old_by_bedrock_short[bedrock_short] = block

    used_indexes, used_colors, max_index = _cm_existing_indexes_and_colors(existing_blocks)
    next_index_box = [max_index + 1]

    explicit_by_java_id = rules.get("explicit_by_java_id", {})
    extras_by_source_java_short = rules.get("extras_by_source_java_short", {})
    bedrock_only_by_bedrock_id = rules.get("bedrock_only_by_bedrock_id", {})

    out_blocks = []
    seen_keys = set()
    report_rows = []

    def emit_block(record: dict, source_generated_row: dict | None, existing_block: dict | None, source_kind: str):
        java_id = _cm_norm_id(record.get("java_id", ""))
        bedrock_id = _cm_norm_id(record.get("effective_bedrock_id", "")) or _cm_norm_id(record.get("bedrock_id", ""))
        java_short = _cm_norm_text(record.get("java_short", "")) or _cm_short_id(java_id)
        bedrock_short = _cm_norm_text(record.get("bedrock_short", "")) or _cm_short_id(bedrock_id)
        states = record.get("states", {})
        if not isinstance(states, dict):
            states = _cm_parse_state_json(states)

        if not java_id and bedrock_id:
            # Bedrock-only block: use Bedrock ID as minecraft_id.
            java_id = bedrock_id
            java_short = bedrock_short

        if not java_id:
            return

        key = (java_id, bedrock_id, _cm_json_dumps(states), source_kind)
        if key in seen_keys:
            return
        seen_keys.add(key)

        source_page = _cm_norm_text(record.get("source_page", ""))
        if source_generated_row and not source_page:
            source_page = _cm_norm_text(source_generated_row.get("SourcePage", ""))

        block = _cm_make_resource_new_block(
            name=java_short or bedrock_short,
            minecraft_id=java_id,
            bedrock_id=bedrock_id or java_id,
            states=states,
            source_page=source_page,
            mapping_type=_cm_norm_text(record.get("mapping_type", "")),
            resolution_source=source_kind,
            states_by_page=states_by_page,
            existing_block=existing_block,
            used_indexes=used_indexes,
            used_colors=used_colors,
            next_index_box=next_index_box,
        )

        out_blocks.append(block)

        report_rows.append({
            "SourceKind": source_kind,
            "JavaID": java_id,
            "BedrockID": bedrock_id or java_id,
            "BedrockStatesJSON": _cm_json_dumps(states),
            "ExistingBlock": existing_block is not None,
            "OutputHasBlockIndex": "blockindex" in block,
            "OutputBlockIndex": block.get("blockindex", ""),
            "OutputColor": block.get("color", ""),
            "MappingType": _cm_norm_text(record.get("mapping_type", "")),
            "SourcePage": source_page,
        })

    # 1. Generated sheet establishes the current universe of rows.
    for _, row in generated_df.iterrows():
        row_dict = row.to_dict()
        java_id = _cm_norm_id(row_dict.get("JavaID", ""))
        java_short = _cm_norm_text(row_dict.get("JavaShortName", "")) or _cm_short_id(java_id)

        if not java_id:
            bedrock_id = _cm_norm_id(row_dict.get("BedrockID", ""))
            if bedrock_id and bedrock_id in bedrock_only_by_bedrock_id:
                record = bedrock_only_by_bedrock_id[bedrock_id]
                existing = old_by_bedrock_short.get(_cm_short_id(bedrock_id))
                emit_block(record, row_dict, existing, "rules_bedrock_only_from_generated")
            continue

        record = explicit_by_java_id.get(java_id)
        if record is None:
            # No authored rule: do not guess. Preserve failure in report only.
            report_rows.append({
                "SourceKind": "missing_rule_for_generated_row",
                "JavaID": java_id,
                "BedrockID": _cm_norm_id(row_dict.get("BedrockID", "")),
                "BedrockStatesJSON": _cm_norm_text(row_dict.get("RequiredBedrockStatesJSON", "")),
                "ExistingBlock": java_short in old_by_java_short,
                "OutputHasBlockIndex": False,
                "OutputBlockIndex": "",
                "OutputColor": "",
                "MappingType": "",
                "SourcePage": _cm_norm_text(row_dict.get("SourcePage", "")),
            })
            continue

        existing = old_by_java_short.get(java_short)
        emit_block(record, row_dict, existing, "rules_explicit_from_generated")

        # 2. Authored extras tied to this Java short name, e.g. double slabs,
        # lit variants, wall/standing banners, light levels, etc.
        for extra in extras_by_source_java_short.get(java_short, []):
            extra_bedrock = _cm_norm_id(extra.get("effective_bedrock_id", "")) or _cm_norm_id(extra.get("bedrock_id", ""))
            extra_existing = old_by_bedrock_short.get(_cm_short_id(extra_bedrock))
            emit_block(extra, row_dict, extra_existing, "rules_extra_for_generated_java_short")

    # 3. Standalone Bedrock-only records that were not attached to a generated row.
    for bedrock_id, record in bedrock_only_by_bedrock_id.items():
        bedrock_id = _cm_norm_id(bedrock_id)
        key_prefix = (bedrock_id, bedrock_id)
        already = any(row.get("JavaID") == bedrock_id and row.get("BedrockID") == bedrock_id for row in report_rows)
        if already:
            continue

        existing = old_by_bedrock_short.get(_cm_short_id(bedrock_id))
        emit_block(record, None, existing, "rules_standalone_bedrock_only")

    output = {"blocks": out_blocks}

    backup_path = output_resources_new_path.with_suffix(output_resources_new_path.suffix + ".bak")
    if output_resources_new_path.exists() and not backup_path.exists():
        shutil.copy2(output_resources_new_path, backup_path)

    with output_resources_new_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    report = {
        "rules_path": str(rules_path),
        "generated_resolved_mappings_xlsx_path": str(generated_path),
        "states_csv_path": str(states_path),
        "current_resources_path": str(current_resources_path),
        "output_resources_new_path": str(output_resources_new_path),
        "existing_block_count": len(existing_blocks),
        "generated_mapping_rows": len(generated_df),
        "resources_new_block_count": len(out_blocks),
        "report_rows": report_rows,
    }

    with output_report_json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    report_df = pd.DataFrame(report_rows)
    with pd.ExcelWriter(output_report_xlsx_path, engine="openpyxl") as writer:
        report_df.to_excel(writer, sheet_name="Rows", index=False)
        pd.DataFrame([
            {"Metric": "existing_block_count", "Value": len(existing_blocks)},
            {"Metric": "generated_mapping_rows", "Value": len(generated_df)},
            {"Metric": "resources_new_block_count", "Value": len(out_blocks)},
            {"Metric": "missing_rule_for_generated_row", "Value": int((report_df["SourceKind"] == "missing_rule_for_generated_row").sum()) if not report_df.empty else 0},
            {"Metric": "new_blocks_with_index", "Value": int(report_df["OutputHasBlockIndex"].sum()) if not report_df.empty and "OutputHasBlockIndex" in report_df else 0},
        ]).to_excel(writer, sheet_name="Summary", index=False)

    autosize_excel_columns(output_report_xlsx_path)

    print(f"WROTE {output_resources_new_path}")
    print(f"WROTE {output_report_xlsx_path}")
    print(f"WROTE {output_report_json_path}")
    if backup_path.exists():
        print(f"BACKUP {backup_path}")
    print(f"resources_new_block_count={len(out_blocks)}")
    print(f"generated_mapping_rows={len(generated_df)}")
    print(f"existing_block_count={len(existing_blocks)}")
    if not report_df.empty:
        print(report_df["SourceKind"].value_counts().to_string())

    return output, report


def run_authoritative_resources_pipeline(
    edited_mapping_table_path: str,
    generated_resolved_mappings_xlsx_path: str = str(RESOLVED_MAPPINGS_XLSX_PATH),
    states_csv_path: str = str(STATES_FLAT_CSV_PATH),
    current_resources_path: str = "CinterWebApp/static/Assets/CraftMaster/26.1/Resources.json",
    rules_path: str = str(RULES_JSON_PATH),
):
    compile_block_mapping_rules(
        edited_mapping_table_path=edited_mapping_table_path,
        output_rules_path=rules_path,
    )

    return build_resources_new_from_rules(
        rules_path=rules_path,
        generated_resolved_mappings_xlsx_path=generated_resolved_mappings_xlsx_path,
        states_csv_path=states_csv_path,
        current_resources_path=current_resources_path,
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-refresh-html", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resonly", type=int, default=0)
    parser.add_argument(
        "--build-rules-from",
        default="",
        help="Edited ResolvedBlockMappings CSV/XLSX. Compiles block_mapping_rules.json.",
    )
    parser.add_argument(
        "--resourcesnew-from-rules",
        action="store_true",
        help="Generate ResourcesNew.json from compiled rules + generated resolved mapping workbook + blockstates.",
    )
    parser.add_argument(
        "--rules-path",
        default=str(RULES_JSON_PATH),
        help="Path to compiled block_mapping_rules.json.",
    )
    parser.add_argument(
        "--resolved-mappings-xlsx",
        default=str(RESOLVED_MAPPINGS_XLSX_PATH),
        help="Generated minecraft_wiki_resolved_block_mappings.xlsx.",
    )
    parser.add_argument("--sleep-seconds", type=float, default=0.10)
    parser.add_argument(
        "--categories",
        nargs="*",
        default=DEFAULT_CATEGORIES,
        help="MediaWiki categories to enumerate. Default: broad block categories.",
    )
    args = parser.parse_args()

    if args.build_rules_from:
        compile_block_mapping_rules(
            edited_mapping_table_path=args.build_rules_from,
            output_rules_path=args.rules_path,
        )

    if args.resourcesnew_from_rules:
        build_resources_new_from_rules(
            rules_path=args.rules_path,
            generated_resolved_mappings_xlsx_path=args.resolved_mappings_xlsx,
            states_csv_path=str(STATES_FLAT_CSV_PATH),
            current_resources_path="CinterWebApp/static/Assets/CraftMaster/26.1/Resources.json",
        )
        return

    if(args.resonly):
        ids_df = _load_wiki_ids(COMBINED_XLSX_PATH)
        states_df = _load_wiki_states(STATES_FLAT_CSV_PATH)
        write_resolved_block_mappings_workbook(ids_df, states_df)

        build_resources_new_json_from_wiki_outputs(
            combined_xlsx_path=COMBINED_XLSX_PATH,
            states_csv_path=STATES_FLAT_CSV_PATH,
            current_resources_path="CinterWebApp/static/Assets/CraftMaster/26.1/Resources.json",
        )
        return

    api = WikiAPI(force_refresh_html=args.force_refresh_html, sleep_seconds=args.sleep_seconds)

    page_index_df = build_page_index(api, args.categories)

    if args.limit > 0:
        page_index_df = page_index_df.head(args.limit).copy()

    print(f"PAGE COUNT: {len(page_index_df)}")

    page_index_df.to_excel(PAGES_INDEX_XLSX_PATH, index=False)
    autosize_excel_columns(PAGES_INDEX_XLSX_PATH)

    summaries: List[Dict[str, object]] = []
    id_frames: List[pd.DataFrame] = []
    state_frames: List[pd.DataFrame] = []

    for index, row in page_index_df.iterrows():
        title = row["Title"]
        url = row["PageURL"]

        try:
            html, source = api.fetch_page_html(title)
            id_df, states_df, summary = parse_page(html, title, url)

            summary["FetchSource"] = source
            summary["Categories"] = row.get("Categories", "")

            write_page_xlsx(title, id_df, states_df, summary)

            summaries.append(summary)
            id_frames.append(id_df)
            state_frames.append(states_df)

            print(
                f"[{index + 1}/{len(page_index_df)}] {title}: "
                f"java={summary['JavaIDCount']} bedrock={summary['BedrockIDCount']} "
                f"rawID={summary['RawIDRows']} likelyID={summary['LikelyBlockIDRows']} "
                f"state={summary['RawStateRows']} class={summary['PageClass']}"
            )

        except Exception as e:
            summary = {
                "PageTitle": title,
                "PageURL": url,
                "JavaIDCount": 0,
                "BedrockIDCount": 0,
                "RawIDRows": 0,
                "LikelyBlockIDRows": 0,
                "RawStateRows": 0,
                "JavaBlockIDs": "",
                "BedrockBlockIDs": "",
                "HasDataValues": False,
                "HasIDSection": False,
                "HasBlockStatesSection": False,
                "PageClass": "error",
                "FetchSource": "ERROR",
                "Categories": row.get("Categories", ""),
                "Status": f"FAILED: {e}",
            }
            summaries.append(summary)
            print(f"[{index + 1}/{len(page_index_df)}] FAILED {title}: {e}")

        if (index + 1) % 25 == 0:
            summaries_df = pd.DataFrame(summaries)
            all_ids_df = pd.concat(id_frames, ignore_index=True) if id_frames else pd.DataFrame()
            all_states_df = pd.concat(state_frames, ignore_index=True) if state_frames else pd.DataFrame()
            write_combined_outputs(page_index_df, summaries_df, all_ids_df, all_states_df)

    # Final fallback: try Fandom only for the filtered official-first no_data_values suspect list.
    summaries_df = pd.DataFrame(summaries)
    all_ids_df = pd.concat(id_frames, ignore_index=True) if id_frames else pd.DataFrame()
    all_states_df = pd.concat(state_frames, ignore_index=True) if state_frames else pd.DataFrame()

    write_combined_outputs(page_index_df, summaries_df, all_ids_df, all_states_df)
    print_missing_both_ids(summaries_df)
    print_java_only_blocks(summaries_df)

    print(f"\nWROTE {COMBINED_XLSX_PATH}")
    print(f"WROTE {PAGES_INDEX_XLSX_PATH}")
    print(f"WROTE {IDS_FLAT_CSV_PATH}")
    print(f"WROTE {STATES_FLAT_CSV_PATH}")
    print(f"WROTE {MISSING_BOTH_CSV_PATH}")
    print(f"WROTE {RESOLVED_MAPPINGS_XLSX_PATH}")

    build_resources_new_json_from_wiki_outputs(
        combined_xlsx_path=COMBINED_XLSX_PATH,
        states_csv_path=STATES_FLAT_CSV_PATH,
        current_resources_path="CinterWebApp/static/Assets/CraftMaster/26.1/Resources.json",
    )

    print("DONE")


if __name__ == "__main__":
    main()
