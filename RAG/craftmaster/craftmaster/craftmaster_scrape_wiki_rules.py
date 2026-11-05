#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CraftMaster ResourcesNew final rule engine.

This script replaces ONLY the rules -> ResourcesNew phase.
It intentionally does not scrape wiki pages.

Expected repo-root usage:

  python CinterServer/cinter/craftmaster/craftmaster_scrape_wiki_rules.py \
    --build-rules-from CinterWebApp/static/Assets/CraftMaster/BlockMappings/wiki_xlsx_official_first_filtered/block_mappings.csv

Optional compatibility flag accepted and ignored:
  --resourcesnew-from-rules

Inputs, resolved from --build-rules-from:
  <mapping-dir>/block_mappings.csv
  <mapping-dir>/minecraft_wiki_resolved_block_mappings.xlsx
  <mapping-dir>/minecraft_wiki_block_states_flat.csv   optional
  CinterWebApp/static/Assets/CraftMaster/26.1/Resources.json

Outputs:
  CinterWebApp/static/Assets/CraftMaster/26.1/ResourcesNew.json
  CinterWebApp/static/Assets/CraftMaster/26.1/ResourcesNew.final_engine_report.json
  CinterWebApp/static/Assets/CraftMaster/26.1/ResourcesNew.final_engine_report.xlsx

Core policy:
  - Emit every generated row.
  - Use authored CSV data first.
  - Apply the finalized mapping rules explicitly.
  - Fall back to generated mapping when a rule is absent/incomplete.
  - Reject obvious stale bad overrides, e.g. oak_fence_gate -> end_bricks.
  - Existing blocks only carry augmentation fields; C++ merge preserves artist color/index/path.
  - New blocks get unique index + transparent blue color.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from openpyxl import load_workbook, Workbook
except Exception as e:
    raise RuntimeError("This script requires openpyxl. Install with: pip install openpyxl") from e


# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

OUTPUT_RESOURCES_DIR = Path("CinterWebApp/static/Assets/CraftMaster/26.1")
CURRENT_RESOURCES_PATH = OUTPUT_RESOURCES_DIR / "Resources.json"
OUTPUT_RESOURCES_NEW_PATH = OUTPUT_RESOURCES_DIR / "ResourcesNew.json"
OUTPUT_REPORT_JSON_PATH = OUTPUT_RESOURCES_DIR / "ResourcesNew.final_engine_report.json"
OUTPUT_REPORT_XLSX_PATH = OUTPUT_RESOURCES_DIR / "ResourcesNew.final_engine_report.xlsx"

COLOR_PREFIXES = [
    "light_gray", "light_blue",
    "white", "orange", "magenta", "yellow", "lime", "pink", "gray",
    "cyan", "purple", "blue", "brown", "green", "red", "black",
]

WOOD_PREFIXES = [
    "dark_oak", "pale_oak",
    "oak", "spruce", "birch", "jungle", "acacia", "mangrove", "cherry", "bamboo", "crimson", "warped",
]

# Bedrock grouped color block families.
# Java suffix -> Bedrock block short id.
COLOR_GROUP_SUFFIX_TO_BEDROCK = {
    "wool": "wool",
    "concrete": "concrete",
    "concrete_powder": "concrete_powder",
    "terracotta": "stained_hardened_clay",
    "stained_glass": "stained_glass",
    "stained_glass_pane": "stained_glass_pane",
    "shulker_box": "shulker_box",
    "bed": "bed",
    "banner": "banner",
}

# Exact bad mappings that must never survive.
BAD_EXACT_OVERRIDES = {
    ("oak_fence_gate", "end_bricks"),
}

KNOWN_CROSS_NAME_MAPPINGS = {
    ("cobweb", "web"),
    ("spawner", "mob_spawner"),
    ("powered_rail", "golden_rail"),
    ("frogspawn", "frog_spawn"),
    ("glow_item_frame", "glow_frame"),
}



# Built at runtime from block_mappings.csv.
# Key: single slab Java short id, e.g. "polished_andesite_slab".
# Value: (Bedrock double slab ID, Bedrock state defaults for that double slab).
DOUBLE_SLAB_TARGETS: Dict[str, Tuple[str, Dict[str, str]]] = {}

# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------

def norm_text(value: Any) -> str:
    if value is None:
        return ""
    s = str(value).replace("\ufeff", "").replace("\xa0", " ").strip()
    if s.lower() in {"nan", "none", "null"}:
        return ""
    return s


def norm_id(value: Any) -> str:
    s = norm_text(value)
    if not s or s == "—":
        return ""
    return s if ":" in s else f"minecraft:{s}"


def short_id(value: Any) -> str:
    s = norm_id(value)
    return s.split(":", 1)[1] if s.startswith("minecraft:") else s


def dedupe_keep_order(values: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for v in values:
        v = norm_text(v)
        if not v or v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def parse_state_json(value: Any) -> Dict[str, str]:
    s = norm_text(value)
    if not s or s in {"{}", "[]"}:
        return {}
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return {norm_text(k): norm_text(v) for k, v in obj.items() if norm_text(k)}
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
        k = norm_text(k).strip("'\"")
        v = norm_text(v).strip("'\"")
        if k:
            out[k] = v
    return out


def json_state_string(states: Dict[str, str]) -> str:
    return json.dumps(states or {}, ensure_ascii=False, sort_keys=True)


def aliases_for(java_id: str, bedrock_id: str) -> List[str]:
    return dedupe_keep_order([bedrock_id, short_id(bedrock_id), java_id, short_id(java_id)])


def block_name_from_java(java_id: str, bedrock_id: str = "") -> str:
    return short_id(java_id or bedrock_id)


def extract_color(java_short: str) -> Tuple[str, str]:
    s = norm_text(java_short)
    for c in COLOR_PREFIXES:
        if s == c:
            return c, ""
        if s.startswith(c + "_"):
            return c, s[len(c) + 1:]
    return "", s


def extract_wood(java_short: str) -> Tuple[str, str]:
    s = norm_text(java_short)
    for w in WOOD_PREFIXES:
        if s == w:
            return w, ""
        if s.startswith(w + "_"):
            return w, s[len(w) + 1:]
    return "", s


def id_tokens(s: str) -> set:
    return set(p for p in short_id(s).split("_") if p)


def synthetic_color(index: int, used_colors: set) -> str:
    # Transparent blue-ish. Unique because old color lookup code can rely on unique colors.
    n = max(0, index)
    for attempt in range(65535):
        x = n + attempt
        color = f"#{0x20 + ((x >> 8) & 0x3F):02x}{0x40 + (x & 0x7F):02x}ff"
        if color not in used_colors:
            used_colors.add(color)
            return color
    return "#2040ff"


def parse_blockindex(block: dict) -> Optional[int]:
    try:
        i = int(str(block.get("blockindex", "")).strip())
        if 0 <= i < 65535:
            return i
    except Exception:
        pass
    return None


def next_free_index(start: int, used: set) -> int:
    i = max(0, start)
    while i in used and i < 65535:
        i += 1
    if i >= 65535:
        raise RuntimeError("No free blockindex below 65535")
    used.add(i)
    return i


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

def load_csv_dicts(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({norm_text(k): norm_text(v) for k, v in row.items()})
    return rows


def load_resolved_rows(path: Path) -> List[Dict[str, str]]:
    wb = load_workbook(path, read_only=True, data_only=True)
    sheet_name = "ResolvedBlockMappings" if "ResolvedBlockMappings" in wb.sheetnames else wb.sheetnames[0]
    ws = wb[sheet_name]
    it = ws.iter_rows(values_only=True)
    headers = [norm_text(c) for c in next(it)]
    rows: List[Dict[str, str]] = []
    for values in it:
        row = {headers[i]: norm_text(values[i] if i < len(values) else "") for i in range(len(headers))}
        rows.append(row)
    wb.close()
    return rows


def load_resources(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------------------
# State metadata support
# --------------------------------------------------------------------------------------

def build_state_metadata_by_page(states_csv_path: Path) -> Dict[str, List[dict]]:
    if not states_csv_path.exists():
        return {}

    by_page: Dict[str, List[dict]] = defaultdict(list)
    with states_csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        for raw in reader:
            row = {norm_text(k): norm_text(v) for k, v in raw.items()}
            edition = row.get("Edition", "").lower()
            if edition != "bedrock":
                continue
            page = row.get("PageTitle", "")
            prop = row.get("Property", "")
            if not page or not prop:
                continue
            by_page[page].append({
                "name": prop,
                "type": row.get("Type", ""),
                "valid_values": row.get("AllowedValue", ""),
                "description": row.get("Description", ""),
            })
    return by_page


# --------------------------------------------------------------------------------------
# Rule engine
# --------------------------------------------------------------------------------------

class Resolution:
    def __init__(self, java_id: str, bedrock_id: str, states: Optional[Dict[str, str]] = None):
        self.java_id = norm_id(java_id)
        self.bedrock_id = norm_id(bedrock_id)
        self.states: Dict[str, str] = dict(states or {})
        self.export_extra: Dict[str, Any] = {}
        self.rule_names: List[str] = []
        self.notes: List[str] = []
        self.review: bool = False

    def add_rule(self, name: str):
        if name and name not in self.rule_names:
            self.rule_names.append(name)

    def note(self, text: str):
        if text:
            self.notes.append(text)

def is_allowed_structural_override(java_id: str, bedrock_id: str, r: Resolution) -> bool:
    j = short_id(java_id)
    b = short_id(bedrock_id)

    # Legacy grouped Bedrock slab families are valid even though token overlap is weak:
    # andesite_slab -> stone_block_slab3
    # prismarine_brick_slab -> stone_block_slab2
    if j.endswith("_slab") and b in {
        "stone_block_slab",
        "stone_block_slab2",
        "stone_block_slab3",
        "stone_block_slab4",
        "double_stone_block_slab",
        "double_stone_block_slab2",
        "double_stone_block_slab3",
        "double_stone_block_slab4",
    }:
        return True

    if j.endswith("_double_slab") and b in {
        "double_stone_block_slab",
        "double_stone_block_slab2",
        "double_stone_block_slab3",
        "double_stone_block_slab4",
    }:
        return True

    # Rule marker fallback.
    applied = "|".join(getattr(r, "applied_rules", []))
    if "legacy_grouped_stone_slab_" in applied:
        return True

    return False

def generated_resolution(row: Dict[str, str]) -> Resolution:
    java_id = norm_id(row.get("JavaID", ""))
    bedrock_id = norm_id(row.get("BedrockID", ""))
    if not java_id and bedrock_id:
        java_id = bedrock_id
    if not bedrock_id:
        bedrock_id = java_id
    states = parse_state_json(row.get("RequiredBedrockStatesJSON", ""))
    r = Resolution(java_id, bedrock_id, states)
    r.add_rule("generated")
    return r


def authored_resolution(row: Dict[str, str], generated_row: Dict[str, str]) -> Resolution:
    java_id = norm_id(row.get("JavaID", "")) or norm_id(generated_row.get("JavaID", ""))
    bedrock_id = norm_id(row.get("BedrockOverride", "")) or norm_id(row.get("BedrockID", "")) or norm_id(generated_row.get("BedrockID", "")) or java_id
    states = parse_state_json(row.get("RequiredBedrockStatesJSON", "")) or parse_state_json(generated_row.get("RequiredBedrockStatesJSON", ""))
    r = Resolution(java_id, bedrock_id, states)
    r.add_rule("authored")
    return r


def apply_air_rule(r: Resolution):
    j = short_id(r.java_id)
    if j in {"air", "cave_air", "void_air", "empty"}:
        r.bedrock_id = "minecraft:air"
        r.states = {}
        r.add_rule("air_collapse")


def apply_light_rule(r: Resolution, mapping_type: str):
    j = short_id(r.java_id)
    if mapping_type == "light_block_*N" or j == "light" or j.startswith("light_"):
        # Java light has a level state; our table may only have light. For the default entry use 0.
        level = "0"
        m = re.search(r"(?:^|_)light[_-]?([0-9]{1,2})$", j)
        if m:
            level = m.group(1)
        r.bedrock_id = f"minecraft:light_block_{level}"
        r.states = {}
        r.export_extra.setdefault("state_rules", []).append({
            "when": {"java_state": "level", "equals": "*"},
            "bedrock_id_template": "minecraft:light_block_{level}",
            "remove_bedrock_states": ["light_level"],
        })
        r.add_rule("light_block_per_level")


def apply_color_group_rule(r: Resolution, mapping_type: str):
    j = short_id(r.java_id)
    color, remainder = extract_color(j)
    if not color or not remainder:
        return

    # wall_banner is an attachment variant of banner; apply wall attachment after color.
    if remainder == "wall_banner":
        r.bedrock_id = "minecraft:banner"
        r.states["color"] = color
        r.states["facing_direction"] = r.states.get("facing_direction", "0")
        r.export_extra["attachment_variant"] = "wall"
        r.add_rule("color_wall_banner_collapse")
        return

    target = COLOR_GROUP_SUFFIX_TO_BEDROCK.get(remainder)
    if target:
        r.bedrock_id = f"minecraft:{target}"
        r.states["color"] = color
        r.add_rule(f"color_group_{remainder}")
        return

    # Explicit mapping types like *c+standing_banner, *c+bed.
    if "*c" in mapping_type:
        suffix = mapping_type.split("+", 1)[1] if "+" in mapping_type else remainder
        suffix = suffix.replace("*c", "").strip("_+") or remainder
        if suffix == "standing_banner":
            r.bedrock_id = "minecraft:banner"
            r.states["color"] = color
            r.states["ground_sign_direction"] = r.states.get("ground_sign_direction", "0")
            r.add_rule("color_standing_banner")
        elif suffix == "wall_banner":
            r.bedrock_id = "minecraft:banner"
            r.states["color"] = color
            r.states["facing_direction"] = r.states.get("facing_direction", "0")
            r.export_extra["attachment_variant"] = "wall"
            r.add_rule("color_wall_banner")
        elif suffix == "bed":
            r.bedrock_id = "minecraft:bed"
            r.states["color"] = color
            r.add_rule("color_bed")
        else:
            r.states["color"] = color
            r.add_rule("color_generic")


def apply_potted_rule(r: Resolution, mapping_type: str):
    j = short_id(r.java_id)
    if j.startswith("potted_") or mapping_type == "potted+*":
        plant = j[len("potted_"):] if j.startswith("potted_") else j
        r.bedrock_id = "minecraft:flower_pot"
        r.states = {"update_bit": "true"}
        r.export_extra["block_entity"] = {
            "id": "FlowerPot",
            "plant": f"minecraft:{plant}",
        }
        r.add_rule("potted_to_flower_pot_block_entity")


def apply_cauldron_rule(r: Resolution, mapping_type: str):
    j = short_id(r.java_id)
    if mapping_type != "cauldron_liquid" and not j.endswith("_cauldron"):
        return
    if j == "water_cauldron":
        r.bedrock_id = "minecraft:cauldron"
        r.states["cauldron_liquid"] = "water"
        r.states.setdefault("fill_level", "6")
        r.add_rule("water_cauldron_to_cauldron")
    elif j in {"lava_cauldron", "powder_snow_cauldron"}:
        r.bedrock_id = f"minecraft:{j}"
        r.states = {}
        r.add_rule("cauldron_liquid_separate_block")



def build_double_slab_targets(mapping_rows: List[Dict[str, str]], generated_rows: List[Dict[str, str]]) -> Dict[str, Tuple[str, Dict[str, str]]]:
    """
    Build the authoritative lookup used by apply_slab_rule().

    The important case is authored blank rows in block_mappings.csv:

        JavaID blank
        BedrockOverride = polished_andesite_slab     # source single slab short id
        BedrockID       = minecraft:polished_andesite_double_slab

    Some stone/legacy families do not follow the simple string-derived
    material_double_slab pattern. This table makes the single slab's
    Java type=double conversion point at the explicit generated/authored
    double-slab destination instead of guessing.
    """
    out: Dict[str, Tuple[str, Dict[str, str]]] = {}

    def remember(single_short: str, bedrock_id: str, states: Dict[str, str]):
        single_short = short_id(single_short)
        bedrock_id = norm_id(bedrock_id)
        if not single_short or not single_short.endswith("_slab"):
            return
        if not bedrock_id or "double_slab" not in short_id(bedrock_id):
            return
        clean_states = dict(states or {})
        clean_states.pop("top_slot_bit", None)
        clean_states.pop("minecraft:vertical_half", None)
        out[single_short] = (bedrock_id, clean_states)

    # 1. Highest priority: authored extra rows. These are the manual truth rows.
    for row in mapping_rows:
        java_id = norm_id(row.get("JavaID", ""))
        if java_id:
            continue

        source_single = norm_text(row.get("BedrockOverride", "")) or norm_text(row.get("JavaShortName", ""))
        bedrock_id = norm_id(row.get("BedrockID", ""))
        states = parse_state_json(row.get("RequiredBedrockStatesJSON", ""))
        remember(source_single, bedrock_id, states)

    # 2. Secondary priority: explicit generated/authored double slab Java rows.
    # This catches files that already have minecraft:<material>_double_slab rows.
    for row in list(mapping_rows) + list(generated_rows):
        java_short = short_id(row.get("JavaID", ""))
        if not java_short or not java_short.endswith("_double_slab"):
            continue

        single_short = java_short[:-len("_double_slab")] + "_slab"
        bedrock_id = norm_id(row.get("BedrockID", "")) or norm_id(row.get("BedrockOverride", "")) or norm_id(java_short)
        states = parse_state_json(row.get("RequiredBedrockStatesJSON", ""))
        remember(single_short, bedrock_id, states)

    return out
def apply_slab_rule(r: Resolution, mapping_type: str):
    """
    Final slab handling.

    Java:
      *_slab[type=bottom/top/double]

    Bedrock has TWO slab eras:

    1. Legacy grouped slab families:
       stone_block_slab, stone_block_slab2, stone_block_slab3, stone_block_slab4
       double_stone_block_slab, double_stone_block_slab2, etc.
       These require stone_slab_type* selector states.

    2. Modern direct slab families:
       polished_tuff_slab -> polished_tuff_double_slab
       tuff_slab -> tuff_double_slab
       resin_brick_slab -> resin_brick_double_slab
       etc.

    Rule:
      - Only known legacy slabs use grouped IDs.
      - Everything else uses direct *_slab / *_double_slab.
      - Wood stays direct because current output looked good.
    """

    j = short_id(r.java_id)

    if not (j.endswith("_slab") or j.endswith("_double_slab") or mapping_type == "*_double_slab"):
        return

    legacy_stone_slabs = {
        # stone_block_slab / double_stone_block_slab
        "smooth_stone_slab":      ("stone_block_slab",  "double_stone_block_slab",  "stone_slab_type",   "smooth_stone"),
        "sandstone_slab":         ("stone_block_slab",  "double_stone_block_slab",  "stone_slab_type",   "sandstone"),
        "cobblestone_slab":       ("stone_block_slab",  "double_stone_block_slab",  "stone_slab_type",   "cobblestone"),
        "brick_slab":             ("stone_block_slab",  "double_stone_block_slab",  "stone_slab_type",   "brick"),
        "stone_brick_slab":       ("stone_block_slab",  "double_stone_block_slab",  "stone_slab_type",   "stone_brick"),
        "quartz_slab":            ("stone_block_slab",  "double_stone_block_slab",  "stone_slab_type",   "quartz"),
        "nether_brick_slab":      ("stone_block_slab",  "double_stone_block_slab",  "stone_slab_type",   "nether_brick"),

        # stone_block_slab2 / double_stone_block_slab2
        "red_sandstone_slab":     ("stone_block_slab2", "double_stone_block_slab2", "stone_slab_type_2", "red_sandstone"),
        "purpur_slab":            ("stone_block_slab2", "double_stone_block_slab2", "stone_slab_type_2", "purpur"),
        "prismarine_slab":        ("stone_block_slab2", "double_stone_block_slab2", "stone_slab_type_2", "prismarine_rough"),
        "dark_prismarine_slab":   ("stone_block_slab2", "double_stone_block_slab2", "stone_slab_type_2", "prismarine_dark"),
        "prismarine_brick_slab":  ("stone_block_slab2", "double_stone_block_slab2", "stone_slab_type_2", "prismarine_brick"),
        "mossy_cobblestone_slab": ("stone_block_slab2", "double_stone_block_slab2", "stone_slab_type_2", "mossy_cobblestone"),
        "smooth_sandstone_slab":  ("stone_block_slab2", "double_stone_block_slab2", "stone_slab_type_2", "smooth_sandstone"),
        "red_nether_brick_slab":  ("stone_block_slab2", "double_stone_block_slab2", "stone_slab_type_2", "red_nether_brick"),

        # stone_block_slab3 / double_stone_block_slab3
        "end_stone_brick_slab":       ("stone_block_slab3", "double_stone_block_slab3", "stone_slab_type_3", "end_stone_brick"),
        "smooth_red_sandstone_slab":  ("stone_block_slab3", "double_stone_block_slab3", "stone_slab_type_3", "smooth_red_sandstone"),
        "polished_andesite_slab":     ("stone_block_slab3", "double_stone_block_slab3", "stone_slab_type_3", "polished_andesite"),
        "andesite_slab":              ("stone_block_slab3", "double_stone_block_slab3", "stone_slab_type_3", "andesite"),
        "diorite_slab":               ("stone_block_slab3", "double_stone_block_slab3", "stone_slab_type_3", "diorite"),
        "polished_diorite_slab":      ("stone_block_slab3", "double_stone_block_slab3", "stone_slab_type_3", "polished_diorite"),
        "granite_slab":               ("stone_block_slab3", "double_stone_block_slab3", "stone_slab_type_3", "granite"),
        "polished_granite_slab":      ("stone_block_slab3", "double_stone_block_slab3", "stone_slab_type_3", "polished_granite"),

        # stone_block_slab4 / double_stone_block_slab4
        "mossy_stone_brick_slab": ("stone_block_slab4", "double_stone_block_slab4", "stone_slab_type_4", "mossy_stone_brick"),
        "smooth_quartz_slab":     ("stone_block_slab4", "double_stone_block_slab4", "stone_slab_type_4", "smooth_quartz"),
        "stone_slab":             ("stone_block_slab4", "double_stone_block_slab4", "stone_slab_type_4", "stone"),
        "cut_sandstone_slab":     ("stone_block_slab4", "double_stone_block_slab4", "stone_slab_type_4", "cut_sandstone"),
        "cut_red_sandstone_slab": ("stone_block_slab4", "double_stone_block_slab4", "stone_slab_type_4", "cut_red_sandstone"),
    }

    def add_state_rule(rule):
        r.export_extra.setdefault("state_rules", []).append(rule)

    def unique_list(values):
        out = []
        seen = set()
        for v in values:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out

    def add_strip_java_states(*states):
        existing = list(r.export_extra.get("strip_java_states", []))
        r.export_extra["strip_java_states"] = unique_list(existing + list(states))

    def remove_half_states():
        r.states.pop("top_slot_bit", None)
        r.states.pop("minecraft:vertical_half", None)

        existing = list(r.export_extra.get("remove_bedrock_states", []))
        r.export_extra["remove_bedrock_states"] = unique_list(existing + [
            "top_slot_bit",
            "minecraft:vertical_half",
        ])

    def direct_double_id_for_single(single_slab_short: str) -> str:
        if single_slab_short.endswith("_slab"):
            return "minecraft:" + single_slab_short[:-len("_slab")] + "_double_slab"
        return "minecraft:" + single_slab_short + "_double_slab"

    def apply_legacy_single_slab(single_slab_short: str):
        single_block, double_block, selector_name, selector_value = legacy_stone_slabs[single_slab_short]

        r.bedrock_id = f"minecraft:{single_block}"
        r.states = {
            selector_name: selector_value,
            "top_slot_bit": "false",
        }

        add_strip_java_states("waterlogged")

        # Existing exporter-style top/bottom rule.
        add_state_rule({
            "java_state": "type",
            "bedrock_state": "top_slot_bit",
            "value_map": {
                "bottom": "false",
                "top": "true",
            },
        })

        # Newer conditional exporter-style double rule.
        add_state_rule({
            "when": {
                "java_state": "type",
                "equals": "double",
            },
            "bedrock_id": f"minecraft:{double_block}",
            "set_bedrock_states": {
                selector_name: selector_value,
            },
            "remove_bedrock_states": [
                "top_slot_bit",
                "minecraft:vertical_half",
            ],
        })

        r.add_rule(f"legacy_grouped_stone_slab_{single_block}_{selector_name}")

    def apply_legacy_double_slab(single_slab_short: str):
        _single_block, double_block, selector_name, selector_value = legacy_stone_slabs[single_slab_short]

        r.bedrock_id = f"minecraft:{double_block}"
        r.states = {
            selector_name: selector_value,
        }

        add_strip_java_states("waterlogged")
        remove_half_states()
        r.add_rule(f"legacy_grouped_double_stone_slab_{double_block}_{selector_name}")

    def apply_direct_single_slab(single_slab_short: str):
        # Modern slabs: polished_tuff_slab, tuff_slab, tuff_brick_slab,
        # resin_brick_slab, copper-family slabs if present, etc.
        #
        # Also wood slabs stay direct because user confirmed wood looked OK.
        r.bedrock_id = f"minecraft:{single_slab_short}"

        # Prefer vertical_half for modern/direct slabs.
        # Remove legacy top_slot_bit if stale CSV/generated data left it behind.
        r.states.pop("top_slot_bit", None)
        r.states.setdefault("minecraft:vertical_half", "bottom")

        add_strip_java_states("waterlogged")

        add_state_rule({
            "when": {
                "java_state": "type",
                "equals": "top",
            },
            "bedrock_id": r.bedrock_id,
            "set_bedrock_states": {
                "minecraft:vertical_half": "top",
            },
        })

        add_state_rule({
            "when": {
                "java_state": "type",
                "equals": "double",
            },
            "bedrock_id": direct_double_id_for_single(single_slab_short),
            "remove_bedrock_states": [
                "top_slot_bit",
                "minecraft:vertical_half",
            ],
        })

        r.add_rule("direct_single_slab_default_plus_double_conversion_rule")

    def apply_direct_double_slab(double_slab_short: str):
        r.bedrock_id = f"minecraft:{double_slab_short}"
        remove_half_states()
        add_strip_java_states("waterlogged")
        r.add_rule("direct_double_slab_identity_no_half_state")

    # ------------------------------------------------------------
    # Explicit generated/extra double slab rows.
    # ------------------------------------------------------------
    if j.endswith("_double_slab"):
        single_candidate = j[:-len("_double_slab")] + "_slab"

        if single_candidate in legacy_stone_slabs:
            apply_legacy_double_slab(single_candidate)
            return

        # Modern direct double slabs, including polished_tuff_double_slab.
        apply_direct_double_slab(j)
        return

    # ------------------------------------------------------------
    # Normal Java slab row.
    # ------------------------------------------------------------
    if j.endswith("_slab"):
        if j in legacy_stone_slabs:
            apply_legacy_single_slab(j)
            return

        # Anything not explicitly legacy must be modern/direct.
        # This is the important fix for:
        #   polished_tuff_slab
        #   tuff_slab
        #   tuff_brick_slab / tuff_bricks_slab depending generated name
        #   resin_brick_slab / resin_bricks_slab
        #   copper-family slabs if they appear later
        apply_direct_single_slab(j)
        return

def apply_wall_attachment_rules(r: Resolution, mapping_type: str):
    j = short_id(r.java_id)

    # Actual material walls end with _wall and are real blocks. Keep exact.
    # Attachment variants contain _wall_ and collapse to the base sign/head/skull/hanging_sign block.
    if "_wall_hanging_sign" in j:
        r.bedrock_id = f"minecraft:{j.replace('_wall_hanging_sign', '_hanging_sign')}"
        r.states.setdefault("facing_direction", "0")
        r.export_extra["attachment_variant"] = "wall"
        r.add_rule("wall_hanging_sign_to_hanging_sign")
        return

    if "_wall_sign" in j:
        r.bedrock_id = f"minecraft:{j.replace('_wall_sign', '_sign')}"
        r.states.setdefault("facing_direction", "0")
        r.export_extra["attachment_variant"] = "wall"
        r.add_rule("wall_sign_to_sign")
        return

    if "_wall_head" in j:
        r.bedrock_id = f"minecraft:{j.replace('_wall_head', '_head')}"
        r.states.setdefault("facing_direction", "0")
        r.export_extra["attachment_variant"] = "wall"
        r.add_rule("wall_head_to_head")
        return

    if "_wall_skull" in j:
        r.bedrock_id = f"minecraft:{j.replace('_wall_skull', '_skull')}"
        r.states.setdefault("facing_direction", "0")
        r.export_extra["attachment_variant"] = "wall"
        r.add_rule("wall_skull_to_skull")
        return

    # Standing signs/hanging signs get default orientation metadata, but keep identity.
    if j.endswith("_sign") and not j.endswith("_wall_sign"):
        r.states.setdefault("ground_sign_direction", "0")
        r.add_rule("standing_sign_default_orientation")
        return

    if j.endswith("_hanging_sign"):
        r.states.setdefault("minecraft:cardinal_direction", "south")
        r.add_rule("hanging_sign_default_orientation")
        return


def apply_berries_rule(r: Resolution, mapping_type: str):
    j = short_id(r.java_id)
    if mapping_type == "*_with_berries" or j.endswith("_with_berries"):
        base = j[:-len("_with_berries")] if j.endswith("_with_berries") else j
        r.bedrock_id = f"minecraft:{base}"
        r.states["berries"] = "true"
        r.add_rule("with_berries_state")


def apply_prefix_boolean_rules(r: Resolution, mapping_type: str):
    j = short_id(r.java_id)
    prefixes = {
        "lit+*": ("lit", "lit"),
        "powered+*": ("powered", "powered_bit"),
        "attached+*": ("attached", "attached_bit"),
        "*_inverted": ("inverted", "inverted_bit"),
    }
    if mapping_type in prefixes:
        prefix, state_name = prefixes[mapping_type]
        # For lit_redstone_lamp etc, strip the prefix if present and set state.
        if j.startswith(prefix + "_"):
            base = j[len(prefix) + 1:]
            r.bedrock_id = f"minecraft:{base}"
        r.states[state_name] = "true"
        r.add_rule(f"boolean_prefix_{prefix}")


def apply_plant_and_tall_rules(r: Resolution, mapping_type: str):
    j = short_id(r.java_id)
    if mapping_type == "*_plant":
        # Keep generated/identity if present. These are usually actual plant block IDs in Bedrock too.
        if not r.bedrock_id:
            r.bedrock_id = f"minecraft:{j}"
        r.add_rule("plant_identity")
    elif mapping_type == "tall_*":
        # e.g. tall_seagrass is a separate Bedrock block in modern data; keep identity unless generated says otherwise.
        if not r.bedrock_id:
            r.bedrock_id = f"minecraft:{j}"
        r.add_rule("tall_identity")


def apply_big_dripleaf_rule(r: Resolution, mapping_type: str):
    j = short_id(r.java_id)
    if mapping_type == "big_dripleaf" or j == "big_dripleaf_stem":
        r.bedrock_id = "minecraft:big_dripleaf"
        r.states["big_dripleaf_head"] = "false"
        r.add_rule("big_dripleaf_stem_to_big_dripleaf_state")


def apply_torch_rule(r: Resolution, mapping_type: str):
    j = short_id(r.java_id)
    if mapping_type == "*_torch" and j.endswith("wall_torch"):
        # wall_torch and soul_wall_torch collapse to torch/soul_torch with wall facing state.
        base = j.replace("_wall_torch", "_torch")
        if base == "wall_torch":
            base = "torch"
        r.bedrock_id = f"minecraft:{base}"
        r.states.setdefault("torch_facing_direction", "west")
        r.export_extra["attachment_variant"] = "wall"
        r.add_rule("wall_torch_to_torch")


def reject_bad_override_if_needed(r: Resolution, generated_row: Dict[str, str]):
    generated_bedrock = norm_id(generated_row.get("BedrockID", ""))
    if not generated_bedrock or not r.bedrock_id:
        return

    j = short_id(r.java_id)
    b = short_id(r.bedrock_id)
    g = short_id(generated_bedrock)

    if (j, b) in BAD_EXACT_OVERRIDES:
        r.note(f"Rejected known bad override {j}->{b}; used generated {g}")
        r.bedrock_id = generated_bedrock
        r.states = parse_state_json(generated_row.get("RequiredBedrockStatesJSON", ""))
        r.add_rule("rejected_bad_override")
        return

    if b == g or (j, b) in KNOWN_CROSS_NAME_MAPPINGS:
        return

    # Do not reject intentional family collapses.
    intentional_rules = {
        "air_collapse", "color_group_wool", "color_group_concrete", "color_group_concrete_powder",
        "color_group_terracotta", "color_group_stained_glass", "color_group_stained_glass_pane",
        "color_group_shulker_box", "color_group_bed", "color_group_banner",
        "color_standing_banner", "color_wall_banner", "potted_to_flower_pot_block_entity",
        "water_cauldron_to_cauldron", "light_block_per_level", "with_berries_state",
        "wall_hanging_sign_to_hanging_sign", "wall_sign_to_sign", "wall_head_to_head", "wall_skull_to_skull",
        "wall_torch_to_torch", "big_dripleaf_stem_to_big_dripleaf_state",
    }
    if any(rule in intentional_rules for rule in r.rule_names):
        return

    if id_tokens(j) and id_tokens(b) and id_tokens(j).isdisjoint(id_tokens(b))  and not is_allowed_structural_override(r.java_id, r.bedrock_id, r):
        r.note(f"Suspicious override {j}->{b}; used generated {g}")
        r.bedrock_id = generated_bedrock
        r.states = parse_state_json(generated_row.get("RequiredBedrockStatesJSON", ""))
        r.add_rule("rejected_suspicious_override")


def resolve_row(generated_row: Dict[str, str], authored_row: Optional[Dict[str, str]]) -> Resolution:
    mapping_type = norm_text(authored_row.get("MappingType", "")) if authored_row else ""
    r = authored_resolution(authored_row, generated_row) if authored_row else generated_resolution(generated_row)

    # Rule order matters: structural collapses first, then family-specific orientation/defaults.
    apply_air_rule(r)
    apply_light_rule(r, mapping_type)
    apply_color_group_rule(r, mapping_type)
    apply_potted_rule(r, mapping_type)
    apply_cauldron_rule(r, mapping_type)
    apply_slab_rule(r, mapping_type)
    apply_wall_attachment_rules(r, mapping_type)
    apply_berries_rule(r, mapping_type)
    apply_prefix_boolean_rules(r, mapping_type)
    apply_plant_and_tall_rules(r, mapping_type)
    apply_big_dripleaf_rule(r, mapping_type)
    apply_torch_rule(r, mapping_type)

    reject_bad_override_if_needed(r, generated_row)

    if authored_row:
        r.add_rule("authored_row_used")
    else:
        r.add_rule("fallback_generated_row_used")

    return r


# --------------------------------------------------------------------------------------
# Output construction
# --------------------------------------------------------------------------------------

def build_existing_indexes(resources: Dict[str, Any]) -> Tuple[Dict[str, dict], Dict[str, dict], set, set, int]:
    blocks = resources.get("blocks", [])
    by_java: Dict[str, dict] = {}
    by_bedrock: Dict[str, dict] = {}
    used_indexes = set()
    used_colors = set()
    max_index = -1

    for block in blocks:
        js = short_id(block.get("minecraft_id", ""))
        bs = short_id(block.get("bedrock_id", ""))
        if js:
            by_java[js] = block
        if bs:
            by_bedrock[bs] = block
        idx = parse_blockindex(block)
        if idx is not None:
            used_indexes.add(idx)
            max_index = max(max_index, idx)
        c = norm_text(block.get("color", ""))
        if c:
            used_colors.add(c)

    return by_java, by_bedrock, used_indexes, used_colors, max_index


def allowed_states_for_page(state_meta_by_page: Dict[str, List[dict]], page: str) -> List[dict]:
    return list(state_meta_by_page.get(page, []))


def make_block_output(
    r: Resolution,
    generated_row: Dict[str, str],
    existing_block: Optional[dict],
    state_meta_by_page: Dict[str, List[dict]],
    used_indexes: set,
    used_colors: set,
    next_index_box: List[int],
) -> dict:
    java_id = r.java_id
    bedrock_id = r.bedrock_id or java_id
    page = norm_text(generated_row.get("SourcePage", ""))

    if existing_block is not None:
        # Existing Resources keeps artist/index/path/etc in C++ merge.
        out = {
            "name": existing_block.get("name", block_name_from_java(java_id, bedrock_id)),
            "minecraft_id": java_id,
        }
    else:
        idx = next_free_index(next_index_box[0], used_indexes)
        next_index_box[0] = idx + 1
        out = {
            "name": block_name_from_java(java_id, bedrock_id),
            "color": synthetic_color(idx, used_colors),
            "alpha": 0,
            "path": "",
            "ground": 1,
            "template": "",
            "blockstate": "",
            "minecraft_id": java_id,
            "blockindex": str(idx),
            "aliases": [],
        }

    out["bedrock_id"] = bedrock_id
    out["bedrock_aliases"] = aliases_for(java_id, bedrock_id)

    if r.states:
        out["bedrock_states"] = dict(r.states)

    export = {
        "defaults": dict(r.states),
        "conversion_mode": "",
        "allowed_bedrock_states": allowed_states_for_page(state_meta_by_page, page),
        "state_rules": [],
        "strip_java_states": [],
        "wiki_java_notes": "",
        "wiki_bedrock_notes": "",
        "wiki_notes": "",
        "aux_state_examples": [],
        "analysis": {
            "classification": "final_engine",
            "resolution_source": "|".join(r.rule_names),
            "family_id": norm_text(generated_row.get("MappingType", "")),
            "family_signature": "",
            "manual_override": "authored_row_used" in r.rule_names,
            "notes": r.notes,
        },
        "wiki_source": {
            "page_title": page,
            "java_id": java_id,
            "bedrock_id": bedrock_id,
            "unrolled": True,
        },
    }

    # Merge rule-generated export data.
    for k, v in r.export_extra.items():
        if k == "state_rules":
            export.setdefault("state_rules", []).extend(v)
        elif k == "remove_bedrock_states":
            export.setdefault("remove_bedrock_states", [])
            for item in v:
                if item not in export["remove_bedrock_states"]:
                    export["remove_bedrock_states"].append(item)
        else:
            export[k] = v

    out["export"] = export
    return out


# --------------------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------------------

def write_json_atomic(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def autosize_excel(path: Path):
    wb = load_workbook(path)
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for col_cells in ws.columns:
            letter = col_cells[0].column_letter
            max_len = 10
            for cell in col_cells:
                value = "" if cell.value is None else str(cell.value)
                max_len = max(max_len, min(90, max((len(p) for p in value.split("\n")), default=0)))
            ws.column_dimensions[letter].width = max(10, min(90, max_len + 2))
    wb.save(path)


def write_report_xlsx(path: Path, rows: List[dict], summary: Dict[str, Any]):
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws.append(["Metric", "Value"])
    for k, v in summary.items():
        if isinstance(v, (dict, list)):
            v = json.dumps(v, ensure_ascii=False, sort_keys=True)
        ws.append([k, v])

    ws2 = wb.create_sheet("Rows")
    headers = [
        "Status", "JavaID", "BedrockID", "States", "ExistingBlock", "NewBlockIndex", "NewBlockColor",
        "SourcePage", "MappingType", "Rules", "Notes",
    ]
    ws2.append(headers)
    for row in rows:
        ws2.append([row.get(h, "") for h in headers])

    ws3 = wb.create_sheet("Review")
    ws3.append(headers)
    for row in rows:
        if row.get("Status", "").startswith("REVIEW") or row.get("Notes"):
            ws3.append([row.get(h, "") for h in headers])

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    autosize_excel(path)


# --------------------------------------------------------------------------------------
# Main build
# --------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-rules-from", required=True, help="Path to block_mappings.csv")
    parser.add_argument("--resourcesnew-from-rules", action="store_true", help="Accepted for backwards compatibility; ignored.")
    parser.add_argument("--resources", default=str(CURRENT_RESOURCES_PATH), help="Path to current Resources.json")
    args = parser.parse_args()

    mappings_path = Path(args.build_rules_from)
    mapping_dir = mappings_path.parent
    resolved_path = mapping_dir / "minecraft_wiki_resolved_block_mappings.xlsx"
    states_path = mapping_dir / "minecraft_wiki_block_states_flat.csv"
    resources_path = Path(args.resources)

    if not mappings_path.exists():
        raise RuntimeError(f"Missing mapping CSV: {mappings_path}")
    if not resolved_path.exists():
        raise RuntimeError(f"Missing resolved mappings workbook: {resolved_path}")
    if not resources_path.exists():
        raise RuntimeError(f"Missing Resources.json: {resources_path}")

    print("USING:")
    print(f" mappings:  {mappings_path}")
    print(f" resolved:  {resolved_path}")
    print(f" states:    {states_path}")
    print(f" resources: {resources_path}")

    mapping_rows = load_csv_dicts(mappings_path)
    generated_rows = load_resolved_rows(resolved_path)

    global DOUBLE_SLAB_TARGETS
    DOUBLE_SLAB_TARGETS = build_double_slab_targets(mapping_rows, generated_rows)

    state_meta_by_page = build_state_metadata_by_page(states_path)
    resources = load_resources(resources_path)

    authored_by_java: Dict[str, Dict[str, str]] = {}
    authored_blank_rows: List[Dict[str, str]] = []
    for row in mapping_rows:
        java_id = norm_id(row.get("JavaID", ""))
        if java_id:
            authored_by_java[java_id] = row
        else:
            authored_blank_rows.append(row)

    existing_by_java, existing_by_bedrock, used_indexes, used_colors, max_index = build_existing_indexes(resources)
    next_index_box = [max_index + 1]

    out_blocks: List[dict] = []
    report_rows: List[dict] = []
    seen = set()

    def emit(r: Resolution, generated_row: Dict[str, str], source_kind: str):
        key = (r.java_id, r.bedrock_id, json_state_string(r.states))
        if key in seen:
            report_rows.append({
                "Status": "SKIPPED_DUPLICATE",
                "JavaID": r.java_id,
                "BedrockID": r.bedrock_id,
                "States": json_state_string(r.states),
                "ExistingBlock": "",
                "NewBlockIndex": "",
                "NewBlockColor": "",
                "SourcePage": generated_row.get("SourcePage", ""),
                "MappingType": generated_row.get("MappingType", ""),
                "Rules": "|".join(r.rule_names),
                "Notes": "; ".join(r.notes),
            })
            return
        seen.add(key)

        existing = existing_by_java.get(short_id(r.java_id)) or existing_by_bedrock.get(short_id(r.bedrock_id))
        block = make_block_output(r, generated_row, existing, state_meta_by_page, used_indexes, used_colors, next_index_box)
        out_blocks.append(block)

        report_rows.append({
            "Status": "EMITTED" if not r.notes else "REVIEW_EMITTED_WITH_NOTES",
            "JavaID": r.java_id,
            "BedrockID": r.bedrock_id,
            "States": json_state_string(r.states),
            "ExistingBlock": bool(existing),
            "NewBlockIndex": block.get("blockindex", ""),
            "NewBlockColor": block.get("color", ""),
            "SourcePage": generated_row.get("SourcePage", ""),
            "MappingType": norm_text((authored_by_java.get(r.java_id) or {}).get("MappingType", "")),
            "Rules": "|".join(r.rule_names),
            "Notes": "; ".join(r.notes),
        })

    for grow in generated_rows:
        java_id = norm_id(grow.get("JavaID", ""))
        bedrock_id = norm_id(grow.get("BedrockID", ""))
        if not java_id and not bedrock_id:
            continue
        lookup_java_id = java_id or bedrock_id
        authored = authored_by_java.get(lookup_java_id)
        r = resolve_row(grow, authored)
        emit(r, grow, "generated")

    # Emit authored blank/extra rows only when they produce a concrete Bedrock target.
    for row in authored_blank_rows:
        mapping_type = norm_text(row.get("MappingType", ""))
        java_short = norm_text(row.get("JavaShortName", ""))
        bedrock = norm_id(row.get("BedrockOverride", "")) or norm_id(row.get("BedrockID", ""))
        if not java_short and not bedrock:
            continue
        pseudo_generated = {
            "JavaID": f"minecraft:{java_short}" if java_short else bedrock,
            "BedrockID": bedrock,
            "RequiredBedrockStatesJSON": row.get("RequiredBedrockStatesJSON", "{}"),
            "SourcePage": row.get("SourcePage", ""),
            "MappingType": mapping_type,
        }
        # If BedrockID is blank, resolve_row may still resolve via rule (light/air/etc). Otherwise skip if still blank.
        r = resolve_row(pseudo_generated, row)
        if not r.bedrock_id:
            continue
        emit(r, pseudo_generated, "authored_extra")

    output = {"blocks": out_blocks}
    if OUTPUT_RESOURCES_NEW_PATH.exists():
        bak = OUTPUT_RESOURCES_NEW_PATH.with_suffix(OUTPUT_RESOURCES_NEW_PATH.suffix + ".bak")
        if not bak.exists():
            shutil.copy2(OUTPUT_RESOURCES_NEW_PATH, bak)
            print(f"BACKUP {bak}")

    write_json_atomic(OUTPUT_RESOURCES_NEW_PATH, output)

    status_counts = Counter(row["Status"] for row in report_rows)
    rule_counts = Counter()
    for row in report_rows:
        for rule in str(row.get("Rules", "")).split("|"):
            if rule:
                rule_counts[rule] += 1

    summary = {
        "generated_rows": len(generated_rows),
        "authored_rows": len(mapping_rows),
        "authored_explicit_java": len(authored_by_java),
        "authored_blank_rows": len(authored_blank_rows),
        "resources_new_blocks": len(out_blocks),
        "existing_resources_blocks": len(resources.get("blocks", [])),
        "status_counts": dict(status_counts),
        "top_rule_counts": dict(rule_counts.most_common(40)),
        "output": str(OUTPUT_RESOURCES_NEW_PATH),
    }

    write_json_atomic(OUTPUT_REPORT_JSON_PATH, {"summary": summary, "rows": report_rows})
    write_report_xlsx(OUTPUT_REPORT_XLSX_PATH, report_rows, summary)

    print(f"WROTE {OUTPUT_RESOURCES_NEW_PATH}")
    print(f"WROTE {OUTPUT_REPORT_JSON_PATH}")
    print(f"WROTE {OUTPUT_REPORT_XLSX_PATH}")
    print(f"generated_rows={len(generated_rows)}")
    print(f"authored_rows={len(mapping_rows)}")
    print(f"authored_explicit_java={len(authored_by_java)}")
    print(f"authored_blank_rows={len(authored_blank_rows)}")
    print(f"resources_new_blocks={len(out_blocks)}")
    for k, v in status_counts.most_common():
        print(f"{k:32s} {v}")


if __name__ == "__main__":
    main()
