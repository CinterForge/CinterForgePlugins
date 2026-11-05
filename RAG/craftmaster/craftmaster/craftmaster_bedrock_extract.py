#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from bs4 import BeautifulSoup, Tag

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from build_paths import builds_root


def parse_markdown_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    table_lines: list[str] = []
    in_table = False
    for raw_line in lines:
        line = raw_line.strip()
        if line.startswith("|"):
            table_lines.append(line)
            in_table = True
        elif in_table:
            break

    if len(table_lines) < 2:
        raise ValueError(f"No markdown table found in {path}")

    headers = [cell.strip() for cell in table_lines[0].strip("|").split("|")]
    rows: list[dict[str, str]] = []
    for line in table_lines[2:]:
        values = [cell.strip() for cell in line.strip("|").split("|")]
        if len(values) < len(headers):
            values.extend([""] * (len(headers) - len(values)))
        row = {headers[i]: values[i] for i in range(len(headers))}
        rows.append(row)
    return headers, rows


def write_csv(path: Path, headers: Iterable[str], rows: Iterable[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(headers))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def normalize_block_name(name: str) -> str:
    name = name.strip()
    if name.startswith("minecraft:"):
        return name
    return "minecraft:" + name.replace(" ", "_")


def split_list_field(value: str) -> list[str]:
    if not value:
        return []
    parts = re.split(r",\s*|\s*\|\s*", value)
    return [part.strip() for part in parts if part.strip() and part.strip() != "*TBD*"]


def parse_aux_states(value: str) -> tuple[str, dict[str, str]]:
    block_id = ""
    states: dict[str, str] = {}
    if not value:
        return block_id, states
    left, _, right = value.partition("[")
    block_id = left.strip()
    state_blob = right.rsplit("]", 1)[0]
    for piece in state_blob.split(","):
        if "=" not in piece:
            continue
        key, raw = piece.split("=", 1)
        states[key.replace('"', "").strip()] = raw.replace('"', "").strip()
    return block_id, states

# --- Helper functions for state rule derivation ---
def parse_int_range(value: str) -> list[str]:
    match = re.fullmatch(r"\s*(-?\d+)\s*-\s*(-?\d+)\s*", value or "")
    if not match:
        return []
    start = int(match.group(1))
    end = int(match.group(2))
    if end < start:
        return []
    return [str(v) for v in range(start, end + 1)]


def split_value_list(value: str) -> list[str]:
    if not value:
        return []
    ranged = parse_int_range(value)
    if ranged:
        return ranged
    parts = re.split(r",\s*|\s*\|\s*", value)
    out: list[str] = []
    for part in parts:
        clean = part.strip().strip('"')
        if clean and clean not in out:
            out.append(clean)
    return out


def bool_value_map(java_values: set[str], bedrock_values: set[str]) -> dict[str, str]:
    java_lower = {value.lower(): value for value in java_values}
    bedrock_lower = {value.lower(): value for value in bedrock_values}

    if "false" not in java_lower or "true" not in java_lower:
        return {}

    false_target = ""
    true_target = ""

    if "false" in bedrock_lower and "true" in bedrock_lower:
        false_target = bedrock_lower["false"]
        true_target = bedrock_lower["true"]
    elif "0" in bedrock_values and "1" in bedrock_values:
        false_target = "0"
        true_target = "1"

    if not false_target or not true_target:
        return {}

    return {
        java_lower["false"]: false_target,
        java_lower["true"]: true_target,
    }

def parse_labeled_values(description: str) -> dict[str, str]:
    result: dict[str, str] = {}
    if not description:
        return result

    # Parse compact wiki descriptions such as:
    #   0 = South, 1 = West, 2 = North 3 = East
    #   0: Down 1: Up 2: North 3: South 4: West 5: East
    # The label is explicitly bounded by the next numeric label marker.
    pattern = re.compile(
        r"\b(-?\d+)\s*(?:=|:)\s*(.*?)\s*(?=\b-?\d+\s*(?:=|:)|$)",
        re.IGNORECASE,
    )

    for match in pattern.finditer(description):
        value = match.group(1).strip()
        label = match.group(2).strip().lower()
        label = re.sub(r"[^a-z_ ]+", " ", label)
        label = re.sub(r"\s+", " ", label).strip()
        if not label:
            continue

        result[label] = value

        # Also index individual semantic tokens so Java values like "north" can match
        # descriptions like "Facing north" without hardcoding a state-pair table.
        for token in label.split():
            if token and token not in result:
                result[token] = value

    return result

def get_vanilla_blockstates_dir(assets_dir: Path) -> Path:
    return assets_dir / "assets" / "minecraft" / "blockstates"


def is_release_minecraft_version_name(version_name: str) -> bool:
    lowered = version_name.lower()
    if "snapshot" in lowered or "pre" in lowered or "rc" in lowered:
        return False
    return re.fullmatch(r"\d+\.\d+(?:\.\d+)?", version_name) is not None


def find_minecraft_client_jar(assets_dir: Path) -> Path | None:
    repo_root = find_cinter_repo_root(assets_dir)

    candidates: list[Path] = [
        assets_dir / "client.jar",
        assets_dir / "minecraft_client.jar",
        builds_root(repo_root) / "Minecraft" / "client.jar",
        builds_root(repo_root) / "Minecraft" / "26.1" / "client.jar",
    ]

    minecraft_version_dirs = [
        Path("~/Library/Application Support/minecraft/versions"),
        Path.home() / "Library" / "Application Support" / "minecraft" / "versions",
    ]

    seen_dirs: set[Path] = set()
    for versions_dir in minecraft_version_dirs:
        if versions_dir in seen_dirs or not versions_dir.exists():
            continue
        seen_dirs.add(versions_dir)

        release_jars: list[Path] = []
        for version_dir in versions_dir.iterdir():
            if not version_dir.is_dir():
                continue
            version_name = version_dir.name
            if not is_release_minecraft_version_name(version_name):
                continue
            jar = version_dir / (version_name + ".jar")
            if jar.exists() and jar.is_file():
                release_jars.append(jar)

        candidates.extend(sorted(release_jars, reverse=True))

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            print(f"[MINECRAFT CLIENT JAR] using {candidate}")
            return candidate

    return None


def ensure_vanilla_blockstates_extracted(assets_dir: Path) -> None:
    blockstates_dir = get_vanilla_blockstates_dir(assets_dir)
    if blockstates_dir.exists() and any(blockstates_dir.glob("*.json")):
        return

    client_jar = find_minecraft_client_jar(assets_dir)
    if client_jar is None:
        print(
            "[MINECRAFT CLIENT JAR MISSING] Could not find a release client jar. "
            "Install/run Minecraft once, or copy a release client.jar to "
            f"{assets_dir / 'client.jar'}"
        )
        return

    blockstates_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(client_jar, "r") as jar:
        for name in jar.namelist():
            if not name.startswith("assets/minecraft/blockstates/") or not name.endswith(".json"):
                continue
            relative = Path(name).relative_to("assets/minecraft/blockstates")
            output_path = blockstates_dir / relative
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(jar.read(name))
            extracted += 1

    print(f"[MINECRAFT CLIENT JAR EXTRACTED] source={client_jar} blockstates={extracted} output={blockstates_dir}")

def find_cinter_repo_root(assets_dir: Path) -> Path:
    search_starts = [Path.cwd(), assets_dir]
    for start in search_starts:
        try:
            resolved = start.resolve()
        except OSError:
            resolved = start
        for candidate in [resolved, *resolved.parents]:
            if (candidate / "CinterWebApp").is_dir():
                return candidate
    return Path.cwd()

# --- Robust Java blockstate JSON path resolution ---
def resolve_blockstate_json_path(path_value: str, assets_dir: Path, minecraft_id: str) -> Path | None:
    candidates: list[Path] = []

    if path_value:
        raw_path = Path(path_value)
        candidates.append(raw_path)
        if not raw_path.is_absolute():
            # Resources.json paths are relative to the Cinter repo root:
            #   CinterWebApp/static/Assets/CraftMaster/26.1/assets/minecraft/blockstates/foo.json
            repo_root = find_cinter_repo_root(assets_dir)
            candidates.append(repo_root / raw_path)
            candidates.append(Path.cwd() / raw_path)
            candidates.append(assets_dir / raw_path)

    short_name = minecraft_id.split(":", 1)[1] if ":" in minecraft_id else minecraft_id
    if short_name:
        ensure_vanilla_blockstates_extracted(assets_dir)
        filename = short_name + ".json"
        repo_root = find_cinter_repo_root(assets_dir)
        candidates.extend(
            [
                repo_root / "CinterWebApp" / "static" / "Assets" / "CraftMaster" / "26.1" / "assets" / "minecraft" / "blockstates" / filename,
                assets_dir / "assets" / "minecraft" / "blockstates" / filename,
                assets_dir / "Minecraft" / "26.1" / "assets" / "minecraft" / "blockstates" / filename,
                assets_dir.parent / "assets" / "minecraft" / "blockstates" / filename,
                assets_dir.parent / "Minecraft" / "26.1" / "assets" / "minecraft" / "blockstates" / filename,
            ]
        )

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    if short_name:
        filename = short_name + ".json"
        search_roots = [
            assets_dir,
            assets_dir.parent,
        ]
        seen_roots: set[Path] = set()
        for root in search_roots:
            if root in seen_roots or not root.exists():
                continue
            seen_roots.add(root)
            try:
                for match in root.rglob(filename):
                    if match.is_file() and "blockstates" in [part.lower() for part in match.parts]:
                        return match
            except OSError:
                continue

    return None

def load_java_state_values_from_blockstate(path_value: str, assets_dir: Path, minecraft_id: str) -> dict[str, set[str]]:
    states: dict[str, set[str]] = defaultdict(set)

    path = resolve_blockstate_json_path(path_value, assets_dir, minecraft_id)
    if path is None:
        # Empty path fields are expected for Bedrock-only / legacy / alias block IDs
        # that do not have a Java blockstate JSON in the vanilla client jar.
        if path_value:
            print(f"[BLOCKSTATE MISSING] minecraft_id={minecraft_id} path_field={path_value}")
        return states

    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[BLOCKSTATE LOAD ERROR] minecraft_id={minecraft_id} resolved_path={path} error={e}")
        return states

    variants = obj.get("variants", {})
    if isinstance(variants, dict):
        for key in variants.keys():
            if not isinstance(key, str) or not key:
                continue
            for piece in key.split(","):
                if "=" not in piece:
                    continue
                state_name, state_value = piece.split("=", 1)
                state_name = state_name.strip()
                state_value = state_value.strip()
                if state_name and state_value:
                    states[state_name].add(state_value)

    multipart = obj.get("multipart", [])
    if isinstance(multipart, list):
        for entry in multipart:
            if not isinstance(entry, dict):
                continue
            when = entry.get("when", {})
            if not isinstance(when, dict):
                continue
            for state_name, state_value in when.items():
                if isinstance(state_value, str):
                    for part in state_value.split("|"):
                        clean = part.strip()
                        if clean:
                            states[str(state_name)].add(clean)
                elif isinstance(state_value, bool):
                    states[str(state_name)].add("true" if state_value else "false")
    if not states:
        variants = obj.get("variants", {})
        multipart = obj.get("multipart", [])

        # Valid stateless Java blockstate files normally look like:
        #   { "variants": { "": { ... } } }
        # These should not be reported as failures.
        is_default_only_variant = isinstance(variants, dict) and set(variants.keys()) <= {""}
        has_no_multipart = not multipart

        if not (is_default_only_variant and has_no_multipart):
            print(f"[BLOCKSTATE EMPTY] minecraft_id={minecraft_id} resolved_path={path}")
    return states


def make_rule(java_state: str, bedrock_state: str, value_map: dict[str, str] | None = None) -> dict[str, object]:
    rule: dict[str, object] = {
        "java_state": java_state,
        "bedrock_state": bedrock_state,
    }
    if value_map:
        rule["value_map"] = value_map
    return rule


def derive_rule_value_map(
    java_values: set[str],
    bedrock_values: set[str],
    bedrock_detail: dict[str, str],
) -> dict[str, str]:
    if not java_values or not bedrock_values:
        return {}

    if java_values.issubset(bedrock_values):
        return {value: value for value in sorted(java_values)}

    bool_map = bool_value_map(java_values, bedrock_values)
    if bool_map:
        return bool_map

    labeled_values = parse_labeled_values(bedrock_detail.get("description", ""))
    if labeled_values:
        mapped: dict[str, str] = {}
        for java_value in java_values:
            target = labeled_values.get(java_value.lower())
            if target in bedrock_values:
                mapped[java_value] = target
        if len(mapped) == len(java_values):
            return mapped

    return {}


def normalize_state_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def java_state_matches_bedrock_state(java_state: str, bedrock_state: str, bedrock_detail: dict[str, str]) -> bool:
    java_token = normalize_state_token(java_state)
    bedrock_token = normalize_state_token(bedrock_state)

    if not java_token or not bedrock_token:
        return False

    if java_token == bedrock_token:
        return True

    if bedrock_token == java_token + "bit":
        return True

    if bedrock_token.endswith(java_token + "bit"):
        return True

    if java_token in bedrock_token and bedrock_token.endswith("direction"):
        return True

    description = bedrock_detail.get("description", "").lower()
    if description:
        description_tokens = {
            normalize_state_token(token)
            for token in re.split(r"\s+", description)
            if token.strip()
        }
        if java_token in description_tokens:
            return True

    return False

def derive_state_rules_from_observed_data(
    java_state_values_by_block: dict[str, dict[str, set[str]]],
    aux_values_by_block: dict[str, dict[str, set[str]]],
    resource_defaults_by_block: dict[str, dict[str, str]],
    trait_descriptions: dict[str, dict[str, str]],
    member_blocks: list[str],
) -> list[dict[str, object]]:
    observed_rules: dict[tuple[str, str], dict[str, str]] = {}
    conflicts: set[tuple[str, str]] = set()

    for block_id in member_blocks:
        java_states = java_state_values_by_block.get(block_id, {})
        bedrock_states = dict(aux_values_by_block.get(block_id, {}))

        for state_name, state_value in resource_defaults_by_block.get(block_id, {}).items():
            bedrock_states.setdefault(state_name, set()).add(str(state_value))

        if not java_states or not bedrock_states:
            continue

        for java_state, java_values in java_states.items():
            for bedrock_state, bedrock_values in bedrock_states.items():
                detail = trait_descriptions.get(bedrock_state, {})
                valid_values = split_value_list(detail.get("valid_values", ""))
                candidate_bedrock_values = set(bedrock_values)
                if valid_values:
                    candidate_bedrock_values.update(valid_values)

                if not java_state_matches_bedrock_state(java_state, bedrock_state, detail):
                    continue

                value_map = derive_rule_value_map(java_values, candidate_bedrock_values, detail)

                key = (java_state, bedrock_state)
                existing = observed_rules.get(key)
                if existing is None:
                    observed_rules[key] = value_map
                elif existing != value_map:
                    conflicts.add(key)

    rules: list[dict[str, object]] = []
    for (java_state, bedrock_state), value_map in sorted(observed_rules.items()):
        if (java_state, bedrock_state) in conflicts:
            continue
        rules.append(make_rule(java_state, bedrock_state, value_map or None))
    return rules


def build_family_indices(family_rows: list[dict[str, str]]) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    families_by_member: dict[str, dict[str, str]] = {}
    families_by_signature: dict[str, dict[str, str]] = {}
    for row in family_rows:
        signature = row.get("signature", "").strip()
        if signature:
            families_by_signature[signature] = row
        for member in row.get("member_blocks", "").split("|"):
            member = member.strip()
            if member:
                families_by_member[normalize_block_name(member)] = row
    return families_by_member, families_by_signature


def clean_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def table_to_rows(section_name: str, table_index: int, table: Tag) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for row_index, tr in enumerate(table.find_all("tr")):
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue
        values = [clean_text(cell.get_text(" ", strip=True)) for cell in cells]
        record = {
            "section_name": section_name,
            "table_index": str(table_index),
            "row_index": str(row_index),
        }
        for i in range(8):
            record[f"col_{i + 1}"] = values[i] if i < len(values) else ""
        rows.append(record)
    return rows


def extract_wiki(html_path: Path, out_dir: Path) -> None:
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    content = soup.find(id="mw-content-text") or soup

    section_rows: list[dict[str, str]] = []
    table_rows: list[dict[str, str]] = []

    current_h2 = ""
    current_h3 = ""
    section_index = 0
    table_index = 0

    for node in content.descendants:
        if not isinstance(node, Tag):
            continue
        if node.name == "h2":
            current_h2 = clean_text(node.get_text(" ", strip=True))
            current_h3 = ""
            continue
        if node.name == "h3":
            current_h3 = clean_text(node.get_text(" ", strip=True))
            continue
        if node.name != "table":
            continue

        section_name = current_h3 or current_h2 or "Unknown"
        table_rows.extend(table_to_rows(section_name, table_index, node))
        table_index += 1

    headings = content.find_all(["h2", "h3"])
    for heading in headings:
        if heading.name == "h2":
            current_h2 = clean_text(heading.get_text(" ", strip=True))
            current_h3 = ""
        else:
            current_h3 = clean_text(heading.get_text(" ", strip=True))

        section_name = current_h3 or current_h2
        if not section_name or section_name in {"Contents"}:
            continue

        java_notes: list[str] = []
        bedrock_notes: list[str] = []
        generic_notes: list[str] = []
        sibling = heading.find_next_sibling()
        while sibling and sibling.name not in {"h2", "h3"}:
            if sibling.name == "p":
                text = clean_text(sibling.get_text(" ", strip=True))
                lower_text = text.lower()
                if "java edition" in lower_text:
                    java_notes.append(text)
                elif "bedrock edition" in lower_text:
                    bedrock_notes.append(text)
                elif text:
                    generic_notes.append(text)
            sibling = sibling.find_next_sibling()

        section_rows.append(
            {
                "section_index": str(section_index),
                "section_name": section_name,
                "java_notes": "\n".join(java_notes),
                "bedrock_notes": "\n".join(bedrock_notes),
                "notes": "\n".join(generic_notes),
            }
        )
        section_index += 1

    write_csv(
        out_dir / "BlockStatesWikiSections.csv",
        ["section_index", "section_name", "java_notes", "bedrock_notes", "notes"],
        section_rows,
    )
    write_csv(
        out_dir / "BlockStatesWikiTables.csv",
        ["section_name", "table_index", "row_index", "col_1", "col_2", "col_3", "col_4", "col_5", "col_6", "col_7", "col_8"],
        table_rows,
    )


def extract_markdown_table(md_path: Path, out_csv_path: Path) -> None:
    headers, rows = parse_markdown_table(md_path)
    normalized_headers = [re.sub(r"[^A-Za-z0-9]+", "_", header.strip()).strip("_").lower() for header in headers]
    normalized_rows: list[dict[str, str]] = []
    for row in rows:
        normalized_rows.append(
            {
                normalized_headers[i]: row[headers[i]]
                for i in range(len(headers))
            }
        )
    write_csv(out_csv_path, normalized_headers, normalized_rows)


def derive_state_families(assets_dir: Path, out_dir: Path) -> None:
    _, trait_rows = parse_markdown_table(assets_dir / "BlockStateAndTraitListings.md")
    _, intrinsic_rows = parse_markdown_table(assets_dir / "IntrinsicBlockStatesList.md")
    _, aux_rows = parse_markdown_table(assets_dir / "AuxValueToBlockStateMap.md")
    resources = json.loads((assets_dir / "Resources.json").read_text(encoding="utf-8"))

    trait_descriptions: dict[str, dict[str, str]] = {}
    for row in trait_rows:
        state_name = row.get("Block State Name", "").strip() or row.get("State", "").strip()
        if state_name:
            trait_descriptions[state_name] = {
                "type": row.get("Type", "").strip(),
                "valid_values": row.get("Valid Values", "").strip(),
                "description": row.get("Description", "").strip(),
            }

    java_state_values_by_block: dict[str, dict[str, set[str]]] = {}
    resource_defaults_by_block: dict[str, dict[str, str]] = {}
    for block in resources.get("blocks", []):
        minecraft_id = normalize_block_name(str(block.get("minecraft_id", "")).strip())
        bedrock_id = normalize_block_name(str(block.get("bedrock_id", "") or minecraft_id).strip())
        path_value = str(block.get("path", "")).strip()

        java_states = load_java_state_values_from_blockstate(path_value, assets_dir, minecraft_id)
        if java_states:
            java_state_values_by_block[minecraft_id] = java_states
            java_state_values_by_block[bedrock_id] = java_states
        else:
            # Keep this visible in the generated family data indirectly: no Java states means no rules.
            # The caller can fix missing source blockstate JSON paths instead of receiving guessed mappings.
            pass

        bedrock_states = block.get("bedrock_states", {}) or {}
        if isinstance(bedrock_states, dict):
            resource_defaults_by_block[bedrock_id] = {str(k): str(v) for k, v in bedrock_states.items()}

    intrinsic_state_names_by_block: dict[str, set[str]] = defaultdict(set)
    intrinsic_sources_by_block: dict[str, set[str]] = defaultdict(set)
    for row in intrinsic_rows:
        state_name = row.get("State", "").strip()
        for block_name in split_list_field(row.get("Associated Blocks", "")):
            block_id = normalize_block_name(block_name)
            intrinsic_state_names_by_block[block_id].add(state_name)
            intrinsic_sources_by_block[block_id].add("intrinsic")

    aux_state_names_by_block: dict[str, set[str]] = defaultdict(set)
    aux_values_by_block: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    aux_defaults_by_block: dict[str, dict[str, str]] = {}
    aux_examples_by_block: dict[str, list[str]] = defaultdict(list)
    for row in aux_rows:
        block_name = normalize_block_name(row.get("Block Name", "").strip())
        parsed_block_id, states = parse_aux_states(row.get("Block States", ""))
        block_id = parsed_block_id or block_name
        for state_name in states.keys():
            aux_state_names_by_block[block_id].add(state_name)
        for state_name, state_value in states.items():
            aux_values_by_block[block_id][state_name].add(str(state_value))
        if row.get("Aux Value", "").strip() == "0":
            aux_defaults_by_block[block_id] = states
        if len(aux_examples_by_block[block_id]) < 8:
            aux_examples_by_block[block_id].append(row.get("Block States", "").strip())

    family_groups: dict[tuple[str, ...], dict[str, object]] = {}

    all_block_ids = set(intrinsic_state_names_by_block.keys()) | set(aux_state_names_by_block.keys())
    for block_id in sorted(all_block_ids):
        intrinsic_states = intrinsic_state_names_by_block.get(block_id, set())
        aux_states = aux_state_names_by_block.get(block_id, set())
        state_names = tuple(sorted(intrinsic_states | aux_states))
        if not state_names:
            continue

        source_parts: list[str] = []
        if aux_states:
            source_parts.append("aux")
        if intrinsic_states:
            source_parts.append("intrinsic")
        source = "+".join(source_parts)

        info = family_groups.setdefault(
            state_names,
            {
                "member_blocks": [],
                "sources": set(),
                "defaults": {},
                "sample_aux_rows": [],
            },
        )
        info["member_blocks"].append(block_id)
        cast_sources = info["sources"]
        assert isinstance(cast_sources, set)
        cast_sources.add(source)
        if block_id in aux_defaults_by_block and not info["defaults"]:
            info["defaults"] = aux_defaults_by_block[block_id]
        sample_rows = info["sample_aux_rows"]
        assert isinstance(sample_rows, list)
        for sample in aux_examples_by_block.get(block_id, []):
            if sample not in sample_rows and len(sample_rows) < 8:
                sample_rows.append(sample)

    family_rows: list[dict[str, str]] = []
    sorted_groups = sorted(
        family_groups.items(),
        key=lambda item: (-len(item[1]["member_blocks"]), item[0]),
    )
    for family_index, (state_names, info) in enumerate(sorted_groups, start=1):
        member_blocks = sorted(info["member_blocks"])
        defaults = info["defaults"] if isinstance(info["defaults"], dict) else {}
        sample_rows = info["sample_aux_rows"] if isinstance(info["sample_aux_rows"], list) else []
        sources = sorted(info["sources"]) if isinstance(info["sources"], set) else []
        state_details = [
            {
                "name": state_name,
                **trait_descriptions.get(state_name, {}),
            }
            for state_name in state_names
        ]
        state_rules = derive_state_rules_from_observed_data(
            java_state_values_by_block,
            aux_values_by_block,
            resource_defaults_by_block,
            trait_descriptions,
            member_blocks,
        )

        family_rows.append(
            {
                "family_id": f"family_{family_index:04d}",
                "signature": "|".join(state_names),
                "state_names": "|".join(state_names),
                "member_count": str(len(member_blocks)),
                "member_blocks": "|".join(member_blocks),
                "default_states": json.dumps(defaults, sort_keys=True),
                "source": "|".join(sources),
                "sample_aux_rows": " || ".join(sample_rows),
                "state_details": json.dumps(state_details, sort_keys=True),
                "state_rules_json": json.dumps(state_rules, sort_keys=True),
                "strip_java_states": "",
                "conversion_mode": "",
            }
        )

    write_csv(
        out_dir / "BedrockStateFamilies.csv",
        [
            "family_id",
            "signature",
            "state_names",
            "member_count",
            "member_blocks",
            "default_states",
            "source",
            "sample_aux_rows",
            "state_details",
            "state_rules_json",
            "strip_java_states",
            "conversion_mode",
        ],
        family_rows,
    )


def derive_block_resolution(assets_dir: Path, out_dir: Path) -> None:
    resources = json.loads((assets_dir / "Resources.json").read_text(encoding="utf-8"))
    _, intrinsic_rows = parse_markdown_table(assets_dir / "IntrinsicBlockStatesList.md")
    _, aux_rows = parse_markdown_table(assets_dir / "AuxValueToBlockStateMap.md")

    intrinsic_states_by_block: dict[str, set[str]] = defaultdict(set)
    for row in intrinsic_rows:
        state_name = row.get("State", "").strip()
        for block_name in split_list_field(row.get("Associated Blocks", "")):
            if state_name:
                intrinsic_states_by_block[normalize_block_name(block_name)].add(state_name)

    aux_states_by_block: dict[str, set[str]] = defaultdict(set)
    aux_defaults_by_block: dict[str, dict[str, str]] = {}
    for row in aux_rows:
        normalized_block_name = normalize_block_name(row.get("Block Name", "").strip())
        parsed_block_id, states = parse_aux_states(row.get("Block States", ""))
        block_id = parsed_block_id or normalized_block_name
        for state_name in states.keys():
            aux_states_by_block[block_id].add(state_name)
        if row.get("Aux Value", "").strip() == "0":
            aux_defaults_by_block[block_id] = states

    family_rows = list(csv.DictReader((out_dir / "BedrockStateFamilies.csv").open(encoding="utf-8", newline="")))
    families_by_member, families_by_signature = build_family_indices(family_rows)

    resolution_rows: list[dict[str, str]] = []
    for block in resources.get("blocks", []):
        blockindex = str(block.get("blockindex", "")).strip()
        name = block.get("name", "").strip()
        minecraft_id = block.get("minecraft_id", "").strip()
        bedrock_id = (block.get("bedrock_id", "") or minecraft_id).strip()
        normalized_bedrock_id = normalize_block_name(bedrock_id)

        intrinsic_states = sorted(intrinsic_states_by_block.get(normalized_bedrock_id, set()))
        aux_states = sorted(aux_states_by_block.get(normalized_bedrock_id, set()))
        family = families_by_member.get(normalized_bedrock_id)
        family_id = family.get("family_id", "") if family else ""
        family_signature = family.get("signature", "") if family else ""
        resource_defaults = dict(block.get("bedrock_states", {}) or {})
        aux_defaults = aux_defaults_by_block.get(normalized_bedrock_id, {})

        observed_states = sorted(set(intrinsic_states) | set(aux_states) | set(resource_defaults.keys()) | set(aux_defaults.keys()))
        family_states = family_signature.split("|") if family_signature else []

        if observed_states:
            classification = "stateful_matched"
        elif family_id:
            classification = "stateful_promoted"
        else:
            classification = "likely_stateless_or_undocumented"

        resolution_source_parts: list[str] = []
        if intrinsic_states:
            resolution_source_parts.append("intrinsic")
        if aux_states:
            resolution_source_parts.append("aux")
        if resource_defaults:
            resolution_source_parts.append("resource_defaults")
        if family_id:
            resolution_source_parts.append("family")

        resolution_rows.append(
            {
                "blockindex": blockindex,
                "name": name,
                "minecraft_id": minecraft_id,
                "bedrock_id": bedrock_id,
                "classification": classification,
                "resolution_source": "|".join(resolution_source_parts),
                "state_count": str(len(observed_states or family_states)),
                "state_names": "|".join(observed_states or family_states),
                "intrinsic_state_names": "|".join(intrinsic_states),
                "aux_state_names": "|".join(aux_states),
                "resource_default_states": json.dumps(resource_defaults, sort_keys=True),
                "aux_default_states": json.dumps(aux_defaults, sort_keys=True),
                "family_id": family_id,
                "family_signature": family_signature,
            }
        )

    write_csv(
        out_dir / "BedrockBlockResolution.csv",
        [
            "blockindex",
            "name",
            "minecraft_id",
            "bedrock_id",
            "classification",
            "resolution_source",
            "state_count",
            "state_names",
            "intrinsic_state_names",
            "aux_state_names",
            "resource_default_states",
            "aux_default_states",
            "family_id",
            "family_signature",
        ],
        resolution_rows,
    )


def derive_manual_override_template(out_dir: Path) -> None:
    resolution_rows = list(csv.DictReader((out_dir / "BedrockBlockResolution.csv").open(encoding="utf-8", newline="")))

    manual_rows: list[dict[str, str]] = []
    # Use existing derived families instead of hardcoded heuristics
    family_rows = list(csv.DictReader((out_dir / "BedrockStateFamilies.csv").open(encoding="utf-8", newline="")))
    families_by_member, _ = build_family_indices(family_rows)
    for row in resolution_rows:
        if row.get("classification", "") != "likely_stateless_or_undocumented":
            continue

        bedrock_id = row.get("bedrock_id", "")
        name = row.get("name", "")
        suggested_family = ""
        suggested_states = ""
        suggested_note = ""

        # Use existing derived families instead of hardcoded heuristics
        normalized_id = normalize_block_name(bedrock_id)
        family = families_by_member.get(normalized_id)

        if family:
            suggested_family = family.get("family_id", "")
            suggested_states = family.get("signature", "")
            suggested_note = "Auto-suggested from derived state families."
        else:
            suggested_note = "No family match found in derived data; requires manual review."

        manual_rows.append(
            {
                "blockindex": row.get("blockindex", ""),
                "name": name,
                "minecraft_id": row.get("minecraft_id", ""),
                "bedrock_id": bedrock_id,
                "action": "",
                "override_family": suggested_family,
                "override_states": suggested_states,
                "override_defaults": "",
                "note": suggested_note,
            }
        )

    write_csv(
        out_dir / "BedrockManualOverrides.csv",
        [
            "blockindex",
            "name",
            "minecraft_id",
            "bedrock_id",
            "action",
            "override_family",
            "override_states",
            "override_defaults",
            "note",
        ],
        manual_rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CraftMaster Bedrock source docs into editable CSV intermediates.")
    parser.add_argument(
        "--assets-dir",
        default="CinterWebApp/static/Assets/CraftMaster/26.1",
        help="CraftMaster asset version directory",
    )
    parser.add_argument(
        "--out-dir",
        default="CinterWebApp/static/Assets/CraftMaster/26.1/BedrockIntermediates",
        help="Output directory for generated CSV intermediates",
    )
    args = parser.parse_args()

    assets_dir = Path(args.assets_dir)
    out_dir = Path(args.out_dir)

    extract_wiki(assets_dir / "Block states – Minecraft Wiki.html", out_dir)
    extract_markdown_table(
        assets_dir / "BlockStateAndTraitListings.md",
        out_dir / "BlockStateAndTraitListings.csv",
    )
    extract_markdown_table(
        assets_dir / "IntrinsicBlockStatesList.md",
        out_dir / "IntrinsicBlockStatesList.csv",
    )
    extract_markdown_table(
        assets_dir / "AuxValueToBlockStateMap.md",
        out_dir / "AuxValueToBlockStateMap.csv",
    )
    derive_state_families(assets_dir, out_dir)
    derive_block_resolution(assets_dir, out_dir)
    derive_manual_override_template(out_dir)

    print(f"Wrote CSV intermediates to {out_dir}")


if __name__ == "__main__":
    main()
