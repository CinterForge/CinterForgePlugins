#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
import json
import shutil
from pathlib import Path

import pandas as pd


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_resources(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def split_list_field(value: str) -> list[str]:
    if not value:
        return []
    parts = re.split(r",\s*|\s*\|\s*", value)
    return [part.strip() for part in parts if part.strip() and part.strip() != "*TBD*"]


def normalize_block_name(name: str) -> str:
    name = name.strip()
    if name.startswith("minecraft:"):
        return name
    return "minecraft:" + name.replace(" ", "_")


def strip_namespace(name: str) -> str:
    return name.split(":", 1)[1] if ":" in name else name


def humanize_block_name(name: str) -> str:
    return strip_namespace(name).replace("_", " ").strip().lower()


def slugify(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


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


def parse_json_object(value: str) -> dict[str, str]:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): str(v) for k, v in parsed.items()}


BEDROCK_BOOLEAN_STATES = {
    "open_bit",
    "upper_block_bit",
    "door_hinge_bit",
    "head_piece_bit",
    "occupied_bit",
    "upside_down_bit",
    "top_slot_bit",
    "hanging_bit",
    "rail_data_bit",
    "powered_bit",
}


def state_definition_is_boolean(state_name: str, state_definition: dict[str, str] | None) -> bool:
    if state_name in BEDROCK_BOOLEAN_STATES:
        return True
    if not state_definition:
        return False
    state_type = str(state_definition.get("type", "")).strip().lower()
    if "bool" in state_type:
        return True
    valid_values = {
        value.strip().lower()
        for value in split_wiki_values(str(state_definition.get("valid_values", "")))
        if value.strip()
    }
    return bool(valid_values) and valid_values <= {"true", "false", "0", "1"}


def normalize_bedrock_state_value(
    state_name: str,
    value: object,
    allowed_state_lookup: dict[str, dict[str, str]],
) -> str:
    normalized_value = str(value).strip()
    if not normalized_value:
        return normalized_value

    lowered = normalized_value.lower()
    state_definition = allowed_state_lookup.get(state_name)
    state_type = str((state_definition or {}).get("type", "")).strip().lower()
    valid_values_text = str((state_definition or {}).get("valid_values", "")).strip()
    valid_values = [v.strip() for v in split_wiki_values(valid_values_text) if v.strip()]

    def definition_is_integer() -> bool:
        if "int" in state_type:
            return True
        if re.fullmatch(r"\s*-?\d+\s*-\s*-?\d+\s*", valid_values_text or ""):
            return True
        return bool(valid_values) and all(re.fullmatch(r"-?\d+", v) for v in valid_values)

    # Bedrock wants top_slot_bit as a boolean. The source data may describe
    # the same state as bottom/top or lower/upper; normalize that here before
    # it reaches Resources.json.
    if state_name == "top_slot_bit":
        if lowered in {"bottom", "lower", "false", "0"}:
            return "false"
        if lowered in {"top", "upper", "true", "1"}:
            return "true"
        return normalized_value

    # Critical: if the Bedrock state is integer, a source default/rule value of
    # false/true is not a Boolean state. It means the generator failed to choose
    # a numeric default. Use 0/1 so the palette entry remains valid Bedrock NBT.
    if definition_is_integer():
        if lowered in {"false", "bottom", "lower"}:
            return "0"
        if lowered in {"true", "top", "upper"}:
            return "1"
        return normalized_value

    if not state_definition_is_boolean(state_name, state_definition):
        return normalized_value

    if lowered in {"true", "1"}:
        return "true"
    if lowered in {"false", "0"}:
        return "false"
    return normalized_value


def normalize_bedrock_defaults(
    default_states: dict[str, object],
    allowed_state_lookup: dict[str, dict[str, str]],
) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for state_name, value in default_states.items():
        normalized[state_name] = normalize_bedrock_state_value(
            state_name,
            value,
            allowed_state_lookup,
        )
    return normalized


def normalize_bedrock_state_rules(
    state_rules: list[dict[str, object]],
    allowed_state_lookup: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    normalized_rules: list[dict[str, object]] = []
    for rule in state_rules:
        normalized_rule = dict(rule)
        bedrock_state = str(normalized_rule.get("bedrock_state", "")).strip()
        value_map = normalized_rule.get("value_map")
        if bedrock_state and isinstance(value_map, dict):
            normalized_rule["value_map"] = {
                str(java_value): normalize_bedrock_state_value(
                    bedrock_state,
                    bedrock_value,
                    allowed_state_lookup,
                )
                for java_value, bedrock_value in value_map.items()
            }
        normalized_rules.append(normalized_rule)
    return normalized_rules


def reconcile_allowed_state_valid_values(
    allowed_states: list[dict[str, str]],
    default_states: dict[str, str],
    state_rules: list[dict[str, object]],
) -> list[dict[str, str]]:
    observed_values_by_state: dict[str, set[str]] = {}

    def add_observed(state_name: str, value: object) -> None:
        state_name = str(state_name or "").strip()
        if not state_name:
            return
        observed_values_by_state.setdefault(state_name, set()).add(str(value).strip())

    for state_name, value in (default_states or {}).items():
        add_observed(state_name, value)

    for rule in state_rules or []:
        bedrock_state = str(rule.get("bedrock_state", "")).strip()
        value_map = rule.get("value_map")
        if not bedrock_state or not isinstance(value_map, dict):
            continue
        for mapped_value in value_map.values():
            add_observed(bedrock_state, mapped_value)

    def parse_existing_values(valid_values: str) -> list[str]:
        return split_wiki_values(valid_values or "")

    def is_bool_token(value: str) -> bool:
        return value.strip().lower() in {"true", "false", "0", "1"}

    def is_int_token(value: str) -> bool:
        return bool(re.fullmatch(r"-?\d+", value.strip()))

    def state_definition_is_integer_row(state_copy: dict[str, str]) -> bool:
        state_type = str(state_copy.get("type", "")).strip().lower()
        valid_values_text = str(state_copy.get("valid_values", "")).strip()
        existing_values = parse_existing_values(valid_values_text)
        if "int" in state_type:
            return True
        if re.fullmatch(r"\s*-?\d+\s*-\s*-?\d+\s*", valid_values_text or ""):
            return True
        return bool(existing_values) and all(is_int_token(value) for value in existing_values)

    normalized_states: list[dict[str, str]] = []
    for state in allowed_states:
        state_copy = dict(state)
        state_name = state_copy.get("name", "").strip()
        observed = sorted(v for v in observed_values_by_state.get(state_name, set()) if v != "")

        if not observed:
            normalized_states.append(state_copy)
            continue

        # Preserve source-declared Integer states. Do not let bogus false/true
        # defaults rewrite an integer state schema to Boolean; convert observed
        # bool-ish tokens to 0/1 for range calculation.
        if state_definition_is_integer_row(state_copy):
            converted_observed: list[str] = []
            for value in observed:
                lowered = value.strip().lower()
                if lowered in {"false", "bottom", "lower"}:
                    converted_observed.append("0")
                elif lowered in {"true", "top", "upper"}:
                    converted_observed.append("1")
                else:
                    converted_observed.append(value)

            if all(is_int_token(value) for value in converted_observed):
                int_values = sorted({int(value) for value in converted_observed})
                if int_values:
                    existing_values = parse_existing_values(state_copy.get("valid_values", ""))
                    existing_int_values = [int(v) for v in existing_values if is_int_token(v)]
                    if existing_int_values:
                        int_values.extend(existing_int_values)
                    state_copy["valid_values"] = f"{min(int_values)} - {max(int_values)}"
                    if not state_copy.get("type", "").strip():
                        state_copy["type"] = "Integer"
                normalized_states.append(state_copy)
                continue

        if all(is_bool_token(value) for value in observed):
            state_copy["valid_values"] = "True, False"
            if not state_copy.get("type", "").strip():
                state_copy["type"] = "Boolean"
            normalized_states.append(state_copy)
            continue

        if all(is_int_token(value) for value in observed):
            int_values = sorted({int(value) for value in observed})
            if int_values:
                state_copy["valid_values"] = f"{int_values[0]} - {int_values[-1]}"
                if not state_copy.get("type", "").strip():
                    state_copy["type"] = "Integer"
            normalized_states.append(state_copy)
            continue

        existing_values = parse_existing_values(state_copy.get("valid_values", ""))
        if not existing_values:
            state_copy["valid_values"] = ", ".join(observed)
            normalized_states.append(state_copy)
            continue

        existing_set = set(existing_values)
        merged_values = list(existing_values)
        for value in observed:
            if value not in existing_set:
                merged_values.append(value)
                existing_set.add(value)

        state_copy["valid_values"] = ", ".join(merged_values)
        normalized_states.append(state_copy)

    return normalized_states


def parse_pipe_list(value: str) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split("|") if part.strip()]


def build_intrinsic_aliases(name: str) -> set[str]:
    aliases: set[str] = set()
    text = humanize_block_name(name)
    if not text:
        return aliases

    aliases.add(text)
    aliases.add(text.replace(" wall ", " "))
    aliases.add(text.replace(" block", ""))

    if text == "golden rail":
        aliases.update({"powered rail", "powered rail block"})
    if " rail" in text:
        aliases.add(text + " block")
    if text.endswith(" torch"):
        aliases.add(text.replace(" wall ", " "))
    if text == "oak door":
        aliases.add("wooden door")
    if text.endswith(" door") and "oak" not in text:
        aliases.add(text.replace(" door", " door"))
    if text.endswith(" slab"):
        wood_tokens = {"oak", "spruce", "birch", "jungle", "acacia", "dark oak", "wood"}
        if any(token in text for token in wood_tokens):
            aliases.update({"wooden slab", text.replace("oak", "wood")})
    if text.endswith(" bed"):
        aliases.add("bed")
    if text.endswith(" trapdoor"):
        aliases.add("trapdoor")
    if text.startswith("potted "):
        aliases.add("flower pot")
    if text in {"seagrass", "tall seagrass"}:
        aliases.add("sea grass")
    if text in {"short grass", "fern", "large fern", "tall grass"}:
        aliases.add("tall grass")
    if text == "grass":
        aliases.add("grass block")
    if "double plant" in text or text in {"sunflower", "lilac", "rose bush", "peony"}:
        aliases.add("double plant")

    return {alias.strip() for alias in aliases if alias.strip()}


def unique_state_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    deduped: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        state_name = row.get("state", "").strip()
        if not state_name or state_name in seen:
            continue
        deduped.append(row)
        seen.add(state_name)
    return deduped


def merge_note_values(rows: list[dict[str, str]], key: str) -> str:
    values: list[str] = []
    seen: set[str] = set()
    for row in rows:
        value = row.get(key, "").strip()
        if value and value not in seen:
            values.append(value)
            seen.add(value)
    return "\n\n".join(values)


def resolve_intrinsic_rows(
    intrinsic_by_block: dict[str, list[dict[str, str]]],
    candidates: list[str],
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for candidate in candidates:
        if not candidate:
            continue
        normalized = normalize_block_name(candidate)
        rows.extend(intrinsic_by_block.get(normalized, []))
        for alias in build_intrinsic_aliases(normalized):
            rows.extend(intrinsic_by_block.get(normalize_block_name(alias), []))
    return unique_state_rows(rows)


def build_trait_map(trait_rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    trait_map: dict[str, dict[str, str]] = {}
    for row in trait_rows:
        state_name = (
            row.get("block_state_name", "").strip()
            or row.get("state", "").strip()
            or row.get("name", "").strip()
        )
        if state_name:
            trait_map[state_name] = row
    return trait_map


def build_family_index(family_rows: list[dict[str, str]]) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, object]]]:
    families_by_member: dict[str, dict[str, object]] = {}
    families_by_signature: dict[str, dict[str, object]] = {}
    for row in family_rows:
        state_names = [value for value in row.get("state_names", "").split("|") if value]
        family = {
            "family_id": row.get("family_id", "").strip(),
            "state_names": state_names,
            "defaults": parse_json_object(row.get("default_states", "")),
            "source": row.get("source", "").strip(),
            "state_rules_json": row.get("state_rules_json", "").strip(),
            "strip_java_states": row.get("strip_java_states", "").strip(),
            "conversion_mode": row.get("conversion_mode", "").strip(),
        }
        signature = row.get("signature", "").strip()
        if signature:
            families_by_signature[signature] = family
        for member in row.get("member_blocks", "").split("|"):
            member = member.strip()
            if member:
                families_by_member[normalize_block_name(member)] = family
    return families_by_member, families_by_signature


def build_resolution_index(resolution_rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    by_blockindex: dict[str, dict[str, str]] = {}
    for row in resolution_rows:
        blockindex = row.get("blockindex", "").strip()
        if blockindex:
            by_blockindex[blockindex] = row
    return by_blockindex


def build_manual_override_index(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    by_blockindex: dict[str, dict[str, str]] = {}
    for row in rows:
        blockindex = row.get("blockindex", "").strip()
        if blockindex:
            by_blockindex[blockindex] = row
    return by_blockindex


def infer_allowed_states_from_aux_examples(
    default_states: dict[str, str],
    aux_examples: list[dict[str, str]],
    trait_map: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    state_names: list[str] = []
    seen: set[str] = set()

    for state_name in default_states.keys():
        if state_name not in seen:
            state_names.append(state_name)
            seen.add(state_name)

    for example in aux_examples:
        for state_name in example.get("states", {}).keys():
            if state_name not in seen:
                state_names.append(state_name)
                seen.add(state_name)

    inferred: list[dict[str, str]] = []
    for state_name in state_names:
        trait = trait_map.get(state_name, {})
        inferred.append(
            {
                "name": state_name,
                "type": trait.get("type", "").strip(),
                "valid_values": trait.get("valid_values", "").strip(),
                "description": trait.get("description", "").strip(),
            }
        )
    return inferred


def infer_allowed_states_from_family(
    family: dict[str, object] | None,
    trait_map: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    if not family:
        return []
    inferred: list[dict[str, str]] = []
    for state_name in family.get("state_names", []):
        if not isinstance(state_name, str) or not state_name:
            continue
        trait = trait_map.get(state_name, {})
        inferred.append(
            {
                "name": state_name,
                "type": trait.get("type", "").strip(),
                "valid_values": trait.get("valid_values", "").strip(),
                "description": trait.get("description", "").strip(),
            }
        )
    return inferred


def state_rule(java_state: str, bedrock_state: str, value_map: dict[str, str] | None = None) -> dict[str, object]:
    rule: dict[str, object] = {
        "java_state": java_state,
        "bedrock_state": bedrock_state,
    }
    if value_map:
        rule["value_map"] = value_map
    return rule


def get_generated_conversion_mode(
    family: dict[str, object] | None,
    override_row: dict[str, str] | None,
) -> str:
    if override_row:
        explicit = override_row.get("conversion_mode", "").strip()
        if explicit:
            return explicit

    if family:
        family_mode = str(family.get("conversion_mode", "")).strip()
        if family_mode:
            return family_mode

    return ""


def get_generated_state_rules(
    wiki_matches: list[dict[str, str]],
    family: dict[str, object] | None,
    override_row: dict[str, str] | None,
    allowed_states: list[dict[str, str]],
) -> tuple[list[dict[str, object]], list[str]]:
    rules: list[dict[str, object]] = []
    strip_states: list[str] = []
    allowed_state_names = {
        state.get("name", "").strip()
        for state in allowed_states
        if state.get("name", "").strip()
    }

    def append_rule(java_state: str, bedrock_state: str, value_map: dict[str, str] | None = None) -> None:
        java_state = java_state.strip()
        bedrock_state = bedrock_state.strip()
        if not java_state or not bedrock_state:
            return

        preferred_state = ""
        for candidate_name in candidate_bedrock_state_names_for_java_state(java_state):
            if candidate_name in allowed_state_names:
                preferred_state = candidate_name
                break
        if preferred_state:
            bedrock_state = preferred_state
        
        candidate = state_rule(java_state, bedrock_state, value_map or None)
        for index, existing in enumerate(rules):
            if existing.get("java_state") != java_state or existing.get("bedrock_state") != bedrock_state:
                continue
            existing_has_map = isinstance(existing.get("value_map"), dict) and bool(existing.get("value_map"))
            new_has_map = isinstance(candidate.get("value_map"), dict) and bool(candidate.get("value_map"))
            if new_has_map and not existing_has_map:
                rules[index] = candidate
            return
        rules.append(candidate)

    def append_strip(state_name: str) -> None:
        state_name = state_name.strip()
        if state_name and state_name not in strip_states:
            strip_states.append(state_name)

    # Highest priority: explicit manual override rows.
    # Supported columns are intentionally data-shaped and optional so the CSV can evolve:
    #   state_rules_json: JSON list of {java_state, bedrock_state, value_map?}
    #   strip_java_states: pipe-separated list
    if override_row:
        state_rules_json = override_row.get("state_rules_json", "").strip()
        if state_rules_json:
            try:
                parsed_rules = json.loads(state_rules_json)
            except json.JSONDecodeError:
                parsed_rules = []
            if isinstance(parsed_rules, list):
                for parsed_rule in parsed_rules:
                    if not isinstance(parsed_rule, dict):
                        continue
                    java_state = str(parsed_rule.get("java_state", ""))
                    bedrock_state = str(parsed_rule.get("bedrock_state", ""))
                    raw_value_map = parsed_rule.get("value_map")
                    value_map = None
                    if isinstance(raw_value_map, dict):
                        value_map = {str(k): str(v) for k, v in raw_value_map.items()}
                    append_rule(java_state, bedrock_state, value_map)

        for strip_state in parse_pipe_list(override_row.get("strip_java_states", "")):
            append_strip(strip_state)

    # Family rows are the normal Stage 2 data source.
    # Supported columns:
    #   state_rules_json: JSON list of {java_state, bedrock_state, value_map?}
    #   strip_java_states: pipe-separated list
    if family:
        state_rules_json = str(family.get("state_rules_json", "")).strip()
        if state_rules_json:
            try:
                parsed_rules = json.loads(state_rules_json)
            except json.JSONDecodeError:
                parsed_rules = []
            if isinstance(parsed_rules, list):
                for parsed_rule in parsed_rules:
                    if not isinstance(parsed_rule, dict):
                        continue
                    java_state = str(parsed_rule.get("java_state", ""))
                    bedrock_state = str(parsed_rule.get("bedrock_state", ""))
                    raw_value_map = parsed_rule.get("value_map")
                    value_map = None
                    if isinstance(raw_value_map, dict):
                        value_map = {str(k): str(v) for k, v in raw_value_map.items()}
                    append_rule(java_state, bedrock_state, value_map)

        for strip_state in parse_pipe_list(str(family.get("strip_java_states", ""))):
            append_strip(strip_state)

    # Wiki rows may carry explicit rules as well. These are notes-derived data, not code heuristics.
    # Supported columns:
    #   state_rules_json: JSON list of {java_state, bedrock_state, value_map?}
    #   strip_java_states: pipe-separated list
    for row in wiki_matches:
        state_rules_json = row.get("state_rules_json", "").strip()
        if state_rules_json:
            try:
                parsed_rules = json.loads(state_rules_json)
            except json.JSONDecodeError:
                parsed_rules = []
            if isinstance(parsed_rules, list):
                for parsed_rule in parsed_rules:
                    if not isinstance(parsed_rule, dict):
                        continue
                    java_state = str(parsed_rule.get("java_state", ""))
                    bedrock_state = str(parsed_rule.get("bedrock_state", ""))
                    raw_value_map = parsed_rule.get("value_map")
                    value_map = None
                    if isinstance(raw_value_map, dict):
                        value_map = {str(k): str(v) for k, v in raw_value_map.items()}
                    append_rule(java_state, bedrock_state, value_map)

        for strip_state in parse_pipe_list(row.get("strip_java_states", "")):
            append_strip(strip_state)

    return rules, strip_states


def infer_allowed_states_from_override(
    override_row: dict[str, str] | None,
    trait_map: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    if not override_row:
        return []
    state_names = parse_pipe_list(override_row.get("override_states", ""))
    inferred: list[dict[str, str]] = []
    for state_name in state_names:
        trait = trait_map.get(state_name, {})
        inferred.append(
            {
                "name": state_name,
                "type": trait.get("type", "").strip(),
                "valid_values": trait.get("valid_values", "").strip(),
                "description": trait.get("description", "").strip(),
            }
        )
    return inferred


def ensure_allowed_state(
    allowed_states: list[dict[str, str]],
    trait_map: dict[str, dict[str, str]],
    state_name: str,
    type_override: str = "",
    valid_values_override: str = "",
    description_override: str = "",
) -> None:
    if any(state.get("name") == state_name for state in allowed_states):
        return
    trait = trait_map.get(state_name, {})
    allowed_states.append(
        {
            "name": state_name,
            "type": type_override or trait.get("type", "").strip(),
            "valid_values": valid_values_override or trait.get("valid_values", "").strip(),
            "description": description_override or trait.get("description", "").strip(),
        }
    )


def upsert_state_rule(
    rules: list[dict[str, object]],
    java_state: str,
    bedrock_state: str,
    value_map: dict[str, str] | None = None,
) -> None:
    candidate = state_rule(java_state, bedrock_state, value_map)
    for index, existing in enumerate(rules):
        if existing.get("java_state") != java_state or existing.get("bedrock_state") != bedrock_state:
            continue
        existing_has_map = isinstance(existing.get("value_map"), dict) and bool(existing.get("value_map"))
        new_has_map = isinstance(candidate.get("value_map"), dict) and bool(candidate.get("value_map"))
        if new_has_map and not existing_has_map:
            rules[index] = candidate
        return
    rules.append(candidate)


def prune_unsafe_passthrough_rules(
    state_rules: list[dict[str, object]],
) -> list[dict[str, object]]:
    sanitized: list[dict[str, object]] = []
    for rule in state_rules:
        java_state = str(rule.get("java_state", "")).strip()
        bedrock_state = str(rule.get("bedrock_state", "")).strip()
        value_map = rule.get("value_map")
        has_map = isinstance(value_map, dict) and bool(value_map)

        # Generic safety rule:
        # A Java `type` enum should not passthrough to a differently named Bedrock
        # enum without an explicit value map.
        if java_state == "type" and bedrock_state != "type" and not has_map:
            continue

        sanitized.append(rule)
    return sanitized


def is_slab_block_id(block_id: str) -> bool:
    return strip_namespace(block_id).endswith("_slab")


def is_double_slab_block_id(block_id: str) -> bool:
    short_name = strip_namespace(block_id)
    return short_name.endswith("_double_slab") or short_name.startswith("double_") and short_name.endswith("_slab")


def build_aux_block_ids_by_state_value(
    aux_rows: list[dict[str, str]],
) -> dict[tuple[str, str], list[str]]:
    ids_by_state_value: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in aux_rows:
        parsed_block_id, states = parse_aux_states(row.get("block_states", ""))
        if not parsed_block_id:
            parsed_block_id = normalize_block_name(row.get("block_name", "").strip())
        if not parsed_block_id:
            continue

        parsed_block_id = normalize_block_name(parsed_block_id)
        if not is_slab_block_id(parsed_block_id):
            continue

        for state_name, state_value in states.items():
            state_name = state_name.strip()
            state_value = str(state_value).strip()
            if not state_name or state_value == "":
                continue
            key = (state_name, state_value)
            if parsed_block_id not in ids_by_state_value[key]:
                ids_by_state_value[key].append(parsed_block_id)
    return ids_by_state_value


def resolve_slab_bedrock_id_from_aux_data(
    minecraft_id: str,
    bedrock_id: str,
    default_states: dict[str, object],
    aux_block_ids_by_state_value: dict[tuple[str, str], list[str]],
) -> str:
    minecraft_id = normalize_block_name(minecraft_id)
    bedrock_id = normalize_block_name(bedrock_id)

    if not is_slab_block_id(minecraft_id):
        return bedrock_id

    if is_double_slab_block_id(minecraft_id):
        return bedrock_id

    ignored_state_names = {
        "top_slot_bit",
        "vertical_half",
        "minecraft:vertical_half",
    }

    candidates: list[str] = []
    for state_name, state_value in default_states.items():
        state_name = str(state_name).strip()
        state_value = str(state_value).strip()
        if not state_name or state_name in ignored_state_names or state_value == "":
            continue
        for candidate in aux_block_ids_by_state_value.get((state_name, state_value), []):
            if candidate not in candidates:
                candidates.append(candidate)

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) > 1:
        current = normalize_block_name(bedrock_id)
        if current in candidates:
            return current
        candidates_without_double = [candidate for candidate in candidates if not is_double_slab_block_id(candidate)]
        if len(candidates_without_double) == 1:
            return candidates_without_double[0]

    return bedrock_id


def apply_family_specific_builder_overrides(
    minecraft_id: str,
    bedrock_id: str,
    default_states: dict[str, str],
    allowed_states: list[dict[str, str]],
    generated_state_rules: list[dict[str, object]],
    generated_strip_states: list[str],
    trait_map: dict[str, dict[str, str]],
) -> str:
    canonical_rail_shape_map = {
        "north_south": "0",
        "east_west": "1",
        "ascending_east": "2",
        "ascending_west": "3",
        "ascending_north": "4",
        "ascending_south": "5",
        "south_east": "6",
        "south_west": "7",
        "north_west": "8",
        "north_east": "9",
    }
    canonical_powered_rail_shape_map = {
        "north_south": "0",
        "east_west": "1",
        "ascending_east": "2",
        "ascending_west": "3",
        "ascending_north": "4",
        "ascending_south": "5",
    }
    single_flower_map = {
        "minecraft:dandelion": ("minecraft:yellow_flower", {}),
        "minecraft:poppy": ("minecraft:red_flower", {"flower_type": "poppy"}),
        "minecraft:blue_orchid": ("minecraft:red_flower", {"flower_type": "orchid"}),
        "minecraft:allium": ("minecraft:red_flower", {"flower_type": "allium"}),
        "minecraft:azure_bluet": ("minecraft:red_flower", {"flower_type": "houstonia"}),
        "minecraft:red_tulip": ("minecraft:red_flower", {"flower_type": "tulip_red"}),
        "minecraft:orange_tulip": ("minecraft:red_flower", {"flower_type": "tulip_orange"}),
        "minecraft:white_tulip": ("minecraft:red_flower", {"flower_type": "tulip_white"}),
        "minecraft:pink_tulip": ("minecraft:red_flower", {"flower_type": "tulip_pink"}),
        "minecraft:oxeye_daisy": ("minecraft:red_flower", {"flower_type": "oxeye"}),
        "minecraft:cornflower": ("minecraft:red_flower", {"flower_type": "cornflower"}),
        "minecraft:lily_of_the_valley": ("minecraft:red_flower", {"flower_type": "lily_of_the_valley"}),
    }
    double_plant_map = {
        "minecraft:sunflower": "sunflower",
        "minecraft:lilac": "syringa",
        "minecraft:tall_grass": "grass",
        "minecraft:large_fern": "fern",
        "minecraft:rose_bush": "rose",
        "minecraft:peony": "paeonia",
    }
    short_plant_map = {
        "minecraft:short_grass": "tall",
        "minecraft:fern": "fern",
    }
    standing_torches = {
        "minecraft:torch",
        "minecraft:redstone_torch",
        "minecraft:soul_torch",
    }
    wall_torches = {
        "minecraft:wall_torch",
        "minecraft:redstone_wall_torch",
        "minecraft:soul_wall_torch",
    }
    crop_bedrock_ids = {
        "minecraft:wheat": "minecraft:wheat",
        "minecraft:carrots": "minecraft:carrots",
        "minecraft:potatoes": "minecraft:potatoes",
        "minecraft:beetroots": "minecraft:beetroot",
    }
    growth_identity_family = {
        "minecraft:wheat",
        "minecraft:carrots",
        "minecraft:potatoes",
        "minecraft:pumpkin_stem",
        "minecraft:melon_stem",
    }
    growth_sparse_family = {
        "minecraft:beetroots": {"0": "0", "1": "2", "2": "4", "3": "7"},
        "minecraft:sweet_berry_bush": {"0": "0", "1": "2", "2": "4", "3": "7"},
    }
    connection_java_states = ("north", "east", "south", "west", "waterlogged")

    def append_strip(java_state: str) -> None:
        if java_state not in generated_strip_states:
            generated_strip_states.append(java_state)

    # --- TRAPDOORS (DATA ONLY, NO SYNTHESIS) ---
    if minecraft_id.endswith("_trapdoor") or minecraft_id in {"minecraft:trapdoor", "minecraft:iron_trapdoor"}:
        allowed_state_names = {
            state.get("name", "").strip()
            for state in allowed_states
            if state.get("name", "").strip()
        }

        # keep only valid rules
        generated_state_rules[:] = [
            r for r in generated_state_rules
            if str(r.get("bedrock_state", "")).strip() in allowed_state_names
        ]

        expected = {"direction", "upside_down_bit", "open_bit"}
        if not expected.issubset(allowed_state_names):
            missing = sorted(expected - allowed_state_names)
            print(f"[DATA ERROR][TRAPDOOR] {minecraft_id} missing {missing}")

        # strip java-only
        append_strip("powered")
        append_strip("waterlogged")

        return bedrock_id

    # --- DOUBLE SLABS ONLY ---
    if is_double_slab_block_id(minecraft_id):
        append_strip("waterlogged")

        if normalize_block_name(minecraft_id) == "minecraft:petrified_oak_double_slab":
            bedrock_id = "minecraft:stone_double_slab"
            default_states.clear()
            default_states["stone_slab_type"] = "wood"
            allowed_states[:] = [
                state for state in allowed_states
                if state.get("name", "").strip() == "stone_slab_type"
            ]
            if not allowed_states:
                ensure_allowed_state(allowed_states, trait_map, "stone_slab_type")
            generated_state_rules[:] = []
            return bedrock_id

        generated_state_rules[:] = [
            rule for rule in generated_state_rules
            if (
                str(rule.get("java_state", "")).strip() != "type"
                and str(rule.get("bedrock_state", "")).strip() not in {
                    "top_slot_bit",
                    "vertical_half",
                    "minecraft:vertical_half",
                }
            )
        ]

        for key in ["top_slot_bit", "vertical_half", "minecraft:vertical_half"]:
            default_states.pop(key, None)

        allowed_states[:] = [
            state for state in allowed_states
            if state.get("name", "").strip() not in {
                "top_slot_bit",
                "vertical_half",
                "minecraft:vertical_half",
            }
        ]

        return bedrock_id
    
    # --- SINGLE SLABS ---
    # Java slabs expose `type=bottom|top|double` plus waterlogged.
    # Bedrock single slabs use `top_slot_bit=false|true` for bottom/top.
    # Double-slab export is handled by the separate *_double_slab block branch above.
    if is_slab_block_id(minecraft_id):
        append_strip("waterlogged")

        ensure_allowed_state(allowed_states, trait_map, "top_slot_bit")

        vertical_half_keys = {"minecraft:vertical_half", "vertical_half"}
        vertical_half_value = None
        for key in list(default_states.keys()):
            if key not in vertical_half_keys:
                continue
            vertical_half_value = default_states.pop(key)

        vertical_half_map = {
            "bottom": "false",
            "lower": "false",
            "top": "true",
            "upper": "true",
            "false": "false",
            "true": "true",
            "0": "false",
            "1": "true",
        }
        if vertical_half_value is not None:
            mapped_value = vertical_half_map.get(str(vertical_half_value).strip().lower())
            if mapped_value is not None:
                default_states["top_slot_bit"] = mapped_value

        if "top_slot_bit" in default_states:
            default_states["top_slot_bit"] = normalize_bedrock_state_value(
                "top_slot_bit",
                default_states["top_slot_bit"],
                {state.get("name", "").strip(): state for state in allowed_states if state.get("name", "").strip()},
            )
        else:
            default_states["top_slot_bit"] = "false"

        allowed_states[:] = [
            state for state in allowed_states
            if state.get("name", "").strip() not in vertical_half_keys
        ]

        generated_state_rules[:] = [
            rule for rule in generated_state_rules
            if (
                str(rule.get("java_state", "")).strip() != "waterlogged"
                and str(rule.get("bedrock_state", "")).strip() not in vertical_half_keys
                and not (
                    str(rule.get("java_state", "")).strip() == "type"
                    and str(rule.get("bedrock_state", "")).strip() != "top_slot_bit"
                )
            )
        ]

        upsert_state_rule(
            generated_state_rules,
            "type",
            "top_slot_bit",
            {"bottom": "false", "top": "true"},
        )

        return bedrock_id
    if minecraft_id in single_flower_map:
        bedrock_id, flower_defaults = single_flower_map[minecraft_id]
        default_states.clear()
        default_states.update(flower_defaults)
        ensure_allowed_state(allowed_states, trait_map, "flower_type")
        generated_state_rules[:] = []
        return bedrock_id

    if minecraft_id in double_plant_map:
        bedrock_id = "minecraft:double_plant"
        default_states.clear()
        default_states.update(
            {
                "double_plant_type": double_plant_map[minecraft_id],
                "upper_block_bit": "false",
            }
        )
        ensure_allowed_state(allowed_states, trait_map, "double_plant_type")
        ensure_allowed_state(allowed_states, trait_map, "upper_block_bit")
        generated_state_rules[:] = [
            rule for rule in generated_state_rules
            if rule.get("bedrock_state") in {"double_plant_type", "upper_block_bit"}
        ]
        upsert_state_rule(
            generated_state_rules,
            "half",
            "upper_block_bit",
            {"lower": "false", "upper": "true"},
        )
        return bedrock_id

    if minecraft_id in short_plant_map:
        bedrock_id = "minecraft:tallgrass"
        default_states.clear()
        default_states["tall_grass_type"] = short_plant_map[minecraft_id]
        ensure_allowed_state(allowed_states, trait_map, "tall_grass_type")
        generated_state_rules[:] = []
        return bedrock_id

    if minecraft_id.endswith("_sapling"):
        ensure_allowed_state(allowed_states, trait_map, "age_bit")
        if "age_bit" not in default_states:
            default_states["age_bit"] = "false"
        upsert_state_rule(
            generated_state_rules,
            "stage",
            "age_bit",
            {"0": "false", "1": "true"},
        )
        return bedrock_id

    if minecraft_id in growth_identity_family:
        bedrock_id = crop_bedrock_ids.get(minecraft_id, bedrock_id)
        ensure_allowed_state(allowed_states, trait_map, "growth")
        if "growth" not in default_states:
            default_states["growth"] = "0"
        upsert_state_rule(
            generated_state_rules,
            "age",
            "growth",
            {str(i): str(i) for i in range(8)},
        )
        return bedrock_id

    if minecraft_id in growth_sparse_family:
        bedrock_id = crop_bedrock_ids.get(minecraft_id, bedrock_id)
        ensure_allowed_state(allowed_states, trait_map, "growth")
        if "growth" not in default_states:
            default_states["growth"] = "0"
        upsert_state_rule(
            generated_state_rules,
            "age",
            "growth",
            growth_sparse_family[minecraft_id],
        )
        return bedrock_id

    if minecraft_id in standing_torches:
        ensure_allowed_state(allowed_states, trait_map, "torch_facing_direction")
        default_states["torch_facing_direction"] = "top"
        generated_state_rules[:] = []
        return bedrock_id

    if minecraft_id in wall_torches:
        ensure_allowed_state(allowed_states, trait_map, "torch_facing_direction")
        default_states["torch_facing_direction"] = "west"
        generated_state_rules[:] = []
        upsert_state_rule(
            generated_state_rules,
            "facing",
            "torch_facing_direction",
            {"east": "west", "west": "east", "north": "south", "south": "north"},
        )
        return bedrock_id

    if minecraft_id.endswith("_fence_gate") or minecraft_id == "minecraft:fence_gate":
        ensure_allowed_state(allowed_states, trait_map, "direction")
        ensure_allowed_state(allowed_states, trait_map, "in_wall_bit")
        ensure_allowed_state(allowed_states, trait_map, "open_bit")
        default_states["direction"] = "0"
        if "in_wall_bit" not in default_states:
            default_states["in_wall_bit"] = "false"
        if "open_bit" not in default_states:
            default_states["open_bit"] = "false"
        upsert_state_rule(
            generated_state_rules,
            "facing",
            "direction",
            {"south": "0", "west": "1", "north": "2", "east": "3"},
        )
        upsert_state_rule(
            generated_state_rules,
            "in_wall",
            "in_wall_bit",
            {"false": "false", "true": "true", "0": "false", "1": "true"},
        )
        upsert_state_rule(
            generated_state_rules,
            "open",
            "open_bit",
            {"false": "false", "true": "true", "0": "false", "1": "true"},
        )
        return bedrock_id

    if minecraft_id.endswith("_fence") and not allowed_states:
        for state_name in connection_java_states:
            append_strip(state_name)
        return bedrock_id

    if minecraft_id.endswith("_pane") and not allowed_states:
        for state_name in connection_java_states:
            append_strip(state_name)
        return bedrock_id

    if minecraft_id.endswith("_wall"):
        ensure_allowed_state(allowed_states, trait_map, "wall_connection_type_east")
        ensure_allowed_state(allowed_states, trait_map, "wall_connection_type_north")
        ensure_allowed_state(allowed_states, trait_map, "wall_connection_type_south")
        ensure_allowed_state(allowed_states, trait_map, "wall_connection_type_west")
        ensure_allowed_state(allowed_states, trait_map, "wall_post_bit")
        if "wall_connection_type_east" not in default_states:
            default_states["wall_connection_type_east"] = "none"
        if "wall_connection_type_north" not in default_states:
            default_states["wall_connection_type_north"] = "none"
        if "wall_connection_type_south" not in default_states:
            default_states["wall_connection_type_south"] = "none"
        if "wall_connection_type_west" not in default_states:
            default_states["wall_connection_type_west"] = "none"
        if "wall_post_bit" not in default_states:
            default_states["wall_post_bit"] = "true"
        upsert_state_rule(
            generated_state_rules,
            "east",
            "wall_connection_type_east",
            {"none": "none", "low": "short", "tall": "tall"},
        )
        upsert_state_rule(
            generated_state_rules,
            "north",
            "wall_connection_type_north",
            {"none": "none", "low": "short", "tall": "tall"},
        )
        upsert_state_rule(
            generated_state_rules,
            "south",
            "wall_connection_type_south",
            {"none": "none", "low": "short", "tall": "tall"},
        )
        upsert_state_rule(
            generated_state_rules,
            "west",
            "wall_connection_type_west",
            {"none": "none", "low": "short", "tall": "tall"},
        )
        upsert_state_rule(
            generated_state_rules,
            "up",
            "wall_post_bit",
            {"false": "false", "true": "true", "0": "false", "1": "true"},
        )
        return bedrock_id

    if (
        (minecraft_id == "minecraft:lantern" or minecraft_id == "minecraft:soul_lantern" or minecraft_id.endswith("_lantern"))
        and minecraft_id not in {"minecraft:sea_lantern", "minecraft:jack_o_lantern"}
    ):
        ensure_allowed_state(allowed_states, trait_map, "hanging_bit")
        if "hanging_bit" not in default_states:
            default_states["hanging_bit"] = "false"
        upsert_state_rule(
            generated_state_rules,
            "hanging",
            "hanging_bit",
            {"false": "false", "true": "true", "0": "false", "1": "true"},
        )
        return bedrock_id

    if minecraft_id == "minecraft:chain" or minecraft_id.endswith("_chain"):
        if minecraft_id == "minecraft:chain_command_block":
            return bedrock_id
        ensure_allowed_state(allowed_states, trait_map, "pillar_axis")
        if "pillar_axis" not in default_states:
            default_states["pillar_axis"] = "y"
        upsert_state_rule(
            generated_state_rules,
            "axis",
            "pillar_axis",
            {"x": "x", "y": "y", "z": "z"},
        )
        return bedrock_id

    if "lightning_rod" in minecraft_id:
        ensure_allowed_state(allowed_states, trait_map, "facing_direction")
        ensure_allowed_state(allowed_states, trait_map, "powered_bit")
        if "facing_direction" not in default_states:
            default_states["facing_direction"] = "1"
        if "powered_bit" not in default_states:
            default_states["powered_bit"] = "false"
        upsert_state_rule(
            generated_state_rules,
            "facing",
            "facing_direction",
            {
                "down": "0",
                "up": "1",
                "north": "2",
                "south": "3",
                "west": "4",
                "east": "5",
            },
        )
        upsert_state_rule(
            generated_state_rules,
            "powered",
            "powered_bit",
            {"false": "false", "true": "true", "0": "false", "1": "true"},
        )
        return bedrock_id


    if minecraft_id == "minecraft:rail":
        ensure_allowed_state(allowed_states, trait_map, "rail_direction")
        if "rail_direction" not in default_states:
            default_states["rail_direction"] = "0"
        generated_state_rules[:] = [
            rule for rule in generated_state_rules
            if rule.get("bedrock_state") == "rail_direction" and rule.get("java_state") != "shape"
        ]
        upsert_state_rule(
            generated_state_rules,
            "shape",
            "rail_direction",
            canonical_rail_shape_map,
        )
        return bedrock_id

    if minecraft_id in {"minecraft:powered_rail", "minecraft:detector_rail", "minecraft:activator_rail"}:
        ensure_allowed_state(allowed_states, trait_map, "rail_data_bit")
        ensure_allowed_state(allowed_states, trait_map, "rail_direction")
        if "rail_data_bit" not in default_states:
            default_states["rail_data_bit"] = "false"
        if "rail_direction" not in default_states:
            default_states["rail_direction"] = "0"
        generated_state_rules[:] = [
            rule for rule in generated_state_rules
            if (
                rule.get("bedrock_state") in {"rail_data_bit", "rail_direction"}
                and not (
                    (rule.get("bedrock_state") == "rail_direction" and rule.get("java_state") == "shape")
                    or (rule.get("bedrock_state") == "rail_data_bit" and rule.get("java_state") == "powered")
                )
            )
        ]
        upsert_state_rule(
            generated_state_rules,
            "shape",
            "rail_direction",
            canonical_powered_rail_shape_map,
        )
        upsert_state_rule(
            generated_state_rules,
            "powered",
            "rail_data_bit",
            {
                "false": "false",
                "true": "true",
                "0": "false",
                "1": "true",
            },
        )
        return bedrock_id

    return bedrock_id


def is_blank_manual_override(override_row: dict[str, str] | None) -> bool:
    if not override_row:
        return False
    return not any(
        (override_row.get(key, "") or "").strip()
        for key in ["action", "override_family", "override_states", "override_defaults", "note"]
    )


def resolve_pattern_family(
    block_name: str,
    minecraft_id: str,
    bedrock_id: str,
    families_by_signature: dict[str, dict[str, object]],
) -> dict[str, object] | None:
    # Build stage must not infer families from block-name patterns.
    # Families come only from BedrockStateFamilies.csv / explicit manual overrides.
    (block_name, minecraft_id, bedrock_id, families_by_signature)
    return None


def get_wiki_section_patterns(block_name: str, minecraft_id: str, bedrock_id: str) -> set[str]:
    canonical = humanize_block_name(block_name)
    java_name = humanize_block_name(minecraft_id)
    bedrock_name = humanize_block_name(bedrock_id)
    names = {value for value in [canonical, java_name, bedrock_name] if value}
    patterns = set(names)

    def has(token: str) -> bool:
        return any(token in name for name in names)

    def ends(token: str) -> bool:
        return any(name.endswith(token) for name in names)

    if has("rail"):
        patterns.add("rails")
    if has("torch"):
        if has("redstone"):
            patterns.add("redstone torch")
        elif has("underwater"):
            patterns.add("underwater torch")
        else:
            patterns.add("torch and soul torch")
    if ends("door"):
        patterns.add("doors")
    if ends("trapdoor"):
        patterns.add("trapdoors")
    if ends("stairs"):
        patterns.add("stairs")
    if ends("bed"):
        patterns.add("beds")
    if ends("slab"):
        patterns.add("slabs")
    if has("lantern"):
        patterns.add("lantern and soul lantern")
    if has("potted"):
        patterns.add("flower pot")
    if has("flower") or canonical in {"dandelion", "poppy", "blue_orchid".replace("_", " ")}:
        patterns.add("flowers")
    if canonical in {"sunflower", "lilac", "rose bush", "peony"}:
        patterns.update({"flowers", "double plant"})
    if canonical in {"short grass", "tall grass", "fern", "large fern"}:
        patterns.add("tall grass and large fern")
    if canonical in {"seagrass", "tall seagrass"}:
        patterns.add("tall seagrass")

    return {slugify(pattern) for pattern in patterns if pattern}


def get_matching_wiki_rows(wiki_rows: list[dict[str, str]], block_name: str, minecraft_id: str, bedrock_id: str) -> list[dict[str, str]]:
    patterns = get_wiki_section_patterns(block_name, minecraft_id, bedrock_id)
    matches: list[dict[str, str]] = []
    for row in wiki_rows:
        section_slug = slugify(row.get("section_name", ""))
        if section_slug and section_slug in patterns:
            matches.append(row)
    return matches


def normalize_wiki_state_name(value: str) -> str:
    value = value.strip()
    value = re.sub(r"\([^)]*\)", "", value)
    value = value.replace("— [ sic ]", "")
    value = value.replace("[ sic ]", "")
    return value.strip()


def split_wiki_values(value: str) -> list[str]:
    if not value:
        return []
    cleaned = value.replace(",", " ")
    cleaned = cleaned.replace("[ sic ]", "")
    parts = [part.strip() for part in cleaned.split() if part.strip()]
    ignored = {"unsupported", "not", "supported", "unused", "inaccessible"}
    return [part for part in parts if part.lower() not in ignored]


def get_matching_wiki_table_rows(
    wiki_table_rows: list[dict[str, str]],
    block_name: str,
    minecraft_id: str,
    bedrock_id: str,
) -> list[dict[str, str]]:
    patterns = get_wiki_section_patterns(block_name, minecraft_id, bedrock_id)
    matches: list[dict[str, str]] = []
    for row in wiki_table_rows:
        section_slug = slugify(row.get("section_name", ""))
        if section_slug and section_slug in patterns:
            matches.append(row)
    return matches


def normalize_runtime_bedrock_id(minecraft_id: str, bedrock_id: str) -> str:
    minecraft_id = minecraft_id.strip()
    bedrock_id = bedrock_id.strip() or minecraft_id

    if minecraft_id.endswith("_door") and minecraft_id != "minecraft:iron_door":
        return "minecraft:wooden_door"

    return bedrock_id


def parse_bedrock_value_labels_from_description(description: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    if not description:
        return labels

    for match in re.finditer(r"\b(\d+)\s*:\s*([^0-9]+?)(?=\s+\d+\s*:|$)", description):
        value = match.group(1).strip()
        label_text = match.group(2).strip().lower()
        label_text = label_text.replace("facing", " ")
        label_text = re.sub(r"[^a-z_ ]+", " ", label_text)
        tokens = [token for token in label_text.split() if token]
        for token in tokens:
            if token in {"down", "up", "north", "south", "west", "east", "bottom", "top", "true", "false"}:
                labels[token] = value
                break
    return labels


def parse_boolean_semantics_from_description(description: str) -> dict[str, str]:
    description = description.strip().lower()
    if not description:
        return {}

    mappings: dict[str, str] = {}
    patterns = [
        (r"false if .*?\bleft\b.*?true if .*?\bright\b", {"left": "false", "right": "true"}),
        (r"false if .*?\blower\b.*?true if .*?\bupper\b", {"lower": "false", "upper": "true"}),
        (r"false if .*?\bfoot\b.*?true if .*?\bhead\b", {"foot": "false", "head": "true"}),
        (r"false if .*?\bbottom\b.*?true if .*?\btop\b", {"bottom": "false", "top": "true"}),
    ]
    for pattern, value_map in patterns:
        if re.search(pattern, description):
            mappings.update(value_map)
    return mappings


def semantic_value_aliases(java_state: str, bedrock_state: str) -> dict[str, str]:
    if java_state == "attachment" and bedrock_state == "attachment":
        return {
            "floor": "standing",
            "ceiling": "hanging",
            "single_wall": "side",
            "double_wall": "multiple",
        }
    if java_state == "part" and bedrock_state == "head_piece_bit":
        return {"foot": "false", "head": "true"}
    if java_state == "type" and bedrock_state == "top_slot_bit":
        return {"bottom": "false", "top": "true"}
    if java_state == "hinge" and bedrock_state == "door_hinge_bit":
        return {"left": "false", "right": "true"}
    return {}


def make_wiki_value_map(java_values: list[str], bedrock_row: dict[str, str], java_state: str = "", bedrock_state: str = "") -> dict[str, str]:
    bedrock_allowed = split_wiki_values(bedrock_row.get("col_4", ""))
    bedrock_metadata_values = split_wiki_values(bedrock_row.get("col_5", ""))
    bedrock_description = bedrock_row.get("col_6", "")

    explicit_labels = parse_bedrock_value_labels_from_description(bedrock_description)
    if explicit_labels:
        mapped = {
            java_value: explicit_labels[java_value]
            for java_value in java_values
            if java_value in explicit_labels
        }
        if mapped:
            return mapped

    semantic_alias_map = semantic_value_aliases(java_state, bedrock_state)
    if semantic_alias_map:
        mapped = {
            java_value: semantic_alias_map[java_value]
            for java_value in java_values
            if java_value in semantic_alias_map
        }
        if mapped:
            return mapped

    boolean_semantics = parse_boolean_semantics_from_description(bedrock_description)
    if boolean_semantics:
        mapped = {
            java_value: boolean_semantics[java_value]
            for java_value in java_values
            if java_value in boolean_semantics
        }
        if mapped:
            return mapped

    if java_values and all(value in bedrock_allowed for value in java_values):
        return {value: value for value in java_values}

    if bedrock_allowed and bedrock_metadata_values and len(bedrock_allowed) == len(bedrock_metadata_values):
        allowed_to_meta = dict(zip(bedrock_allowed, bedrock_metadata_values))
        mapped = {
            java_value: allowed_to_meta[java_value]
            for java_value in java_values
            if java_value in allowed_to_meta
        }
        if mapped:
            return mapped

    if java_values == ["false", "true"] and "0" in bedrock_metadata_values and "1" in bedrock_metadata_values:
        return {"false": "0", "true": "1"}

    if java_values and bedrock_metadata_values and len(java_values) == len(bedrock_metadata_values):
        return dict(zip(java_values, bedrock_metadata_values))

    return {}


def count_candidate_bedrock_values(bedrock_row: dict[str, str]) -> int:
    labels = parse_bedrock_value_labels_from_description(bedrock_row.get("col_6", ""))
    if labels:
        return len(labels)

    allowed = split_wiki_values(bedrock_row.get("col_4", ""))
    metadata = split_wiki_values(bedrock_row.get("col_5", ""))
    if allowed and metadata and len(allowed) == len(metadata):
        return len(allowed)
    if metadata:
        return len(metadata)
    return len(allowed)


def candidate_bedrock_state_names_for_java_state(java_state: str) -> list[str]:
    java_state = java_state.strip()
    candidates = [java_state] if java_state else []

    alias_map = {
        "facing": ["direction", "weirdo_direction", "facing_direction", "minecraft:facing_direction"],
        "half": ["upside_down_bit", "upper_block_bit", "vertical_half", "top_slot_bit"],
        "open": ["open_bit"],
        "hinge": ["door_hinge_bit"],
        "attached": ["attached_bit"],
        "powered": ["rail_data_bit", "powered_bit"],
        "in_wall": ["in_wall_bit"],
        "conditional": ["conditional_bit"],
        "toggle": ["toggle_bit"],
        "lit": ["lit"],
        "waterlogged": ["waterlogged"],
        "hanging": ["hanging_bit", "hanging"],
        "occupied": ["occupied_bit"],
        "part": ["head_piece_bit"],
        "direction": ["direction", "facing_direction", "weirdo_direction"],
        "shape": ["rail_direction"],
        "type": ["top_slot_bit", "stone_slab_type", "stone_slab_type_2", "stone_slab_type_3", "stone_slab_type_4"],
    }

    lower = java_state.lower()
    aliases = alias_map.get(lower, [])
    for alias in aliases:
        if alias not in candidates:
            candidates.append(alias)

    return candidates


def canonicalize_state_alias_name(state_name: str, allowed_state_names: set[str]) -> str:
    alias_map = {
        "hanging": "hanging_bit",
        "vertical_half": "top_slot_bit",
        "minecraft:vertical_half": "top_slot_bit",
    }
    preferred = alias_map.get(state_name, state_name)
    if preferred in allowed_state_names:
        return preferred
    return state_name


def is_numeric_value_row(value: str) -> bool:
    value = value.strip()
    return bool(value) and re.fullmatch(r"[0-9 ]+", value) is not None


def collect_java_table_state_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    logical_rows: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    for row in rows:
        if row.get("row_index", "") == "0":
            continue

        col_1 = row.get("col_1", "").strip()
        col_2 = row.get("col_2", "").strip()
        col_3 = row.get("col_3", "").strip()
        col_4 = row.get("col_4", "").strip()

        state_name = normalize_wiki_state_name(col_1)
        if state_name and not state_name[0].isdigit() and col_3:
            current = {
                "state_name": state_name,
                "allowed_values": col_3,
                "description": col_4,
            }
            logical_rows.append(current)
            continue

        if current and col_1 and not col_3 and col_2:
            allowed_values = split_wiki_values(current.get("allowed_values", ""))
            for value in split_wiki_values(col_1):
                if value not in allowed_values:
                    allowed_values.append(value)
            current["allowed_values"] = " ".join(allowed_values)
            if col_2:
                current["description"] = (current.get("description", "") + " " + col_2).strip()

    return logical_rows


def collect_bedrock_table_state_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    logical_rows: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    for row in rows:
        if row.get("row_index", "") == "0":
            continue

        col_1 = row.get("col_1", "").strip()
        col_2 = row.get("col_2", "").strip()
        col_3 = row.get("col_3", "").strip()
        col_4 = row.get("col_4", "").strip()
        col_5 = row.get("col_5", "").strip()
        col_6 = row.get("col_6", "").strip()

        state_name = normalize_wiki_state_name(col_1)
        if state_name and not state_name[0].isdigit():
            current = {
                "state_name": state_name,
                "allowed_values": col_4,
                "metadata_values": col_5,
                "description": col_6,
            }
            logical_rows.append(current)
            continue

        if current and is_numeric_value_row(col_1):
            allowed_values = split_wiki_values(current.get("allowed_values", ""))
            metadata_values = split_wiki_values(current.get("metadata_values", ""))

            for value in split_wiki_values(col_1):
                if value not in allowed_values:
                    allowed_values.append(value)

            for value in split_wiki_values(col_2):
                if value not in metadata_values:
                    metadata_values.append(value)

            current["allowed_values"] = " ".join(allowed_values)
            current["metadata_values"] = " ".join(metadata_values)

            extra_description = col_6 or col_3
            if extra_description:
                current["description"] = (current.get("description", "") + " " + extra_description).strip()

    return logical_rows


def build_state_rules_from_wiki_tables(
    wiki_table_rows: list[dict[str, str]],
    allowed_states: list[dict[str, str]],
) -> list[dict[str, object]]:
    allowed_state_names = {
        state.get("name", "").strip()
        for state in allowed_states
        if state.get("name", "").strip()
    }
    if not allowed_state_names:
        return []

    tables_by_key: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in wiki_table_rows:
        tables_by_key[(row.get("section_name", ""), row.get("table_index", ""))].append(row)

    java_rows: list[dict[str, str]] = []
    bedrock_rows: list[dict[str, str]] = []

    for rows in tables_by_key.values():
        header = next((row for row in rows if row.get("row_index", "") == "0"), None)
        if not header:
            continue

        header_col_2 = header.get("col_2", "").strip().lower()
        header_col_3 = header.get("col_3", "").strip().lower()
        header_col_5 = header.get("col_5", "").strip().lower()

        if header_col_2 == "default value" and header_col_3 == "allowed values":
            java_rows.extend(collect_java_table_state_rows(rows))

        elif header_col_2 == "metadata bits" and header_col_5 == "values for metadata bits":
            bedrock_rows.extend(collect_bedrock_table_state_rows(rows))

    rules: list[dict[str, object]] = []

    def append_rule(rule: dict[str, object]) -> None:
        for index, existing in enumerate(rules):
            if existing.get("java_state") != rule.get("java_state"):
                continue
            if existing.get("bedrock_state") != rule.get("bedrock_state"):
                continue

            existing_has_map = isinstance(existing.get("value_map"), dict) and bool(existing.get("value_map"))
            new_has_map = isinstance(rule.get("value_map"), dict) and bool(rule.get("value_map"))

            if existing_has_map and not new_has_map:
                return
            if new_has_map and not existing_has_map:
                rules[index] = rule
                return
            if existing == rule:
                return

        rules.append(rule)

    for java_row in java_rows:
        java_state = normalize_wiki_state_name(java_row.get("state_name", ""))
        java_values = split_wiki_values(java_row.get("allowed_values", ""))
        if not java_state or not java_values:
            continue

        candidate_names = candidate_bedrock_state_names_for_java_state(java_state)
        for candidate_name in candidate_names:
            if candidate_name not in allowed_state_names:
                continue

            matching_bedrock_rows = [
                row for row in bedrock_rows
                if normalize_wiki_state_name(row.get("state_name", "")) in candidate_names
            ]
            if not matching_bedrock_rows:
                continue

            best_rule: dict[str, object] | None = None
            best_score: tuple[int, int, int] | None = None
            for bedrock_row in matching_bedrock_rows:
                value_map = make_wiki_value_map(
                    java_values,
                    {
                        "col_4": bedrock_row.get("allowed_values", ""),
                        "col_5": bedrock_row.get("metadata_values", ""),
                        "col_6": bedrock_row.get("description", ""),
                    },
                    java_state,
                    candidate_name,
                )

                rule = state_rule(java_state, candidate_name, value_map or None)
                coverage = len(value_map)
                candidate_values = count_candidate_bedrock_values(
                    {
                        "col_4": bedrock_row.get("allowed_values", ""),
                        "col_5": bedrock_row.get("metadata_values", ""),
                        "col_6": bedrock_row.get("description", ""),
                    }
                )
                extra_values = max(0, candidate_values - coverage)
                unsupported_penalty = 1 if "unsupported" in bedrock_row.get("description", "").lower() else 0
                score = (coverage, -extra_values, -unsupported_penalty)
                if best_score is None or score > best_score:
                    best_score = score
                    best_rule = rule

            if best_rule:
                append_rule(best_rule)

            break

    return rules


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a draft Resources-style Bedrock overlay from editable CSV intermediates.")
    parser.add_argument(
        "--assets-dir",
        default="CinterWebApp/static/Assets/CraftMaster/26.1",
        help="CraftMaster asset version directory",
    )
    parser.add_argument(
        "--intermediate-dir",
        default="CinterWebApp/static/Assets/CraftMaster/26.1/BedrockIntermediates",
        help="Directory containing edited CSV intermediates",
    )
    parser.add_argument(
        "--out",
        default="CinterWebApp/static/Assets/CraftMaster/26.1/Resources.bedrock.generated.json",
        help="Generated draft overlay path",
    )
    args = parser.parse_args()

    assets_dir = Path(args.assets_dir)
    intermediate_dir = Path(args.intermediate_dir)
    resources = load_resources(assets_dir / "Resources.json")

    trait_rows = read_csv(intermediate_dir / "BlockStateAndTraitListings.csv")
    intrinsic_rows = read_csv(intermediate_dir / "IntrinsicBlockStatesList.csv")
    aux_rows = read_csv(intermediate_dir / "AuxValueToBlockStateMap.csv")
    wiki_rows = read_csv(intermediate_dir / "BlockStatesWikiSections.csv")
    wiki_table_rows = read_csv(intermediate_dir / "BlockStatesWikiTables.csv")
    family_rows = read_csv(intermediate_dir / "BedrockStateFamilies.csv")
    resolution_rows = read_csv(intermediate_dir / "BedrockBlockResolution.csv")
    manual_override_rows = read_csv(intermediate_dir / "BedrockManualOverrides.csv")
    trait_map = build_trait_map(trait_rows)
    families_by_member, families_by_signature = build_family_index(family_rows)
    resolution_by_blockindex = build_resolution_index(resolution_rows)
    manual_overrides_by_blockindex = build_manual_override_index(manual_override_rows)
    aux_block_ids_by_state_value = build_aux_block_ids_by_state_value(aux_rows)

    intrinsic_by_block: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in intrinsic_rows:
        for block_name in split_list_field(row.get("associated_blocks", "")):
            normalized = normalize_block_name(block_name)
            intrinsic_by_block[normalized].append(row)
            for alias in build_intrinsic_aliases(normalized):
                intrinsic_by_block[normalize_block_name(alias)].append(row)

    aux_zero_by_block: dict[str, tuple[str, dict[str, str]]] = {}
    aux_examples_by_block: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in aux_rows:
        block_name = row.get("block_name", "").strip()
        if not block_name:
            continue
        block_id = normalize_block_name(block_name)
        _, states = parse_aux_states(row.get("block_states", ""))
        aux_examples_by_block[block_id].append(
            {
                "aux_value": row.get("aux_value", "").strip(),
                "states": states,
            }
        )
        if row.get("aux_value", "").strip() == "0":
            parsed_block_id, parsed_states = parse_aux_states(row.get("block_states", ""))
            aux_zero_by_block[block_id] = (parsed_block_id or block_id, parsed_states)

    generated_blocks = []
    for block in resources.get("blocks", []):
        blockindex = str(block.get("blockindex", "")).strip()
        minecraft_id = block.get("minecraft_id", "").strip()
        bedrock_id = block.get("bedrock_id", "").strip() or minecraft_id
        if not minecraft_id:
            continue

        resource_default_states = dict(block.get("bedrock_states", {}) or {})
        bedrock_id = resolve_slab_bedrock_id_from_aux_data(
            minecraft_id,
            bedrock_id,
            resource_default_states,
            aux_block_ids_by_state_value,
        )
        aux_block_id, aux_default_states = aux_zero_by_block.get(bedrock_id, (bedrock_id, {}))
        default_states = dict(resource_default_states)
        default_states.update(aux_default_states)
        aux_examples = aux_examples_by_block.get(aux_block_id or bedrock_id, [])
        intrinsic_candidates = [
            aux_block_id,
            bedrock_id,
            minecraft_id,
            block.get("name", ""),
        ]
        intrinsic = resolve_intrinsic_rows(intrinsic_by_block, intrinsic_candidates)
        family = None
        for candidate in intrinsic_candidates:
            normalized = normalize_block_name(candidate)
            family = families_by_member.get(normalized)
            if family:
                break
        if not family:
            family = resolve_pattern_family(
                block.get("name", ""),
                minecraft_id,
                bedrock_id,
                families_by_signature,
            )
        override_row = manual_overrides_by_blockindex.get(blockindex)

        wiki_matches = get_matching_wiki_rows(
            wiki_rows,
            block.get("name", ""),
            minecraft_id,
            bedrock_id,
        )
        wiki_table_matches = get_matching_wiki_table_rows(
            wiki_table_rows,
            block.get("name", ""),
            minecraft_id,
            bedrock_id,
        )

        allowed_states = []
        for row in intrinsic:
            state_name = row.get("state", "").strip()
            if not state_name:
                continue
            allowed_states.append(
                {
                    "name": state_name,
                    "type": row.get("type", "").strip(),
                    "valid_values": row.get("valid_values", "").strip(),
                    "description": row.get("description", "").strip(),
                }
            )
        if not allowed_states:
            allowed_states = infer_allowed_states_from_aux_examples(default_states, aux_examples, trait_map)
        if not allowed_states:
            allowed_states = infer_allowed_states_from_family(family, trait_map)
        if not allowed_states:
            allowed_states = infer_allowed_states_from_override(override_row, trait_map)

            
        # --- PATCH: ensure allowed_states includes ALL observed states (defaults + aux) ---
        existing_names = {
            state.get("name", "").strip()
            for state in allowed_states
            if state.get("name", "").strip()
        }

        # include default states
        for state_name in default_states.keys():
            state_name = canonicalize_state_alias_name(state_name, existing_names)
            if state_name and state_name not in existing_names:
                trait = trait_map.get(state_name, {})
                allowed_states.append(
                    {
                        "name": state_name,
                        "type": trait.get("type", "").strip(),
                        "valid_values": trait.get("valid_values", "").strip(),
                        "description": trait.get("description", "").strip(),
                    }
                )
                existing_names.add(state_name)

        # include aux example states
        for example in aux_examples:
            for state_name in example.get("states", {}).keys():
                state_name = canonicalize_state_alias_name(state_name, existing_names)
                if state_name and state_name not in existing_names:
                    trait = trait_map.get(state_name, {})
                    allowed_states.append(
                        {
                            "name": state_name,
                            "type": trait.get("type", "").strip(),
                            "valid_values": trait.get("valid_values", "").strip(),
                            "description": trait.get("description", "").strip(),
                        }
                    )
                    existing_names.add(state_name)

        if family and not default_states:
            family_defaults = family.get("defaults", {})
            if isinstance(family_defaults, dict):
                default_states = dict(family_defaults)
        if override_row and override_row.get("override_defaults", "").strip():
            default_states.update(parse_json_object(override_row.get("override_defaults", "")))

        canonical_allowed_state_names = {
            state.get("name", "").strip()
            for state in allowed_states
            if state.get("name", "").strip()
        }
        canonical_defaults: dict[str, str] = {}
        for key, value in default_states.items():
            canonical_key = canonicalize_state_alias_name(key, canonical_allowed_state_names)
            if is_slab_block_id(minecraft_id) and canonical_key in {"vertical_half", "minecraft:vertical_half"}:
                canonical_key = "top_slot_bit"
            canonical_defaults[canonical_key] = value
        default_states = canonical_defaults
        allowed_state_lookup = {
            state.get("name", "").strip(): state
            for state in allowed_states
            if state.get("name", "").strip()
        }
        default_states = normalize_bedrock_defaults(default_states, allowed_state_lookup)

        family_signature = ""
        if family and isinstance(family.get("state_names", []), list):
            family_signature = "|".join([state for state in family.get("state_names", []) if isinstance(state, str)])
        if not family_signature and allowed_states:
            family_signature = "|".join(
                sorted(
                    state.get("name", "").strip()
                    for state in allowed_states
                    if state.get("name", "").strip()
                )
            )


        generated_state_rules, generated_strip_states = get_generated_state_rules(
            wiki_matches,
            family,
            override_row,
            allowed_states,
        )
        wiki_table_rules = build_state_rules_from_wiki_tables(
            wiki_table_matches,
            allowed_states,
        )
        for rule in wiki_table_rules:
            replaced = False
            for index, existing in enumerate(generated_state_rules):
                if existing.get("java_state") != rule.get("java_state"):
                    continue
                if existing.get("bedrock_state") != rule.get("bedrock_state"):
                    continue
                existing_has_map = isinstance(existing.get("value_map"), dict) and bool(existing.get("value_map"))
                new_has_map = isinstance(rule.get("value_map"), dict) and bool(rule.get("value_map"))
                if new_has_map and not existing_has_map:
                    generated_state_rules[index] = rule
                elif new_has_map and existing_has_map:
                    if rule.get("java_state") == "shape" and rule.get("bedrock_state") == "rail_direction":
                        existing_size = len(existing.get("value_map", {}))
                        new_size = len(rule.get("value_map", {}))
                        if any(state.get("name") == "rail_data_bit" for state in allowed_states):
                            if new_size < existing_size:
                                generated_state_rules[index] = rule
                        else:
                            if new_size > existing_size:
                                generated_state_rules[index] = rule
                replaced = True
                break

            if not replaced and rule not in generated_state_rules:
                generated_state_rules.append(rule)

        generated_state_rules = prune_unsafe_passthrough_rules(generated_state_rules)

        generated_conversion_mode = get_generated_conversion_mode(
            family,
            override_row,
        )

        bedrock_id = apply_family_specific_builder_overrides(
            minecraft_id,
            bedrock_id,
            default_states,
            allowed_states,
            generated_state_rules,
            generated_strip_states,
            trait_map,
        )

        if generated_strip_states:
            for key in generated_strip_states:
                default_states.pop(key, None)
            allowed_states = [state for state in allowed_states if state.get("name") not in set(generated_strip_states)]
            allowed_state_lookup = {
                state.get("name", "").strip(): state
                for state in allowed_states
                if state.get("name", "").strip()
            }

        if is_slab_block_id(minecraft_id):
            allowed_states = [
                state for state in allowed_states
                if state.get("name", "").strip() not in {"vertical_half", "minecraft:vertical_half"}
            ]
            default_states.pop("vertical_half", None)
            default_states.pop("minecraft:vertical_half", None)
        allowed_states = reconcile_allowed_state_valid_values(
            allowed_states,
            default_states,
            generated_state_rules,
        )
        allowed_state_lookup = {
            state.get("name", "").strip(): state
            for state in allowed_states
            if state.get("name", "").strip()
        }

        default_states = normalize_bedrock_defaults(default_states, allowed_state_lookup)
        generated_state_rules = normalize_bedrock_state_rules(generated_state_rules, allowed_state_lookup)

        classification = resolution_by_blockindex.get(blockindex, {}).get("classification", "")
        if override_row and override_row.get("action", "").strip():
            classification = override_row.get("action", "").strip()
        elif classification == "likely_stateless_or_undocumented" and allowed_states:
            classification = "stateful_promoted"
        elif (
            classification == "likely_stateless_or_undocumented"
            and not allowed_states
            and (minecraft_id.endswith("_fence") or minecraft_id.endswith("_pane"))
        ):
            classification = "assumed_stateless"
        elif classification == "likely_stateless_or_undocumented" and is_blank_manual_override(override_row):
            classification = "assumed_stateless"

        runtime_bedrock_id = normalize_runtime_bedrock_id(minecraft_id, bedrock_id)

        generated_blocks.append(
            {
                "blockindex": blockindex,
                "name": block.get("name", ""),
                "minecraft_id": minecraft_id,
                "bedrock_id": runtime_bedrock_id,
                "export": {
                    "defaults": default_states,
                    "conversion_mode": generated_conversion_mode,
                    "allowed_bedrock_states": allowed_states,
                    "state_rules": generated_state_rules,
                    "strip_java_states": generated_strip_states,
                    "wiki_java_notes": merge_note_values(wiki_matches, "java_notes"),
                    "wiki_bedrock_notes": merge_note_values(wiki_matches, "bedrock_notes"),
                    "wiki_notes": merge_note_values(wiki_matches, "notes"),
                    "aux_state_examples": aux_examples[:32],
                    "analysis": {
                        "classification": classification,
                        "resolution_source": resolution_by_blockindex.get(blockindex, {}).get("resolution_source", ""),
                        "family_id": resolution_by_blockindex.get(blockindex, {}).get("family_id", ""),
                        "family_signature": resolution_by_blockindex.get(blockindex, {}).get("family_signature", ""),
                        "manual_override": bool(override_row and (
                            override_row.get("action", "").strip()
                            or override_row.get("override_states", "").strip()
                            or override_row.get("override_defaults", "").strip()
                        )),
                    },
                },
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"blocks": generated_blocks, "traits": trait_rows}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote draft overlay to {out_path}")


if __name__ == "__main__":
    main()
