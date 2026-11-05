#!/usr/bin/env python3
"""Pokemon RAG workbook normalization helpers.

The workbook currently contains Minecraft/CraftMaster records as explicit
stand-in data.  This module is intentionally Pokemon-named so the final
Pokemon scraper can replace ``scrape_pokemon_source_records`` without changing
the build/runtime contract.
"""
from __future__ import annotations

import json
import csv
from pathlib import Path
from typing import Any, Iterable

TOPIC_ID = "pokemon"
TOPIC_DISPLAY_NAME = "Pokemon"
CORPUS_ID = "rag.pokemon"
WORKBOOK_NAME = "Pokemon_RAG.xlsx"
STAND_IN_SOURCE = "minecraft_craftmaster_example"


def _log(message: str) -> None:
    print(f"[PokemonRAGWorkbook] {message}", flush=True)


def _csv_sheets(workbook_path: Path):
    """Read converted worksheets directly; an XLSX file is never required."""
    prefix = workbook_path.stem + " - "
    paths = sorted(workbook_path.parent.glob(prefix + "*.csv"))
    if not paths:
        raise RuntimeError(f"No converted RAG CSV worksheets for {workbook_path}")
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield path.stem[len(prefix):], list(csv.reader(stream))


def _cell_value(value: Any) -> Any:
    if value is None:
        return ""
    return value


def read_pokemon_workbook_rows(workbook_path: Path) -> list[dict[str, Any]]:
    """Read every non-empty data row from the topic workbook.

    Minecraft rows are deliberately preserved as stand-in/example records until
    the real Pokemon source scraper is implemented.
    """
    rows: list[dict[str, Any]] = []
    for sheet_name, values in _csv_sheets(workbook_path):
        if not values:
            continue
        header_index = None
        for idx, candidate in enumerate(values[:10]):
            normalized = [str(v or "").strip() for v in candidate]
            if "id" in normalized or "record_id" in normalized:
                header_index = idx
                break
        if header_index is None:
            continue
        headers = [str(v or "").strip() for v in values[header_index]]
        for row_index, source_row in enumerate(values[header_index + 1 :], start=header_index + 2):
            if not any(v not in (None, "") for v in source_row):
                continue
            record = {}
            for col, value in enumerate(source_row):
                if col >= len(headers) or not headers[col]:
                    continue
                record[headers[col]] = _cell_value(value)
            record_id = str(record.get("id") or record.get("record_id") or "").strip()
            record["id"] = record_id or f"standin:{TOPIC_ID}:{sheet_name}:{row_index}"
            record["target_topic"] = TOPIC_ID
            record["target_corpus_id"] = CORPUS_ID
            record["stand_in"] = True
            record["stand_in_source"] = STAND_IN_SOURCE
            record["stand_in_sheet"] = sheet_name
            rows.append(record)
    _log(f"read rows={len(rows)} workbook={workbook_path}")
    return rows


def scrape_pokemon_source_records(*, workbook_path: Path) -> list[dict[str, Any]]:
    """Current functional scraper: normalize the workbook's stand-in rows.

    Replace this function with the real Pokemon source scraper later while
    preserving its return contract: a list of normalized record dictionaries.
    """
    return read_pokemon_workbook_rows(workbook_path)


def write_pokemon_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count
