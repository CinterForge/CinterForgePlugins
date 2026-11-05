#!/usr/bin/env python3
"""Minecraft/CraftMaster RAG spreadsheet sync/export helpers.

CraftMaster RAG data is authored as a folder of small spreadsheets instead of a
single workbook.  Each editable JSONL source gets its own ``.xlsx`` file in the
``CraftMaster_RAG`` folder, which keeps Excel usable and avoids giant mixed-role
workbooks.  Existing user cells are never overwritten: new columns and missing
records are appended, while hand-edited rows remain authoritative.

Cells intentionally do not contain JSON blobs.  Nested ``data``/``retrieval`` and
unknown extra fields are flattened into dotted columns such as
``data.output.item`` or ``retrieval.subject``.  Export reconstructs those nested
objects before regenerating JSONL artifacts.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Iterable

# Legacy single-workbook name kept only for migration/import.  New writes use the
# folder below so people can edit focused spreadsheets without huge JSON cells.
WORKBOOK_NAME = "Minecraft_RAG.xlsx"
WORKBOOK_FOLDER_NAME = "Minecraft_RAG"
EDITABLE_SPREADSHEET_FOLDER_NAME = "Editable"
REFERENCE_SPREADSHEET_FOLDER_NAME = "Reference"
DATA_SHEET_NAME = "Rows"
INDEX_SHEET_NAME = "Index"

EDITABLE_JSONL_FILES = (
    "curated_playbooks.jsonl",
    "curated_tables.jsonl",
    "strategy_chunks.jsonl",
    "correction_rules.jsonl",
)
REFERENCE_JSONL_FILES = (
    "capability_scenarios.jsonl",
    "capability_checklists.jsonl",
    "capability_craft_recipes.jsonl",
    "capability_brewing_recipes.jsonl",
    "capability_find_locations.jsonl",
    "capability_table_lookups.jsonl",
    "capability_glossary_entities.jsonl",
    # The raw Mojang dump is generated source data, not editable CraftMaster
    # authoring content.  Keeping it out of Excel prevents multi-megabyte,
    # thousands-row reference workbooks from dominating setup time.  Runtime
    # JSONL/manifest/index generation still includes java_official_*.jsonl.
    "java_official_26.2.jsonl",
)

SKIP_REFERENCE_SPREADSHEET_PREFIXES = (
    "java_official_",
)

CORE_COLUMNS = [
    "enabled",
    "record_id",
    "source_file",
    "id",
    "title",
    "function",
    "intent_class",
    "subject",
    "subject_type",
    "category",
    "format",
    "domain",
    "goal",
    "stage",
    "prerequisites",
    "aliases",
    "tags",
    "negative_matches",
    "retrieval_priority",
    "text",
    "grounded_answer",
    "answer_markdown",
    "source_path",
    "source",
    "confidence",
    "notes",
]

REFERENCE_COLUMNS = [
    "record_id",
    "source_file",
    "id",
    "title",
    "function",
    "category",
    "domain",
    "text",
    "answer_markdown",
    "tags",
    "source_path",
    "source",
    "confidence",
]

LIST_COLUMNS = {"aliases", "tags", "negative_matches", "prerequisites"}
INTERNAL_COLUMNS = {"enabled", "source_file", "record_id"}
CANONICAL_JSON_KEYS = {
    "id", "game", "edition", "domain", "category", "title", "format", "tags", "retrieval_priority",
    "text", "grounded_answer", "answer_markdown", "source", "source_path", "confidence", "data",
    "retrieval", "sha256", "version", "function", "intent_class", "subject", "subject_type", "goal",
    "stage", "prerequisites", "aliases", "negative_matches", "notes", "record_id", "enabled",
}


def _require_openpyxl():
    try:
        import openpyxl  # type: ignore
        from openpyxl import Workbook, load_workbook  # type: ignore
        from openpyxl.styles import Alignment, Font, PatternFill  # type: ignore
    except Exception as exc:  # pragma: no cover - only hit on build machines missing dependency.
        raise RuntimeError(
            "Minecraft RAG spreadsheet support requires the pure-Python build dependency openpyxl. "
            "Install it in the build environment or run without spreadsheet sync."
        ) from exc
    return openpyxl, Workbook, load_workbook, Alignment, Font, PatternFill


def _log(message: str) -> None:
    print(f"[MinecraftRAGWorkbook] {message}", flush=True)


def _worksheet_max_row_fast(ws) -> int:
    """Return the worksheet row count without repeatedly scanning every cell.

    openpyxl's public ``Worksheet.max_row`` can become very expensive after a
    large generated sheet has thousands of rows and many flattened columns.  The
    build path appends rows sequentially, so the internal current-row cursor is
    the accurate fast path once the sheet is loaded or created.  Falling back to
    the public property preserves compatibility with alternate worksheet
    implementations.
    """
    current = getattr(ws, "_current_row", None)
    if isinstance(current, int) and current > 0:
        return current
    return int(ws.max_row or 1)


def _worksheet_filter_ref(ws, header_count: int, max_row: int) -> str:
    try:
        from openpyxl.utils import get_column_letter  # type: ignore
        last_col = get_column_letter(max(1, header_count))
        return f"A1:{last_col}{max(1, max_row)}"
    except Exception:
        return ws.dimensions


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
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
            except Exception:
                value = {"id": f"malformed:{path.name}:{line_no}", "text": text, "notes": "Malformed JSONL row preserved for manual repair."}
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def _slug(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("minecraft:", "")
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "unknown"


def _row_record_id(source_file: str, row: dict[str, Any]) -> str:
    rid = str(row.get("record_id") or row.get("id") or "").strip()
    if rid:
        return rid
    seed = json.dumps(row, ensure_ascii=False, sort_keys=True)
    import hashlib
    return f"generated:{source_file}:{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:16]}"


def _spreadsheet_root(rag_dir: Path, folder_path: Path | None = None) -> Path:
    return folder_path or (rag_dir / WORKBOOK_FOLDER_NAME)


def _spreadsheet_role_folder(root: Path, *, editable: bool) -> Path:
    return root / (EDITABLE_SPREADSHEET_FOLDER_NAME if editable else REFERENCE_SPREADSHEET_FOLDER_NAME)


def _spreadsheet_path(rag_dir: Path, source_file: str, folder_path: Path | None = None, *, editable: bool | None = None) -> Path:
    root = _spreadsheet_root(rag_dir, folder_path)
    folder = _spreadsheet_role_folder(root, editable=editable) if editable is not None else root
    return folder / f"{Path(source_file).stem}.xlsx"


def _legacy_flat_spreadsheet_path(rag_dir: Path, source_file: str, folder_path: Path | None = None) -> Path:
    return _spreadsheet_path(rag_dir, source_file, folder_path, editable=None)


def _migrate_flat_sheet_if_needed(rag_dir: Path, source_file: str, target_path: Path, folder_path: Path | None = None) -> bool:
    """Copy a pre-split spreadsheet into its new role folder once.

    Earlier builds wrote every sheet directly under ``Minecraft_RAG/``.  When
    splitting into ``Editable`` and ``Reference`` subfolders, copy an existing
    flat workbook forward instead of making users manually move files.  The old
    flat file is left in place as a harmless migration source.
    """
    if target_path.exists():
        return False
    old_path = _legacy_flat_spreadsheet_path(rag_dir, source_file, folder_path)
    if not old_path.exists():
        return False
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(old_path, target_path)
    return True


def _as_cell_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, str)):
        return value
    # Complex values should normally be flattened before this point.  Keep a
    # readable fallback instead of silently dropping data from unexpected shapes.
    return str(value)


def _join_list(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " | ".join(str(v).strip() for v in value if str(v).strip())
    return str(value)


def _flatten(value: Any, prefix: str, out: dict[str, Any]) -> None:
    """Flatten nested JSON-compatible data into dotted spreadsheet columns."""
    if value is None:
        return
    if isinstance(value, dict):
        for key in sorted(value.keys(), key=str):
            child = f"{prefix}.{_slug(key)}" if prefix else _slug(key)
            _flatten(value[key], child, out)
        return
    if isinstance(value, list):
        if all(not isinstance(item, (dict, list)) for item in value):
            out[prefix] = _join_list(value)
            return
        for idx, item in enumerate(value, start=1):
            _flatten(item, f"{prefix}.{idx}", out)
        return
    out[prefix] = _as_cell_value(value)


def _row_to_sheet(row: dict[str, Any], source_file: str, columns: list[str], *, editable: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"enabled": True if editable else "", "source_file": source_file, "record_id": _row_record_id(source_file, row)}
    extra: dict[str, Any] = {}
    for key, value in row.items():
        if key == "data":
            _flatten(value, "data", out)
        elif key == "retrieval":
            _flatten(value, "retrieval", out)
        elif key in LIST_COLUMNS:
            out[key] = _join_list(value)
        elif key in columns or key in CANONICAL_JSON_KEYS:
            out[key] = _as_cell_value(value)
        else:
            extra[key] = value
    if extra:
        _flatten(extra, "extra", out)
    return out


def _parse_bool(value: Any, default: bool = True) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"0", "false", "no", "n", "disabled", "off", "skip"}


def _parse_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    if not text:
        return []
    # Legacy workbooks may still contain JSON list cells.  Accept them on read so
    # migration is non-destructive, but new writes never create JSON list cells.
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if str(v).strip()]
        except Exception:
            pass
    parts = re.split(r"\s*\|\s*|\s*,\s*", text)
    return [p.strip() for p in parts if p.strip()]


def _coerce_scalar(value: Any) -> Any:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        low = text.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return text
    return value


def _assign_path(root: dict[str, Any], dotted: str, value: Any) -> None:
    value = _coerce_scalar(value)
    if value is None:
        return
    parts = [p for p in dotted.split(".") if p]
    if not parts:
        return
    cur: dict[str, Any] = root
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _collapse_indexed_dicts(value: Any) -> Any:
    if isinstance(value, dict):
        collapsed = {k: _collapse_indexed_dicts(v) for k, v in value.items()}
        if collapsed and all(str(k).isdigit() for k in collapsed.keys()):
            return [collapsed[k] for k in sorted(collapsed.keys(), key=lambda x: int(str(x)))]
        return collapsed
    if isinstance(value, list):
        return [_collapse_indexed_dicts(v) for v in value]
    return value


def _parse_json_cell(value: Any) -> Any:
    """Legacy compatibility for old *_json columns only."""
    if value is None or value == "":
        return None
    if isinstance(value, (dict, list)):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        return None


def _sheet_row_to_json(row: dict[str, Any]) -> dict[str, Any] | None:
    if not _parse_bool(row.get("enabled"), default=True):
        return None
    result: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    for key, value in row.items():
        if key in INTERNAL_COLUMNS:
            continue
        if value is None or value == "":
            continue
        if key in LIST_COLUMNS:
            parsed = _parse_list(value)
            if parsed:
                result[key] = parsed
        elif key == "data_json":  # legacy monolithic workbook import
            parsed = _parse_json_cell(value)
            if parsed is not None:
                result["data"] = parsed
        elif key == "retrieval_json":  # legacy monolithic workbook import
            parsed = _parse_json_cell(value)
            if parsed is not None:
                result["retrieval"] = parsed
        elif key == "extra_json":  # legacy monolithic workbook import
            parsed = _parse_json_cell(value)
            if isinstance(parsed, dict):
                extra.update(parsed)
        elif key.startswith("data."):
            _assign_path(result.setdefault("data", {}), key[len("data."):], value)
        elif key.startswith("retrieval."):
            _assign_path(result.setdefault("retrieval", {}), key[len("retrieval."):], value)
        elif key.startswith("extra."):
            _assign_path(extra, key[len("extra."):], value)
        else:
            result[key] = value
    if extra:
        result.update(_collapse_indexed_dicts(extra))
    if "data" in result:
        result["data"] = _collapse_indexed_dicts(result["data"])
    if "retrieval" in result:
        result["retrieval"] = _collapse_indexed_dicts(result["retrieval"])
    if "id" not in result and row.get("record_id"):
        result["id"] = row.get("record_id")
    if not result.get("id") and not result.get("title") and not result.get("text"):
        return None
    return result


def _headers(ws) -> list[str]:
    if ws.max_row < 1:
        return []
    return [str(cell.value or "").strip() for cell in ws[1] if str(cell.value or "").strip()]


def _ensure_columns(ws, columns: list[str], rows: list[dict[str, Any]] | None = None) -> list[str]:
    headers = _headers(ws)
    if not headers:
        for col_idx, name in enumerate(columns, start=1):
            ws.cell(row=1, column=col_idx, value=name)
        headers = list(columns)
    for row in rows or []:
        for name in row.keys():
            if name not in headers:
                headers.append(name)
                ws.cell(row=1, column=len(headers), value=name)
    for name in columns:
        if name not in headers:
            headers.append(name)
            ws.cell(row=1, column=len(headers), value=name)
    return headers


def _apply_style(ws, *, editable: bool) -> None:
    _, _, _, Alignment, Font, PatternFill = _require_openpyxl()
    fill = PatternFill("solid", fgColor="0F766E" if editable else "475569")
    for cell in ws[1]:
        cell.fill = fill
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"
    width_map = {
        "title": 34, "text": 64, "grounded_answer": 64, "answer_markdown": 64,
        "aliases": 36, "tags": 32, "negative_matches": 32, "notes": 40,
    }
    headers = _headers(ws)
    for i, name in enumerate(headers, start=1):
        if name.startswith(("data.", "retrieval.", "extra.")):
            width = 28
        else:
            width = width_map.get(name, 18)
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width
    max_row = _worksheet_max_row_fast(ws)
    for row in ws.iter_rows(min_row=2, max_row=min(max_row, 500)):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    ws.auto_filter.ref = _worksheet_filter_ref(ws, len(headers), max_row)


def _existing_row_keys(ws, headers: list[str]) -> set[str]:
    key_cols = [headers.index(k) + 1 for k in ("record_id", "id") if k in headers]
    keys: set[str] = set()
    max_row = _worksheet_max_row_fast(ws)
    for r in range(2, max_row + 1):
        for c in key_cols:
            value = ws.cell(row=r, column=c).value
            if value:
                keys.add(str(value).strip())
    return keys


def _load_or_create_spreadsheet(path: Path, *, title: str, role: str):
    _, Workbook, load_workbook, *_ = _require_openpyxl()
    if path.exists():
        return load_workbook(path)
    wb = Workbook()
    idx = wb.active
    idx.title = INDEX_SHEET_NAME
    idx.append(["Minecraft RAG Spreadsheet", title])
    idx.append(["Role", role])
    wb.create_sheet(DATA_SHEET_NAME)
    return wb


def _upsert_jsonl_spreadsheet(path: Path, source_file: str, rows: list[dict[str, Any]], *, editable: bool, version: str = "") -> dict[str, Any]:
    role = "editable_source" if editable else "generated_reference"
    wb = _load_or_create_spreadsheet(path, title=source_file, role=role)
    if INDEX_SHEET_NAME not in wb.sheetnames:
        wb.create_sheet(INDEX_SHEET_NAME, 0)
    if DATA_SHEET_NAME not in wb.sheetnames:
        wb.create_sheet(DATA_SHEET_NAME)
    idx = wb[INDEX_SHEET_NAME]
    idx.delete_rows(1, idx.max_row)
    idx.append(["Minecraft RAG Spreadsheet", source_file])
    idx.append(["Role", role])
    idx.append(["Updated Unix", int(time.time())])
    idx.append(["Version", version])
    idx.append(["Source JSONL", source_file])
    idx.append(["Rule", "Existing edited cells win. New generated records/columns append only."])
    idx.append(["Cell contract", "No JSON blobs. Nested fields use dotted columns such as data.foo and retrieval.subject."])

    ws = wb[DATA_SHEET_NAME]
    columns = CORE_COLUMNS if editable else REFERENCE_COLUMNS
    normalized_rows = [_row_to_sheet(raw, source_file, columns, editable=editable) for raw in rows]
    headers = _ensure_columns(ws, columns, normalized_rows)
    keys = _existing_row_keys(ws, headers)
    appended = 0
    next_row = _worksheet_max_row_fast(ws) + 1
    for normalized in normalized_rows:
        key = str(normalized.get("record_id") or normalized.get("id") or "").strip()
        if key and key in keys:
            continue
        r = next_row
        next_row += 1
        for c, name in enumerate(headers, start=1):
            ws.cell(row=r, column=c, value=normalized.get(name, ""))
        if key:
            keys.add(key)
        appended += 1
    _apply_style(idx, editable=False)
    _apply_style(ws, editable=editable)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return {"path": str(path), "source_file": source_file, "rows": len(rows), "appended": appended, "editable": editable}


def _legacy_workbook_path(rag_dir: Path, workbook_path: Path | None = None) -> Path:
    return workbook_path or (rag_dir / WORKBOOK_NAME)


def _folder_path(rag_dir: Path, workbook_path: Path | None = None) -> Path:
    if workbook_path is None:
        return rag_dir / WORKBOOK_FOLDER_NAME
    if workbook_path.suffix.lower() == ".xlsx":
        return workbook_path.with_suffix("")
    return workbook_path


def update_workbook_from_rag_dir(rag_dir: Path, workbook_path: Path | None = None, *, version: str = "") -> dict[str, Any]:
    """Create/update the RAG spreadsheet folder without overwriting edits.

    ``workbook_path`` remains accepted for compatibility.  If it points to the
    old ``Minecraft_RAG.xlsx`` path, the new folder becomes
    ``Minecraft_RAG/`` next to that legacy file.
    """
    folder = _folder_path(rag_dir, workbook_path)
    editable_folder = _spreadsheet_role_folder(folder, editable=True)
    reference_folder = _spreadsheet_role_folder(folder, editable=False)
    summary: dict[str, Any] = {
        "folder": str(folder),
        "editable_folder": str(editable_folder),
        "reference_folder": str(reference_folder),
        "spreadsheets": {},
    }
    _log(f"sync folder={folder} editable_folder={editable_folder} reference_folder={reference_folder}")
    for source_file in EDITABLE_JSONL_FILES:
        rows = _read_jsonl(rag_dir / source_file)
        path = _spreadsheet_path(rag_dir, source_file, folder, editable=True)
        if _migrate_flat_sheet_if_needed(rag_dir, source_file, path, folder):
            _log(f"migrated editable spreadsheet source={source_file} to={path}")
        _log(f"updating editable spreadsheet source={source_file} rows={len(rows)}")
        info = _upsert_jsonl_spreadsheet(path, source_file, rows, editable=True, version=version)
        summary["spreadsheets"][source_file] = info
        _log(f"updated editable spreadsheet source={source_file} appended={info.get('appended', 0)}")

    skipped_reference_spreadsheets: dict[str, dict[str, Any]] = {}
    for source_file in REFERENCE_JSONL_FILES:
        rows = _read_jsonl(rag_dir / source_file)
        if not rows:
            continue
        if not _should_write_reference_spreadsheet(source_file):
            skipped_reference_spreadsheets[source_file] = {
                "source_file": source_file,
                "rows": len(rows),
                "reason": "generated_runtime_source_not_spreadsheet_authoring_data",
            }
            _log(f"skipping generated reference spreadsheet source={source_file} rows={len(rows)} reason=not_authoring_data")
            continue
        path = _spreadsheet_path(rag_dir, source_file, folder, editable=False)
        if _migrate_flat_sheet_if_needed(rag_dir, source_file, path, folder):
            _log(f"migrated reference spreadsheet source={source_file} to={path}")
        _log(f"updating reference spreadsheet source={source_file} rows={len(rows)}")
        info = _upsert_jsonl_spreadsheet(path, source_file, rows, editable=False, version=version)
        summary["spreadsheets"][source_file] = info
        _log(f"updated reference spreadsheet source={source_file} appended={info.get('appended', 0)}")
    if skipped_reference_spreadsheets:
        summary["skipped_reference_spreadsheets"] = skipped_reference_spreadsheets
    return summary




def _should_write_reference_spreadsheet(source_file: str) -> bool:
    """Return whether a generated JSONL file belongs in the spreadsheet folder.

    The spreadsheet folder is for human review/authoring.  Large machine-made
    reference dumps, such as java_official_*.jsonl, remain in JSONL and the
    runtime manifest but are intentionally not mirrored into XLSX files.
    """
    return not any(source_file.startswith(prefix) for prefix in SKIP_REFERENCE_SPREADSHEET_PREFIXES)


def _read_rows_sheet(path: Path) -> list[dict[str, Any]]:
    _, _, load_workbook, *_ = _require_openpyxl()
    wb = load_workbook(path, data_only=True)
    ws = wb[DATA_SHEET_NAME] if DATA_SHEET_NAME in wb.sheetnames else wb[wb.sheetnames[-1]]
    headers = _headers(ws)
    rows: list[dict[str, Any]] = []
    max_row = _worksheet_max_row_fast(ws)
    for r in range(2, max_row + 1):
        row_map = {headers[c - 1]: ws.cell(row=r, column=c).value for c in range(1, len(headers) + 1)}
        parsed = _sheet_row_to_json(row_map)
        if parsed is not None:
            rows.append(parsed)
    return rows


def _legacy_export_editable_sheets_to_jsonl(rag_dir: Path, legacy_path: Path) -> dict[str, int]:
    if not legacy_path.exists():
        return {}
    _, _, load_workbook, *_ = _require_openpyxl()
    wb = load_workbook(legacy_path, data_only=True)
    counts: dict[str, int] = {}
    for source_file in EDITABLE_JSONL_FILES:
        sheet_name = source_file.replace(".jsonl", "")
        if sheet_name not in wb.sheetnames:
            continue
        ws = wb[sheet_name]
        headers = _headers(ws)
        rows: list[dict[str, Any]] = []
        max_row = _worksheet_max_row_fast(ws)
        for r in range(2, max_row + 1):
            row_map = {headers[c - 1]: ws.cell(row=r, column=c).value for c in range(1, len(headers) + 1)}
            parsed = _sheet_row_to_json(row_map)
            if parsed is not None:
                rows.append(parsed)
        counts[source_file] = _write_jsonl(rag_dir / source_file, rows)
    return counts


def export_editable_sheets_to_jsonl(rag_dir: Path, workbook_path: Path | None = None) -> dict[str, int]:
    """Write editable spreadsheet files back to their JSONL source files.

    Preferred input is ``Minecraft_RAG/<source>.xlsx``.  If that folder has not
    been created yet, the legacy single ``Minecraft_RAG.xlsx`` is ingested once
    so existing user edits are not lost during migration.
    """
    folder = _folder_path(rag_dir, workbook_path)
    counts: dict[str, int] = {}
    any_folder_sheet = False
    for source_file in EDITABLE_JSONL_FILES:
        path = _spreadsheet_path(rag_dir, source_file, folder, editable=True)
        if not path.exists():
            # Backward-compatible read path for the first run after migrating from
            # the original flat ``Minecraft_RAG/<source>.xlsx`` layout.
            path = _legacy_flat_spreadsheet_path(rag_dir, source_file, folder)
        if not path.exists():
            continue
        any_folder_sheet = True
        counts[source_file] = _write_jsonl(rag_dir / source_file, _read_rows_sheet(path))
    if any_folder_sheet:
        return counts
    legacy_path = _legacy_workbook_path(rag_dir, workbook_path if workbook_path and workbook_path.suffix.lower() == ".xlsx" else None)
    return _legacy_export_editable_sheets_to_jsonl(rag_dir, legacy_path)
