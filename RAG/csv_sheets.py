"""Read converted workbook worksheets from adjacent CSV files (no XLSX fallback)."""
from __future__ import annotations
import csv
from pathlib import Path

def sheet_path(workbook: Path, sheet: str) -> Path:
    return workbook.with_name(f"{workbook.stem} - {sheet}.csv")

def read_sheet(workbook: Path, sheet: str) -> list[list[str]]:
    path = sheet_path(workbook, sheet)
    if not path.is_file():
        raise RuntimeError(f"Required converted CSV worksheet missing: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))

def sheet_names(workbook: Path) -> list[str]:
    prefix = workbook.stem + " - "
    return sorted(p.stem[len(prefix):] for p in workbook.parent.glob(prefix + "*.csv"))
