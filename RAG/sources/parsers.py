#!/usr/bin/env python3
"""Reusable content parsers for downloaded RAG sources."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Iterable
import zipfile


class JSONParser:
    def parse(self, path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))


class JSONLParser:
    def parse(self, path: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                text = line.strip()
                if not text:
                    continue
                value = json.loads(text)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number}: JSONL row is not an object")
                rows.append(value)
        return rows


class CSVParser:
    def parse(self, path: Path, *, encoding: str = "utf-8-sig") -> list[dict[str, str]]:
        with path.open("r", encoding=encoding, newline="") as stream:
            return [dict(row) for row in csv.DictReader(stream)]


class XLSXParser:
    def parse(self, path: Path, *, sheet_name: str | None = None) -> list[dict[str, Any]]:
        from openpyxl import load_workbook
        workbook = load_workbook(path, read_only=True, data_only=True)
        worksheet = workbook[sheet_name] if sheet_name else workbook[workbook.sheetnames[0]]
        rows = worksheet.iter_rows(values_only=True)
        headers = [str(value or "").strip() for value in next(rows)]
        return [
            {headers[index]: value for index, value in enumerate(values) if index < len(headers) and headers[index]}
            for values in rows
        ]


class HTMLParser:
    """Parse HTML to normalized visible text and optional structured tables."""

    def parse_text(self, path: Path) -> str:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        return "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())

    def parse_tables(self, path: Path) -> list[list[list[str]]]:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
        tables: list[list[list[str]]] = []
        for table in soup.find_all("table"):
            rows: list[list[str]] = []
            for tr in table.find_all("tr"):
                cells = [cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"])]
                if cells:
                    rows.append(cells)
            if rows:
                tables.append(rows)
        return tables


class ZipArchiveParser:
    """Read selected text/JSON members from ZIP/JAR archives without extraction."""

    def names(self, path: Path) -> list[str]:
        with zipfile.ZipFile(path) as archive:
            return archive.namelist()

    def read_bytes(self, path: Path, member: str) -> bytes:
        with zipfile.ZipFile(path) as archive:
            return archive.read(member)

    def read_json(self, path: Path, member: str) -> Any:
        return json.loads(self.read_bytes(path, member).decode("utf-8"))
