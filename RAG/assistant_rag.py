#!/usr/bin/env python3
"""Build one Assistant-owned RAG from its editable source catalog.

Each Assistant owns ``Editable/Sources.xlsx``.  Rows may point to:
- repo-relative or Assistant-relative local files;
- repo-relative or Assistant-relative local folders;
- remote HTTP/HTTPS resources.

Generated ``Data/RAG`` output is disposable.  The editable workbook and the
referenced canonical sources are authoritative.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst", ".json", ".jsonl", ".yaml", ".yml",
    ".csv", ".tsv", ".xml", ".html", ".htm", ".js", ".ts", ".py", ".cpp",
    ".cc", ".c", ".h", ".hpp", ".mm", ".m", ".swift", ".java", ".cs",
    ".sh", ".ps1", ".toml", ".ini", ".cfg", ".properties",
}
IGNORED_NAMES = {".DS_Store", "__MACOSX", "__pycache__", ".git", ".svn"}
GENERATED_NAMES = {"Data", "Output", "Build", "Builds"}
SOURCE_WORKBOOK = "Sources.xlsx"
from build_paths import builds_root
from csv_sheets import read_sheet, sheet_path
SOURCE_SHEET = "Sources"




def assistant_project_by_id(repo_root: Path, assistant_id: str) -> Path:
    """Resolve one authoritative source Assistant project by stable assistant_id."""
    # The shared Unicode-safe Assistant discovery code belongs to the Forge
    # build tools, not the RAG plugin directory.
    build_root = (
        Path(__file__).resolve().parents[2]
        / "CinterForgeServer"
        / "cinter"
        / "build_cinterforge"
    )
    if not build_root.is_dir():
        raise RuntimeError(f"CinterForge build tools directory is missing: {build_root}")
    if str(build_root) not in sys.path:
        sys.path.insert(0, str(build_root))
    from common.unicode_paths import assistant_project_entries

    # The authored project directory is the identity source. Assistant.json is
    # not part of the current Assistant project format; unrelated projects must
    # never prevent resolution of the requested Assistant.
    wanted = f"{assistant_id.strip()} Assistant".casefold()
    matches = [
        Path(entry["path"])
        for entry in assistant_project_entries(repo_root)
        if bool(entry["available"])
        and Path(entry["path"]).name.casefold() == wanted
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Assistant project resolution for {assistant_id!r} expected one source project "
            f"named {wanted!r}, found {len(matches)}"
        )
    return matches[0]

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "assistant"


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader
    pages = []
    for page_number, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Page {page_number}]\n{text.strip()}")
    return "\n\n".join(pages)


def _read_docx(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml").decode("utf-8", errors="replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    xml = re.sub(r"<w:tab[^>]*/>", "\t", xml)
    xml = re.sub(r"<[^>]+>", "", xml)
    return re.sub(r"\n{3,}", "\n\n", xml).strip()


def _read_xlsx(path: Path) -> str:
    from openpyxl import load_workbook
    workbook = load_workbook(path, read_only=True, data_only=True)
    blocks = []
    for sheet in workbook.worksheets:
        rows = []
        for values in sheet.iter_rows(values_only=True):
            cells = [str(value).strip() if value is not None else "" for value in values]
            while cells and not cells[-1]:
                cells.pop()
            if cells:
                rows.append("\t".join(cells))
        if rows:
            blocks.append(f"[Worksheet: {sheet.title}]\n" + "\n".join(rows))
    return "\n\n".join(blocks)


def _read_csv(path: Path) -> str:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
        return "\n".join("\t".join(cell.strip() for cell in row) for row in csv.reader(stream, delimiter=delimiter))


def extract_text(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".docx":
        return _read_docx(path)
    if suffix in {".xlsx", ".xlsm"}:
        return _read_xlsx(path)
    if suffix in {".csv", ".tsv"}:
        return _read_csv(path)
    if suffix in TEXT_EXTENSIONS or not suffix:
        return path.read_text(encoding="utf-8", errors="replace")
    return None


def iter_source_files(roots: Iterable[Path]) -> Iterable[tuple[Path, Path]]:
    for root in roots:
        root = root.resolve()
        if root.is_file():
            yield root.parent, root
            continue
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                name for name in dirnames
                if name not in IGNORED_NAMES and name not in GENERATED_NAMES and not name.startswith(".")
            ]
            current = Path(dirpath)
            for filename in sorted(filenames):
                if filename in IGNORED_NAMES or filename.startswith("._"):
                    continue
                yield root, current / filename


def _assistant_config(assistant_dir: Path) -> dict:
    for name in ("AssistantManifest.json", "Assistant.json"):
        path = assistant_dir / name
        if path.is_file():
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(value, dict):
                    return value
            except Exception:
                pass
    return {}


def _assistant_identity(assistant_dir: Path) -> tuple[str, str, str]:
    config = _assistant_config(assistant_dir)
    assistant_name = str(config.get("name") or config.get("display_name") or assistant_dir.name).strip()
    assistant_id = str(config.get("assistant_id") or config.get("id") or _slug(assistant_name)).strip()
    template_id = "CONV-" + assistant_id.upper()
    return assistant_id, assistant_name, template_id


def _enabled(value: object) -> bool:
    return str(value or "").strip().casefold() not in {"", "0", "false", "no", "off", "disabled"}


def load_source_catalog(assistant_dir: Path) -> list[dict[str, object]]:
    path = assistant_dir / "Editable" / SOURCE_WORKBOOK
    csv_path = sheet_path(path, SOURCE_SHEET)
    if not csv_path.is_file():
        return []
    rows = read_sheet(path, SOURCE_SHEET)
    if not rows:
        return []
    headers = [str(value or "").strip().casefold().replace(" ", "_") for value in rows[0]]
    result = []
    for values in rows[1:]:
        row = {headers[i]: values[i] for i in range(min(len(headers), len(values))) if headers[i]}
        if not _enabled(row.get("enabled")):
            continue
        location = str(row.get("location") or "").strip()
        kind = str(row.get("kind") or "").strip().casefold()
        if not location or kind not in {"file", "folder", "url"}:
            continue
        result.append(row)
    return result


def _google_drive_candidates(location: str) -> list[Path]:
    """Return cross-platform Google Drive Desktop candidates for one source path.

    Source workbooks may use a normal ``~`` path copied from either macOS or
    Windows.  When that literal path is unavailable, preserve the path below
    ``My Drive`` and probe the standard Google Drive Desktop mount locations
    on both platforms.  ``CINTERFORGE_GOOGLE_DRIVE_ROOT`` may explicitly point
    at either the Google Drive account root or its ``My Drive`` folder.
    """
    normalized = location.replace("\\", "/")
    marker = "/My Drive/"
    if marker in normalized:
        tail = normalized.split(marker, 1)[1]
    elif normalized.endswith("/My Drive"):
        tail = ""
    else:
        return []

    home = Path.home()
    roots: list[Path] = []
    configured = os.environ.get("CINTERFORGE_GOOGLE_DRIVE_ROOT", "").strip()
    if configured:
        configured_root = Path(os.path.expandvars(os.path.expanduser(configured)))
        roots.append(configured_root)
        if configured_root.name.casefold() != "my drive":
            roots.append(configured_root / "My Drive")

    # macOS Google Drive Desktop account mounts.
    cloud_storage = home / "Library" / "CloudStorage"
    if cloud_storage.is_dir():
        roots.extend(sorted(cloud_storage.glob("GoogleDrive-*")))
        roots.extend(sorted(cloud_storage.glob("GoogleDrive-*/My Drive")))

    # Common user-relative Windows/macOS layouts.
    roots.extend([
        home / "My Drive",
        home / "Google Drive" / "My Drive",
        home / "GoogleDrive" / "My Drive",
    ])

    # Google Drive Desktop on Windows commonly mounts a drive letter.
    if os.name == "nt":
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            root = Path(f"{letter}:/")
            roots.extend([root / "My Drive", root])

    result: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        candidate_root = root / "My Drive" if root.name.casefold().startswith("googledrive-") else root
        candidate = candidate_root / tail if tail else candidate_root
        key = os.path.normcase(str(candidate))
        if key not in seen:
            seen.add(key)
            result.append(candidate)
    return result


def _resolve_local(repo_root: Path, assistant_dir: Path, location: str) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(location)))
    candidates: list[Path] = []
    if expanded.is_absolute():
        candidates.append(expanded)
    else:
        candidates.extend([assistant_dir / expanded, repo_root / expanded])
    candidates.extend(_google_drive_candidates(location))

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    # Preserve the original deterministic failure path for useful diagnostics.
    return candidates[0].resolve() if candidates else expanded.resolve()


def _fetch_url(url: str, cache_root: Path, source_id: str) -> tuple[Path, dict[str, object]]:
    cache_root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]
    content_path = cache_root / f"{_slug(source_id)}-{key}.txt"
    meta_path = cache_root / f"{_slug(source_id)}-{key}.json"
    meta = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    headers = {"User-Agent": "CinterForge-RAG/1.0"}
    if meta.get("etag"):
        headers["If-None-Match"] = str(meta["etag"])
    if meta.get("last_modified"):
        headers["If-Modified-Since"] = str(meta["last_modified"])
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            data = response.read()
            charset = response.headers.get_content_charset() or "utf-8"
            text = data.decode(charset, errors="replace")
            content_path.write_text(text, encoding="utf-8")
            meta = {
                "url": url,
                "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified"),
                "sha256": _sha256_bytes(text.encode("utf-8")),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    except urllib.error.HTTPError as exc:
        if exc.code != 304 or not content_path.is_file():
            raise
        meta["checked_at"] = datetime.now(timezone.utc).isoformat()
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return content_path, meta


def _append_jsonl_records(path: Path, base_id: str, common: dict, records: list[dict], sources: list[dict]) -> None:
    source_hash = _sha256_file(path)
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            except json.JSONDecodeError:
                text = line
            records.append({**common, "id": f"{base_id}:{line_number}", "kind": "registry_record", "title": f"{path.stem} {line_number}", "text": text})
            count += 1
    sources.append({"path": str(common.get("path") or path.name), "sha256": source_hash, "bytes": path.stat().st_size, "records": count})


def build_assistant_rag(
    *,
    assistant_dir: Path,
    source_roots: list[Path] | None = None,
    output_dir: Path | None = None,
    source_location_overrides: dict[str, Path] | None = None,
    repo_root: Path | None = None,
    template_id: str | None = None,
) -> dict:
    assistant_dir = assistant_dir.resolve()
    # The Assistant may live outside the Cinter checkout (e.g. Lagomorph in Drive).
    # Resolve generated caches from the explicit source checkout, never the Assistant location.
    repo_root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[2]
    builds_root(repo_root)  # Fail before creating output if the source checkout is invalid.
    assistant_id, assistant_name, derived_template_id = _assistant_identity(assistant_dir)
    template_id = template_id or derived_template_id
    output_dir = (output_dir or assistant_dir / "Data" / "RAG").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_source_catalog(assistant_dir)

    overrides = {
        str(source_id).strip(): Path(path).expanduser().resolve()
        for source_id, path in (source_location_overrides or {}).items()
        if str(source_id).strip()
    }

    configured: list[tuple[str, str, object]] = []
    if catalog:
        for index, row in enumerate(catalog, start=1):
            source_id = str(row.get("source_id") or f"source-{index}").strip()
            kind = str(row.get("kind") or "").strip().casefold()
            location: object = overrides.get(source_id, str(row.get("location") or "").strip())
            configured.append((source_id, kind, location))
    else:
        for index, path in enumerate(source_roots or [assistant_dir / "Knowledge"], start=1):
            if path.exists():
                configured.append((f"legacy-{index}", "folder" if path.is_dir() else "file", path))

    records: list[dict] = []
    sources: list[dict] = []
    errors: list[dict] = []
    remote_cache = builds_root(repo_root) / "Intermediates" / "RAG" / "RemoteSources" / assistant_id

    for source_id, kind, location_value in configured:
        try:
            if kind == "url":
                url = str(location_value)
                path, remote_meta = _fetch_url(url, remote_cache, source_id)
                roots = [(path.parent, path, url)]
            else:
                path = location_value if isinstance(location_value, Path) else _resolve_local(repo_root, assistant_dir, str(location_value))
                if not path.exists():
                    raise RuntimeError(f"configured {kind} source does not exist: {path}")
                # Retain authored relative identity, not the local developer's
                # absolute source checkout path in published RAG records.
                roots = [(base, child, str(location_value) if not isinstance(location_value, Path) else f"Knowledge/{source_id}")
                         for base, child in iter_source_files([path])]
                remote_meta = None

            for configured_root, path, source_label in roots:
                relative = path.name if kind == "url" else path.relative_to(configured_root).as_posix()
                common = {
                    "topic_id": assistant_id,
                    "corpus_id": f"rag.assistant.{assistant_id}",
                    "assistant_id": assistant_id,
                    "assistant_name": assistant_name,
                    "function": "assistant.canonical_source.lookup",
                    "domain": "assistant_canonical_source",
                    "source_id": source_id,
                    "source": source_label,
                    "path": relative,
                }
                base_id = f"assistant:{assistant_id}:{_slug(source_id)}:{relative}"
                if path.suffix.lower() == ".jsonl":
                    _append_jsonl_records(path, base_id, common, records, sources)
                    continue
                text = extract_text(path)
                if text is None or not text.strip():
                    continue
                source_hash = _sha256_file(path)
                records.append({**common, "id": base_id, "kind": "source_document", "title": path.stem.replace("_", " "), "source_sha256": source_hash, "text": text.strip()})
                entry = {"path": relative, "source_id": source_id, "sha256": source_hash, "bytes": path.stat().st_size}
                if remote_meta:
                    entry["remote"] = remote_meta
                sources.append(entry)
        except Exception as exc:
            errors.append({"source_id": source_id, "kind": kind, "location": str(location_value), "error": str(exc)})

    records.sort(key=lambda item: str(item["id"]))
    records_path = output_dir / "records.jsonl"
    records_path.write_text("".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records), encoding="utf-8")
    generated_at = datetime.now(timezone.utc).isoformat()
    sources_payload = {
        "schema": "cinterforge.assistant-rag.sources.v2", "assistant_id": assistant_id,
        "assistant_name": assistant_name, "generated_at": generated_at,
        "source_catalog": str(sheet_path(assistant_dir / "Editable" / SOURCE_WORKBOOK, SOURCE_SHEET).relative_to(assistant_dir).as_posix()),
        "sources": sources, "errors": errors,
    }
    manifest = {
        "schema": "cinterforge.assistant-rag.manifest.v2", "assistant_id": assistant_id,
        "assistant_name": assistant_name, "topic_id": assistant_id,
        "corpus_id": f"rag.assistant.{assistant_id}", "template_id": template_id,
        "record_count": len(records), "records_file": "records.jsonl",
        "records_sha256": _sha256_file(records_path), "sources_file": "sources.json",
        "source_count": len(sources), "error_count": len(errors), "generated_at": generated_at,
    }
    (output_dir / "sources.json").write_text(json.dumps(sources_payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return {"ok": not errors, "assistant": assistant_name, "assistant_id": assistant_id, "template_id": template_id, "record_count": len(records), "source_count": len(sources), "errors": errors, "output": str(output_dir)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build one Assistant-owned editable-source RAG corpus.")
    parser.add_argument("assistant_dir", type=Path)
    parser.add_argument("--source-root", action="append", type=Path, default=[])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(argv)
    report = build_assistant_rag(assistant_dir=args.assistant_dir, source_roots=args.source_root or None, output_dir=args.output_dir, repo_root=args.repo_root)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
