#!/usr/bin/env python3
"""Acquire, parse, and normalize spreadsheet-configured build sources.

All transient output is constrained to ``Builds/Intermediates``.  Providers
produce normalized JSONL records that downstream Registry/RAG builders may
consume without owning any network or local-copy logic.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

SCHEMA = "cinterforge.acquisition.manifest.v1"
PARSER_VERSION = "1"
BUILDER_VERSION = "2"
SHEET_NAME = "Acquisition Sources"

# Direct script execution does not automatically include CinterForgeServer on sys.path.
SERVER_ROOT = Path(__file__).resolve().parents[3]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from cf.io.CinterFileIO import cinterforgeBuildsRootPath


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")


def truthy(value: Any) -> bool:
    return str(value or "").strip().lower() not in {"", "0", "false", "no", "off", "disabled"}


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def relative(repo_root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def load_rows(workbook_path: Path) -> list[dict[str, Any]]:
    csv_path = workbook_path.with_name(f"{workbook_path.stem} - {SHEET_NAME}.csv")
    if not csv_path.is_file():
        raise RuntimeError(f"Acquisition CSV source missing: {csv_path}")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows:
        raise RuntimeError(f"Acquisition CSV source is empty: {csv_path}")
    headers = [str(value or "").strip() for value in rows[0]]
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, values in enumerate(rows[1:], start=2):
        row = {headers[index]: value for index, value in enumerate(values) if index < len(headers) and headers[index]}
        source_id = str(row.get("Source ID") or "").strip()
        if not source_id:
            continue
        if source_id in seen:
            raise RuntimeError(f"duplicate acquisition Source ID {source_id!r} at row {number}")
        seen.add(source_id)
        row["_row"] = number
        output.append(row)
    return output


@dataclass
class Paths:
    download: Path
    parsed: Path
    normalized: Path
    dirty: Path
    report: Path


def source_paths(intermediates: Path, row: dict[str, Any]) -> Paths:
    corpus = stable_id(str(row.get("Output Corpus") or "uncategorized"))
    source_id = stable_id(str(row["Source ID"]))
    extension = str(row.get("Extension") or "").strip().lstrip(".")
    if not extension:
        parser = str(row.get("Parser") or "text").strip().lower()
        extension = {"json": "json", "mediawiki": "json", "html": "html", "markdown": "md", "text": "txt"}.get(parser, "bin")
    return Paths(
        download=intermediates / "Downloads" / corpus / source_id / f"source.{extension}",
        parsed=intermediates / "Parsed" / corpus / f"{source_id}.json",
        normalized=intermediates / "Normalized" / corpus / f"{source_id}.jsonl",
        dirty=intermediates / "Dirty" / f"{source_id}.json",
        report=intermediates / "Reports" / "Acquisition" / f"{source_id}.json",
    )


def mediawiki_url(base_url: str, title: str) -> str:
    query = urlencode({
        "action": "parse", "page": title, "prop": "text|sections|displaytitle",
        "format": "json", "formatversion": "2",
    })
    return f"{base_url}?{query}"


def acquire_http(url: str, destination: Path, metadata: dict[str, Any], *, force: bool, timeout: int) -> tuple[bool, dict[str, Any]]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "CinterForge Build Acquisition/1.0"}
    if not force and destination.is_file():
        if metadata.get("etag"):
            headers["If-None-Match"] = str(metadata["etag"])
        if metadata.get("last_modified"):
            headers["If-Modified-Since"] = str(metadata["last_modified"])
    request = urllib.request.Request(url, headers=headers)
    temp = destination.with_suffix(destination.suffix + ".download")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, temp.open("wb") as stream:
            shutil.copyfileobj(response, stream)
            response_headers = dict(response.headers.items())
        changed = not destination.is_file() or sha256(temp) != sha256(destination)
        temp.replace(destination)
        return changed, {
            "etag": response_headers.get("ETag", ""),
            "last_modified": response_headers.get("Last-Modified", ""),
            "status": 200,
        }
    except urllib.error.HTTPError as exc:
        temp.unlink(missing_ok=True)
        if exc.code == 304 and destination.is_file():
            return False, {"etag": metadata.get("etag", ""), "last_modified": metadata.get("last_modified", ""), "status": 304}
        raise RuntimeError(f"download failed HTTP {exc.code}: {url}") from exc
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def acquire_local(url: str, destination: Path, *, force: bool) -> tuple[bool, dict[str, Any]]:
    source = Path(url.removeprefix("file://")).expanduser().resolve()
    if not source.is_file():
        raise RuntimeError(f"local acquisition source not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    changed = force or not destination.is_file() or sha256(source) != sha256(destination)
    if changed:
        temp = destination.with_suffix(destination.suffix + ".copy")
        shutil.copy2(source, temp)
        temp.replace(destination)
    return changed, {"status": "local", "source_path": str(source)}


def strip_html(value: str) -> str:
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(value, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        return "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    except Exception:
        value = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", value)
        value = re.sub(r"(?s)<[^>]+>", "\n", value)
        return "\n".join(html.unescape(line).strip() for line in value.splitlines() if html.unescape(line).strip())


def parse_source(path: Path, parser_name: str) -> dict[str, Any]:
    name = parser_name.strip().lower()
    if name in {"json", "mediawiki"}:
        value = json.loads(path.read_text(encoding="utf-8"))
        if name == "mediawiki":
            parse = value.get("parse") if isinstance(value, dict) else None
            if not isinstance(parse, dict):
                raise RuntimeError(f"MediaWiki response has no parse object: {path}")
            html_value = str(parse.get("text") or "")
            return {"title": str(parse.get("displaytitle") or ""), "text": strip_html(html_value), "raw": value}
        return {"title": "", "text": json.dumps(value, ensure_ascii=False, sort_keys=True), "raw": value}
    text = path.read_text(encoding="utf-8", errors="replace")
    if name == "html":
        text = strip_html(text)
    return {"title": "", "text": text}


def normalize_record(row: dict[str, Any], parsed: dict[str, Any], source_url: str) -> dict[str, Any]:
    source_id = str(row["Source ID"]).strip()
    title = str(row.get("Title") or parsed.get("title") or source_id).strip()
    text = str(parsed.get("text") or "").strip()
    if not text:
        raise RuntimeError(f"source {source_id} parsed to empty text")
    tags = [part.strip() for part in re.split(r"[,|;]", str(row.get("Tags") or "")) if part.strip()]
    return {
        "id": f"acquisition:{stable_id(source_id)}",
        "title": title,
        "text": text,
        "source_id": source_id,
        "source_url": source_url,
        "provider": str(row.get("Downloader") or "http").strip(),
        "parser": str(row.get("Parser") or "text").strip(),
        "corpus_id": str(row.get("Output Corpus") or "").strip(),
        "edition": str(row.get("Edition") or "").strip(),
        "tags": tags,
        "priority": int(row.get("Priority") or 0),
    }


def remove_disabled(paths: Paths) -> list[str]:
    removed: list[str] = []
    for path in (paths.parsed, paths.normalized, paths.dirty, paths.report):
        if path.exists():
            path.unlink()
            removed.append(str(path))
    return removed


def run_row(repo_root: Path, intermediates: Path, row: dict[str, Any], *, force: bool, offline: bool = False) -> dict[str, Any]:
    paths = source_paths(intermediates, row)
    source_id = str(row["Source ID"]).strip()
    if not truthy(row.get("Enabled")):
        return {"source_id": source_id, "enabled": False, "ok": True, "removed": remove_disabled(paths)}

    downloader = str(row.get("Downloader") or "http").strip().lower()
    parser_name = str(row.get("Parser") or "text").strip().lower()
    url = str(row.get("Source URL") or "").strip()
    if not url:
        raise RuntimeError(f"enabled source {source_id} has no Source URL")
    if downloader == "mediawiki":
        title = str(row.get("Provider Argument") or row.get("Title") or "").strip()
        if not title:
            raise RuntimeError(f"MediaWiki source {source_id} has no Provider Argument/title")
        url = mediawiki_url(url, title)
    previous = read_json(paths.dirty)
    old_hash = str(previous.get("source_hash") or "")
    config_payload = {
        key: row.get(key)
        for key in sorted(row)
        if not key.startswith("_")
    }
    config_hash = hashlib.sha256(
        json.dumps(config_payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    config_changed = str(previous.get("config_hash") or "") != config_hash
    timeout = int(row.get("Timeout Seconds") or 90)

    if downloader in {"http", "mediawiki"}:
        if offline:
            if not paths.download.is_file():
                raise RuntimeError(
                    f"cached acquisition source missing in offline mode: {paths.download} "
                    f"(run the explicit RAG/source update before Update Artwork)"
                )
            downloaded = False
            transport = {
                "status": "cached",
                "etag": previous.get("etag", ""),
                "last_modified": previous.get("last_modified", ""),
            }
        else:
            downloaded, transport = acquire_http(url, paths.download, previous, force=force, timeout=timeout)
    elif downloader in {"local", "file"}:
        downloaded, transport = acquire_local(url, paths.download, force=force)
    else:
        raise RuntimeError(f"unsupported downloader {downloader!r} for {source_id}")

    source_hash = sha256(paths.download)
    parser_changed = str(previous.get("parser_version") or "") != PARSER_VERSION
    builder_changed = str(previous.get("builder_version") or "") != BUILDER_VERSION
    parse_dirty = downloaded or source_hash != old_hash or parser_changed or config_changed or not paths.parsed.is_file()
    normalized_dirty = parse_dirty or builder_changed or config_changed or not paths.normalized.is_file()

    if parse_dirty:
        parsed = parse_source(paths.download, parser_name)
        write_json(paths.parsed, parsed)
    else:
        parsed = read_json(paths.parsed)
    include_in_rag = truthy(row.get("Include In RAG"))
    if normalized_dirty:
        paths.normalized.parent.mkdir(parents=True, exist_ok=True)
        if include_in_rag:
            record = normalize_record(row, parsed, url)
            paths.normalized.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        else:
            paths.normalized.write_text("", encoding="utf-8")

    state = {
        "schema": SCHEMA,
        "source_id": source_id,
        "source_url": url,
        "version": str(row.get("Version") or ""),
        "etag": transport.get("etag", previous.get("etag", "")),
        "last_modified": transport.get("last_modified", previous.get("last_modified", "")),
        "source_hash": source_hash,
        "config_hash": config_hash,
        "parser_version": PARSER_VERSION,
        "builder_version": BUILDER_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "outputs": [relative(repo_root, paths.download), relative(repo_root, paths.parsed), relative(repo_root, paths.normalized)],
    }
    write_json(paths.dirty, state)
    report = {
        **state,
        "ok": True,
        "enabled": True,
        "downloaded": downloaded,
        "parsed": parse_dirty,
        "normalized": normalized_dirty,
        "include_in_rag": include_in_rag,
        "download": relative(repo_root, paths.download),
        "parsed_output": relative(repo_root, paths.parsed),
        "normalized_output": relative(repo_root, paths.normalized),
    }
    write_json(paths.report, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run shared CinterForge source acquisition.")
    script_dir = Path(__file__).resolve().parent
    default_repo = script_dir.parents[3]
    parser.add_argument("--repo-root", type=Path, default=default_repo)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--offline", action="store_true", help="Use cached HTTP/MediaWiki downloads only; never access the network")
    parser.add_argument("--corpus", action="append", default=[])
    args = parser.parse_args(argv)
    repo_root = args.repo_root.expanduser().resolve()
    intermediates = cinterforgeBuildsRootPath(repo_root) / "Intermediates"
    workbook = (args.workbook or (repo_root / "CinterForgePlugins" / "RAG" / "CinterForge RAGs.xlsx")).expanduser().resolve()
    rows = load_rows(workbook)
    filters = {stable_id(value) for value in args.corpus}
    reports: list[dict[str, Any]] = []
    errors: list[str] = []
    for row in rows:
        corpus = stable_id(str(row.get("Output Corpus") or ""))
        if filters and corpus not in filters:
            continue
        try:
            reports.append(run_row(repo_root, intermediates, row, force=args.force, offline=args.offline))
        except Exception as exc:
            error = f"{row.get('Source ID')}: {exc}"
            errors.append(error)
            reports.append({"source_id": str(row.get("Source ID") or ""), "ok": False, "error": str(exc)})
            print(f"[acquisition] ERROR {error}", file=sys.stderr, flush=True)
    summary = {
        "schema": "cinterforge.acquisition.run.v1",
        "ok": not errors,
        "workbook": relative(repo_root, workbook),
        "intermediates": relative(repo_root, intermediates),
        "sources": reports,
        "errors": errors,
    }
    report_path = intermediates / "Reports" / "Acquisition" / "manifest.json"
    write_json(report_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
