#!/usr/bin/env python3
"""Reusable, deterministic download adapters for RAG source builders.

Downloaders only acquire bytes and write cache metadata. They do not interpret
content. Parsers are separate so the same HTTP/local/MediaWiki downloader can be
reused by Minecraft, Magic, Yu-Gi-Oh!, Pokemon, and Cinter corpora.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Mapping
from urllib.parse import urlencode
import urllib.error
import urllib.request


@dataclass(frozen=True)
class DownloadRequest:
    source_id: str
    url: str
    destination: Path
    force: bool = False
    timeout_seconds: int = 60
    headers: Mapping[str, str] | None = None


@dataclass(frozen=True)
class DownloadResult:
    source_id: str
    url: str
    path: str
    downloaded: bool
    byte_count: int
    sha256: str
    fetched_at: str
    metadata_path: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_metadata(request: DownloadRequest, *, downloaded: bool) -> DownloadResult:
    path = request.destination
    metadata_path = path.with_suffix(path.suffix + ".source.json")
    result = DownloadResult(
        source_id=request.source_id,
        url=request.url,
        path=str(path),
        downloaded=downloaded,
        byte_count=path.stat().st_size,
        sha256=_sha256(path),
        fetched_at=datetime.now(timezone.utc).isoformat(),
        metadata_path=str(metadata_path),
    )
    metadata_path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


class HTTPDownloader:
    """Download one HTTP(S) resource atomically into the build cache."""

    def __init__(self, *, user_agent: str = "CinterForge RAG Builder") -> None:
        self.user_agent = user_agent

    def download(self, request: DownloadRequest) -> DownloadResult:
        destination = request.destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_file() and not request.force:
            return _write_metadata(request, downloaded=False)

        temp = destination.with_suffix(destination.suffix + ".download")
        headers = {"User-Agent": self.user_agent, **dict(request.headers or {})}
        http_request = urllib.request.Request(request.url, headers=headers)
        try:
            with urllib.request.urlopen(http_request, timeout=request.timeout_seconds) as response, temp.open("wb") as out:
                shutil.copyfileobj(response, out)
        except (urllib.error.URLError, TimeoutError, OSError):
            temp.unlink(missing_ok=True)
            raise
        temp.replace(destination)
        return _write_metadata(request, downloaded=True)


class LocalFileDownloader:
    """Materialize a local source into the same deterministic cache contract."""

    def download(self, request: DownloadRequest) -> DownloadResult:
        source = Path(request.url.removeprefix("file://"))
        if not source.is_file():
            raise FileNotFoundError(f"local RAG source not found: {source}")
        request.destination.parent.mkdir(parents=True, exist_ok=True)
        downloaded = request.force or not request.destination.is_file() or _sha256(source) != _sha256(request.destination)
        if downloaded:
            temp = request.destination.with_suffix(request.destination.suffix + ".copy")
            shutil.copy2(source, temp)
            temp.replace(request.destination)
        return _write_metadata(request, downloaded=downloaded)


class MediaWikiAPIDownloader:
    """Download parsed MediaWiki article HTML through the action API."""

    def __init__(self, api_url: str, *, user_agent: str = "CinterForge RAG Builder") -> None:
        self.api_url = api_url
        self.http = HTTPDownloader(user_agent=user_agent)

    def article(self, *, source_id: str, title: str, destination: Path, force: bool = False, timeout_seconds: int = 60) -> DownloadResult:
        query = urlencode({
            "action": "parse",
            "page": title,
            "prop": "text|sections|displaytitle",
            "format": "json",
            "formatversion": "2",
        })
        return self.http.download(DownloadRequest(
            source_id=source_id,
            url=f"{self.api_url}?{query}",
            destination=destination,
            force=force,
            timeout_seconds=timeout_seconds,
        ))
