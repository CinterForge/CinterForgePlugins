#!/usr/bin/env python3
"""Build a large, provenance-locked PD12M corpus for Cinter ELLA training.

This builder intentionally acquires only the pinned Spawning/PD12M dataset.
PD12M publishes 12.4M image/caption rows with per-asset URL, caption,
dimensions, MD5, license, and source metadata. Images are hosted by PD12M.

Design goals:
- fail closed on asset license and image host
- pin the dataset revision for reproducibility
- verify PD12M's published MD5 before accepting an image
- compute our own SHA-256 and deduplicate by image content
- normalize images without stretching and strip embedded metadata
- preserve source/license/caption/provenance for every accepted asset
- derive deterministic caption keyword tags for indexing/inspection
- distribute selection across all metadata shards rather than taking the
  first N rows
- persist every attempt in SQLite so million-image acquisition can resume
- write deterministic train/validation JSONL manifests after completion

This script does NOT alter the existing 25K Adapter corpus and is not invoked
by the outer DLC build scripts.  Build the large ELLA corpus explicitly, e.g.:

    python CinterForge/CinterForgeServer/cf/build_cinterforge/dlc/\
        build_cinter_ella_pd12m_corpus.py --count 1000000
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

DATASET_ID = "Spawning/PD12M"
# Metadata partitioning commit: 100K-row parquet shards + source column.
DATASET_REVISION = "cc777e23d7ec85bc1fb62f135b2305427917a88c"
DATASET_LICENSE = "CDLA-Permissive-2.0"
DATASET_LICENSE_URI = "https://cdla.dev/permissive-2-0/"
SCHEMA = "cinterforge.cinter-ella-pd12m-corpus.v1"
DB_SCHEMA = "cinterforge.cinter-ella-pd12m-state.v1"
PAIR_CACHE_SCHEMA = "cinterforge.cinter-lavibridge-pair-cache.v1"
PAIR_CACHE_VERSION = 1

APPROVED_LICENSE_URLS = {
    "https://creativecommons.org/publicdomain/zero/1.0/": "cc0-1.0",
    "http://creativecommons.org/publicdomain/zero/1.0/": "cc0-1.0",
    "https://creativecommons.org/publicdomain/mark/1.0/": "public-domain-mark-1.0",
    "http://creativecommons.org/publicdomain/mark/1.0/": "public-domain-mark-1.0",
}
APPROVED_IMAGE_HOSTS = {
    "pd12m.s3.us-west-2.amazonaws.com",
    "pd12m.s3.amazonaws.com",
}
SUPPORTED_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/tiff",
}

# These are deliberately conservative English function words. Tags are only
# an inspection/indexing aid; ELLA training uses the full PD12M caption.
TAG_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "for", "from", "has", "have", "he", "her", "his", "in", "into",
    "is", "it", "its", "of", "on", "or", "she", "that", "the", "their",
    "there", "they", "this", "to", "was", "were", "with", "which", "who",
    "image", "photo", "photograph", "picture", "shows", "showing", "appears",
}
TAG_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)?", re.IGNORECASE)

_thread_local = threading.local()


def fail(message: str) -> None:
    raise RuntimeError(message)


def project_root() -> Path:
    # .../CinterForgeServer/cf/build_cinterforge/dlc/<this file>
    # parents[4] is the CinterForge project root.
    return Path(__file__).resolve().parents[4]


def resolve_project_path(value: str) -> Path:
    """Resolve corpus paths through the canonical external Builds authority.

    Relative Builds paths are anchored outside Cinter, regardless of the
    process working directory. Other relative paths remain project-relative.
    """
    root = project_root()
    server_root = root / "CinterForgeServer"
    if str(server_root) not in sys.path:
        sys.path.insert(0, str(server_root))

    from cf.io.CinterFileIO import cinterforgeBuildsRootPath

    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()

    parts = path.parts
    if parts[:3] == ("Cinter", "CinterForge", "Builds"):
        raise ValueError("Obsolete in-repository Builds path: " + value)
    if parts[:2] == ("CinterForge", "Builds"):
        return cinterforgeBuildsRootPath(root).joinpath(*parts[2:]).resolve()
    if parts and parts[0] == "Builds":
        return cinterforgeBuildsRootPath(root).joinpath(*parts[1:]).resolve()
    if parts and parts[0] == root.name:
        return (root.parent / path).resolve()
    return (root / path).resolve()


def normalize_license_url(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    # PD12M uses canonical Creative Commons URLs. Preserve path semantics while
    # accepting a missing trailing slash.
    if not text.endswith("/"):
        text += "/"
    return text


def license_code(value: Any) -> str:
    return APPROVED_LICENSE_URLS.get(normalize_license_url(value), "")


def stable_score(sample_id: str, seed: int) -> bytes:
    return hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest()


def stable_bucket(sample_id: str, seed: int) -> int:
    return int.from_bytes(stable_score(sample_id, seed)[:8], "big") % 10000


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def normalize_training_caption(value: str) -> str:
    """Normalize source captions without changing semantic content."""
    return " ".join(str(value or "").replace("\x00", " ").split()).strip()


def pair_cache_from_record(record: dict[str, Any]) -> tuple[str, str, str]:
    """Return authoritative record hash, caption hash, and compact training-pair JSON."""
    sample_id = str(record.get("id") or "").strip()
    image = str(record.get("image") or "").strip()
    caption = normalize_training_caption(str(record.get("caption") or ""))
    image_sha256 = str(record.get("sha256") or "").strip().lower()
    if not sample_id or not image or not caption or len(image_sha256) != 64:
        fail(
            "Accepted PD12M record cannot produce a training pair: "
            f"id={sample_id!r} image={image!r} caption_len={len(caption)} sha256={image_sha256!r}"
        )
    pair = {
        "schema": PAIR_CACHE_SCHEMA,
        "version": PAIR_CACHE_VERSION,
        "id": sample_id,
        "image": image,
        "caption": caption,
        "image_sha256": image_sha256,
        "source": str(record.get("source") or ""),
        "asset_license": str(record.get("asset_license") or ""),
        "asset_license_uri": str(record.get("asset_license_uri") or ""),
        "dataset": str(record.get("dataset") or DATASET_ID),
        "dataset_revision": str(record.get("dataset_revision") or ""),
    }
    canonical_record = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    canonical_pair = json.dumps(pair, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return (
        hashlib.sha256(canonical_record.encode("utf-8")).hexdigest(),
        hashlib.sha256(caption.encode("utf-8")).hexdigest(),
        canonical_pair,
    )


def upsert_pair_cache(
    connection: sqlite3.Connection,
    record: dict[str, Any],
    *,
    now: float | None = None,
) -> bool:
    """Create/repair one derived pair-cache row. True means row changed."""
    sample_id = str(record.get("id") or "").strip()
    record_sha256, caption_sha256, pair_json = pair_cache_from_record(record)
    existing = connection.execute(
        "SELECT record_sha256,caption_sha256,pair_json,cache_version FROM pair_cache WHERE sample_id=?",
        (sample_id,),
    ).fetchone()
    desired = (record_sha256, caption_sha256, pair_json, PAIR_CACHE_VERSION)
    if existing is not None and tuple(existing) == desired:
        return False
    connection.execute(
        """
        INSERT INTO pair_cache(sample_id,record_sha256,caption_sha256,pair_json,cache_version,updated_unix)
        VALUES(?,?,?,?,?,?)
        ON CONFLICT(sample_id) DO UPDATE SET
            record_sha256=excluded.record_sha256,
            caption_sha256=excluded.caption_sha256,
            pair_json=excluded.pair_json,
            cache_version=excluded.cache_version,
            updated_unix=excluded.updated_unix
        """,
        (
            sample_id,
            record_sha256,
            caption_sha256,
            pair_json,
            PAIR_CACHE_VERSION,
            time.time() if now is None else float(now),
        ),
    )
    return True


def pair_cache_count(connection: sqlite3.Connection) -> int:
    return int(connection.execute("SELECT COUNT(*) FROM pair_cache").fetchone()[0])


def reconcile_pair_cache(
    connection: sqlite3.Connection,
    *,
    progress_every: int = 100_000,
) -> tuple[int, int, int]:
    """Repair missing/dirty pair cache from authoritative accepted records."""
    total = accepted_count(connection)
    cached = pair_cache_count(connection)
    print(
        "Cinter PD12M pair cache reconcile: START "
        f"accepted={total:,} cached={cached:,} schema={PAIR_CACHE_SCHEMA}",
        flush=True,
    )
    current = 0
    updated = 0
    scanned = 0
    started = time.monotonic()
    for sample_id, record_json in connection.execute(
        "SELECT sample_id,record_json FROM accepted ORDER BY ordinal"
    ):
        try:
            record = json.loads(str(record_json))
        except Exception as exc:
            fail(f"Accepted PD12M record JSON is invalid for {sample_id!r}: {exc}")
        if upsert_pair_cache(connection, record):
            updated += 1
        else:
            current += 1
        scanned += 1
        if scanned % max(int(progress_every), 1) == 0:
            connection.commit()
            elapsed = max(time.monotonic() - started, 1e-9)
            print(
                "Cinter PD12M pair cache reconcile: "
                f"{scanned:,}/{total:,} current={current:,} repaired={updated:,} "
                f"rate={scanned / elapsed:,.0f}/s",
                flush=True,
            )
    connection.commit()
    final = pair_cache_count(connection)
    if final != total:
        fail(f"PD12M pair cache count mismatch after reconcile: accepted={total} pair_cache={final}")
    print(
        "Cinter PD12M pair cache reconcile: PASS "
        f"accepted={total:,} current={current:,} repaired={updated:,}",
        flush=True,
    )
    return total, current, updated


def caption_tags(caption: str, source: str, license_name: str, limit: int) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for token in TAG_TOKEN_RE.findall(caption.lower()):
        if len(token) < 3 or token in TAG_STOPWORDS or token.isdigit() or token in seen:
            continue
        seen.add(token)
        result.append(token)
        if len(result) >= limit:
            break
    source_slug = re.sub(r"[^a-z0-9]+", "-", source.lower()).strip("-")
    if source_slug:
        result.append(f"source:{source_slug}")
    result.append(f"license:{license_name}")
    return result


def requests_session() -> Any:
    session = getattr(_thread_local, "requests_session", None)
    if session is not None:
        return session
    try:
        import requests
    except Exception as exc:
        fail(f"requests is required for PD12M acquisition: {exc}")
    session = requests.Session()
    session.headers.update({"User-Agent": "CinterForge-PD12M-Corpus/1.0"})
    _thread_local.requests_session = session
    return session


def normalize_image(raw: bytes, max_dimension: int, jpeg_quality: int) -> tuple[bytes, int, int, int, int]:
    try:
        from PIL import Image, ImageOps
    except Exception as exc:
        fail(f"Pillow is required for PD12M acquisition: {exc}")
    with Image.open(io.BytesIO(raw)) as opened:
        opened.load()
        image = ImageOps.exif_transpose(opened)
        original_width, original_height = image.size
        if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
            rgba = image.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.getchannel("A"))
            image = background
        else:
            image = image.convert("RGB")
        if max(image.size) > max_dimension:
            scale = max_dimension / float(max(image.size))
            resized = (
                max(1, int(round(image.width * scale))),
                max(1, int(round(image.height * scale))),
            )
            image = image.resize(resized, Image.Resampling.LANCZOS)
        width, height = image.size
        output = io.BytesIO()
        # Saving a newly-created RGB image intentionally strips EXIF/XMP/IPTC.
        image.save(output, format="JPEG", quality=jpeg_quality, optimize=True, progressive=True)
        return output.getvalue(), original_width, original_height, width, height


@dataclass(frozen=True)
class Candidate:
    sample_id: str
    url: str
    caption: str
    metadata_width: int
    metadata_height: int
    mime_type: str
    published_md5: str
    license_url: str
    license_name: str
    source: str
    metadata_shard: str
    order_key: bytes


@dataclass(frozen=True)
class DownloadResult:
    candidate: Candidate
    status: str
    reason: str
    image_sha256: str = ""
    image_md5: str = ""
    relative_image: str = ""
    original_width: int = 0
    original_height: int = 0
    width: int = 0
    height: int = 0
    normalized_bytes: bytes | None = None


def row_to_candidate(
    row: Any,
    shard_name: str,
    seed: int,
    min_dimension: int,
    max_aspect_ratio: float,
    excluded_sources: set[str],
) -> tuple[Candidate | None, str]:
    def value(name: str, default: Any = "") -> Any:
        if hasattr(row, name):
            result = getattr(row, name)
            return default if result is None else result
        return default

    sample_id = str(value("id")).strip()
    url = str(value("url")).strip()
    caption = " ".join(str(value("caption")).strip().split())
    mime_type = str(value("mime_type")).strip().lower()
    published_md5 = str(value("hash")).strip().lower()
    raw_license = str(value("license")).strip()
    source = " ".join(str(value("source")).strip().split())
    try:
        width = int(value("width", 0))
        height = int(value("height", 0))
    except Exception:
        return None, "invalid_metadata_dimensions"

    if not sample_id:
        return None, "missing_id"
    if not url:
        return None, "missing_url"
    parsed = urlparse(url)
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in APPROVED_IMAGE_HOSTS:
        return None, "image_host_not_allowlisted"
    if not caption:
        return None, "missing_caption"
    if len(caption) < 8:
        return None, "caption_too_short"
    if mime_type and mime_type not in SUPPORTED_MIME_TYPES:
        return None, "unsupported_mime_type"
    if not re.fullmatch(r"[0-9a-f]{32}", published_md5):
        return None, "invalid_published_md5"
    normalized_license = normalize_license_url(raw_license)
    name = APPROVED_LICENSE_URLS.get(normalized_license, "")
    if not name:
        return None, "asset_license_not_allowlisted"
    if not source:
        return None, "missing_source"
    if source.casefold() in excluded_sources:
        return None, "source_excluded"
    if width < min_dimension or height < min_dimension:
        return None, "metadata_image_too_small"
    aspect = max(width / max(height, 1), height / max(width, 1))
    if aspect > max_aspect_ratio:
        return None, "metadata_aspect_ratio_too_large"

    return Candidate(
        sample_id=sample_id,
        url=url,
        caption=caption,
        metadata_width=width,
        metadata_height=height,
        mime_type=mime_type,
        published_md5=published_md5,
        license_url=normalized_license,
        license_name=name,
        source=source,
        metadata_shard=shard_name,
        order_key=stable_score(sample_id, seed),
    ), ""


def download_candidate(candidate: Candidate, args: argparse.Namespace) -> DownloadResult:
    session = requests_session()
    last_error = ""
    for attempt in range(1, args.retries + 1):
        try:
            response = session.get(candidate.url, timeout=(args.connect_timeout, args.read_timeout))
            if response.status_code != 200:
                last_error = f"http_{response.status_code}"
                if 400 <= response.status_code < 500 and response.status_code not in {408, 429}:
                    break
                time.sleep(min(args.retry_backoff * (2 ** (attempt - 1)), 15.0))
                continue
            raw = response.content
            if not raw:
                return DownloadResult(candidate, "rejected", "empty_image")
            md5 = hashlib.md5(raw).hexdigest()  # nosec B324 -- dataset integrity contract is MD5.
            if md5 != candidate.published_md5:
                return DownloadResult(candidate, "rejected", "published_md5_mismatch", image_md5=md5)
            try:
                normalized, original_width, original_height, width, height = normalize_image(
                    raw, args.max_dimension, args.jpeg_quality
                )
            except Exception as exc:
                return DownloadResult(candidate, "rejected", f"invalid_image:{exc}")
            if original_width < args.min_dimension or original_height < args.min_dimension:
                return DownloadResult(candidate, "rejected", "decoded_image_too_small")
            aspect = max(
                original_width / max(original_height, 1),
                original_height / max(original_width, 1),
            )
            if aspect > args.max_aspect_ratio:
                return DownloadResult(candidate, "rejected", "decoded_aspect_ratio_too_large")
            sha = hashlib.sha256(normalized).hexdigest()
            relative = Path("images") / sha[:2] / sha[2:4] / f"{sha}.jpg"
            return DownloadResult(
                candidate=candidate,
                status="accepted",
                reason="",
                image_sha256=sha,
                image_md5=md5,
                relative_image=relative.as_posix(),
                original_width=original_width,
                original_height=original_height,
                width=width,
                height=height,
                normalized_bytes=normalized,
            )
        except Exception as exc:
            last_error = f"network_error:{type(exc).__name__}:{exc}"
            if attempt < args.retries:
                time.sleep(min(args.retry_backoff * (2 ** (attempt - 1)), 15.0))
    return DownloadResult(candidate, "rejected", last_error or "download_failed")


def open_state_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=60.0)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS attempts (
            sample_id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            reason TEXT NOT NULL,
            metadata_shard TEXT NOT NULL,
            source TEXT NOT NULL,
            license_url TEXT NOT NULL,
            url TEXT NOT NULL,
            updated_unix REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS accepted (
            ordinal INTEGER PRIMARY KEY AUTOINCREMENT,
            sample_id TEXT NOT NULL UNIQUE,
            image_sha256 TEXT NOT NULL UNIQUE,
            record_json TEXT NOT NULL,
            source TEXT NOT NULL,
            metadata_shard TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pair_cache (
            sample_id TEXT PRIMARY KEY,
            record_sha256 TEXT NOT NULL,
            caption_sha256 TEXT NOT NULL,
            pair_json TEXT NOT NULL,
            cache_version INTEGER NOT NULL,
            updated_unix REAL NOT NULL,
            FOREIGN KEY(sample_id) REFERENCES accepted(sample_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS attempts_status_idx ON attempts(status);
        CREATE INDEX IF NOT EXISTS accepted_source_idx ON accepted(source);
        CREATE INDEX IF NOT EXISTS accepted_shard_idx ON accepted(metadata_shard);
        """
    )
    schema = connection.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
    if schema is None:
        connection.execute("INSERT INTO meta(key,value) VALUES('schema',?)", (DB_SCHEMA,))
        connection.commit()
    elif schema[0] != DB_SCHEMA:
        fail(f"Unsupported PD12M state database schema: {schema[0]!r}")
    return connection


def db_get_meta(connection: sqlite3.Connection, key: str) -> str | None:
    row = connection.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return None if row is None else str(row[0])


def db_set_meta(connection: sqlite3.Connection, key: str, value: Any) -> None:
    connection.execute(
        "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, json.dumps(value, sort_keys=True) if not isinstance(value, str) else value),
    )


def validate_or_initialize_state(connection: sqlite3.Connection, args: argparse.Namespace) -> None:
    identity = {
        "dataset": DATASET_ID,
        "dataset_revision": args.revision,
        "count": args.count,
        "seed": args.seed,
        "validation_per_10000": args.validation_per_10000,
        "min_dimension": args.min_dimension,
        "max_dimension": args.max_dimension,
        "max_aspect_ratio": args.max_aspect_ratio,
        "jpeg_quality": args.jpeg_quality,
        "excluded_sources": sorted(args.exclude_source),
    }
    serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    existing = db_get_meta(connection, "build_identity")
    if existing is None:
        db_set_meta(connection, "build_identity", serialized)
        connection.commit()
        return

    if existing == serialized:
        return

    # Backward compatibility: corpora created before count became part of the
    # locked build identity stored exactly the fields below.  Accept that
    # legacy identity only when every historical field still matches, then
    # upgrade the stored identity in place by adding the requested count.
    # This preserves the authoritative existing corpus rather than forcing a
    # redownload merely because the state schema evolved.
    try:
        existing_identity = json.loads(existing)
    except Exception as exc:
        fail(f"Existing PD12M build_identity is not valid JSON: {exc}")

    if not isinstance(existing_identity, dict):
        fail("Existing PD12M build_identity is not a JSON object")

    legacy_identity = dict(identity)
    legacy_identity.pop("count", None)
    if existing_identity == legacy_identity:
        db_set_meta(connection, "build_identity", serialized)
        connection.commit()
        print(
            "Cinter ELLA PD12M state identity: legacy corpus matched; "
            f"upgraded build identity with count={args.count}",
            flush=True,
        )
        return

    differing = []
    all_keys = sorted(set(existing_identity) | set(identity))
    for key in all_keys:
        if existing_identity.get(key) != identity.get(key):
            differing.append(
                f"{key}: stored={existing_identity.get(key)!r} requested={identity.get(key)!r}"
            )
    fail(
        "Existing PD12M corpus state was created with different build parameters: "
        + "; ".join(differing)
        + ". Use the original parameters or a different --output directory."
    )


def accepted_count(connection: sqlite3.Connection) -> int:
    return int(connection.execute("SELECT COUNT(*) FROM accepted").fetchone()[0])


def shard_accepted_count(connection: sqlite3.Connection, shard_name: str) -> int:
    return int(
        connection.execute("SELECT COUNT(*) FROM accepted WHERE metadata_shard=?", (shard_name,)).fetchone()[0]
    )


def attempted_ids(connection: sqlite3.Connection, sample_ids: list[str]) -> set[str]:
    if not sample_ids:
        return set()
    result: set[str] = set()
    # SQLite defaults to a 999-variable limit on many builds.
    for start in range(0, len(sample_ids), 800):
        group = sample_ids[start : start + 800]
        placeholders = ",".join("?" for _ in group)
        rows = connection.execute(
            f"SELECT sample_id FROM attempts WHERE sample_id IN ({placeholders})", group
        ).fetchall()
        result.update(str(row[0]) for row in rows)
    return result


def write_download_result(
    connection: sqlite3.Connection,
    root: Path,
    result: DownloadResult,
    args: argparse.Namespace,
) -> bool:
    candidate = result.candidate
    now = time.time()
    if result.status != "accepted":
        connection.execute(
            "INSERT INTO attempts(sample_id,status,reason,metadata_shard,source,license_url,url,updated_unix) "
            "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(sample_id) DO UPDATE SET "
            "status=excluded.status,reason=excluded.reason,updated_unix=excluded.updated_unix",
            (
                candidate.sample_id,
                "rejected",
                result.reason,
                candidate.metadata_shard,
                candidate.source,
                candidate.license_url,
                candidate.url,
                now,
            ),
        )
        return False

    if result.normalized_bytes is None:
        fail(f"Accepted result contains no image bytes: {candidate.sample_id}")
    existing_hash = connection.execute(
        "SELECT sample_id FROM accepted WHERE image_sha256=?", (result.image_sha256,)
    ).fetchone()
    if existing_hash is not None:
        connection.execute(
            "INSERT INTO attempts(sample_id,status,reason,metadata_shard,source,license_url,url,updated_unix) "
            "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(sample_id) DO UPDATE SET "
            "status=excluded.status,reason=excluded.reason,updated_unix=excluded.updated_unix",
            (
                candidate.sample_id,
                "rejected",
                f"duplicate_content:{existing_hash[0]}",
                candidate.metadata_shard,
                candidate.source,
                candidate.license_url,
                candidate.url,
                now,
            ),
        )
        return False

    target = root / result.relative_image
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256_file(target) != result.image_sha256:
            fail(f"Existing normalized image hash mismatch: {target}")
    else:
        temporary = target.with_suffix(".jpg.tmp")
        temporary.write_bytes(result.normalized_bytes)
        temporary.replace(target)

    tags = caption_tags(candidate.caption, candidate.source, candidate.license_name, args.max_tags)
    record = {
        "schema": SCHEMA,
        "id": candidate.sample_id,
        "image": result.relative_image,
        "caption": candidate.caption,
        "tags": tags,
        "source": candidate.source,
        "source_url": candidate.url,
        "asset_license": candidate.license_name,
        "asset_license_uri": candidate.license_url,
        "dataset": DATASET_ID,
        "dataset_revision": args.revision,
        "dataset_license": DATASET_LICENSE,
        "dataset_license_uri": DATASET_LICENSE_URI,
        "dataset_metadata_shard": candidate.metadata_shard,
        "dataset_md5": candidate.published_md5,
        "download_md5": result.image_md5,
        "sha256": result.image_sha256,
        "metadata_width": candidate.metadata_width,
        "metadata_height": candidate.metadata_height,
        "original_width": result.original_width,
        "original_height": result.original_height,
        "width": result.width,
        "height": result.height,
        "normalized_format": "jpeg",
    }
    record_json = json.dumps(record, ensure_ascii=False, sort_keys=True)
    connection.execute(
        "INSERT INTO accepted(sample_id,image_sha256,record_json,source,metadata_shard) VALUES(?,?,?,?,?)",
        (
            candidate.sample_id,
            result.image_sha256,
            record_json,
            candidate.source,
            candidate.metadata_shard,
        ),
    )
    # Accepted is authoritative. Keep the cheap derived pair cache current in
    # the same transaction so every newly downloaded image is training-ready.
    upsert_pair_cache(connection, record, now=now)
    connection.execute(
        "INSERT INTO attempts(sample_id,status,reason,metadata_shard,source,license_url,url,updated_unix) "
        "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(sample_id) DO UPDATE SET "
        "status=excluded.status,reason=excluded.reason,updated_unix=excluded.updated_unix",
        (
            candidate.sample_id,
            "accepted",
            "",
            candidate.metadata_shard,
            candidate.source,
            candidate.license_url,
            candidate.url,
            now,
        ),
    )
    return True


def list_metadata_shards(args: argparse.Namespace) -> list[str]:
    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        fail(f"huggingface_hub is required to enumerate PD12M metadata: {exc}")
    api = HfApi()
    files = api.list_repo_files(repo_id=DATASET_ID, repo_type="dataset", revision=args.revision)
    shards = sorted(
        name for name in files
        if name.startswith("metadata/pd12m.") and name.endswith(".parquet")
    )
    if not shards:
        fail(f"No PD12M metadata parquet shards found at {DATASET_ID}@{args.revision}")
    return shards


def download_metadata_shard(args: argparse.Namespace, shard_name: str, cache_dir: Path) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        fail(f"huggingface_hub is required to download PD12M metadata: {exc}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    return Path(
        hf_hub_download(
            repo_id=DATASET_ID,
            filename=shard_name,
            repo_type="dataset",
            revision=args.revision,
            cache_dir=str(cache_dir),
        )
    )


def read_candidates(
    parquet_path: Path,
    shard_name: str,
    args: argparse.Namespace,
) -> tuple[list[Candidate], Counter[str]]:
    try:
        import pandas as pd
    except Exception as exc:
        fail(f"pandas is required to read PD12M parquet metadata: {exc}")
    try:
        frame = pd.read_parquet(
            parquet_path,
            columns=["id", "url", "caption", "width", "height", "mime_type", "hash", "license", "source"],
        )
    except Exception as exc:
        fail(f"Could not read PD12M metadata parquet {parquet_path}: {exc}")
    rejected: Counter[str] = Counter()
    excluded = {str(value).casefold() for value in args.exclude_source}
    candidates: list[Candidate] = []
    for row in frame.itertuples(index=False):
        candidate, reason = row_to_candidate(
            row,
            shard_name,
            args.seed,
            args.min_dimension,
            args.max_aspect_ratio,
            excluded,
        )
        if candidate is None:
            rejected[reason] += 1
        else:
            candidates.append(candidate)
    # This produces a deterministic pseudo-random sample within every metadata
    # shard, preventing source/order bias without needing all 12.4M rows in RAM.
    candidates.sort(key=lambda item: item.order_key)
    return candidates, rejected


def write_progress_report(
    root: Path,
    connection: sqlite3.Connection,
    args: argparse.Namespace,
    shards: list[str],
    current_shard: str,
    started: float,
    metadata_rejections: Counter[str],
) -> None:
    accepted = accepted_count(connection)
    cached_pairs = pair_cache_count(connection)
    attempted = int(connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0])
    rejected = int(connection.execute("SELECT COUNT(*) FROM attempts WHERE status='rejected'").fetchone()[0])
    source_rows = connection.execute(
        "SELECT source,COUNT(*) FROM accepted GROUP BY source ORDER BY COUNT(*) DESC,source"
    ).fetchall()
    elapsed = max(time.monotonic() - started, 0.0)
    report = {
        "schema": SCHEMA,
        "status": "complete" if accepted >= args.count else "in_progress",
        "dataset": DATASET_ID,
        "dataset_revision": args.revision,
        "dataset_license": DATASET_LICENSE,
        "requested": args.count,
        "accepted": accepted,
        "pair_cache": {
            "schema": PAIR_CACHE_SCHEMA,
            "version": PAIR_CACHE_VERSION,
            "cached": cached_pairs,
            "current": cached_pairs == accepted,
        },
        "attempted_downloads": attempted,
        "rejected_downloads": rejected,
        "metadata_rejections_this_run": dict(sorted(metadata_rejections.items())),
        "current_metadata_shard": current_shard,
        "metadata_shards": len(shards),
        "elapsed_seconds_this_run": elapsed,
        "source_counts": {str(source): int(count) for source, count in source_rows},
        "settings": {
            "seed": args.seed,
            "validation_per_10000": args.validation_per_10000,
            "min_dimension": args.min_dimension,
            "max_dimension": args.max_dimension,
            "max_aspect_ratio": args.max_aspect_ratio,
            "jpeg_quality": args.jpeg_quality,
            "workers": args.workers,
            "excluded_sources": sorted(args.exclude_source),
        },
    }
    atomic_write_json(root / "reports" / "acquisition.json", report)



STAGE_MANIFEST_SCHEMA = "cinterforge.cinter-ella-pd12m-stage.v1"


def _stage_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_manifest_is_ready(root: Path, args: argparse.Namespace, accepted_prefix: int) -> bool:
    destination = root / "manifests" / "stages" / f"{int(accepted_prefix):08d}"
    manifest_path = destination / "manifest.json"
    required = [destination / "train.jsonl", destination / "validation.jsonl", destination / "provenance.jsonl", manifest_path]
    if any(not path.is_file() for path in required):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(manifest, dict) or manifest.get("schema") != STAGE_MANIFEST_SCHEMA:
        return False
    expected = {
        "accepted_prefix": int(accepted_prefix),
        "dataset_revision": str(args.revision),
        "seed": int(args.seed),
        "validation_per_10000": int(args.validation_per_10000),
    }
    return all(manifest.get(key) == value for key, value in expected.items())


def freeze_stage_manifest_from_db(
    root: Path,
    state_db: Path,
    args: argparse.Namespace,
    accepted_prefix: int,
) -> Path:
    """Freeze an immutable deterministic accepted-prefix manifest for training.

    This function intentionally uses the authoritative accepted rows directly.  The
    split is stable by sample id, so later larger stages preserve each earlier
    split-specific prefix exactly.
    """
    accepted_prefix = int(accepted_prefix)
    destination = root / "manifests" / "stages" / f"{accepted_prefix:08d}"
    destination.mkdir(parents=True, exist_ok=True)
    if stage_manifest_is_ready(root, args, accepted_prefix):
        return destination

    train_path = destination / "train.jsonl"
    validation_path = destination / "validation.jsonl"
    provenance_path = destination / "provenance.jsonl"
    train_tmp = train_path.with_suffix(".jsonl.tmp")
    validation_tmp = validation_path.with_suffix(".jsonl.tmp")
    provenance_tmp = provenance_path.with_suffix(".jsonl.tmp")
    train_count = 0
    validation_count = 0
    seen = 0
    with sqlite3.connect(str(state_db), timeout=60.0) as connection:
        with train_tmp.open("w", encoding="utf-8") as train_handle, \
             validation_tmp.open("w", encoding="utf-8") as validation_handle, \
             provenance_tmp.open("w", encoding="utf-8") as provenance_handle:
            available = accepted_count(connection)
            if available < accepted_prefix:
                fail(f"Cannot freeze PD12M stage {accepted_prefix:,}: only {available:,} accepted rows exist")
            cursor = connection.execute(
                "SELECT sample_id,record_json FROM accepted WHERE ordinal<=? ORDER BY ordinal",
                (accepted_prefix,),
            )
            for sample_id, record_json in cursor:
                raw = str(record_json)
                provenance_handle.write(raw + "\n")
                if stable_bucket(str(sample_id), int(args.seed)) < int(args.validation_per_10000):
                    validation_handle.write(raw + "\n")
                    validation_count += 1
                else:
                    train_handle.write(raw + "\n")
                    train_count += 1
                seen += 1
    if seen != accepted_prefix:
        fail(f"Frozen PD12M stage row-count mismatch: saw={seen:,} expected={accepted_prefix:,}")
    if train_count <= 0 or validation_count <= 0:
        fail(f"Frozen PD12M stage has empty split: train={train_count:,} validation={validation_count:,}")
    train_tmp.replace(train_path)
    validation_tmp.replace(validation_path)
    provenance_tmp.replace(provenance_path)
    manifest = {
        "schema": STAGE_MANIFEST_SCHEMA,
        "accepted_prefix": accepted_prefix,
        "dataset": DATASET_ID,
        "dataset_revision": str(args.revision),
        "seed": int(args.seed),
        "validation_per_10000": int(args.validation_per_10000),
        "train": train_count,
        "validation": validation_count,
        "train_sha256": _stage_sha256(train_path),
        "validation_sha256": _stage_sha256(validation_path),
        "provenance_sha256": _stage_sha256(provenance_path),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write_json(destination / "manifest.json", manifest)
    print(
        "Cinter ELLA PD12M MILESTONE READY: "
        f"accepted_prefix={accepted_prefix} train={train_count} validation={validation_count} path={destination}",
        flush=True,
    )
    return destination

def generate_manifests(root: Path, connection: sqlite3.Connection, args: argparse.Namespace) -> tuple[int, int]:
    manifests = root / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    train_path = manifests / "train.jsonl"
    validation_path = manifests / "validation.jsonl"
    provenance_path = manifests / "provenance.jsonl"
    pairs_path = manifests / "pairs.jsonl"
    train_tmp = train_path.with_suffix(".jsonl.tmp")
    validation_tmp = validation_path.with_suffix(".jsonl.tmp")
    provenance_tmp = provenance_path.with_suffix(".jsonl.tmp")
    pairs_tmp = pairs_path.with_suffix(".jsonl.tmp")
    train_count = 0
    validation_count = 0
    with (
        train_tmp.open("w", encoding="utf-8") as train_handle,
        validation_tmp.open("w", encoding="utf-8") as validation_handle,
        provenance_tmp.open("w", encoding="utf-8") as provenance_handle,
        pairs_tmp.open("w", encoding="utf-8") as pairs_handle,
    ):
        cursor = connection.execute(
            """
            SELECT a.sample_id,a.record_json,p.pair_json
            FROM accepted AS a
            LEFT JOIN pair_cache AS p ON p.sample_id=a.sample_id
            ORDER BY a.ordinal
            """
        )
        for sample_id, record_json, pair_json in cursor:
            if pair_json is None:
                fail(f"Missing pair cache row during manifest finalization: {sample_id}")
            line = str(record_json) + "\n"
            provenance_handle.write(line)
            pairs_handle.write(str(pair_json) + "\n")
            if stable_bucket(str(sample_id), args.seed) < args.validation_per_10000:
                validation_handle.write(line)
                validation_count += 1
            else:
                train_handle.write(line)
                train_count += 1
    if train_count == 0 or validation_count == 0:
        fail(f"Deterministic split produced empty partition: train={train_count} validation={validation_count}")
    train_tmp.replace(train_path)
    validation_tmp.replace(validation_path)
    provenance_tmp.replace(provenance_path)
    pairs_tmp.replace(pairs_path)
    return train_count, validation_count


def corpus_is_complete(root: Path, connection: sqlite3.Connection, args: argparse.Namespace) -> tuple[bool, str]:
    count = accepted_count(connection)
    if count < args.count:
        return False, f"accepted={count}/{args.count}"
    required = [
        root / "manifests" / "train.jsonl",
        root / "manifests" / "validation.jsonl",
        root / "manifests" / "provenance.jsonl",
        root / "manifests" / "pairs.jsonl",
        root / "reports" / "acquisition.json",
        root / "dataset_manifest.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return False, "missing finalized outputs: " + ", ".join(missing)
    return True, f"accepted={count}/{args.count}; finalized manifests present"


def build(args: argparse.Namespace) -> None:
    root = resolve_project_path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    state_db_path = root / "state" / "ingestion.sqlite"
    connection = open_state_db(state_db_path)
    try:
        validate_or_initialize_state(connection, args)
        # Backfill/repair all previously accepted records before resuming
        # acquisition. Newly accepted rows are maintained transactionally.
        reconcile_pair_cache(
            connection,
            progress_every=max(args.progress_every * 100, 100_000),
        )
        complete, reason = corpus_is_complete(root, connection, args)
        if args.check_only:
            if not complete:
                fail(f"PD12M ELLA corpus is not complete: {reason}")
            print(f"Cinter ELLA PD12M corpus: CURRENT — {reason}")
            return
        if complete:
            print(f"Cinter ELLA PD12M corpus: CURRENT — {reason}")
            return

        shards = list_metadata_shards(args)
        print("Cinter ELLA PD12M corpus: START", flush=True)
        print(f"  dataset: {DATASET_ID}@{args.revision}", flush=True)
        print(f"  target accepted images: {args.count}", flush=True)
        print(f"  metadata shards: {len(shards)}", flush=True)
        print(f"  output: {root}", flush=True)
        print(f"  workers: {args.workers}", flush=True)
        print(
            f"  image policy: min={args.min_dimension}px max={args.max_dimension}px "
            f"max_aspect={args.max_aspect_ratio:g} JPEG q={args.jpeg_quality}",
            flush=True,
        )
        print("  rights policy: fail closed CC0/Public Domain Mark; PD12M-hosted HTTPS images only", flush=True)
        print(f"  resume database: {state_db_path}", flush=True)

        cache_dir = root / "metadata_cache"
        started = time.monotonic()
        metadata_rejections: Counter[str] = Counter()
        accepted_start = accepted_count(connection)
        last_progress_count = accepted_start
        last_progress_time = time.monotonic()

        with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="pd12m") as executor:
            for shard_index, shard_name in enumerate(shards):
                total_accepted = accepted_count(connection)
                if total_accepted >= args.count:
                    break
                remaining_shards = len(shards) - shard_index
                remaining_needed = args.count - total_accepted
                # Spread accepted assets across every remaining metadata shard.
                desired_this_shard = int(math.ceil(remaining_needed / max(remaining_shards, 1)))
                already_from_shard = shard_accepted_count(connection, shard_name)
                shard_needed = max(desired_this_shard - already_from_shard, 0)
                if shard_needed <= 0:
                    continue

                parquet_path = download_metadata_shard(args, shard_name, cache_dir)
                candidates, rejected_meta = read_candidates(parquet_path, shard_name, args)
                metadata_rejections.update(rejected_meta)
                ids = [item.sample_id for item in candidates]
                already_attempted = attempted_ids(connection, ids)
                candidates = [item for item in candidates if item.sample_id not in already_attempted]
                print(
                    f"Cinter ELLA PD12M shard {shard_index + 1}/{len(shards)}: {shard_name} "
                    f"need={shard_needed} candidates={len(candidates)} previous={already_from_shard}",
                    flush=True,
                )

                shard_added = 0
                position = 0
                while shard_added < shard_needed and position < len(candidates):
                    remaining_for_shard = shard_needed - shard_added
                    batch_size = min(
                        max(args.workers * args.prefetch_per_worker, remaining_for_shard * args.oversample_factor),
                        len(candidates) - position,
                    )
                    batch = candidates[position : position + batch_size]
                    position += batch_size
                    futures = [executor.submit(download_candidate, candidate, args) for candidate in batch]
                    for future in as_completed(futures):
                        result = future.result()
                        was_accepted = write_download_result(connection, root, result, args)
                        if was_accepted:
                            shard_added += 1
                        if (
                            connection.total_changes % args.commit_every == 0
                            or shard_added >= shard_needed
                        ):
                            connection.commit()

                        current = accepted_count(connection)
                        if current >= args.count or shard_added >= shard_needed:
                            break
                        if current - last_progress_count >= args.progress_every:
                            now = time.monotonic()
                            elapsed = max(now - started, 1e-9)
                            new_count = current - accepted_start
                            rate = new_count / elapsed if new_count else 0.0
                            interval_elapsed = max(now - last_progress_time, 1e-9)
                            interval_rate = (current - last_progress_count) / interval_elapsed
                            eta = (args.count - current) / rate if rate > 0 else 0.0
                            rejected_downloads = int(
                                connection.execute(
                                    "SELECT COUNT(*) FROM attempts WHERE status='rejected'"
                                ).fetchone()[0]
                            )
                            print(
                                "Cinter ELLA PD12M progress: "
                                f"accepted={current}/{args.count} rejected={rejected_downloads} "
                                f"rate={rate:.2f}/s interval={interval_rate:.2f}/s "
                                f"elapsed={elapsed / 60.0:.1f}m eta={eta / 60.0:.1f}m",
                                flush=True,
                            )
                            write_progress_report(
                                root, connection, args, shards, shard_name, started, metadata_rejections
                            )
                            last_progress_count = current
                            last_progress_time = now
                    connection.commit()
                    if accepted_count(connection) >= args.count:
                        break

                print(
                    f"Cinter ELLA PD12M shard complete: {shard_name} added={shard_added} "
                    f"accepted={accepted_count(connection)}/{args.count}",
                    flush=True,
                )
                write_progress_report(root, connection, args, shards, shard_name, started, metadata_rejections)

        total = accepted_count(connection)
        if total < args.count:
            fail(
                f"PD12M metadata exhausted before target was reached: accepted={total} requested={args.count}. "
                "Review reports/acquisition.json and state/ingestion.sqlite; do not silently fall back to another source."
            )
        if total > args.count:
            # This should not normally happen because the main loop stops at count,
            # but keep the contract strict if concurrent completions ever overshoot.
            fail(f"PD12M accepted count exceeded target unexpectedly: accepted={total} requested={args.count}")

        train_count, validation_count = generate_manifests(root, connection, args)
        source_rows = connection.execute(
            "SELECT source,COUNT(*) FROM accepted GROUP BY source ORDER BY COUNT(*) DESC,source"
        ).fetchall()
        license_counter: Counter[str] = Counter()
        for (record_json,) in connection.execute("SELECT record_json FROM accepted"):
            record = json.loads(str(record_json))
            license_counter[str(record.get("asset_license") or "")] += 1
        rejected_downloads = int(connection.execute("SELECT COUNT(*) FROM attempts WHERE status='rejected'").fetchone()[0])
        dataset_manifest = {
            "schema": SCHEMA,
            "status": "complete",
            "dataset": DATASET_ID,
            "dataset_revision": args.revision,
            "dataset_license": DATASET_LICENSE,
            "dataset_license_uri": DATASET_LICENSE_URI,
            "rights_policy": "fail_closed_cc0_public_domain",
            "approved_asset_license_uris": sorted(APPROVED_LICENSE_URLS),
            "approved_image_hosts": sorted(APPROVED_IMAGE_HOSTS),
            "accepted": total,
            "train": train_count,
            "validation": validation_count,
            "rejected_downloads": rejected_downloads,
            "source_counts": {str(source): int(count) for source, count in source_rows},
            "license_counts": dict(sorted(license_counter.items())),
            "settings": {
                "seed": args.seed,
                "validation_per_10000": args.validation_per_10000,
                "min_dimension": args.min_dimension,
                "max_dimension": args.max_dimension,
                "max_aspect_ratio": args.max_aspect_ratio,
                "jpeg_quality": args.jpeg_quality,
                "max_tags": args.max_tags,
                "excluded_sources": sorted(args.exclude_source),
            },
            "outputs": {
                "train": str(root / "manifests" / "train.jsonl"),
                "validation": str(root / "manifests" / "validation.jsonl"),
                "provenance": str(root / "manifests" / "provenance.jsonl"),
                "pairs": str(root / "manifests" / "pairs.jsonl"),
                "state_db": str(state_db_path),
                "images": str(root / "images"),
            },
        }
        atomic_write_json(root / "dataset_manifest.json", dataset_manifest)
        write_progress_report(root, connection, args, shards, "", started, metadata_rejections)
        print("Cinter ELLA PD12M corpus build: PASS")
        print(f"  accepted: {total}")
        print(f"  train: {train_count}")
        print(f"  validation: {validation_count}")
        print(f"  sources: {len(source_rows)}")
        print(f"  output: {root}")
        print(f"  manifest: {root / 'dataset_manifest.json'}")
    finally:
        connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the large PD12M corpus for Cinter ELLA training")
    parser.add_argument("--output", default="Builds/CinterTraining/ELLA-PD12M")
    parser.add_argument("--count", type=int, default=1_000_000)
    parser.add_argument("--revision", default=DATASET_REVISION)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--validation-per-10000", type=int, default=500, help="Validation share; 500 = 5%%")
    parser.add_argument("--min-dimension", type=int, default=256)
    parser.add_argument("--max-dimension", type=int, default=768, help="Downscale long edge to control million-image disk usage")
    parser.add_argument("--max-aspect-ratio", type=float, default=4.0)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--max-tags", type=int, default=24)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--prefetch-per-worker", type=int, default=2)
    parser.add_argument("--oversample-factor", type=int, default=2)
    parser.add_argument("--connect-timeout", type=float, default=10.0)
    parser.add_argument("--read-timeout", type=float, default=45.0)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--retry-backoff", type=float, default=0.5)
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument("--commit-every", type=int, default=100)
    parser.add_argument(
        "--exclude-source",
        action="append",
        default=[],
        help="Exact PD12M source name to exclude; may be repeated. Default keeps all known-good PD12M assets.",
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    if args.count < 100:
        fail("--count must be at least 100")
    if not 1 <= args.validation_per_10000 <= 5000:
        fail("--validation-per-10000 must be between 1 and 5000")
    if args.min_dimension < 64:
        fail("--min-dimension must be at least 64")
    if args.max_dimension < args.min_dimension:
        fail("--max-dimension must be >= --min-dimension")
    if not 1.0 <= args.max_aspect_ratio <= 20.0:
        fail("--max-aspect-ratio must be between 1 and 20")
    if not 70 <= args.jpeg_quality <= 100:
        fail("--jpeg-quality must be between 70 and 100")
    if not 1 <= args.max_tags <= 100:
        fail("--max-tags must be between 1 and 100")
    if not 1 <= args.workers <= 256:
        fail("--workers must be between 1 and 256")
    if args.prefetch_per_worker < 1 or args.oversample_factor < 1:
        fail("prefetch and oversample factors must be >= 1")
    if args.retries < 1:
        fail("--retries must be >= 1")
    if args.progress_every < 1 or args.commit_every < 1:
        fail("progress/commit intervals must be >= 1")

    build(args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print(
            "\nCinter ELLA PD12M corpus: INTERRUPTED — SQLite state and accepted images are preserved for resume.",
            file=sys.stderr,
        )
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
