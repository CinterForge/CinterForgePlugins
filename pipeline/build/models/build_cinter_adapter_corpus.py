#!/usr/bin/env python3
"""Build the provenance-locked Cinter Phase 0 training corpora.

Step 4 owns both approved corpora:

* Mitsua Art Museums PD: the small 25K debug/validation corpus used by the
  historical adapter/cache path.
* PD12M: the large ELLA training corpus, acquired once and exposed as nested
  1M / 4M / 12M deterministic stages.

The Mitsua acquisition is two-stage and resumable:

1. Download the pinned WebDataset TAR shards into a persistent Hugging Face
   cache under the corpus root.  Hugging Face owns resumable network transfer.
2. Build the 25K Cinter subset from those local TAR files while checkpointing
   every accepted/rejected record.  An interrupted build resumes from the
   partial manifests and skips completed shards.

No arbitrary web scraping, LAION, Flickr, generic Wikimedia, alternate dataset,
or silent source fallback is permitted by this program. PD12M acquisition is
fail-closed and delegated to the pinned local PD12M implementation module.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

# Resolve generated products through the shared filesystem authority even when
# this builder is invoked directly rather than as a cinter module.
CINTERFORGE_SERVER_ROOT = Path(__file__).resolve().parents[3]
if str(CINTERFORGE_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(CINTERFORGE_SERVER_ROOT))
from cf.io.CinterFileIO import cinterforgeBuildsRootPath


DATASET_ID = "Mitsua/art-museums-pd-440k"
DATASET_REVISION = "fba945da78b36262eb9272067197cc28d06cffbf"
DATASET_LICENSE = "CC BY 4.0"
DATASET_LICENSE_URI = "https://creativecommons.org/licenses/by/4.0/"
SCHEMA = "cinterforge.cinter-adapter-corpus.v2"
LEGACY_COMPLETE_SCHEMA = "cinterforge.cinter-adapter-corpus.v1"
CHECKPOINT_SCHEMA = "cinterforge.cinter-adapter-corpus-checkpoint.v1"

APPROVED_SOURCE_HOSTS = {
    "artic.edu": "art-institute-chicago",
    "www.artic.edu": "art-institute-chicago",
    "metmuseum.org": "metropolitan-museum-art",
    "www.metmuseum.org": "metropolitan-museum-art",
    "collectionapi.metmuseum.org": "metropolitan-museum-art",
    "clevelandart.org": "cleveland-museum-art",
    "www.clevelandart.org": "cleveland-museum-art",
    "openaccess-api.clevelandart.org": "cleveland-museum-art",
    "si.edu": "smithsonian",
    "www.si.edu": "smithsonian",
    "ids.si.edu": "smithsonian",
    "collections.si.edu": "smithsonian",
}
APPROVED_ASSET_LICENSES = {"cc0", "public domain", "public-domain", "pd"}


def fail(message: str) -> None:
    raise RuntimeError(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_bucket(sample_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 10000


def source_from_record(meta: dict[str, Any]) -> tuple[str, str]:
    candidates = [str(meta.get("URL") or ""), str(meta.get("ImageURL") or "")]
    for value in candidates:
        if not value:
            continue
        host = (urlparse(value).hostname or "").lower()
        if host in APPROVED_SOURCE_HOSTS:
            return APPROVED_SOURCE_HOSTS[host], value
    return "", ""


def normalized_license(meta: dict[str, Any]) -> str:
    return " ".join(str(meta.get("License") or "").strip().lower().split())


def image_bytes_and_size(value: bytes) -> tuple[bytes, int, int, str]:
    try:
        from PIL import Image
    except Exception as exc:
        fail(f"Pillow is required to build the Cinter adapter corpus: {exc}")
    try:
        image = Image.open(io.BytesIO(value)).convert("RGB")
        width, height = image.size
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=95, optimize=True)
        return out.getvalue(), width, height, "jpg"
    except Exception as exc:
        fail(f"Invalid dataset image: {exc}")


def count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    result: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except Exception as exc:
                fail(f"Invalid JSONL checkpoint {path}:{line_number}: {exc}")
            if not isinstance(value, dict):
                fail(f"Invalid JSONL checkpoint object {path}:{line_number}")
            result.append(value)
    return result


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def corpus_is_current(args: argparse.Namespace) -> tuple[bool, str]:
    root = Path(args.output).resolve()
    report_path = root / "reports" / "acquisition.json"
    train_path = root / "manifests" / "train.jsonl"
    validation_path = root / "manifests" / "validation.jsonl"
    provenance_path = root / "manifests" / "provenance.jsonl"
    images_dir = root / "images"

    required = (report_path, train_path, validation_path, provenance_path, images_dir)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return False, "missing required corpus outputs: " + ", ".join(missing)

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid acquisition report: {exc}"

    report_schema = report.get("schema")
    if report_schema not in {SCHEMA, LEGACY_COMPLETE_SCHEMA}:
        return False, f"unsupported acquisition report schema: {report_schema!r}"
    expected = {
        "status": "complete",
        "policy": "fail_closed_allowlist",
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "requested": args.count,
        "accepted": args.count,
        "seed": args.seed,
        "validation_per_10000": args.validation_per_10000,
        "minimum_dimension": args.min_dimension,
    }
    if report_schema == SCHEMA:
        expected["acquisition_mode"] = "local_shard_cache_resumable"
    for key, value in expected.items():
        if report.get(key) != value:
            return False, f"acquisition report mismatch for {key}: found={report.get(key)!r} expected={value!r}"

    train_expected = int(report.get("train", -1))
    validation_expected = int(report.get("validation", -1))
    if train_expected <= 0 or validation_expected <= 0:
        return False, "acquisition report contains invalid train/validation counts"
    if train_expected + validation_expected != args.count:
        return False, "acquisition report train/validation counts do not equal requested corpus size"

    try:
        train_actual = count_lines(train_path)
        validation_actual = count_lines(validation_path)
        provenance_actual = count_lines(provenance_path)
    except Exception as exc:
        return False, f"could not validate corpus manifests: {exc}"

    if train_actual != train_expected:
        return False, f"train manifest count mismatch: found={train_actual} expected={train_expected}"
    if validation_actual != validation_expected:
        return False, f"validation manifest count mismatch: found={validation_actual} expected={validation_expected}"
    if provenance_actual != args.count:
        return False, f"provenance manifest count mismatch: found={provenance_actual} expected={args.count}"

    image_count = sum(1 for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() == ".jpg")
    if image_count < args.count:
        return False, f"corpus image count is incomplete: found={image_count} expected_at_least={args.count}"
    if report_schema == LEGACY_COMPLETE_SCHEMA:
        return True, "complete legacy streaming corpus is provenance-valid and accepted without rebuild"
    return True, "complete corpus and provenance manifests match the requested pinned build"


def approved_tar_shards(api: Any) -> list[str]:
    files = api.list_repo_files(repo_id=DATASET_ID, repo_type="dataset", revision=DATASET_REVISION)
    shards = sorted(name for name in files if name.startswith("ArtMuseumsPD_") and name.endswith(".tar"))
    if not shards:
        fail(f"Pinned approved dataset contains no ArtMuseumsPD_*.tar shards: {DATASET_ID}@{DATASET_REVISION}")
    return shards


def iter_tar_samples(tar_path: Path) -> Iterable[tuple[str, dict[str, Any], bytes]]:
    """Yield (sample key, metadata, image bytes) from a local WebDataset TAR."""
    pending: dict[str, dict[str, Any]] = {}
    with tarfile.open(tar_path, mode="r:*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            member_name = Path(member.name).name
            suffix = Path(member_name).suffix.lower()
            if suffix not in {".json", ".jpg", ".jpeg", ".png", ".webp"}:
                continue
            key = member_name[: -len(suffix)]
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            data = extracted.read()
            item = pending.setdefault(key, {})
            if suffix == ".json":
                try:
                    meta = json.loads(data.decode("utf-8"))
                except Exception as exc:
                    fail(f"Invalid metadata JSON in {tar_path.name}:{member.name}: {exc}")
                if not isinstance(meta, dict):
                    fail(f"Metadata is not an object in {tar_path.name}:{member.name}")
                item["meta"] = meta
            else:
                if "image" in item:
                    fail(f"Multiple image members for sample {key!r} in shard {tar_path.name}")
                item["image"] = data
            if "meta" in item and "image" in item:
                yield key, item["meta"], item["image"]
                del pending[key]


def load_resume_state(root: Path, args: argparse.Namespace) -> tuple[list[dict[str, Any]], set[str], set[tuple[str, str, str]], list[str]]:
    manifests_dir = root / "manifests"
    reports_dir = root / "reports"
    accepted_path = manifests_dir / "accepted.partial.jsonl"
    rejected_path = reports_dir / "rejected.partial.jsonl"
    checkpoint_path = reports_dir / "checkpoint.json"

    accepted = read_jsonl(accepted_path)
    accepted_ids: set[str] = set()
    for item in accepted:
        sample_id = str(item.get("id") or "")
        if not sample_id or sample_id in accepted_ids:
            fail(f"Duplicate/invalid accepted checkpoint ID: {sample_id!r}")
        accepted_ids.add(sample_id)

    rejected_keys: set[tuple[str, str, str]] = set()
    for item in read_jsonl(rejected_path):
        rejected_keys.add((str(item.get("shard") or ""), str(item.get("id") or ""), str(item.get("reason") or "")))

    completed_shards: list[str] = []
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        expected = {
            "schema": CHECKPOINT_SCHEMA,
            "dataset": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "requested": args.count,
            "seed": args.seed,
            "validation_per_10000": args.validation_per_10000,
            "minimum_dimension": args.min_dimension,
        }
        for key, value in expected.items():
            if checkpoint.get(key) != value:
                fail(f"Resume checkpoint mismatch for {key}: found={checkpoint.get(key)!r} expected={value!r}; use --force for an intentional rebuild")
        completed_shards = [str(value) for value in checkpoint.get("completed_shards", [])]
    return accepted, accepted_ids, rejected_keys, completed_shards


def write_checkpoint(root: Path, args: argparse.Namespace, accepted_count: int, rejected_count: int, completed_shards: list[str], active_shard: str) -> None:
    atomic_write_json(root / "reports" / "checkpoint.json", {
        "schema": CHECKPOINT_SCHEMA,
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "requested": args.count,
        "seed": args.seed,
        "validation_per_10000": args.validation_per_10000,
        "minimum_dimension": args.min_dimension,
        "accepted": accepted_count,
        "rejected": rejected_count,
        "completed_shards": completed_shards,
        "active_shard": active_shard,
        "status": "building",
    })


def reset_partial_build(root: Path) -> None:
    for path in (
        root / "manifests" / "accepted.partial.jsonl",
        root / "reports" / "rejected.partial.jsonl",
        root / "reports" / "checkpoint.json",
        root / "reports" / "acquisition.json",
        root / "manifests" / "train.jsonl",
        root / "manifests" / "validation.jsonl",
        root / "manifests" / "provenance.jsonl",
        root / "reports" / "rejected.jsonl",
    ):
        if path.exists():
            path.unlink()


def build(args: argparse.Namespace) -> None:
    current, detail = corpus_is_current(args)
    if current and not args.force:
        print("Cinter adapter corpus: CURRENT")
        print(f"  approved dataset: {DATASET_ID}@{DATASET_REVISION}")
        print(f"  corpus: {Path(args.output).resolve()}")
        print(f"  accepted: {args.count}")
        print(f"  validation: {detail}")
        return
    if args.check_only:
        if current:
            print("Cinter adapter corpus check: PASS")
            print(f"  {detail}")
            return
        fail(f"Cinter adapter corpus is not current: {detail}")

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except Exception as exc:
        fail(f"huggingface_hub is required for resumable approved-shard acquisition: {exc}")

    root = Path(args.output).resolve()
    images_dir = root / "images"
    manifests_dir = root / "manifests"
    reports_dir = root / "reports"
    cache_dir = root / "cache" / "huggingface"
    for path in (images_dir, manifests_dir, reports_dir, cache_dir):
        path.mkdir(parents=True, exist_ok=True)

    if args.force:
        print("Cinter adapter corpus: FORCE REBUILD (persistent shard cache retained)")
        reset_partial_build(root)
    else:
        print("Cinter adapter corpus: BUILD/RESUME REQUIRED")
        print(f"  reason: {detail}")

    api = HfApi()
    print("Cinter adapter corpus: resolving pinned approved TAR shards...", flush=True)
    shards = approved_tar_shards(api)
    print(f"  dataset: {DATASET_ID}@{DATASET_REVISION}", flush=True)
    print(f"  approved shards available: {len(shards)}", flush=True)
    print(f"  persistent cache: {cache_dir}", flush=True)
    print(f"  target accepted samples: {args.count}", flush=True)

    accepted, accepted_ids, rejected_keys, completed_shards = load_resume_state(root, args)
    completed_set = set(completed_shards)
    source_counts: Counter[str] = Counter(str(item.get("source") or "") for item in accepted)
    source_counts.pop("", None)
    if len(accepted) > args.count:
        fail(f"Resume checkpoint has more accepted records than requested: {len(accepted)} > {args.count}")

    if accepted:
        print(
            f"Cinter adapter corpus: RESUME accepted={len(accepted)}/{args.count} "
            f"completed_shards={len(completed_shards)} rejected_checkpointed={len(rejected_keys)}",
            flush=True,
        )

    accepted_path = manifests_dir / "accepted.partial.jsonl"
    rejected_partial_path = reports_dir / "rejected.partial.jsonl"
    build_started = time.monotonic()
    starting_accepted = len(accepted)
    last_progress_time = build_started
    last_progress_accepted = len(accepted)
    scanned_this_run = 0

    def reject(shard: str, sample_id: str, reason: str, **extra: Any) -> None:
        key = (shard, sample_id, reason)
        if key in rejected_keys:
            return
        rejected_keys.add(key)
        record = {"shard": shard, "id": sample_id, "reason": reason, **extra}
        with rejected_partial_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()

    for shard_index, shard_name in enumerate(shards, 1):
        if len(accepted) >= args.count:
            break
        if shard_name in completed_set:
            continue

        print(
            f"Cinter adapter corpus: acquiring shard {shard_index}/{len(shards)} {shard_name} "
            f"(cache hit resumes immediately; interrupted transfer is reusable)...",
            flush=True,
        )
        download_started = time.monotonic()
        local_name = hf_hub_download(
            repo_id=DATASET_ID,
            filename=shard_name,
            repo_type="dataset",
            revision=DATASET_REVISION,
            cache_dir=str(cache_dir),
        )
        tar_path = Path(local_name).resolve()
        print(
            f"Cinter adapter corpus: shard local in {time.monotonic() - download_started:.1f}s "
            f"size={tar_path.stat().st_size / (1024 ** 3):.2f}GiB path={tar_path}",
            flush=True,
        )
        write_checkpoint(root, args, len(accepted), len(rejected_keys), completed_shards, shard_name)

        reached_target = False
        for sample_key, meta, raw_image in iter_tar_samples(tar_path):
            scanned_this_run += 1
            if len(accepted) >= args.count:
                reached_target = True
                break
            sample_id = str(meta.get("ImageID") or sample_key or "").strip()
            if sample_id in accepted_ids:
                continue
            if not sample_id:
                reject(shard_name, sample_key, "missing_id")
                continue
            license_value = normalized_license(meta)
            if license_value not in APPROVED_ASSET_LICENSES:
                reject(shard_name, sample_id, "asset_license_not_allowlisted", license=meta.get("License"))
                continue
            source, source_uri = source_from_record(meta)
            if not source:
                reject(shard_name, sample_id, "source_not_allowlisted", url=meta.get("URL"), image_url=meta.get("ImageURL"))
                continue
            caption = str(meta.get("captionEn") or "").strip()
            if not caption:
                reject(shard_name, sample_id, "missing_english_caption")
                continue
            try:
                data, width, height, ext = image_bytes_and_size(raw_image)
            except Exception as exc:
                reject(shard_name, sample_id, "invalid_image", detail=str(exc))
                continue
            if width < args.min_dimension or height < args.min_dimension:
                reject(shard_name, sample_id, "image_too_small", width=width, height=height)
                continue

            digest = sha256_bytes(data)
            relative_image = Path("..") / "images" / f"{sample_id}.{ext}"
            target = images_dir / f"{sample_id}.{ext}"
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                    fail(f"Existing corpus image hash mismatch: {target}")
            else:
                target.write_bytes(data)

            item = {
                "schema": SCHEMA,
                "id": sample_id,
                "image": relative_image.as_posix(),
                "caption": caption,
                "source": source,
                "source_uri": source_uri,
                "source_image_uri": str(meta.get("ImageURL") or ""),
                "source_id": sample_id,
                "asset_license": str(meta.get("License") or ""),
                "asset_license_normalized": license_value,
                "dataset": DATASET_ID,
                "dataset_revision": DATASET_REVISION,
                "dataset_shard": shard_name,
                "dataset_license": DATASET_LICENSE,
                "dataset_license_uri": DATASET_LICENSE_URI,
                "dataset_attribution": "ELAN MITSUA Project / Abstract Engine",
                "sha256": digest,
                "width": width,
                "height": height,
                "title": str(meta.get("Title") or ""),
                "author": str(meta.get("Author") or ""),
            }
            with accepted_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
            accepted.append(item)
            accepted_ids.add(sample_id)
            source_counts[source] += 1

            accepted_count = len(accepted)
            if accepted_count == 1 or accepted_count % args.progress_every == 0 or accepted_count == args.count:
                now = time.monotonic()
                elapsed = max(now - build_started, 1e-9)
                interval_elapsed = max(now - last_progress_time, 1e-9)
                interval_count = accepted_count - last_progress_accepted
                new_this_run = accepted_count - starting_accepted
                overall_rate = new_this_run / elapsed if new_this_run else 0.0
                interval_rate = interval_count / interval_elapsed
                remaining = max(args.count - accepted_count, 0)
                eta_seconds = remaining / overall_rate if overall_rate > 0 else 0.0
                print(
                    "Cinter adapter corpus progress: "
                    f"accepted={accepted_count}/{args.count} rejected={len(rejected_keys)} "
                    f"scanned_this_run={scanned_this_run} rate={overall_rate:.2f}/s "
                    f"interval={interval_rate:.2f}/s elapsed={elapsed / 60.0:.1f}m "
                    f"eta={eta_seconds / 60.0:.1f}m shard={shard_name}",
                    flush=True,
                )
                write_checkpoint(root, args, accepted_count, len(rejected_keys), completed_shards, shard_name)
                last_progress_time = now
                last_progress_accepted = accepted_count

        if reached_target or len(accepted) >= args.count:
            break
        completed_shards.append(shard_name)
        completed_set.add(shard_name)
        write_checkpoint(root, args, len(accepted), len(rejected_keys), completed_shards, "")
        print(f"Cinter adapter corpus: completed local shard {shard_name}; accepted={len(accepted)}/{args.count}", flush=True)

    if len(accepted) != args.count:
        fail(f"Approved corpus exhausted before requested count: accepted={len(accepted)} requested={args.count}")

    train_path = manifests_dir / "train.jsonl"
    validation_path = manifests_dir / "validation.jsonl"
    provenance_path = manifests_dir / "provenance.jsonl"
    rejected_path = reports_dir / "rejected.jsonl"
    train_count = validation_count = 0
    with train_path.open("w", encoding="utf-8") as train_f, validation_path.open("w", encoding="utf-8") as val_f, provenance_path.open("w", encoding="utf-8") as prov_f:
        for item in accepted:
            line = json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
            prov_f.write(line)
            if stable_bucket(item["id"], args.seed) < args.validation_per_10000:
                val_f.write(line)
                validation_count += 1
            else:
                train_f.write(line)
                train_count += 1

    rejected_records = read_jsonl(rejected_partial_path)
    with rejected_path.open("w", encoding="utf-8") as handle:
        for item in rejected_records:
            handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")

    if train_count == 0 or validation_count == 0:
        fail(f"Deterministic split produced an empty partition: train={train_count} validation={validation_count}")

    report = {
        "schema": SCHEMA,
        "status": "complete",
        "policy": "fail_closed_allowlist",
        "acquisition_mode": "local_shard_cache_resumable",
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "dataset_license": DATASET_LICENSE,
        "approved_asset_licenses": sorted(APPROVED_ASSET_LICENSES),
        "approved_source_hosts": sorted(APPROVED_SOURCE_HOSTS),
        "requested": args.count,
        "accepted": len(accepted),
        "rejected_before_completion": len(rejected_records),
        "train": train_count,
        "validation": validation_count,
        "seed": args.seed,
        "validation_per_10000": args.validation_per_10000,
        "minimum_dimension": args.min_dimension,
        "source_counts": dict(sorted(source_counts.items())),
        "persistent_huggingface_cache": str(cache_dir),
        "completed_shards": completed_shards,
        "manifests": {
            "train": str(train_path),
            "validation": str(validation_path),
            "provenance": str(provenance_path),
            "rejected": str(rejected_path),
            "resume_accepted": str(accepted_path),
            "checkpoint": str(reports_dir / "checkpoint.json"),
        },
    }
    report_path = reports_dir / "acquisition.json"
    atomic_write_json(report_path, report)
    write_checkpoint(root, args, len(accepted), len(rejected_records), completed_shards, "")
    checkpoint = json.loads((reports_dir / "checkpoint.json").read_text(encoding="utf-8"))
    checkpoint["status"] = "complete"
    atomic_write_json(reports_dir / "checkpoint.json", checkpoint)

    print("Cinter adapter corpus build: PASS")
    print(f"  approved dataset: {DATASET_ID}@{DATASET_REVISION}")
    print(f"  acquisition: local cached TAR shards + resumable checkpoints")
    print(f"  accepted: {len(accepted)} train={train_count} validation={validation_count}")
    print(f"  rejected before completion: {len(rejected_records)}")
    print(f"  sources: {dict(sorted(source_counts.items()))}")
    print(f"  persistent cache: {cache_dir}")
    print(f"  train manifest: {train_path}")
    print(f"  provenance: {provenance_path}")
    print(f"  report: {report_path}")



def ensure_ella_pd12m(args: argparse.Namespace) -> None:
    """Ensure the large ELLA PD12M corpus as part of the existing Step 4."""
    try:
        import build_cinter_ella_pd12m_corpus as pd12m
    except Exception as exc:
        fail(f"Could not load integrated PD12M corpus builder: {exc}")

    pd_args = argparse.Namespace(
        output=args.ella_output,
        count=args.ella_count,
        stage_count=[1_000_000, 4_000_000, 12_000_000],
        revision=pd12m.DATASET_REVISION,
        seed=args.ella_seed,
        validation_per_10000=args.ella_validation_per_10000,
        min_dimension=args.ella_min_dimension,
        max_dimension=args.ella_max_dimension,
        max_aspect_ratio=args.ella_max_aspect_ratio,
        jpeg_quality=args.ella_jpeg_quality,
        max_tags=args.ella_max_tags,
        workers=args.ella_workers,
        download_workers=args.ella_download_workers,
        decode_workers=args.ella_decode_workers,
        prefetch_per_worker=2,
        oversample_factor=2,
        connect_timeout=10.0,
        read_timeout=45.0,
        retries=4,
        retry_backoff=0.5,
        progress_every=args.ella_progress_every,
        heartbeat_seconds=args.ella_heartbeat_seconds,
        commit_every=100,
        exclude_source=[],
        check_only=args.check_only,
    )
    print("", flush=True)
    print("Cinter Step 4 ELLA corpus: ensuring pinned PD12M training data", flush=True)
    pd12m.build(pd_args)

def main() -> int:
    parser = argparse.ArgumentParser(description="Build the approved Cinter adapter image/caption corpus")
    parser.add_argument("--output", default=str(cinterforgeBuildsRootPath() / "CinterTraining" / "Adapter"))
    parser.add_argument("--count", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--validation-per-10000", type=int, default=500, help="Deterministic validation share; 500 = 5%%")
    parser.add_argument("--min-dimension", type=int, default=256)
    parser.add_argument("--progress-every", type=int, default=250, help="Checkpoint and print progress after this many accepted samples")
    parser.add_argument("--force", action="store_true", help="Rebuild corpus/manifests while retaining the persistent approved-shard cache")
    parser.add_argument("--check-only", action="store_true", help="Validate that both the 25K debug corpus and large ELLA corpus are complete; never download")
    parser.add_argument("--ella-output", default=str(cinterforgeBuildsRootPath() / "CinterTraining" / "ELLA-PD12M"))
    parser.add_argument("--ella-count", type=int, default=12_000_000, help="Accepted PD12M images to ensure for ELLA training")
    parser.add_argument("--ella-seed", type=int, default=20260817)
    parser.add_argument("--ella-validation-per-10000", type=int, default=500)
    parser.add_argument("--ella-min-dimension", type=int, default=256)
    parser.add_argument("--ella-max-dimension", type=int, default=768)
    parser.add_argument("--ella-max-aspect-ratio", type=float, default=4.0)
    parser.add_argument("--ella-jpeg-quality", type=int, default=90)
    parser.add_argument("--ella-max-tags", type=int, default=24)
    parser.add_argument("--ella-download-workers", type=int, default=192, help="Concurrent PD12M S3 downloads")
    parser.add_argument("--ella-decode-workers", type=int, default=min(32, max(8, os.cpu_count() or 8)), help="Concurrent PD12M image normalize/re-encode workers")
    parser.add_argument("--ella-workers", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--ella-progress-every", type=int, default=1000)
    parser.add_argument("--ella-heartbeat-seconds", type=float, default=30.0, help="Print PD12M acquisition heartbeat even before the next progress interval")
    args = parser.parse_args()
    if args.count < 100:
        fail("Corpus count must be at least 100")
    if not 1 <= args.validation_per_10000 <= 5000:
        fail("--validation-per-10000 must be between 1 and 5000")
    if args.progress_every < 1:
        fail("--progress-every must be at least 1")
    build(args)
    ensure_ella_pd12m(args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCinter adapter corpus: INTERRUPTED — downloaded shards and checkpointed accepted records are preserved for resume.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
