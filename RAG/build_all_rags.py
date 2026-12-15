#!/usr/bin/env python3
"""Build and stage every CinterForge 1.0 RAG topic.

Each topic owns its scraper/normalizer. This orchestrator is the only build-time
entry point: it runs the topic builder, validates its manifest, and copies the
normalized runtime artifacts into the shared Builds/RAG/<assistant_id> staging
root. Assistant project folders contain source/configuration only; generated RAG
binaries never return to the source tree.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import traceback
import hashlib
import os
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_ROOT = REPO_ROOT / "CinterForgeServer" / "cf" / "build_cinterforge"
if not (BUILD_ROOT / "common" / "unicode_paths.py").is_file():
    raise RuntimeError(f"CinterForge shared Python module is missing: {BUILD_ROOT / 'common' / 'unicode_paths.py'}")
if str(BUILD_ROOT) not in sys.path:
    sys.path.insert(0, str(BUILD_ROOT))
from common.unicode_paths import assistant_project_entries, resolve_existing_path

# Direct script invocation does not automatically include CinterForgeServer on sys.path.
SERVER_ROOT = REPO_ROOT / "CinterForgeServer"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))
from build_paths import builds_root, workspace_root



def _generated_product_cache_module():
    """Load the sibling orchestration cache module without relying on package search paths."""
    module_path = REPO_ROOT / "CinterForgePlugins" / "pipeline" / "setup" / "provenance" / "generated_product_cache.py"
    spec = importlib.util.spec_from_file_location("cinterforge_generated_product_cache", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load generated product cache module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

CATALOG_WORKBOOK = "CinterForge RAGs - RAG Topics.csv"
RUNTIME_FILENAMES = ("records.jsonl", "manifest.json", "sources.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def _fingerprint_paths(paths: list[Path], *, extra: dict[str, str] | None = None) -> str:
    digest = hashlib.sha256()
    for path in sorted({p.resolve() for p in paths}, key=lambda p: str(p)):
        digest.update(str(path).encode("utf-8"))
        if not path.exists():
            digest.update(b"<missing>")
            continue
        if path.is_file():
            digest.update(str(path.stat().st_size).encode("ascii"))
            digest.update(_sha256(path).encode("ascii"))
    for key, value in sorted((extra or {}).items()):
        digest.update(key.encode("utf-8"))
        digest.update(str(value).encode("utf-8"))
    return digest.hexdigest()



def _repo_is_dirty(path: Path) -> bool:
    try:
        completed = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=normal"], text=True, capture_output=True)
        return completed.returncode == 0 and bool(completed.stdout.strip())
    except Exception:
        return False


def _topic_source_paths(root: Path, topic: str, mapping: dict[str, str]) -> list[Path]:
    folder = Path(mapping["folder"])
    if folder.parts and folder.parts[0].lower() == "rag":
        folder = Path(*folder.parts[1:])
    topic_dir = root / folder
    paths = [root / CATALOG_WORKBOOK, topic_dir / mapping["scraper_builder"], Path(__file__).resolve()]
    for optional_key in ("topic_workbook", "workbook_adapter"):
        value = str(mapping.get(optional_key) or "").strip()
        if value:
            paths.append(topic_dir / value)
    fingerprint_inputs = str(mapping.get("fingerprint_inputs") or "").strip()
    if fingerprint_inputs:
        repo_root = _repo_root_from(root)
        for raw in fingerprint_inputs.split("|"):
            relative = raw.strip()
            if not relative:
                continue
            candidate = repo_root / relative
            if candidate.is_dir():
                paths.extend(sorted(path for path in candidate.rglob("*") if path.is_file()))
            else:
                paths.append(candidate)
    repo_root = _repo_root_from(root)
    normalized_provider_dir = builds_root(repo_root) / "Intermediates" / "Normalized" / topic
    if normalized_provider_dir.is_dir():
        paths.extend(sorted(normalized_provider_dir.glob("*.jsonl")))
    from build_paths import registry_output_root
    registry_output = registry_output_root(repo_root)
    registry_sources = {
        "magic": registry_output / "WIZCST" / "ScryfallCompact.jsonl",
        "yugioh": registry_output / "KONAMI" / "YuGiOhCompact.jsonl",
        "pokemon": registry_output / "POKEMN" / "PokemonCompact.jsonl",
    }
    if topic in {"minecraft", "craftmaster"}:
        assistant_dir = _assistant_project_by_id(repo_root, "craftmaster")
        for source_root in (assistant_dir / "Knowledge", assistant_dir / "Editable"):
            if source_root.is_dir():
                paths.extend(sorted(path for path in source_root.rglob("*") if path.is_file() and path.name != ".DS_Store" and not path.name.startswith("._")))
    if topic in registry_sources:
        paths.append(registry_sources[topic])
        # Trading-card builders share the Registry-to-RAG normalization code.
        # Changes there must invalidate each owning topic fingerprint.
        paths.append(root / "registry_rag.py")
    elif topic == "agatha":
        from agatha.build_agatha_rag import fingerprint_inputs as agatha_inputs
        paths.extend(agatha_inputs(repo_root))
    elif topic == "cinter":
        from repo_rag import cinter_document_roots, source_fingerprint_files
        paths.extend(source_fingerprint_files(
            scan_root=repo_root,
            roots=cinter_document_roots(repo_root),
            explicit_excludes=[],
        ))
    return paths


def _load_state(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _runtime_outputs_complete(output_dir: Path) -> bool:
    return all((output_dir / name).is_file() for name in RUNTIME_FILENAMES)

def _load_topic_catalog(root: Path) -> dict[str, dict[str, str]]:
    """Read the authoritative CSV topic catalog (not the retired XLSX workbook)."""
    path = root / CATALOG_WORKBOOK
    if not path.is_file():
        raise RuntimeError(f"RAG topic catalog CSV not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "topic_id" not in reader.fieldnames:
            raise RuntimeError(f"RAG topic catalog CSV missing topic_id header: {path}")
        rows = list(reader)

    catalog: dict[str, dict[str, str]] = {}
    for values in rows:
        row = {key: str(value or "").strip() for key, value in values.items() if key is not None}
        topic_id = row.get("topic_id", "")
        if not topic_id:
            continue
        if topic_id in catalog:
            raise RuntimeError(f"duplicate topic_id in RAG catalog: {topic_id}")
        required_fields = ["corpus_id", "folder", "scraper_builder", "template_id", "assistant_id"]
        if row.get("delivery", "assistant-pack") != "conversation-card":
            required_fields.append("owning_pack_card_id")
        for required in required_fields:
            if not row.get(required):
                raise RuntimeError(f"RAG catalog row {topic_id!r} missing {required}")
        catalog[topic_id] = row
    catalog.setdefault("cinter", {
        "topic_id": "cinter",
        "corpus_id": "rag.cinter",
        "folder": "cinter",
        "topic_workbook": "",
        "workbook_adapter": "",
        "scraper_builder": "build_cinter_rag.py",
        "owning_pack_card_id": "",
        "template_id": "CONV-CINTER",
        "delivery": "conversation-card",
        "assistant_id": "cinter",
    })
    return catalog


def _build_minecraft_workbook_only(*, root: Path, output_dir: Path, mapping: dict[str, str]) -> dict[str, object]:
    """Normalize the editable Minecraft workbook without network/datagen.

    This is the Update Artwork path: local source edits become deterministic
    runtime JSON immediately. The full Mojang scraper remains an explicit
    operation and can refresh the workbook separately.
    """
    try:
        from openpyxl import load_workbook
    except Exception as exc:
        raise RuntimeError(f"openpyxl is required for local Minecraft RAG build: {exc}") from exc
    folder = Path(mapping["folder"])
    if folder.parts and folder.parts[0].lower() == "rag":
        folder = Path(*folder.parts[1:])
    workbook_path = root / folder / mapping["topic_workbook"]
    if not workbook_path.is_file():
        raise RuntimeError(f"Minecraft topic workbook not found: {workbook_path}")
    wb = load_workbook(workbook_path, read_only=True, data_only=True)
    records: list[dict[str, object]] = []
    seen: set[str] = set()
    editable_sheets = {"curated_playbooks", "curated_tables", "strategy_chunks", "correction_rules"}
    for ws in wb.worksheets:
        if ws.title not in editable_sheets:
            continue
        rows = list(ws.iter_rows(values_only=True))
        header_index = next((i for i, row in enumerate(rows) if row and str(row[0] or "").strip().lower() == "enabled"), None)
        if header_index is None:
            continue
        headers = [str(v or "").strip() for v in rows[header_index]]
        for values in rows[header_index + 1:]:
            row = {headers[i]: values[i] for i in range(min(len(headers), len(values))) if headers[i]}
            enabled = row.get("enabled")
            if enabled in (False, 0, "0", "false", "False", "no", "No", None, ""):
                continue
            record_id = str(row.get("id") or "").strip()
            text = str(row.get("text") or row.get("answer_markdown") or "").strip()
            if not record_id or not text:
                continue
            if record_id in seen:
                continue
            seen.add(record_id)
            record = {k: v for k, v in row.items() if v not in (None, "")}
            record["id"] = record_id
            record["corpus_id"] = mapping["corpus_id"]
            records.append(record)
    if not records:
        raise RuntimeError(f"Minecraft workbook produced no enabled records: {workbook_path}")
    records.sort(key=lambda r: str(r["id"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    records_path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    generated_at = datetime.now(timezone.utc).isoformat()
    sources = {"schema": "cinterforge.rag.sources.v1", "topic_id": "craftmaster", "corpus_id": mapping["corpus_id"], "workbook": str(workbook_path), "mode": "local-workbook-only"}
    manifest = {"schema": "cinterforge.rag.manifest.v1", "topic_id": "craftmaster", "corpus_id": mapping["corpus_id"], "pack_card_id": mapping["owning_pack_card_id"], "template_id": mapping["template_id"], "record_count": len(records), "records_file": "records.jsonl", "records_sha256": _sha256(records_path), "sources_file": "sources.json", "generated_at": generated_at}
    (output_dir / "sources.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"topic_id": "craftmaster", "ok": True, "local_workbook_only": True, "record_count": len(records), "output": str(output_dir)}

def _repo_root_from(root: Path) -> Path:
    # .../CinterForgePlugins/RAG -> CinterForge
    return root.parents[1]


def _copy_runtime_rag(*, output_dir: Path, target: Path) -> list[str]:
    target.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    keep: set[str] = set()
    for name in RUNTIME_FILENAMES:
        source = output_dir / name
        if not source.is_file():
            raise RuntimeError(f"RAG manifest output is incomplete; missing {source}")
        destination = target / name
        keep.add(name)
        if not destination.is_file() or source.read_bytes() != destination.read_bytes():
            shutil.copy2(source, destination)
        copied.append(str(destination))
    # The topic's normalized three-file contract is only part of an Assistant
    # corpus. Minecraft also writes capability JSONL, curated playbooks, workbook
    # exports, and runtime indexes into this same Builds/RAG directory. Never
    # prune those richer generated assets while staging the normalized contract.
    return copied


def _assistant_project_by_id(repo_root: Path, assistant_id: str) -> Path:
    """Only used for optional CraftMaster authored Knowledge; not RAG identity."""
    if assistant_id != "craftmaster":
        raise RuntimeError(f"RAGs must not resolve Assistant folders: {assistant_id}")
    project = repo_root / "CinterForgePlugins" / "Assistants" / "CraftMaster"
    if not project.is_dir():
        raise RuntimeError(f"CraftMaster authored Knowledge directory missing: {project}")
    return project


def _stage_runtime_rag(*, repo_root: Path, output_dir: Path, mapping: dict[str, str]) -> dict[str, object]:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"RAG builder did not produce {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    template_id = str(manifest.get("template_id") or "").strip()
    topic_id = str(manifest.get("topic_id") or "").strip()
    if not template_id:
        raise RuntimeError(f"RAG manifest has no template_id: {manifest_path}")
    if not topic_id:
        raise RuntimeError(f"RAG manifest has no topic_id: {manifest_path}")

    assistant_id = str(mapping.get("assistant_id") or "").strip()
    if not assistant_id:
        raise RuntimeError(f"RAG catalog row {topic_id!r} has no assistant_id")

    # Identity is the CONV card filename, not its Assistant or Pack folder.
    from conv_contract import conv_cards
    expected = conv_cards(repo_root).get(assistant_id.casefold())
    if expected is None:
        raise RuntimeError(f"No CONV-{assistant_id.upper()} card for generated RAG {topic_id}")
    if template_id.casefold() != expected.stem.casefold():
        raise RuntimeError(f"RAG template mismatch: {topic_id} declares {template_id}, expected {expected.stem}")
    assistant_dir = None
    assistant_target = builds_root(repo_root) / "Templates" / "RAG" / assistant_id
    assistant_files = _copy_runtime_rag(output_dir=output_dir, target=assistant_target)
    print(
        f"[build_all_rags] staged topic={topic_id} template={template_id} "
        f"assistant={assistant_id} files={len(assistant_files)} "
        f"assistant_project={'present' if assistant_dir else 'not-yet-present'}",
        flush=True,
    )
    return {
        "topic_id": topic_id,
        "template_id": template_id,
        "delivery": str(mapping.get("delivery") or "assistant-pack"),
        "assistant": assistant_id,
        "assistant_dir": str(assistant_dir) if assistant_dir else None,
        "rag_dir": str(assistant_target),
        "files": assistant_files,
    }




def _merge_acquisition_records(*, repo_root: Path, topic: str, output_dir: Path) -> dict[str, int | bool]:
    """Merge normalized provider records and detect replacements, not only additions."""
    normalized_root = builds_root(repo_root) / "Intermediates" / "Normalized" / topic
    records_path = output_dir / "records.jsonl"
    if not records_path.is_file():
        raise RuntimeError(f"topic records missing before acquisition merge: {records_path}")

    records: dict[str, dict[str, object]] = {}
    for line in records_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict) or not str(value.get("id") or "").strip():
            raise RuntimeError(f"invalid topic record in {records_path}")
        records[str(value["id"])] = value

    added = 0
    replaced = 0
    provider_ids: set[str] = set()
    if normalized_root.is_dir():
        for source in sorted(normalized_root.glob("*.jsonl")):
            for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict) or not str(value.get("id") or "").strip():
                    raise RuntimeError(f"invalid acquisition record {source}:{line_number}")
                record_id = str(value["id"])
                provider_ids.add(record_id)
                if record_id not in records:
                    added += 1
                elif records[record_id] != value:
                    replaced += 1
                records[record_id] = value

    ordered = [records[key] for key in sorted(records)]
    rendered = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in ordered)
    changed = records_path.read_text(encoding="utf-8") != rendered
    if changed:
        records_path.write_text(rendered, encoding="utf-8")

    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["record_count"] = len(ordered)
    manifest["records_sha256"] = _sha256(records_path)
    manifest["acquisition_record_count"] = len(provider_ids)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return {"added": added, "replaced": replaced, "provider_records": len(provider_ids), "changed": changed}


def _merge_assistant_canonical_records(*, repo_root: Path, topic: str, output_dir: Path) -> dict[str, object]:
    """Merge Assistant-owned Knowledge into the owning runtime topic corpus."""
    if topic not in {"minecraft", "craftmaster"}:
        return {"added": 0, "replaced": 0, "source_records": 0}
    assistant_dir = _assistant_project_by_id(repo_root, "craftmaster")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from assistant_rag import build_assistant_rag
    assistant_output = builds_root(repo_root) / "Intermediates" / "RAG" / "AssistantCanonical" / topic
    built = build_assistant_rag(assistant_dir=assistant_dir, output_dir=assistant_output, repo_root=repo_root)
    source_records = assistant_output / "records.jsonl"
    if not source_records.is_file():
        return {"added": 0, "replaced": 0, "source_records": 0, "build": built}
    records_path = output_dir / "records.jsonl"
    existing: dict[str, dict] = {}
    for line in records_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            existing[str(row["id"])] = row
    added = replaced = count = 0
    for line in source_records.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["topic_id"] = topic
        row["corpus_id"] = f"rag.{topic}"
        record_id = str(row["id"])
        count += 1
        if record_id not in existing:
            added += 1
        elif existing[record_id] != row:
            replaced += 1
        existing[record_id] = row
    ordered = [existing[key] for key in sorted(existing)]
    records_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in ordered), encoding="utf-8")
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["record_count"] = len(ordered)
    manifest["records_sha256"] = _sha256(records_path)
    manifest["assistant_canonical_record_count"] = count
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return {"added": added, "replaced": replaced, "source_records": count, "build": built}


def _remove_cross_topic_standins(*, topic: str, output_dir: Path, mapping: dict[str, str]) -> dict[str, object]:
    """Remove only records that are actually owned by Minecraft.

    The non-Minecraft workbook builders currently mark their generated rows with
    ``stand_in=true`` for historical reasons.  That flag does not mean the rows
    are disposable: the rows can still be the complete, topic-specific workbook
    corpus.  Cross-topic validation therefore keys only on concrete Minecraft
    ownership markers.  A rebuild that contains no valid rows is rejected rather
    than replacing the last good corpus with a one-record placeholder.
    """
    if topic in {"minecraft", "craftmaster"}:
        return {"removed": 0, "placeholder_written": False}

    records_path = output_dir / "records.jsonl"
    manifest_path = output_dir / "manifest.json"
    sources_path = output_dir / "sources.json"
    if not records_path.is_file() or not manifest_path.is_file():
        raise RuntimeError(f"RAG topic output incomplete before stand-in validation: {output_dir}")

    kept: list[dict[str, object]] = []
    removed = 0
    for line_number, line in enumerate(records_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise RuntimeError(f"invalid RAG row {records_path}:{line_number}")
        retrieval = row.get("retrieval") if isinstance(row.get("retrieval"), dict) else {}
        ownership_values = [
            str(row.get("function") or ""),
            str(retrieval.get("function") or ""),
            str(retrieval.get("capability") or ""),
            str(row.get("topic_id") or ""),
            str(row.get("corpus_id") or ""),
            str(row.get("stand_in_source") or ""),
        ]
        is_minecraft = any(
            value.lower() == "minecraft"
            or value.lower().startswith("minecraft.")
            or value.lower().startswith("rag.minecraft")
            for value in ownership_values
            if value
        )
        if is_minecraft:
            removed += 1
            continue
        kept.append(row)

    if not kept:
        raise RuntimeError(
            f"{topic} RAG rebuild produced no valid topic-owned records after removing "
            f"{removed} Minecraft record(s); refusing to replace the last valid corpus"
        )

    kept.sort(key=lambda row: str(row.get("id") or ""))
    records_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in kept), encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["record_count"] = len(kept)
    manifest["records_sha256"] = _sha256(records_path)
    manifest["stand_in"] = False
    manifest["stand_in_records_removed"] = removed
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    if sources_path.is_file():
        sources = json.loads(sources_path.read_text(encoding="utf-8"))
        if isinstance(sources, dict):
            sources["stand_in"] = False
            sources["stand_in_records_removed"] = removed
            sources["validation"] = "concrete cross-topic Minecraft records removed"
            sources_path.write_text(json.dumps(sources, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return {"removed": removed, "placeholder_written": False, "record_count": len(kept)}


def _write_aggregate_contract(*, repo_root: Path, output_root: Path, reports: list[dict[str, object]]) -> None:
    """Emit the generic top-level contract expected by the complete build."""
    topics = []
    source_files = []
    for report in reports:
        topic_id = str(report.get("topic_id") or "")
        topic_dir = output_root / topic_id
        manifest_path = topic_dir / "manifest.json"
        sources_path = topic_dir / "sources.json"
        if not manifest_path.is_file() or not sources_path.is_file():
            raise RuntimeError(f"RAG topic contract incomplete: {topic_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        topics.append({
            "topic_id": topic_id,
            "corpus_id": manifest.get("corpus_id"),
            "template_id": manifest.get("template_id"),
            "pack_card_id": manifest.get("pack_card_id"),
            "record_count": manifest.get("record_count", 0),
            "manifest": manifest_path.relative_to(output_root).as_posix(),
            "records": (topic_dir / "records.jsonl").relative_to(output_root).as_posix(),
            "sources": sources_path.relative_to(output_root).as_posix(),
        })
        source_files.append(sources_path.relative_to(output_root).as_posix())
    aggregate_manifest = {
        "schema": "cinterforge.rag.aggregate.manifest.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "record_count": sum(int(topic.get("record_count") or 0) for topic in topics),
        "topics": topics,
    }
    aggregate_sources = {
        "schema": "cinterforge.rag.aggregate.sources.v1",
        "acquisition_manifest": "../Reports/Acquisition/manifest.json",
        "topic_sources": source_files,
    }
    (output_root / "manifest.json").write_text(json.dumps(aggregate_manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    (output_root / "sources.json").write_text(json.dumps(aggregate_sources, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def build_topic(topic: str, *, root: Path, repo_root: Path, output_root: Path, downloads_root: Path, state: dict[str, object], minecraft_version: str, force_refresh: bool, mapping: dict[str, str]) -> dict[str, object]:
    folder = Path(mapping["folder"])
    if folder.parts and folder.parts[0].lower() == "rag":
        folder = Path(*folder.parts[1:])
    topic_dir = root / folder
    builder = topic_dir / mapping["scraper_builder"]
    if not builder.is_file():
        return {"topic_id": topic, "ok": False, "error": f"missing builder: {builder}"}
    out_dir = output_root / topic
    source_paths = _topic_source_paths(root, topic, mapping)
    fingerprint = _fingerprint_paths(source_paths, extra={"minecraft_version": minecraft_version})
    previous_topics = state.get("topics") if isinstance(state.get("topics"), dict) else {}
    previous = previous_topics.get(topic) if isinstance(previous_topics, dict) else {}
    previous_fingerprint = previous.get("fingerprint") if isinstance(previous, dict) else None
    dirty = bool(force_refresh or fingerprint != previous_fingerprint or not _runtime_outputs_complete(out_dir))

    if not dirty:
        try:
            staged = _stage_runtime_rag(repo_root=repo_root, output_dir=out_dir, mapping=mapping)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            return {"topic_id": topic, "ok": True, "skipped": True, "reason": "clean", "fingerprint": fingerprint, "record_count": manifest.get("record_count", 0), "output": str(out_dir), "staged": staged}
        except Exception:
            dirty = True

    cinter_dirty = topic == "cinter" and _repo_is_dirty(repo_root.parent)
    if dirty and not force_refresh and not cinter_dirty:
        generated_cache = _generated_product_cache_module()
        restored = generated_cache.try_restore(repo_root=repo_root, product=f"rag-{topic}", fingerprint=fingerprint, target_dir=out_dir)
        if restored:
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            staged = _stage_runtime_rag(repo_root=repo_root, output_dir=out_dir, mapping=mapping)
            return {"topic_id": topic, "ok": True, "restored_from_cache": True, "fingerprint": fingerprint, "record_count": manifest.get("record_count", 0), "output": str(out_dir), "staged": staged, "cache": restored}

    if topic in {"minecraft", "craftmaster"}:
        topic_downloads = downloads_root / "craftmaster"
        assistant_rag_dir = builds_root(repo_root) / "Templates" / "RAG" / "craftmaster"
        command = [sys.executable, str(builder), "--version", minecraft_version, "--repo-root", str(repo_root), "--cache-root", str(topic_downloads), "--out-root", str(out_dir), "--write-rag", "--rag-dir", str(assistant_rag_dir)]
        # A changed source definition/workbook means the corpus must be made whole
        # again from its configured source. Missing downloads are fetched by the
        # builder automatically; dirty or forced topics refresh them explicitly.
        if force_refresh or fingerprint != previous_fingerprint:
            command.append("--force-download")
    else:
        command = [sys.executable, str(builder), "--repo-root", str(repo_root), "--out-root", str(out_dir)]
    backup_dir = out_dir.parent / f".{topic}.last_good"
    had_valid_previous = _runtime_outputs_complete(out_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    if had_valid_previous:
        shutil.copytree(out_dir, backup_dir)

    completed = subprocess.run(command, cwd=topic_dir, text=True, capture_output=True)
    report: dict[str, object] = {
        "topic_id": topic,
        "ok": completed.returncode == 0,
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout[-4000:],
        "stderr": completed.stderr[-4000:],
        "output": str(out_dir),
        "dirty": dirty,
        "fingerprint": fingerprint,
    }
    if completed.returncode == 0:
        try:
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            manifest_contract = [("corpus_id", "corpus_id"), ("template_id", "template_id")]
            if topic != "cinter":
                manifest_contract.append(("pack_card_id", "owning_pack_card_id"))
            for manifest_key, mapping_key in manifest_contract:
                if str(manifest.get(manifest_key) or "").strip() != str(mapping.get(mapping_key) or "").strip():
                    raise RuntimeError(
                        f"{topic} manifest {manifest_key} does not match RAG catalog: "
                        f"{manifest.get(manifest_key)!r} != {mapping.get(mapping_key)!r}"
                    )
            if topic == "cinter" and "pack_card_id" in manifest:
                raise RuntimeError(
                    "Cinter is conversation-card-only; its RAG manifest must not contain pack_card_id"
                )
            merge_report = _merge_acquisition_records(repo_root=repo_root, topic=topic, output_dir=out_dir)
            report["acquisition_merge"] = merge_report
            assistant_merge = _merge_assistant_canonical_records(repo_root=repo_root, topic=topic, output_dir=out_dir)
            report["assistant_canonical_merge"] = assistant_merge
            standin_report = _remove_cross_topic_standins(topic=topic, output_dir=out_dir, mapping=mapping)
            report["standin_validation"] = standin_report
            report["acquisition_records_added"] = merge_report["added"]
            report["acquisition_records_replaced"] = merge_report["replaced"]
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            report["record_count"] = manifest.get("record_count", 0)
            report["staged"] = _stage_runtime_rag(repo_root=repo_root, output_dir=out_dir, mapping=mapping)
        except Exception as exc:
            report["ok"] = False
            report["error"] = str(exc)

    if report.get("ok"):
        try:
            generated_cache = _generated_product_cache_module()
            publish = os.environ.get("CINTERFORGE_CLOUDFLARE_UPLOADS_ALLOWED") == "1" and not cinter_dirty
            report["cache"] = generated_cache.store_and_maybe_publish(repo_root=repo_root, product=f"rag-{topic}", fingerprint=fingerprint, source_dir=out_dir, publish=publish)
            if cinter_dirty:
                report["cache"]["publish_skipped_reason"] = "dirty Cinter repository"
        except Exception as exc:
            report["cache_warning"] = str(exc)
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
    elif had_valid_previous and backup_dir.is_dir():
        if out_dir.exists():
            shutil.rmtree(out_dir)
        shutil.move(str(backup_dir), str(out_dir))
        report["previous_corpus_restored"] = True
    elif backup_dir.exists():
        shutil.rmtree(backup_dir)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and stage all CinterForge 1.0 RAG topics.")
    root = Path(__file__).resolve().parent
    repo_root = _repo_root_from(root)
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--output-root", type=Path, default=builds_root(repo_root) / "Intermediates" / "RAG")
    parser.add_argument("--minecraft-version", default="26.2")
    parser.add_argument("--force-refresh", action="store_true", help="Force every configured RAG source to be reacquired and rebuilt.")
    parser.add_argument("--topics", nargs="+", help="Build only the selected catalog RAG topics; other topic state is preserved; assistant refresh is omitted for selective builds.")
    parser.add_argument("--skip-registry-topics", action="store_true", help="Preserve existing Magic/Yu-Gi-Oh!/Pokémon corpora when the private Registry producer dataset is unavailable.")
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    output_root = args.output_root.resolve()
    intermediates_root = builds_root(repo_root) / "Intermediates" / "RAG"
    if output_root != intermediates_root.resolve():
        raise RuntimeError(f"RAG intermediate output must stay under Builds/Intermediates/RAG: {output_root}")
    downloads_root = builds_root(repo_root) / "Intermediates" / "Downloads"
    state_path = intermediates_root / "rag_build_state.json"
    from conv_contract import validate_pairs
    validate_pairs(repo_root)
    catalog = _load_topic_catalog(root)
    state = _load_state(state_path)
    selected_topics = tuple(args.topics or catalog.keys())
    unknown_topics = [topic for topic in selected_topics if topic not in catalog]
    if unknown_topics:
        raise RuntimeError(f"Unknown RAG topic(s); not present in {CATALOG_WORKBOOK}: {unknown_topics}")
    reports: list[dict[str, object]] = []
    registry_topics = {"magic", "yugioh", "pokemon"}
    for topic in selected_topics:
        if args.skip_registry_topics and topic in registry_topics:
            out_dir = output_root / topic
            if not _runtime_outputs_complete(out_dir):
                reports.append({
                    "topic_id": topic,
                    "ok": False,
                    "skipped": True,
                    "reason": "Registry source unavailable and no existing/published corpus is installed",
                    "output": str(out_dir),
                })
                continue
            mapping = catalog[topic]
            try:
                manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
                staged = _stage_runtime_rag(repo_root=repo_root, output_dir=out_dir, mapping=mapping)
                reports.append({
                    "topic_id": topic,
                    "ok": True,
                    "skipped": True,
                    "reason": "Registry source unavailable; preserved existing/published corpus",
                    "record_count": manifest.get("record_count", 0),
                    "output": str(out_dir),
                    "staged": staged,
                })
                print(f"[build_all_rags] SKIPPED {topic}: Registry source unavailable; preserved existing/published corpus", flush=True)
            except Exception as exc:
                reports.append({"topic_id": topic, "ok": False, "skipped": True, "reason": str(exc), "output": str(out_dir)})
            continue
        try:
            reports.append(
                build_topic(
                    topic,
                    root=root,
                    repo_root=repo_root,
                    output_root=output_root,
                    downloads_root=downloads_root,
                    state=state,
                    minecraft_version=args.minecraft_version,
                    force_refresh=args.force_refresh,
                    mapping=catalog[topic],
                )
            )
        except Exception as exc:
            failure = {
                "topic_id": topic,
                "ok": False,
                "error": str(exc),
                "exception_type": type(exc).__name__,
                "traceback": traceback.format_exc(),
            }
            reports.append(failure)
            print(
                f"[build_all_rags] topic failed: {topic}\n"
                f"Exception: {type(exc).__name__}: {exc}\n"
                f"{failure['traceback']}",
                file=sys.stderr,
                flush=True,
            )
        if not reports[-1].get("ok"):
            print(json.dumps(reports[-1], indent=2), file=sys.stderr, flush=True)
            break

    # Assistant projects own additional canonical knowledge under
    # CinterForgePlugins/Assistants/<Assistant>/Knowledge. Build every one on the
    # same RAG pass. Generated output is written only to Builds/RAG and can be
    # recreated deterministically during Setup/Update Assets.
    assistant_report = {"ok": True, "skipped": True, "reason": "selective topic setup"}
    if not args.topics and all(bool(r.get("ok")) for r in reports):
        assistant_builder = root / "build_assistant_rags.py"
        assistant_completed = subprocess.run(
            [sys.executable, str(assistant_builder), "--repo-root", str(repo_root)],
            cwd=root,
            text=True,
            capture_output=True,
        )
        assistant_report = {"ok": assistant_completed.returncode == 0,
                            "returncode": assistant_completed.returncode}
        if assistant_completed.stdout.strip():
            print(assistant_completed.stdout, end="" if assistant_completed.stdout.endswith("\n") else "\n")
        if assistant_completed.stderr.strip():
            assistant_report["stderr"] = assistant_completed.stderr[-4000:]

    summary = {
        "schema": "cinterforge.rag.build_all.v4",
        "ok": all(bool(r.get("ok")) for r in reports) and bool(assistant_report.get("ok")),
        "topics": reports,
        "assistants": assistant_report,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "build_all_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if summary["ok"]:
        _write_aggregate_contract(repo_root=repo_root, output_root=output_root, reports=reports)
    if summary["ok"]:
        previous_topic_state = state.get("topics") if isinstance(state.get("topics"), dict) else {}
        merged_topic_state = dict(previous_topic_state)
        merged_topic_state.update({str(r.get("topic_id")): {"fingerprint": r.get("fingerprint"), "record_count": r.get("record_count", 0)} for r in reports})
        new_state = {"schema": "cinterforge.rag.build_state.v1", "updated_at": datetime.now(timezone.utc).isoformat(), "topics": merged_topic_state}
        state_path.write_text(json.dumps(new_state, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
