#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common.input_csv import load_csv_workbook


def main() -> int:
    parser = argparse.ArgumentParser(description="Select only Pack payloads owned by dirty RAG templates.")
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    repo_root = args.repo_root.expanduser().resolve()
    report = json.loads(args.report.expanduser().resolve().read_text(encoding="utf-8"))
    topics = report.get("topics") if isinstance(report, dict) else None
    if not isinstance(topics, list):
        raise RuntimeError(f"invalid RAG build report: {args.report}")

    dirty_templates: set[str] = set()
    dirty_topics: list[str] = []
    for topic in topics:
        if not isinstance(topic, dict) or not topic.get("ok"):
            continue
        is_dirty = bool(topic.get("dirty")) or not bool(topic.get("skipped"))
        if not is_dirty:
            continue
        staged = topic.get("staged") if isinstance(topic.get("staged"), dict) else {}
        template_id = str(staged.get("template_id") or "").strip()
        if template_id:
            dirty_templates.add(template_id)
        dirty_topics.append(str(topic.get("topic_id") or ""))

    workbook = repo_root / "CinterForgeServer" / "cinter" / "build_cinterforge" / "input" / "CinterForge Packs - Packs.csv"
    selected_pack_stems: set[str] = set()
    if dirty_templates and workbook.is_file():
        wb = load_csv_workbook("CinterForge Packs")
        ws = wb["Packs"]
        rows = ws.iter_rows(values_only=True)
        headers = [str(v or "").strip() for v in next(rows)]
        index = {name: i for i, name in enumerate(headers)}
        for row in rows:
            if not row or not bool(row[index.get("enabled", 1)]):
                continue
            raw_cards = row[index.get("Cards", 11)]
            try:
                cards = json.loads(raw_cards) if isinstance(raw_cards, str) else []
            except json.JSONDecodeError:
                cards = []
            if not dirty_templates.intersection(str(card) for card in cards):
                continue
            card_path = str(row[index.get("Card Path", 4)] or "").strip()
            if card_path:
                selected_pack_stems.add(Path(card_path).stem)

    items: dict[str, Any] = {}
    for stem in sorted(selected_pack_stems):
        items[f"pack:{stem}"] = {
            "item": {
                "target_card_path": f"repo:Builds/Intermediates/UpdateArtwork/PackMasters/{stem}.jpg"
            }
        }

    payload = {
        "schema": "cinterforge.rag.dirty_assets.v1",
        "dirty_topics": sorted(t for t in dirty_topics if t),
        "dirty_templates": sorted(dirty_templates),
        "selected_pack_stems": sorted(selected_pack_stems),
        "items": items,
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
