#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from build_paths import builds_root

REPO_ROOT = Path(__file__).resolve().parents[4]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge generated Bedrock export data back into Resources.json for end-to-end testing."
    )
    parser.add_argument(
        "--resources",
        default="CinterWebApp/static/Assets/CraftMaster/26.1/Resources.json",
        help="Base Resources.json path",
    )
    parser.add_argument(
        "--generated",
        default="CinterWebApp/static/Assets/CraftMaster/26.1/Resources.bedrock.generated.json",
        help="Generated Bedrock overlay path",
    )
    parser.add_argument(
        "--output",
        default=str(builds_root(REPO_ROOT) / "MinecraftData" / "Bedrock" / "Resources.testing.json"),
        help="Merged output path",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Write the merged result back to the base Resources.json path",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="When using --in-place, write a .bak copy of the original file first",
    )
    parser.add_argument(
        "--sync-bedrock-states",
        action="store_true",
        help="Also copy generated export.defaults into top-level bedrock_states for runtime testing",
    )
    parser.add_argument(
        "--strip-analysis",
        action="store_true",
        help="Remove export.analysis before writing the merged file",
    )
    parser.add_argument(
        "--strip-review-notes",
        action="store_true",
        help="Remove wiki notes and aux examples from export before writing the merged file",
    )
    args = parser.parse_args()

    resources_path = Path(args.resources)
    generated_path = Path(args.generated)
    output_path = resources_path if args.in_place else Path(args.output)

    base_obj = load_json(resources_path)
    generated_obj = load_json(generated_path)

    generated_by_blockindex: dict[str, dict] = {}
    generated_by_mcid: dict[str, dict] = {}
    for block in generated_obj.get("blocks", []):
        blockindex = str(block.get("blockindex", "")).strip()
        mcid = block.get("minecraft_id", "").strip()
        if blockindex:
            generated_by_blockindex[blockindex] = block
        if mcid:
            generated_by_mcid[mcid] = block

    merged_count = 0
    for block in base_obj.get("blocks", []):
        blockindex = str(block.get("blockindex", "")).strip()
        mcid = block.get("minecraft_id", "").strip()
        generated_block = generated_by_blockindex.get(blockindex) or generated_by_mcid.get(mcid)
        if not generated_block:
            continue

        generated_export = dict(generated_block.get("export", {}) or {})
        if args.strip_analysis:
            generated_export.pop("analysis", None)
        if args.strip_review_notes:
            generated_export.pop("wiki_java_notes", None)
            generated_export.pop("wiki_bedrock_notes", None)
            generated_export.pop("wiki_notes", None)
            generated_export.pop("aux_state_examples", None)

        block["export"] = generated_export

        generated_bedrock_id = str(generated_block.get("bedrock_id", "")).strip()
        if generated_bedrock_id:
            block["bedrock_id"] = generated_bedrock_id

        if args.sync_bedrock_states:
            export_defaults = generated_export.get("defaults", {})
            if isinstance(export_defaults, dict):
                if export_defaults:
                    block["bedrock_states"] = dict(export_defaults)
                else:
                    block.pop("bedrock_states", None)

        merged_count += 1

    if args.in_place and args.backup:
        backup_path = resources_path.with_suffix(resources_path.suffix + ".bak")
        backup_path.write_text(resources_path.read_text(encoding="utf-8"), encoding="utf-8")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(base_obj, indent=2) + "\n", encoding="utf-8")

    print(f"Merged {merged_count} block export records into {output_path}")
    if args.in_place and args.backup:
        print(f"Backup written to {resources_path.with_suffix(resources_path.suffix + '.bak')}")


if __name__ == "__main__":
    main()
