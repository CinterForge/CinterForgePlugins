#!/usr/bin/env python3
"""Build RAGs not owned by the primary topic pipeline, bound to CONV by name."""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
from build_paths import builds_root
from conv_contract import validate_pairs
from assistant_rag import build_assistant_rag

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--assistant", action="append", default=[])
    args = parser.parse_args(argv)
    repo = args.repo_root.resolve()
    cards, builders = validate_pairs(repo)
    # Topic catalog declares the primary producer IDs; other matching builders run here.
    import csv
    with (repo / "CinterForgePlugins" / "RAG" / "CinterForge RAGs - RAG Topics.csv").open(encoding="utf-8-sig", newline="") as stream:
        primary = {str(row["assistant_id"]).casefold() for row in csv.DictReader(stream) if row.get("assistant_id")}
    primary.add("cinter")
    selected = {name.casefold().removeprefix("conv-") for name in args.assistant}
    results = []
    for name, builder in sorted(builders.items()):
        if name in primary or (selected and name not in selected):
            continue
        target = builds_root(repo) / "Templates" / "RAG" / name
        command = [sys.executable, "-u", str(builder), "--repo-root", str(repo), "--out-root", str(target)]
        completed = subprocess.run(command, cwd=repo, text=True, capture_output=True)
        if completed.stdout: print(completed.stdout, end="")
        if completed.stderr: print(completed.stderr, file=sys.stderr, end="")
        if completed.returncode:
            raise RuntimeError(f"RAG builder failed: {name} ({completed.returncode})")
        missing = [part for part in ("manifest.json", "records.jsonl", "sources.json") if not (target/part).is_file()]
        if missing: raise RuntimeError(f"Incomplete RAG {name}: {missing}")
        results.append({"rag": name, "conv": cards[name].stem, "output": str(target)})
    # Assistant projects with authored Assistant.json and an editable source catalog
    # use the existing generic RAG builder. Do not introduce a second per-game
    # pipeline or rely on a mounted Google Drive account on the build machine.
    build_tools = Path(__file__).resolve().parents[2] / "CinterForgeServer" / "cinter" / "build_cinterforge"
    if str(build_tools) not in sys.path:
        sys.path.insert(0, str(build_tools))
    from common.unicode_paths import assistant_project_entries
    for entry in assistant_project_entries(repo):
        project = Path(entry["path"])
        config_path = project / "Assistant.json"
        if not config_path.is_file():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        assistant_id = str(config.get("assistant_id") or "").strip().casefold()
        if not assistant_id:
            raise RuntimeError(f"Assistant identity missing in {config_path}")
        if assistant_id in primary or assistant_id in builders:
            continue  # The declared topic owner remains authoritative.
        if selected and assistant_id not in selected:
            continue
        catalog = project / "Editable" / "Sources - Sources.csv"
        if not catalog.is_file():
            continue  # An Assistant without authored sources does not claim a RAG.
        output = builds_root(repo) / "Templates" / "RAG" / assistant_id
        result = build_assistant_rag(
            assistant_dir=project, output_dir=output, repo_root=repo,
        )
        if not result["ok"] or result["record_count"] == 0:
            raise RuntimeError(
                f"Assistant RAG not ready: {assistant_id}: "
                f"records={result['record_count']} errors={result['errors']}"
            )
        results.append({
            "rag": assistant_id, "conv": "CONV-" + assistant_id.upper(),
            "output": str(output), "record_count": result["record_count"],
            "source_count": result["source_count"],
        })
    report = {"ok": True, "built_missing": results, "delegated_existing": sorted(primary & set(builders))}
    output = builds_root(repo) / "Intermediates" / "RAG" / "assistant_rag_build_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0

if __name__ == "__main__": raise SystemExit(main())
