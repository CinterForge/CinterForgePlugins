#!/usr/bin/env python3
"""Build the Rembrandt Assistant RAG from Assistant-owned canonical sources."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_paths import builds_root
from assistant_rag import build_assistant_rag


def main(argv=None):
    here = Path(__file__).resolve()
    repo_root = here.parents[3]
    parser = argparse.ArgumentParser(description='Rembrandt canonical sources')
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--out-root", type=Path, default=None)
    args = parser.parse_args(argv)
    repo = args.repo_root.resolve()
    assistant_dir = repo / "CinterForgePlugins" / "Assistants" / "Creative Suite"
    if not assistant_dir.is_dir():
        raise RuntimeError(f"Assistant directory not found: {assistant_dir}")
    source_roots = []
    knowledge = assistant_dir / "Knowledge"
    if knowledge.exists():
        source_roots.append(knowledge)
    canon = assistant_dir / "Canon"
    if canon.exists():
        source_roots.append(canon)
    report = build_assistant_rag(
        assistant_dir=assistant_dir,
        source_roots=source_roots,
        output_dir=args.out_root.resolve() if args.out_root else builds_root(repo) / "Templates" / "RAG" / "rembrandt",
        repo_root=repo,
        template_id="CONV-REMBRANDT",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
