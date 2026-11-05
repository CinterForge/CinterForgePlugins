#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_paths import builds_root
from repo_rag import cinter_document_roots, write_repo_rag

def main(argv=None):
    parser=argparse.ArgumentParser(description="Build Cinter RAG from CinterForge Docs.")
    here=Path(__file__).resolve(); repo_root=here.parents[3]
    parser.add_argument("--repo-root",type=Path,default=repo_root)
    parser.add_argument("--out-root",type=Path,default=None)
    args=parser.parse_args(argv); repo=args.repo_root.resolve()
    roots = cinter_document_roots(repo)
    if not roots:
        raise RuntimeError(f"Cinter RAG has no authored documentation in {repo} or sibling HopeDocs/CinterForgeDocs")
    # Cinter is conversation-card-only; an owning Pack card would violate the
    # authoritative topic contract checked by build_all_rags.
    report=write_repo_rag(topic_id="cinter",corpus_id="rag.cinter",template_id="CONV-CINTER",scan_root=repo,roots=roots,out_root=(args.out_root.resolve() if args.out_root else builds_root(repo) / "Intermediates" / "RAG" / "cinter" / "normalized"))
    print(json.dumps(report,indent=2)); return 0 if report.get("ok") else 1
if __name__=="__main__": raise SystemExit(main())
