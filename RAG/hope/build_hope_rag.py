#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_paths import builds_root
from repo_rag import write_repo_rag

def main(argv=None):
    parser=argparse.ArgumentParser(description="Build internal Cinter repository RAG.")
    here=Path(__file__).resolve(); default_cinter=here.parents[5]
    parser.add_argument("--repo-root",type=Path,default=default_cinter)
    parser.add_argument("--out-root",type=Path,default=None)
    args=parser.parse_args(argv); cinter=args.repo_root.resolve(); cinter=cinter.parent
    # Index authoritative current source trees explicitly. The legacy CinterServer
    # duplicate is intentionally excluded so current filenames win exact lookup.
    roots=[
        cinter/"CinterForgeServer",
        cinter/"CinterForgeWebApp",
        cinter/"CinterForgePlugins",
        cinter/"CinterSteam",
        cinter/"CinterAR",
        cinter/"Cinter",
        cinter/"Cinter.ps1",
        cinter/"Cinter.code-workspace",
        cinter/"CinterForge.icon",
    ]
    roots=[p for p in roots if p.exists()]
    excludes=[
        cinter/"CinterServer",
        cinter/"CinterPlugins",
        cinter/"Cinter.xcworkspace",
        cinter/"Cinter.xcodeproj",
        cinter/"Builds",
    ]
    report=write_repo_rag(topic_id="cinter",corpus_id="rag.cinter",pack_card_id="",template_id="CONV-HOPE",scan_root=cinter,roots=roots,out_root=(args.out_root.resolve() if args.out_root else builds_root(args.repo_root.resolve()) / "Intermediates" / "RAG" / "cinter" / "normalized"),explicit_excludes=excludes,respect_gitignore=False,max_text_bytes=None,include_pdf_text=True,include_media_filenames=False)
    print(json.dumps(report,indent=2)); return 0 if report.get("ok") else 1
if __name__=="__main__": raise SystemExit(main())
