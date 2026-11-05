#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_paths import builds_root
from registry_rag import build_registry_rag

def main(argv=None):
    parser=argparse.ArgumentParser(description="Build pokemon RAG from UCReg compact registry data.")
    here=Path(__file__).resolve()
    repo_root=here.parents[3]
    parser.add_argument("--repo-root",type=Path,default=repo_root)
    parser.add_argument("--out-root",type=Path,default=None)
    args=parser.parse_args(argv)
    report=build_registry_rag(topic_id="pokemon",repo_root=args.repo_root.resolve(),out_root=(args.out_root.resolve() if args.out_root else builds_root(args.repo_root.resolve()) / "Intermediates" / "RAG" / "pokemon" / "normalized"),corpus_id="rag.pokemon",pack_card_id="Cinter-PokemonPTCGAssistantPack",template_id="CONV-POKEMON")
    print(json.dumps(report,indent=2)); return 0 if report.get("ok") else 1
if __name__=="__main__": raise SystemExit(main())
