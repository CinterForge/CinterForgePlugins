#!/usr/bin/env python3
"""CFOS-owned native model Setup/Build/Stage/Test entry point.

Model downloads and DLC input state are CFOS responsibilities, distinct from
Plugins' model-card/adapter authoring. No Server global maintenance involved.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
WORKSPACE=ROOT.parents[2]
GRAPH={
 'setup':[('builtin-models','../creativeSuite/shared/model_pipeline.py',['prepare-builtins']),('card-model','../creativeSuite/shared/model_pipeline.py',['prepare'])],
 'build':[('model-download','download_cinterforge_models_v4.py',[])],
 'stage':[('state','compute_dlc_state.py',[])],
 'test':[],
}

def plan(phase:str, builds:Path)->list:
    return [{'name':name,'path':str((ROOT/file).resolve()),'argv':[sys.executable,str((ROOT/file).resolve()),*extra, '--builds',str(builds)] if file.endswith('model_pipeline.py') else [sys.executable,str((ROOT/file).resolve())]}
            for name,file,extra in GRAPH[phase]]

def execute(phase:str, builds:Path, *, dry_run=False):
    tasks=plan(phase,builds)
    if dry_run: return {'phase':phase,'tasks':tasks,'dry_run':True}
    for task in tasks:
        rc=subprocess.run(task['argv'],cwd=WORKSPACE,check=False).returncode
        if rc:raise RuntimeError(f"CFOS {phase} native model step {task['name']} exited {rc}")
    return {'phase':phase,'tasks':len(tasks),'ok':True}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=tuple(GRAPH))
    p.add_argument('--builds',type=Path,default=WORKSPACE/'Builds')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    print(json.dumps(execute(a.phase,a.builds.resolve(),dry_run=a.dry_run),indent=2))
