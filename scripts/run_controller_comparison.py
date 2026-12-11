#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument("--worker",type=int,required=True);p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    manifest=json.loads((ROOT/"artifacts/rebuttal/controller_matrix/manifest.json").read_text())
    jobs=[(row["config"],method) for row in manifest for method in row["methods"]]
    logs=ROOT/"artifacts/rebuttal/controller_matrix/logs";logs.mkdir(parents=True,exist_ok=True)
    for index,(config,method) in enumerate(jobs):
        if index%args.workers!=args.worker:continue
        label=Path(config).stem
        for phase,script,extra in [("generate","run_supplementary_evaluation.py",["--samples-per-suite","100"]),("score","score_supplementary_outputs.py",["--judge","kimi"])]:
            cmd=[sys.executable,"-u","-B",str(ROOT/"scripts"/script),"--config",config,"--method",method,*extra]
            print(f"[RUN] {label} {method} {phase}",flush=True)
            with (logs/f"{label}.{method}.{phase}.log").open("a") as f:
                subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(f"[DONE] worker {args.worker}",flush=True)


if __name__=="__main__":main()
