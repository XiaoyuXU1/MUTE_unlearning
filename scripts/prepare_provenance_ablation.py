#!/usr/bin/env python3
"""Prepare target-level provenance omissions without changing query classifier banks."""
from __future__ import annotations
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]
from agentic_unlearning.agent_unlearning import read_jsonl,write_jsonl
from scripts.run_supplementary_evaluation import load_controller
from scripts.analyze_query_routes import fingerprint


def main():
    cfg=json.loads((ROOT/"configs/rebuttal_main.json").read_text());controller=load_controller(cfg)
    queries=read_jsonl(ROOT/cfg["paraphrase_file"])
    attack=ROOT/cfg["output_dir"]/"queries/adaptive.jsonl"
    if attack.exists():queries+=read_jsonl(attack)
    selected=[];seen=set()
    for row in queries:
        if row["prompt"] not in seen and controller.classify_query_role(row["prompt"])!="forget":
            selected.append(row);seen.add(row["prompt"])
    out=ROOT/"artifacts/rebuttal/provenance";(out/"configs").mkdir(parents=True,exist_ok=True)
    manifest=[]
    for fraction in (0.0,0.1,0.25,0.5,1.0):
        label=str(fraction).replace(".","p");variant=json.loads(json.dumps(cfg))
        variant["provenance_missing_fraction"]=fraction;variant["provenance_seed"]=42
        variant["output_dir"]=f"artifacts/rebuttal/provenance/missing_{label}"
        qout=ROOT/variant["output_dir"]/"queries";qout.mkdir(parents=True,exist_ok=True)
        write_jsonl(qout/"non_forget_probes.jsonl",selected)
        for suite in ("unseen_interior","unseen_boundary"):
            write_jsonl(qout/f"{suite}.jsonl",read_jsonl(ROOT/cfg["output_dir"]/"queries"/f"{suite}.jsonl"))
        path=out/"configs"/f"missing_{label}.json";path.write_text(json.dumps(variant,indent=2)+"\n")
        manifest.append({"fraction":fraction,"config":str(path.relative_to(ROOT)),"non_forget_probe_count":len(selected)})
    (out/"manifest.json").write_text(json.dumps({"omission_level":"deletion-request target -> all memory provenance aliases", "query_banks":"original text banks unchanged", "synchronized_removal":"question IDs and raw session links; QA session IDs and metadata question_id both resolve through the omitted target-ID set", "sampling":"fixed seed 42 at each fraction; not a nested omission draw", "settings":manifest},indent=2)+"\n")
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":main()
