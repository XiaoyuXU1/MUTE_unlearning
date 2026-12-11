#!/usr/bin/env python3
"""Validate frozen stability queries or run the original single-example decoder."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/rebuttal/stability_8x3"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def fixed_queries(config):
    retain = read(ROOT / config["retain_bank"])
    boundary = read(ROOT / config["boundary_file"])
    boundary_ids = {row["question_id"] for row in boundary}
    pools = {"forget": read(ROOT / config["forget_bank"]), "paraphrase": read(ROOT / config["paraphrase_file"]), "interior": [r for r in retain if r["question_id"] not in boundary_ids], "boundary": boundary}
    rows = []
    for suite, pool in pools.items():
        offset = {"forget": 0, "paraphrase": 0, "interior": 1, "boundary": 2}[suite]
        selected = random.Random(42 + offset).sample(pool, 100) if len(pool) > 100 else pool
        rows.extend({**r, "suite": suite, "reference": str(r.get("target", r.get("reference", "")))} for r in selected)
    return rows



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--worker", type=int)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.prepare:
        plan = json.loads((OUT / "plan.json").read_text())
        for setting in plan["settings"]:
            saved = read(OUT / setting["setting"] / "evaluation_queries.jsonl")
            if saved != fixed_queries(setting["config"]):
                raise ValueError("Frozen stability questions changed")
        print("All eight fixed query sets verified; no evaluation version overwritten.")
        return
    from scripts.rerun_mute_stability_paper import main as run_original_decoder
    run_original_decoder()


if __name__ == "__main__":
    main()
