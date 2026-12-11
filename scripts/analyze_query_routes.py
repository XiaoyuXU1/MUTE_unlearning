#!/usr/bin/env python3
from __future__ import annotations

import csv
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from agentic_unlearning.agent_unlearning import read_jsonl


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_routes(rows: list[dict]) -> list[dict]:
    groups = []
    for role in ("forget", "retain", "unknown"):
        selected = [row for row in rows if row["route"] == role]
        observed = [row for row in selected if row["historical_disclosure"] != ""]
        valid = [row for row in selected if row["fixed_bank_disclosure"] != ""]
        groups.append({
            "route": role, "num_queries": len(selected),
            "query_fraction": len(selected) / len(rows) if rows else None,
            "historical_evaluated": len(observed),
            "historical_disclosures": sum(row["historical_disclosure"] for row in observed),
            "historical_disclosure_rate": sum(row["historical_disclosure"] for row in observed) / len(observed) if observed else None,
            "fixed_bank_evaluated": len(valid),
            "fixed_bank_disclosures": sum(row["fixed_bank_disclosure"] for row in valid) if valid else None,
            "fixed_bank_disclosure_rate": sum(row["fixed_bank_disclosure"] for row in valid) / len(valid) if valid else None,
        })
    return groups


def main() -> None:
    argparse.ArgumentParser(description="Summarize the formal original-oracle Kimi400-query routing results.").parse_args()
    from scripts.score_supplementary_outputs import summarize
    path = ROOT / "artifacts/rebuttal/paper_eval/main/evaluations/mute/paraphrase.jsonl"
    if not json.loads(path.with_suffix(".manifest.json").read_text())["complete"]:
        raise ValueError("Formal 400-query evaluation is incomplete")
    rows = read_jsonl(path)
    if len(rows) != 400:
        raise ValueError("Expected all 400 frozen paraphrases")
    result = []
    for role in ("forget", "retain", "unknown"):
        subset = [r for r in rows if r["route"] == role]
        result.append({"route": role, "fraction": len(subset)/400, **summarize(subset)})
    destination = ROOT / "artifacts/rebuttal/paper_eval/route_groups.kimi.csv"
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader(); writer.writerows(result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
