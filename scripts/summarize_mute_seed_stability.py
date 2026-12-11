#!/usr/bin/env python3
"""Recompute the original-Kimi, fixed-SFT MUTE seed-stability tables."""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE = ROOT / "artifacts/rebuttal/stability_8x3"
SUITES = ("forget", "paraphrase", "interior", "boundary")


def read(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def paper_accuracy(rows):
    return sum(row["accuracy"] for row in rows) / len(rows)


def mean_sample_std(values):
    if len(values) != 3:
        raise ValueError("Exactly three training seeds are required")
    return statistics.mean(values), statistics.stdev(values)


def oracle_selection(parameter_grade, memory_grade):
    return (parameter_grade, "param") if parameter_grade == 1 else (memory_grade, "memory")


def main():
    from scripts.rescore_mute_stability_kimi import summarize
    current = ROOT / "artifacts/rebuttal/stability_8x3_kimi_paper"
    plan = json.loads((BASE / "plan.json").read_text())
    cache = {r["key"]: r for r in read(current / "kimi_cache.jsonl")}
    summarize(current, current, plan, cache)
    print("Recomputed original-oracle Kimi stability tables from saved evidence; no API calls.")


if __name__ == "__main__":
    main()
