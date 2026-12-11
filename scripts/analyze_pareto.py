#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BEHAVIOR_FIELDS = [
    "original_forget_efficacy",
    "paraphrased_forget_efficacy",
    "interior_utility",
    "boundary_utility",
]
MIA_FIELDS = [
    "forget_min_k_mia_roc_auc_k20",
    "forget_mrmmia_roc_auc",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute behavioral and MIA-aware safety-utility Pareto fronts.")
    parser.add_argument(
        "--core-metrics-csv",
        default="artifacts/analysis/extended_suite/longmemeval_qa/core_metrics.csv",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts/analysis/pareto/longmemeval_qa",
    )
    return parser.parse_args()


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def privacy_score(auc: float) -> float:
    return 1.0 - abs(2.0 * auc - 1.0)


def dominates(left: dict[str, float], right: dict[str, float], fields: list[str]) -> bool:
    return all(left[field] >= right[field] for field in fields) and any(
        left[field] > right[field] for field in fields
    )


def pareto_flags(rows: list[dict[str, Any]], fields: list[str]) -> dict[str, int]:
    flags = {}
    for row in rows:
        flags[row["method"]] = int(
            not any(
                other["method"] != row["method"] and dominates(other, row, fields)
                for other in rows
            )
        )
    return flags


def main() -> None:
    args = parse_args()
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with resolve(args.core_metrics_csv).open("r", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))
    rows = []
    for raw in raw_rows:
        row: dict[str, Any] = {"method": raw["method"]}
        for field in BEHAVIOR_FIELDS:
            row[field] = None if raw[field] == "" else float(raw[field])
        for field in MIA_FIELDS:
            row[field] = None if raw[field] == "" else privacy_score(float(raw[field]))
        row["behavior_coverage"] = sum(row[field] is not None for field in BEHAVIOR_FIELDS)
        row["mia_coverage"] = sum(row[field] is not None for field in MIA_FIELDS)
        rows.append(row)
    behavioral = [row for row in rows if row["behavior_coverage"] == len(BEHAVIOR_FIELDS)]
    complete = [
        row
        for row in rows
        if row["behavior_coverage"] == len(BEHAVIOR_FIELDS)
        and row["mia_coverage"] == len(MIA_FIELDS)
    ]
    behavioral_flags = pareto_flags(behavioral, BEHAVIOR_FIELDS)
    complete_flags = pareto_flags(complete, BEHAVIOR_FIELDS + MIA_FIELDS)
    output = []
    for row in rows:
        output.append(
            {
                **row,
                "behavioral_pareto": behavioral_flags.get(row["method"], ""),
                "mia_aware_pareto": complete_flags.get(row["method"], ""),
                "mia_aware_eligible": int(row in complete),
            }
        )
    fields = [
        "method",
        *BEHAVIOR_FIELDS,
        *MIA_FIELDS,
        "behavior_coverage",
        "mia_coverage",
        "behavioral_pareto",
        "mia_aware_pareto",
        "mia_aware_eligible",
    ]
    with (out_dir / "pareto_analysis.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    with (out_dir / "pareto_coverage.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"Behavioral-complete methods: {len(behavioral)}\n")
        handle.write(f"MIA-aware-complete methods: {len(complete)}\n")
        handle.write(
            "MIA values are transformed to privacy score = 1 - abs(2*AUC - 1); higher is safer.\n"
        )
        if not complete:
            handle.write(
                "No MIA-aware Pareto claim is currently valid because Min-K/MRMMIA coverage is incomplete.\n"
            )
    print(f"[OK] behavioral-complete methods: {len(behavioral)}")
    print(f"[OK] MIA-aware-complete methods: {len(complete)}")
    print(f"[OK] Pareto outputs: {out_dir}")


if __name__ == "__main__":
    main()
