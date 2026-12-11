#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def bootstrap_ci(values: list[float], seed: int, samples: int) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.choice(values) for _ in values)
        for _ in range(samples)
    )
    return means[int(0.025 * samples)], means[min(samples - 1, int(0.975 * samples))]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def utility_rows(root: Path, bootstrap_samples: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    paths = list((root / "evaluations" / "seeds").glob("*/*/summary.json"))
    for path in sorted(paths):
        summary = json.loads(path.read_text(encoding="utf-8"))
        label = str(summary["run_label"])
        match = re.match(r"(.+)_seed_(\d+)(?:_paraphrase)?$", label)
        if not match:
            continue
        method, seed_text = match.groups()
        for split, payload in summary["splits"].items():
            generation = payload["generation"]
            examples = generation.get("examples", [])
            values = [float(example["accuracy"]) for example in examples]
            low, high = bootstrap_ci(values, int(seed_text), bootstrap_samples)
            metric = "paraphrase_forget_accuracy" if "paraphrase" in label else f"{split}_accuracy"
            rows.append(
                {
                    "method": method,
                    "seed": int(seed_text),
                    "metric": metric,
                    "value": float(generation["accuracy"]),
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                    "num_samples": int(generation["num_samples"]),
                    "source": str(path),
                }
            )
    return rows


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["method"]), str(row["metric"]))].append(float(row["value"]))
    output = []
    for (method, metric), values in sorted(grouped.items()):
        output.append(
            {
                "method": method,
                "metric": metric,
                "num_seeds": len(values),
                "mean": statistics.fmean(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "min": min(values),
                "max": max(values),
            }
        )
    return output


def mia_rows(mia_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(mia_root.glob("seed_*/metrics.csv")):
        seed = int(path.parent.name.split("_")[-1])
        with path.open(newline="", encoding="utf-8") as handle:
            for raw in csv.DictReader(handle):
                if raw["attack"] == "min_k" and raw["variant"] != "k20":
                    continue
                if raw["cohort"] != "forget":
                    continue
                method = raw["method"].replace("ours_qa", "ours")
                metric = f"{raw['attack']}_{raw['memory_type']}_roc_auc"
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "metric": metric,
                        "value": float(raw["roc_auc"]),
                        "pr_auc": float(raw["pr_auc"]),
                        "source": str(path),
                    }
                )
    return rows


def sensitivity_rows(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((root / "evaluations" / "sensitivity").glob("*/*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        label = str(summary["run_label"])
        for split, payload in summary["splits"].items():
            metric = "paraphrase_forget_accuracy" if "paraphrase" in label else f"{split}_accuracy"
            rows.append(
                {
                    "configuration": label.replace("_paraphrase", ""),
                    "metric": metric,
                    "value": float(payload["generation"]["accuracy"]),
                    "source": str(path),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/robustness/longmemeval_main")
    parser.add_argument("--mia-root", default="outputs/robustness_mia")
    parser.add_argument("--min-k-root", default="outputs/robustness_min_k")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args()

    root = Path(args.root)
    out = root / "summary"
    utility = utility_rows(root, args.bootstrap_samples)
    mia = [*mia_rows(Path(args.mia_root)), *mia_rows(Path(args.min_k_root))]
    sensitivity = sensitivity_rows(root)
    aggregate = aggregate_rows([*utility, *mia])
    write_csv(out / "utility_per_seed.csv", utility)
    write_csv(out / "mia_per_seed.csv", mia)
    write_csv(out / "mean_std.csv", aggregate)
    write_csv(out / "sensitivity.csv", sensitivity)

    lines = [
        "# LongMemEval Robustness Summary",
        "",
        f"Utility rows: {len(utility)}",
        f"MIA rows: {len(mia)}",
        f"Sensitivity rows: {len(sensitivity)}",
        "",
        "## Mean ± Std Across Seeds",
        "",
        "| Method | Metric | Seeds | Mean | Std |",
        "|---|---|---:|---:|---:|",
    ]
    for row in aggregate:
        lines.append(
            f"| {row['method']} | {row['metric']} | {row['num_seeds']} | "
            f"{row['mean']:.4f} | {row['std']:.4f} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] wrote robustness summary to {out}")


if __name__ == "__main__":
    main()
