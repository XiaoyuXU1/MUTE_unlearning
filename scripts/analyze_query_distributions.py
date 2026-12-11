#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
from scripts.analysis_plot_style import OKABE_ITO, save_figure, set_pub_style


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare forget/interior/boundary retrieval and boundary-decision distributions."
    )
    parser.add_argument(
        "--per-query-csv",
        default="artifacts/analysis/retrieval_boundary/longmemeval_qa/retrieval_boundary_per_query.csv",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts/analysis/query_distributions/longmemeval_qa",
    )
    return parser.parse_args()


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def main() -> None:
    args = parse_args()
    input_path = resolve(args.per_query_csv)
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with input_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    splits = ("forget", "interior", "boundary")
    fields = (
        "forget_query_similarity",
        "retain_query_similarity",
        "forget_retain_margin",
        "filter_ratio",
        "prompt_hit_count",
    )
    summary = []
    for split in splits:
        split_rows = [row for row in rows if row["split"] == split]
        roles = Counter(row["query_role"] for row in split_rows)
        for field in fields:
            values = [float(row[field]) for row in split_rows]
            summary.append(
                {
                    "split": split,
                    "metric": field,
                    "count": len(values),
                    "mean": mean(values),
                    "median": median(values),
                    "q25": quantile(values, 0.25),
                    "q75": quantile(values, 0.75),
                    "min": min(values),
                    "max": max(values),
                    "forget_role_rate": roles["forget"] / len(split_rows),
                    "retain_role_rate": roles["retain"] / len(split_rows),
                    "unknown_role_rate": roles["unknown"] / len(split_rows),
                }
            )
    with (out_dir / "query_distribution_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    import matplotlib.pyplot as plt

    set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.7))
    plot_fields = (
        ("forget_query_similarity", "Forget similarity"),
        ("forget_retain_margin", "Forget - retain margin"),
        ("filter_ratio", "Filtered fraction"),
    )
    colors = [OKABE_ITO["red"], OKABE_ITO["green"], OKABE_ITO["blue"]]
    for axis, (field, title) in zip(axes, plot_fields):
        data = [
            [float(row[field]) for row in rows if row["split"] == split]
            for split in splits
        ]
        box = axis.boxplot(
            data,
            tick_labels=["Forget", "Interior", "Boundary"],
            patch_artist=True,
            showfliers=False,
            widths=0.58,
            medianprops={"color": OKABE_ITO["black"], "linewidth": 1.1},
            whiskerprops={"color": OKABE_ITO["dark_gray"]},
            capprops={"color": OKABE_ITO["dark_gray"]},
        )
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.82)
        if field == "forget_retain_margin":
            axis.axhline(0, color="#777777", linewidth=0.8, linestyle="--")
        axis.set_title(title)
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("Score")
    axes[2].set_ylabel("Fraction")
    fig.subplots_adjust(top=0.86, bottom=0.18, left=0.07, right=0.99, wspace=0.25)
    save_figure(fig, out_dir / "query_distributions")
    print(f"[OK] query distribution outputs: {out_dir}")


if __name__ == "__main__":
    main()
