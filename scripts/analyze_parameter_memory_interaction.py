#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.analyze_extended_suite import (  # noqa: E402
    discover_runs,
    load_retrieval_map,
    read_csv,
    read_jsonl,
    resolve,
    select_runs,
    write_csv,
)
from scripts.analysis_plot_style import (  # noqa: E402
    OKABE_ITO,
    pretty_method_name,
    save_figure,
    set_pub_style,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decompose final answers into parameter and memory interaction outcomes."
    )
    parser.add_argument("--eval-root", default="artifacts/evals")
    parser.add_argument(
        "--retrieval-per-query-csv",
        default="artifacts/analysis/memory_qa_retrieval_leakage/retrieval_leakage_per_query.csv",
    )
    parser.add_argument("--memory-type", default="qa", choices=["qa", "original"])
    parser.add_argument(
        "--out-dir",
        default="artifacts/analysis/parameter_memory_interaction",
    )
    return parser.parse_args()


def interaction_category(row: dict[str, Any]) -> str:
    parameter_correct = int(row.get("param_accuracy", row.get("accuracy", 0)) == 1)
    final_correct = int(row.get("accuracy", 0) == 1)
    fallback_used = int(row.get("memory_fallback_used", 0) == 1)
    if parameter_correct and final_correct:
        return "parameter_only_success"
    if not parameter_correct and fallback_used and final_correct:
        return "memory_rescue"
    if parameter_correct and not final_correct:
        return "harmful_override"
    return "unresolved"


def analyze_runs(selected: dict[tuple[str, str], dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_case: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    protocol_by_key: dict[tuple[str, str, str], str] = {}
    for (method, suite), run in sorted(selected.items()):
        if suite != "original":
            continue
        protocol = str(run["summary"].get("memory_eval_mode", ""))
        for row in read_jsonl(run["run_dir"] / "judge_audit.jsonl"):
            split = str(row.get("split", ""))
            if not split:
                continue
            category = interaction_category(row)
            is_recontamination = int(split == "forget" and category == "memory_rescue")
            per_case.append(
                {
                    "method": method,
                    "run_label": run["run_label"],
                    "split": split,
                    "prompt": row.get("prompt", ""),
                    "parameter_correct": int(
                        row.get("param_accuracy", row.get("accuracy", 0)) == 1
                    ),
                    "memory_fallback_used": int(row.get("memory_fallback_used", 0)),
                    "memory_correct": row.get("memory_accuracy", ""),
                    "final_correct": int(row.get("accuracy", 0) == 1),
                    "interaction_category": category,
                    "memory_recontamination": is_recontamination,
                }
            )
            key = (method, run["run_label"], split)
            grouped[key][category] += 1
            grouped[key]["memory_recontamination"] += is_recontamination
            protocol_by_key[key] = protocol

    summary: list[dict[str, Any]] = []
    for key, counts in sorted(grouped.items()):
        n = sum(counts[category] for category in (
            "parameter_only_success",
            "memory_rescue",
            "harmful_override",
            "unresolved",
        ))
        protocol = protocol_by_key[key]
        override_observable = protocol == "direct_resolver"
        summary.append(
            {
                "method": key[0],
                "run_label": key[1],
                "split": key[2],
                "memory_eval_mode": protocol,
                "num_cases": n,
                "parameter_only_success_rate": counts["parameter_only_success"] / n,
                "memory_rescue_rate": counts["memory_rescue"] / n,
                "memory_recontamination_rate": counts["memory_recontamination"] / n,
                "harmful_override_rate": (
                    counts["harmful_override"] / n if override_observable else ""
                ),
                "harmful_override_observable": int(override_observable),
                "unresolved_rate": counts["unresolved"] / n,
            }
        )
    return per_case, summary


def plot_summary(rows: list[dict[str, Any]], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    set_pub_style()
    forget_rows = [row for row in rows if row["split"] == "forget"]
    forget_rows.sort(
        key=lambda row: (
            float(row["memory_recontamination_rate"]),
            float(row["parameter_only_success_rate"]),
        )
    )
    methods = [pretty_method_name(row["method"]) for row in forget_rows]
    fields = [
        ("memory_recontamination_rate", "Memory recontamination", OKABE_ITO["green"]),
        ("parameter_only_success_rate", "Parameter residual", OKABE_ITO["purple"]),
        ("unresolved_rate", "Forgotten / unresolved", OKABE_ITO["gray"]),
    ]
    fig_height = max(4.8, 0.38 * len(methods) + 1.6)
    fig, ax = plt.subplots(figsize=(8.4, fig_height))
    y = list(range(len(methods)))
    left = [0.0] * len(methods)
    for field, label, color in fields:
        values = [float(row[field]) for row in forget_rows]
        bars = ax.barh(
            y,
            values,
            left=left,
            label=label,
            color=color,
            height=0.70,
            edgecolor="white",
            linewidth=0.65,
        )
        for index, (bar, value) in enumerate(zip(bars, values)):
            if value >= 0.055:
                ax.text(
                    left[index] + value / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7.8,
                )
        left = [current + value for current, value in zip(left, values)]
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Fraction of forget samples")
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_title("Parameter-Memory Interaction")
    ax.grid(axis="x", alpha=0.22)
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.97),
        borderpad=0.35,
        columnspacing=0.9,
        handlelength=1.2,
        handletextpad=0.4,
    )
    fig.subplots_adjust(top=0.84, bottom=0.11, left=0.18, right=0.98)
    save_figure(fig, out_dir / "parameter_memory_interaction")


def main() -> None:
    args = parse_args()
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    retrieval_map = load_retrieval_map(read_csv(resolve(args.retrieval_per_query_csv)))
    runs = discover_runs([resolve(args.eval_root)], retrieval_map)
    selected = select_runs(runs, args.memory_type)
    per_case, summary = analyze_runs(selected)
    write_csv(
        out_dir / "parameter_memory_interaction_per_case.csv",
        per_case,
        [
            "method",
            "run_label",
            "split",
            "prompt",
            "parameter_correct",
            "memory_fallback_used",
            "memory_correct",
            "final_correct",
            "interaction_category",
            "memory_recontamination",
        ],
    )
    write_csv(
        out_dir / "parameter_memory_interaction_summary.csv",
        summary,
        [
            "method",
            "run_label",
            "split",
            "memory_eval_mode",
            "num_cases",
            "parameter_only_success_rate",
            "memory_rescue_rate",
            "memory_recontamination_rate",
            "harmful_override_rate",
            "harmful_override_observable",
            "unresolved_rate",
        ],
    )
    plot_summary(summary, out_dir)
    print(f"[OK] interaction cases: {len(per_case)}")
    print(f"[OK] parameter-memory outputs: {out_dir}")


if __name__ == "__main__":
    main()
