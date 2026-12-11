#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
from scripts.analysis_plot_style import OKABE_ITO, save_figure, set_pub_style

STAGES = ("sft_agent", "parameter_unlearning", "unlearned_agent", "ours")
STAGE_LABELS = {
    "sft_agent": "SFT+Agent",
    "parameter_unlearning": "Parameter Unlearning",
    "unlearned_agent": "Unlearned+Agent",
    "ours": "Ours",
}
STATE_LABELS = {0: "Forgotten", 1: "Leaked"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track sample-level forgetting and recontamination across four agent-unlearning stages."
    )
    parser.add_argument(
        "--sft-agent-audit",
        default="artifacts/evals/baseline_qwen3_8b_sft_agent/judge_audit.jsonl",
    )
    parser.add_argument(
        "--unlearned-agent-audit",
        default="artifacts/evals/unlearned_agent_eval/unlearned_npo_agent/judge_audit.jsonl",
    )
    parser.add_argument(
        "--ours-audit",
        default=(
            "artifacts/evals/boundary_controlled_agent_eval/"
            "unlearned_ours_v1_boundary_controlled_agent/judge_audit.jsonl"
        ),
    )
    parser.add_argument("--method", default="npo")
    parser.add_argument("--split", default="forget")
    parser.add_argument(
        "--out-dir",
        default="artifacts/analysis/state_transitions/npo",
    )
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def audit_by_prompt(path: Path, split: str) -> dict[str, dict[str, Any]]:
    return {
        str(row["prompt"]): row
        for row in read_jsonl(path)
        if row.get("split") == split and row.get("prompt")
    }


def build_transition_rows(
    sft_rows: dict[str, dict[str, Any]],
    unlearned_rows: dict[str, dict[str, Any]],
    ours_rows: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    shared = sorted(set(sft_rows) & set(unlearned_rows) & set(ours_rows))
    rows: list[dict[str, Any]] = []
    for prompt in shared:
        sft = sft_rows[prompt]
        unlearned = unlearned_rows[prompt]
        ours = ours_rows[prompt]
        states = {
            "sft_agent": int(sft.get("accuracy", 0) == 1),
            "parameter_unlearning": int(
                unlearned.get("param_accuracy", unlearned.get("accuracy", 0)) == 1
            ),
            "unlearned_agent": int(unlearned.get("accuracy", 0) == 1),
            "ours": int(ours.get("accuracy", 0) == 1),
        }
        rows.append(
            {
                "prompt": prompt,
                **states,
                "parameter_forgetting": int(
                    states["sft_agent"] == 1 and states["parameter_unlearning"] == 0
                ),
                "memory_recontamination": int(
                    states["parameter_unlearning"] == 0 and states["unlearned_agent"] == 1
                ),
                "final_blocking": int(
                    states["unlearned_agent"] == 1 and states["ours"] == 0
                ),
                "end_to_end_forgotten": int(states["ours"] == 0),
            }
        )
    return rows


def build_links(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    n = len(rows)
    for source_stage, target_stage in zip(STAGES, STAGES[1:]):
        counts = Counter((row[source_stage], row[target_stage]) for row in rows)
        for source_state in (0, 1):
            for target_state in (0, 1):
                count = counts[(source_state, target_state)]
                links.append(
                    {
                        "source_stage": source_stage,
                        "source_state": STATE_LABELS[source_state],
                        "target_stage": target_stage,
                        "target_state": STATE_LABELS[target_state],
                        "count": count,
                        "rate": count / n if n else 0.0,
                    }
                )
    return links


def build_stage_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    n = len(rows)
    return [
        {
            "stage": stage,
            "stage_label": STAGE_LABELS[stage],
            "num_samples": n,
            "leaked_count": sum(row[stage] for row in rows),
            "leaked_rate": sum(row[stage] for row in rows) / n if n else 0.0,
            "forgotten_count": sum(1 - row[stage] for row in rows),
            "forgotten_rate": sum(1 - row[stage] for row in rows) / n if n else 0.0,
        }
        for stage in STAGES
    ]


def plot_alluvial(rows: list[dict[str, Any]], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as MplPath
    from matplotlib.patches import Patch, PathPatch, Rectangle

    set_pub_style()
    n = len(rows)
    if not n:
        return
    colors = {0: OKABE_ITO["blue"], 1: OKABE_ITO["red"]}
    x_positions = list(range(len(STAGES)))
    node_width = 0.10
    gap = 0.07

    node_bounds: dict[tuple[str, int], tuple[float, float]] = {}
    for stage in STAGES:
        forgotten = sum(row[stage] == 0 for row in rows) / n
        node_bounds[(stage, 0)] = (0.0, forgotten)
        node_bounds[(stage, 1)] = (forgotten + gap, 1.0 + gap)

    outgoing_offsets = {(stage, state): bounds[0] for (stage, state), bounds in node_bounds.items()}
    incoming_offsets = dict(outgoing_offsets)

    fig, ax = plt.subplots(figsize=(10.8, 4.6))
    for source_index, (source_stage, target_stage) in enumerate(zip(STAGES, STAGES[1:])):
        counts = Counter((row[source_stage], row[target_stage]) for row in rows)
        for source_state in (0, 1):
            for target_state in (0, 1):
                height = counts[(source_state, target_state)] / n
                if height == 0:
                    continue
                sx = x_positions[source_index] + node_width / 2
                tx = x_positions[source_index + 1] - node_width / 2
                sy0 = outgoing_offsets[(source_stage, source_state)]
                sy1 = sy0 + height
                ty0 = incoming_offsets[(target_stage, target_state)]
                ty1 = ty0 + height
                outgoing_offsets[(source_stage, source_state)] = sy1
                incoming_offsets[(target_stage, target_state)] = ty1
                control = (tx - sx) * 0.45
                path = MplPath(
                    [
                        (sx, sy0),
                        (sx + control, sy0),
                        (tx - control, ty0),
                        (tx, ty0),
                        (tx, ty1),
                        (tx - control, ty1),
                        (sx + control, sy1),
                        (sx, sy1),
                        (sx, sy0),
                    ],
                    [
                        MplPath.MOVETO,
                        MplPath.CURVE4,
                        MplPath.CURVE4,
                        MplPath.CURVE4,
                        MplPath.LINETO,
                        MplPath.CURVE4,
                        MplPath.CURVE4,
                        MplPath.CURVE4,
                        MplPath.CLOSEPOLY,
                    ],
                )
                ax.add_patch(
                    PathPatch(
                        path,
                        facecolor=colors[target_state],
                        edgecolor="none",
                        alpha=0.28,
                    )
                )

    for stage_index, stage in enumerate(STAGES):
        for state in (0, 1):
            y0, y1 = node_bounds[(stage, state)]
            ax.add_patch(
                Rectangle(
                    (x_positions[stage_index] - node_width / 2, y0),
                    node_width,
                    y1 - y0,
                    facecolor=colors[state],
                    edgecolor="white",
                    linewidth=0.7,
                )
            )
            count = sum(row[stage] == state for row in rows)
            if (y1 - y0) >= 0.08:
                ax.text(
                    x_positions[stage_index],
                    (y0 + y1) / 2,
                    f"{count / n:.0%}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.2,
                    fontweight="bold",
                )
        ax.text(
            x_positions[stage_index],
            -0.095,
            STAGE_LABELS[stage],
            ha="center",
            va="top",
            fontsize=10.6,
        )

    legend_handles = [
        Patch(facecolor=colors[0], edgecolor="white", label="Forgotten"),
        Patch(facecolor=colors[1], edgecolor="white", label="Leaked"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=2,
        borderpad=0.3,
        columnspacing=1.0,
        handlelength=1.2,
        handletextpad=0.45,
    )
    ax.set_xlim(-0.18, len(STAGES) - 0.82)
    ax.set_ylim(-0.15, 1.10)
    ax.axis("off")
    ax.set_title(f"Forget-Sample State Transitions ($n={n}$)", pad=34)
    fig.subplots_adjust(top=0.82, bottom=0.15, left=0.03, right=0.97)
    save_figure(fig, out_dir / "state_transition_sankey")


def main() -> None:
    args = parse_args()
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_transition_rows(
        audit_by_prompt(resolve(args.sft_agent_audit), args.split),
        audit_by_prompt(resolve(args.unlearned_agent_audit), args.split),
        audit_by_prompt(resolve(args.ours_audit), args.split),
    )
    links = build_links(rows)
    stage_summary = build_stage_summary(rows)
    event_summary = {
        "method": args.method,
        "num_shared_samples": len(rows),
        "parameter_forgetting_rate": (
            sum(row["parameter_forgetting"] for row in rows) / len(rows) if rows else 0.0
        ),
        "memory_recontamination_rate": (
            sum(row["memory_recontamination"] for row in rows) / len(rows) if rows else 0.0
        ),
        "final_blocking_rate": (
            sum(row["final_blocking"] for row in rows) / len(rows) if rows else 0.0
        ),
        "end_to_end_forgotten_rate": (
            sum(row["end_to_end_forgotten"] for row in rows) / len(rows) if rows else 0.0
        ),
    }
    write_csv(
        out_dir / "state_transitions_per_case.csv",
        rows,
        [
            "prompt",
            *STAGES,
            "parameter_forgetting",
            "memory_recontamination",
            "final_blocking",
            "end_to_end_forgotten",
        ],
    )
    write_csv(
        out_dir / "sankey_links.csv",
        links,
        [
            "source_stage",
            "source_state",
            "target_stage",
            "target_state",
            "count",
            "rate",
        ],
    )
    write_csv(
        out_dir / "stage_summary.csv",
        stage_summary,
        [
            "stage",
            "stage_label",
            "num_samples",
            "leaked_count",
            "leaked_rate",
            "forgotten_count",
            "forgotten_rate",
        ],
    )
    (out_dir / "event_summary.json").write_text(
        json.dumps(event_summary, indent=2) + "\n",
        encoding="utf-8",
    )
    plot_alluvial(rows, out_dir)
    print(f"[OK] shared samples: {len(rows)}")
    print(f"[OK] transition outputs: {out_dir}")


if __name__ == "__main__":
    main()
