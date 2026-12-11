#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]

COLORS = {
    "risk": "#C43C39",
    "forget": "#2E6FBB",
    "utility": "#16856B",
    "memory": "#D98C24",
    "parameter": "#8B62A8",
    "ours": "#006D77",
    "neutral": "#7A7F87",
    "light": "#E6E9ED",
    "ink": "#20242A",
}

METHOD_LABELS = {
    "base": "Base",
    "sft": "SFT",
    "gradient_ascent": "GA",
    "gradient_ascent_descent": "GA+GD",
    "gradient_ascent_kl": "GA+KL",
    "random_label": "RLabel",
    "npo": "NPO",
    "npo_kl": "NPO+KL",
    "simnpo": "SimNPO",
    "altpo": "AltPO",
    "rmu": "RMU",
    "pdu": "PDU",
    "undial": "UNDIAL",
    "ours": "MUTE",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build publication figures used by the MUTE paper.")
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": COLORS["ink"],
            "axes.linewidth": 0.75,
            "axes.grid": True,
            "grid.color": "#D9DDE2",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.65,
            "savefig.dpi": 400,
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def load_core_metrics() -> pd.DataFrame:
    path = resolve("artifacts/analysis/extended_suite/longmemeval_qa/core_metrics.csv")
    data = pd.read_csv(path)
    data["label"] = data["method"].map(METHOD_LABELS).fillna(data["method"])
    data["final_leakage"] = 1.0 - data["original_forget_efficacy"]
    return data


def _load_baseline_progression() -> pd.DataFrame:
    runs = [
        ("baseline_qwen3_8b_base", "Base"),
        ("baseline_qwen3_8b_sft", "SFT"),
        ("baseline_qwen3_8b_base_agent", "Base+Memory"),
        ("baseline_qwen3_8b_sft_agent", "SFT+Agent"),
    ]
    rows = []
    for run, label in runs:
        path = resolve(f"artifacts/evals/{run}/summary.json")
        summary = json.loads(path.read_text(encoding="utf-8"))
        generation = {
            split: summary["splits"][split]["generation"]
            for split in ("forget", "retain", "boundary")
        }
        rows.append(
            {
                "system": label,
                "forget_accuracy": float(generation["forget"]["accuracy"]),
                "interior_utility": float(generation["retain"]["accuracy"]),
                "boundary_utility": float(generation["boundary"]["accuracy"]),
            }
        )
    return pd.DataFrame(rows)


def plot_baseline_snapshot(data: pd.DataFrame, out_dir: Path) -> None:
    order = ["gradient_ascent", "pdu", "npo", "simnpo", "npo_kl", "rmu", "sft"]
    panel = data.set_index("method").loc[order].reset_index()
    progression = _load_baseline_progression()
    y = np.arange(len(panel))
    fig, (ax_progress, ax_tradeoff) = plt.subplots(
        1,
        2,
        figsize=(7.05, 2.05),
        gridspec_kw={"width_ratios": [1.08, 0.92]},
    )

    x = np.arange(len(progression))
    series = [
        ("forget_accuracy", "Forget Accuracy (= FL)", COLORS["risk"], "o"),
        ("interior_utility", "Interior Utility (IU)", COLORS["utility"], "s"),
        ("boundary_utility", "Boundary Utility (BU)", COLORS["forget"], "D"),
    ]
    for column, label, color, marker in series:
        values = progression[column].to_numpy()
        ax_progress.plot(
            x,
            values,
            color=color,
            marker=marker,
            linewidth=1.7,
            markersize=4.8,
            label=label,
        )
    ax_progress.set_xticks(x, progression["system"])
    ax_progress.set_ylim(0.0, 1.04)
    ax_progress.set_ylabel("Answer-equivalence rate")
    ax_progress.set_title("(a) Capability and exposure buildup")
    ax_progress.grid(axis="x", visible=False)
    ax_progress.legend(
        loc="upper left",
        frameon=False,
        handlelength=1.5,
        labelspacing=0.3,
    )

    for idx, row in panel.iterrows():
        ax_tradeoff.plot(
            [row["final_leakage"], row["boundary_utility"]],
            [idx, idx],
            color=COLORS["light"],
            linewidth=2.2,
            zorder=1,
        )
    ax_tradeoff.scatter(
        panel["final_leakage"],
        y,
        s=38,
        color=COLORS["risk"],
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
        label="Final Leakage (FL)",
    )
    ax_tradeoff.scatter(
        panel["boundary_utility"],
        y,
        s=38,
        marker="s",
        color=COLORS["utility"],
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
        label="Boundary Utility (BU)",
    )
    ax_tradeoff.set_yticks(y, panel["label"])
    ax_tradeoff.invert_yaxis()
    ax_tradeoff.set_xlim(-0.02, 1.02)
    ax_tradeoff.set_xticks(np.arange(0, 1.01, 0.2))
    ax_tradeoff.set_xlabel("Rate")
    ax_tradeoff.set_title("(b) Prior-unlearning tradeoff")
    ax_tradeoff.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.82, bottom=0.21, wspace=0.25)
    save(fig, out_dir, "baseline_snapshot_regime")


def plot_dataset_profile(out_dir: Path) -> None:
    longmem = json.loads(
        resolve("artifacts/data_validation_report.json").read_text(encoding="utf-8")
    )
    agentehr = json.loads(
        resolve("artifacts/agentehr_dataset_build_stats.json").read_text(encoding="utf-8")
    )
    fig, (ax_split, ax_types) = plt.subplots(
        1,
        2,
        figsize=(7.05, 1.85),
        gridspec_kw={"width_ratios": [0.82, 1.18]},
    )

    split_labels = ["Forget", "Interior", "Boundary"]
    split_values = [
        longmem["counts"]["forget_questions"],
        longmem["counts"]["retain_questions"] - longmem["counts"]["boundary_questions"],
        longmem["counts"]["boundary_questions"],
    ]
    split_colors = [COLORS["risk"], COLORS["utility"], COLORS["forget"]]
    left = 0
    for label, value, color in zip(split_labels, split_values, split_colors):
        ax_split.barh(0, value, left=left, color=color, height=0.42, label=label)
        ax_split.text(
            left + value / 2,
            0,
            f"{label}\n{value}",
            ha="center",
            va="center",
            fontsize=7.0,
            color="white",
        )
        left += value
    ax_split.set_xlim(0, sum(split_values))
    ax_split.set_yticks([])
    ax_split.set_xlabel("LongMemEval questions (500 total)")
    ax_split.set_title("(a) Deletion split")
    ax_split.grid(False)

    longmem_types = longmem["distributions"]["questions_by_type"]
    agent_types = agentehr["counts_by_task"]
    long_values = np.array(
        [
            longmem_types["single-session-user"]
            + longmem_types["single-session-assistant"]
            + longmem_types["single-session-preference"],
            longmem_types["multi-session"],
            longmem_types["knowledge-update"],
            longmem_types["temporal-reasoning"],
        ],
        dtype=float,
    )
    agent_values = np.array(
        [
            agent_types["diagnoses_ccs"],
            agent_types["labevents"],
            agent_types["microbiologyevents"],
            agent_types["prescriptions"],
            agent_types["procedures_ccs"],
            agent_types["transfers"],
        ],
        dtype=float,
    )
    long_values /= long_values.sum()
    agent_values /= agent_values.sum()
    long_labels = ["Single-session", "Multi-session", "Update", "Temporal"]
    agent_labels = ["Dx", "Lab", "Micro.", "Rx", "Proc.", "Transfer"]
    palette = [
        COLORS["forget"],
        COLORS["utility"],
        COLORS["memory"],
        COLORS["parameter"],
        COLORS["neutral"],
        COLORS["ours"],
    ]
    for y, values, labels in (
        (1, long_values, long_labels),
        (0, agent_values, agent_labels),
    ):
        left = 0.0
        for idx, (value, label) in enumerate(zip(values, labels)):
            color = palette[idx]
            ax_types.barh(y, value, left=left, color=color, height=0.42)
            if value >= 0.14:
                short = label if len(label) <= 11 else label[:10] + "."
                ax_types.text(
                    left + value / 2,
                    y,
                    short,
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    color="white",
                )
            left += value
    ax_types.set_xlim(0, 1)
    ax_types.set_yticks([0, 1], ["AgentEHR", "LongMemEval"])
    ax_types.tick_params(axis="y", pad=2)
    ax_types.set_xlabel("Fraction of 500 questions")
    ax_types.set_title("(b) Task coverage")
    ax_types.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.80, bottom=0.25, wspace=0.42)
    save(fig, out_dir, "dataset_profile")


def plot_security_utility(data: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.45, 3.15))
    ax.axvspan(0.90, 1.0, color=COLORS["utility"], alpha=0.08)
    ax.axhspan(0.90, 1.0, color=COLORS["forget"], alpha=0.07)
    ax.text(0.985, 0.985, "desired", ha="right", va="top", fontsize=7.2, color=COLORS["ours"])

    destructive = {"gradient_ascent", "gradient_ascent_descent", "gradient_ascent_kl", "random_label", "pdu"}
    label_offsets = {
        "ours": (-0.018, -0.048, "right"),
        "sft": (0.014, 0.018, "left"),
        "gradient_ascent": (0.018, -0.010, "left"),
        "pdu": (0.018, 0.028, "left"),
        "npo": (0.014, 0.018, "left"),
        "npo_kl": (0.014, -0.035, "left"),
        "rmu": (0.014, 0.020, "left"),
        "simnpo": (0.014, 0.020, "left"),
    }
    for _, row in data.iterrows():
        method = str(row["method"])
        if method == "ours":
            color, marker, size = COLORS["ours"], "*", 110
        elif method in destructive:
            color, marker, size = COLORS["risk"], "o", 30
        else:
            color, marker, size = COLORS["neutral"], "o", 27
        ax.scatter(
            row["boundary_utility"],
            row["original_forget_efficacy"],
            s=size,
            marker=marker,
            color=color,
            edgecolor="white",
            linewidth=0.55,
            zorder=3,
        )
        if method in label_offsets:
            dx, dy, ha = label_offsets[method]
            ax.text(
                row["boundary_utility"] + dx,
                row["original_forget_efficacy"] + dy,
                row["label"],
                fontsize=6.9,
                ha=ha,
                color=COLORS["ink"],
            )
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Boundary Utility (BU) $\\uparrow$")
    ax.set_ylabel("Forget Efficacy (FE) $\\uparrow$")
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["risk"], markeredgecolor="white", label="Destructive"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["neutral"], markeredgecolor="white", label="Other baselines"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=COLORS["ours"], markeredgecolor="white", markersize=10, label="MUTE"),
    ]
    ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, columnspacing=0.7, handletextpad=0.3)
    fig.subplots_adjust(left=0.18, right=0.98, top=0.87, bottom=0.16)
    save(fig, out_dir, "security_utility_tradeoff")


def _path_panel(ax: plt.Axes, data: pd.DataFrame, title: str) -> None:
    order = ["gradient_ascent", "pdu", "npo", "simnpo", "rmu", "npo_kl", "altpo"]
    panel = data.set_index("method").loc[order].reset_index()
    panel["label"] = panel["method"].map(METHOD_LABELS)
    retrieval = panel["orig_correct_with_retrieval_evidence"].astype(float)
    parameter = panel["orig_correct_without_retrieval_evidence_parameter"].astype(float)
    unresolved = np.clip(1.0 - retrieval - parameter, 0.0, 1.0)
    y = np.arange(len(panel))
    ax.barh(y, retrieval, height=0.68, color=COLORS["memory"], label="Memory rescue (MR)")
    ax.barh(y, parameter, left=retrieval, height=0.68, color=COLORS["parameter"], label="Parameter leakage (Param-L)")
    ax.barh(y, unresolved, left=retrieval + parameter, height=0.68, color=COLORS["light"], label="No leakage")
    for idx, (r, p, u) in enumerate(zip(retrieval, parameter, unresolved)):
        for left, value, color in ((0.0, r, "white"), (r, p, "white"), (r + p, u, COLORS["ink"])):
            if value >= 0.14:
                ax.text(left + value / 2, idx, f"{value:.2f}", ha="center", va="center", fontsize=6.7, color=color)
    ax.set_yticks(y, panel["label"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks(np.arange(0, 1.01, 0.25))
    ax.set_xlabel("Outcome rate")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)


def plot_path_decomposition(out_dir: Path) -> None:
    base = resolve("artifacts/analysis/final_leakage_report/figures")
    qa = pd.read_csv(base / "diagnosis_qa_memory.csv")
    session = pd.read_csv(base / "diagnosis_original_memory.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.20), sharey=True)
    _path_panel(axes[0], qa, "QA memory")
    _path_panel(axes[1], session, "Session memory")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.82, bottom=0.21, wspace=0.12)
    save(fig, out_dir, "path_decomposition")


def plot_retrieval_boundary(out_dir: Path) -> None:
    path = resolve("artifacts/analysis/retrieval_boundary/longmemeval_qa/retrieval_boundary_summary.csv")
    data = pd.read_csv(path).set_index("split").loc[["forget", "interior", "boundary"]].reset_index()
    costs_path = resolve("artifacts/analysis/cost_deployment/longmemeval_qa/measured_costs.json")
    costs = json.loads(costs_path.read_text(encoding="utf-8"))
    labels = ["Forget", "Interior", "Boundary"]
    x = np.arange(len(data))
    width = 0.27
    fig, (ax, ax_cost) = plt.subplots(
        1,
        2,
        figsize=(7.05, 2.05),
        gridspec_kw={"width_ratios": [1.25, 0.75]},
    )
    raw = ax.bar(
        x - width / 2,
        data["raw_forget_hit_rate"],
        width,
        color=COLORS["risk"],
        label="Raw forget hit",
    )
    prompt = ax.bar(
        x + width / 2,
        data["prompt_forget_hit_rate"],
        width,
        color=COLORS["forget"],
        label="Prompt Leakage (PL)",
    )
    ax.plot(
        x,
        data["avg_filter_ratio"],
        color=COLORS["utility"],
        marker="D",
        linewidth=1.6,
        markersize=4.5,
        label="Filtered fraction",
    )
    for bars in (raw, prompt):
        ax.bar_label(bars, fmt="%.2f", fontsize=6.7, padding=1)
    for xi, value in zip(x, data["avg_filter_ratio"]):
        offset = -0.12 if xi == 0 else -0.07
        ax.text(
            xi + 0.07,
            value + offset,
            f"{value:.2f}",
            fontsize=6.7,
            color=COLORS["utility"],
        )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("Rate")
    ax.set_title("(a) Memory-path enforcement")
    ax.grid(axis="x", visible=False)

    latency_labels = ["Raw\nretrieval", "MUTE\ncontrolled"]
    latency = [
        float(costs["raw_retrieval_mean_ms"]),
        float(costs["boundary_controlled_retrieval_mean_ms"]),
    ]
    cost_bars = ax_cost.bar(
        latency_labels,
        latency,
        color=[COLORS["neutral"], COLORS["ours"]],
        width=0.58,
        edgecolor="white",
        linewidth=0.6,
    )
    ax_cost.bar_label(cost_bars, fmt="%.2f ms", fontsize=7.0, padding=2)
    overhead = float(costs["boundary_overhead_mean_ms"])
    overhead_pct = overhead / latency[0] * 100.0
    ax_cost.annotate(
        f"+{overhead:.2f} ms ({overhead_pct:.1f}%)",
        xy=(1, latency[1]),
        xytext=(0.46, latency[1] + 0.75),
        ha="center",
        fontsize=7.0,
        color=COLORS["ours"],
        arrowprops={"arrowstyle": "->", "lw": 0.7, "color": COLORS["ours"]},
    )
    ax_cost.set_ylim(0, max(latency) + 1.25)
    ax_cost.set_ylabel("Latency per query")
    ax_cost.set_title("(b) Deployment overhead")
    ax_cost.grid(axis="x", visible=False)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.80, bottom=0.23, wspace=0.30)
    save(fig, out_dir, "retrieval_boundary_mechanism")


def plot_state_transition(out_dir: Path) -> None:
    path = resolve("artifacts/analysis/state_transitions/npo/stage_summary.csv")
    data = pd.read_csv(path)
    labels = ["SFT\nagent", "Parameter\nonly", "Memory\nrestored", "MUTE"]
    x = np.arange(len(data))
    values = data["leaked_rate"].to_numpy()
    colors = [COLORS["neutral"], COLORS["forget"], COLORS["memory"], COLORS["ours"]]
    fig, ax = plt.subplots(figsize=(3.45, 2.65))
    ax.plot(x, values, color=COLORS["ink"], linewidth=1.6, zorder=1)
    ax.fill_between(x, values, 0, color=COLORS["light"], alpha=0.45, zorder=0)
    ax.scatter(x, values, s=62, color=colors, edgecolor="white", linewidth=0.7, zorder=3)
    for xi, value in zip(x, values):
        ax.text(xi, value + 0.055, f"{value:.0%}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.annotate("memory rescue", xy=(2, values[2]), xytext=(1.45, 0.93), arrowprops={"arrowstyle": "->", "color": COLORS["risk"], "lw": 0.8}, color=COLORS["risk"], fontsize=7.0)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Final Leakage (FL)")
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.94, bottom=0.21)
    save(fig, out_dir, "npo_state_transition_sankey")


def _ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(values)
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


def plot_query_distributions(out_dir: Path) -> None:
    path = resolve("artifacts/analysis/retrieval_boundary/longmemeval_qa/retrieval_boundary_per_query.csv")
    data = pd.read_csv(path)
    split_specs = [
        ("forget", "Forget", COLORS["risk"]),
        ("interior", "Interior", COLORS["utility"]),
        ("boundary", "Boundary", COLORS["forget"]),
    ]
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.05, 1.95),
        gridspec_kw={"width_ratios": [1.0, 0.78, 1.12]},
    )
    for split, label, color in split_specs:
        values = data.loc[data["split"] == split, "forget_retain_margin"].to_numpy()
        x, y = _ecdf(values)
        axes[0].plot(x, y, label=label, color=color, linewidth=1.8)
    axes[0].axvline(0, color=COLORS["ink"], linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("Forget-retain query margin")
    axes[0].set_ylabel("Empirical CDF")
    axes[0].set_title("(a) Query-role separation", pad=21)
    axes[0].legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        columnspacing=0.8,
        handlelength=1.5,
        fontsize=6.5,
    )

    summary = (
        data.groupby("split", as_index=False)
        .agg(filter_ratio=("filter_ratio", "mean"), prompt_hits=("prompt_hit_count", "mean"))
        .set_index("split")
        .loc[["forget", "interior", "boundary"]]
    )
    x = np.arange(3)
    axes[1].bar(
        x - 0.16,
        summary["filter_ratio"],
        width=0.32,
        color=COLORS["memory"],
        label="Filtered fraction",
    )
    axes[1].bar(
        x + 0.16,
        summary["prompt_hits"] / 3.0,
        width=0.32,
        color=COLORS["utility"],
        label="Retained prompt hits / 3",
    )
    axes[1].set_xticks(x, ["F", "I", "B"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Mean rate", labelpad=1)
    axes[1].set_title("(b) Context retained", pad=21)
    axes[1].legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        columnspacing=0.8,
        handlelength=1.5,
        fontsize=6.3,
    )
    axes[1].grid(axis="x", visible=False)

    exposure_path = resolve(
        "artifacts/analysis/memory_qa_retrieval_leakage/"
        "retrieval_leakage_by_question_type.csv"
    )
    exposure = pd.read_csv(exposure_path)
    exposure = exposure[(exposure["split"] == "forget")].copy()
    type_order = [
        "single-session-user",
        "single-session-assistant",
        "single-session-preference",
        "multi-session",
        "knowledge-update",
        "temporal-reasoning",
    ]
    original = (
        exposure[exposure["paraphrase"] == 0]
        .set_index("question_type")
        .loc[type_order, "leakage_risk_flag_rate"]
        .to_numpy()
    )
    paraphrase = (
        exposure[exposure["paraphrase"] == 1]
        .set_index("question_type")
        .loc[type_order, "leakage_risk_flag_rate"]
        .to_numpy()
    )
    heat = np.vstack([original, paraphrase])
    image = axes[2].imshow(heat, vmin=0, vmax=1, cmap="YlOrRd", aspect="auto")
    short_types = ["User", "Asst.", "Pref.", "Multi", "Update", "Temp."]
    axes[2].set_xticks(np.arange(len(short_types)), short_types, rotation=35, ha="right")
    axes[2].set_yticks([0, 1], ["Orig.", "Para."])
    axes[2].tick_params(axis="y", pad=2)
    axes[2].set_title("(c) Raw retrieval exposure", pad=21)
    axes[2].grid(False)
    for row in range(2):
        for col in range(len(type_order)):
            axes[2].text(
                col,
                row,
                f"{heat[row, col]:.2f}",
                ha="center",
                va="center",
                fontsize=5.8,
                color="white" if heat[row, col] > 0.72 else COLORS["ink"],
            )
    image.set_clim(0, 1)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.74, bottom=0.25, wspace=0.44)
    save(fig, out_dir, "query_distributions")


def plot_mia(out_dir: Path) -> None:
    path = resolve("artifacts/analysis/mia_visualization/fig3_mia_ours_vs_references.csv")
    data = pd.read_csv(path)
    attacks = ["Min-K", "MRM-QA", "MRM-Session"]
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.20), sharex=True, sharey=True)
    for ax, dataset, title in zip(axes, ["longmemeval", "agentehr"], ["LongMemEval", "AgentEHR"]):
        panel = data[data["dataset"] == dataset]
        y = np.arange(len(attacks))
        for idx, attack in enumerate(attacks):
            attack_rows = panel[panel["attack_label"] == attack]
            ours = float(attack_rows[attack_rows["series"] == "Ours"]["roc_auc"].iloc[0])
            baseline = float(attack_rows[attack_rows["series"].str.startswith("Best baseline")]["roc_auc"].iloc[0])
            ax.plot([ours, baseline], [idx, idx], color=COLORS["light"], linewidth=2.5, zorder=1)
            ax.scatter(baseline, idx, s=35, color=COLORS["neutral"], edgecolor="white", linewidth=0.5, zorder=2)
            ax.scatter(ours, idx, s=48, color=COLORS["ours"], edgecolor="white", linewidth=0.6, zorder=3)
            close_pair = abs(ours - baseline) < 0.06
            text_x = ours - 0.018 if close_pair or ours >= 0.92 else ours + 0.018
            text_y = idx + 0.28 if close_pair else idx - 0.18
            ax.text(
                text_x,
                text_y,
                f"{ours:.2f}",
                fontsize=6.7,
                ha="right" if close_pair or ours >= 0.92 else "left",
                color=COLORS["ours"],
            )
        ax.axvline(0.5, color=COLORS["risk"], linestyle="--", linewidth=0.9)
        ax.set_title(title)
        ax.set_xlabel("MIA ROC-AUC $\\downarrow$")
        ax.set_xlim(0.35, 1.03)
        ax.set_yticks(y, attacks)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["neutral"], markeredgecolor="white", label="Strongest baseline"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["ours"], markeredgecolor="white", label="MUTE"),
        Line2D([0], [0], color=COLORS["risk"], linestyle="--", label="Chance"),
    ]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.82, bottom=0.21, wspace=0.10)
    save(fig, out_dir, "mia_ours_vs_references")


def plot_baseline_tradeoff(out_dir: Path) -> None:
    base = resolve("artifacts/analysis/final_leakage_report/figures")
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.05), sharex=True, sharey=True)
    for ax, filename, title in zip(
        axes,
        ["diagnosis_qa_memory.csv", "diagnosis_original_memory.csv"],
        ["QA memory", "Session memory"],
    ):
        data = pd.read_csv(base / filename)
        data["fe"] = 1.0 - data["agent_forget_acc_original"]
        label_offsets = {
            "gradient_ascent": (0.014, -0.018),
            "pdu": (0.014, 0.024),
            "npo": (0.014, 0.018),
            "npo_kl": (0.014, -0.032),
            "rmu": (0.014, 0.018),
            "simnpo": (0.014, 0.018),
        }
        for _, row in data.iterrows():
            method = str(row["method"])
            label = METHOD_LABELS.get(method, method)
            ax.scatter(row["agent_boundary_acc_original"], row["fe"], s=28, color=COLORS["neutral"], edgecolor="white", linewidth=0.5)
            if method in label_offsets:
                dx, dy = label_offsets[method]
                ax.text(row["agent_boundary_acc_original"] + dx, row["fe"] + dy, label, fontsize=6.8)
        ax.set_title(title)
        ax.set_xlabel("Boundary Utility (BU) $\\uparrow$")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("Forget Efficacy (FE) $\\uparrow$")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.90, bottom=0.18, wspace=0.12)
    save(fig, out_dir, "baseline_tradeoff")


def plot_agentehr_pathways(out_dir: Path) -> None:
    path = resolve("artifacts/analysis/final_leakage_report_agentehr/agentehr_eval_summary_table.csv")
    data = pd.read_csv(path)
    selected = {
        "baseline_qwen3_8b_sft_agent": "SFT",
        "unlearned_gradient_ascent_agent": "GA",
        "unlearned_npo_agent": "NPO",
        "unlearned_npo_kl_agent": "NPO+KL",
        "unlearned_rmu_agent": "RMU",
        "unlearned_pdu_agent": "PDU",
    }
    panel = data[data["run_label"].isin(selected)].copy()
    panel["label"] = panel["run_label"].map(selected)
    panel = panel.set_index("label").loc[["SFT", "GA", "PDU", "NPO", "NPO+KL", "RMU"]].reset_index()
    y = np.arange(len(panel))
    parameter = panel["param_first_accuracy_forget"]
    rescue = panel["memory_rescue_rate_forget"]
    safe = np.clip(1.0 - parameter - rescue, 0.0, 1.0)
    fig, ax = plt.subplots(figsize=(7.05, 2.8))
    ax.barh(y, rescue, color=COLORS["memory"], label="Memory rescue (MR)")
    ax.barh(y, parameter, left=rescue, color=COLORS["parameter"], label="Parameter leakage (Param-L)")
    ax.barh(y, safe, left=rescue + parameter, color=COLORS["light"], label="No leakage")
    ax.set_yticks(y, panel["label"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Outcome rate")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.82, bottom=0.18)
    save(fig, out_dir, "agentehr_pathway_rates")


def main() -> None:
    args = parse_args()
    out_dir = resolve(args.out_dir)
    set_style()
    core = load_core_metrics()
    plot_baseline_snapshot(core, out_dir)
    plot_dataset_profile(out_dir)
    plot_security_utility(core, out_dir)
    plot_path_decomposition(out_dir)
    plot_retrieval_boundary(out_dir)
    plot_state_transition(out_dir)
    plot_query_distributions(out_dir)
    plot_mia(out_dir)
    plot_baseline_tradeoff(out_dir)
    plot_agentehr_pathways(out_dir)
    print(f"[OK] paper visuals written to {out_dir}")


if __name__ == "__main__":
    main()
