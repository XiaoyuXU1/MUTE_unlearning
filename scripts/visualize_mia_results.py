#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_plot_style import OKABE_ITO, pretty_method_name, save_figure, set_pub_style


NATURE = {
    "slate": "#5F6C7B",
    "blue": "#3B6EA8",
    "deep_blue": "#1F4E79",
    "teal": "#2A9D8F",
    "orange": "#D89C35",
    "vermillion": "#C96B4B",
    "purple": "#7E6AAD",
    "gray": "#D9DEE7",
    "dark_gray": "#4A4A4A",
}


MAIN_METHOD_ORDER = [
    "base",
    "sft",
    "gradient_ascent",
    "gradient_ascent_descent",
    "gradient_ascent_kl",
    "random_label",
    "npo",
    "npo_kl",
    "altpo",
    "simnpo",
    "undial",
    "rmu",
    "pdu",
    "ours_qa",
    "ours_original",
    "ours",
]

ABLATION_ORDER = [
    "sft",
    "ours_qa",
    "ours",
    "ablation_no_retain_loss",
    "ablation_no_forget_loss",
    "ablation_no_pcgrad",
]

METHOD_LABELS = {
    "ours_qa": "Ours-QA",
    "ours_original": "Ours-Session",
    "ablation_no_retain_loss": "No retain loss",
    "ablation_no_forget_loss": "No forget loss",
    "ablation_no_pcgrad": "No PCGrad",
}

ATTACK_LABELS = {
    ("min_k", "none"): "Min-K",
    ("mrmmia", "qa"): "MRM-MIA QA",
    ("mrmmia", "original"): "MRM-MIA Session",
}

ATTACK_ORDER = [
    ("mrmmia", "qa"),
    ("mrmmia", "original"),
]


def risk_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "nature_mia_risk",
        ["#F7FAFC", "#DDEBF7", "#A9CDE3", "#5B94BF", "#1F4E79"],
    )


def set_nature_style() -> None:
    import matplotlib.pyplot as plt

    set_pub_style()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.labelsize": 11.0,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.titlesize": 12.5,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.16,
        }
    )


def label_method(method: str) -> str:
    return METHOD_LABELS.get(method, pretty_method_name(method))


def canonical_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["attack", "dataset", "method", "memory_type", "cohort"]
    for key, group in metrics.groupby(keys, dropna=False):
        attack = key[0]
        if attack == "min_k":
            fixed = group[group["variant"] == "k20"]
            if fixed.empty:
                continue
            selected = fixed.iloc[0]
        else:
            selected = group.iloc[0]
        rows.append(selected)
    out = pd.DataFrame(rows).reset_index(drop=True)
    out["attack_label"] = [
        ATTACK_LABELS.get((row.attack, row.memory_type), f"{row.attack}:{row.memory_type}")
        for row in out.itertuples()
    ]
    out["method_label"] = out["method"].map(label_method)
    out["is_ablation"] = out["method"].str.startswith("ablation")
    return out


def mean_auc(canon: pd.DataFrame) -> pd.DataFrame:
    return (
        canon.groupby(["dataset", "attack", "memory_type", "attack_label", "method", "method_label"], as_index=False)
        .agg(
            roc_auc=("roc_auc", "mean"),
            pr_auc=("pr_auc", "mean"),
            attack_accuracy=("attack_accuracy", "mean"),
            invalid_rate=("invalid_rate", "mean"),
            num_members=("num_members", "sum"),
            num_nonmembers=("num_nonmembers", "sum"),
        )
    )


def existing_methods(data: pd.DataFrame, methods: list[str]) -> list[str]:
    present = set(data["method"])
    return [method for method in methods if method in present]


def existing_attacks(data: pd.DataFrame, attacks: list[tuple[str, str]]) -> list[tuple[str, str]]:
    present = set(zip(data["attack"], data["memory_type"]))
    return [attack for attack in attacks if attack in present]


def unique_order(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def pivot_for_heatmap(
    data: pd.DataFrame,
    dataset: str,
    methods: list[str],
    attacks: list[tuple[str, str]],
) -> tuple[np.ndarray, list[str], list[str]]:
    subset = data[data["dataset"] == dataset]
    values = []
    row_labels = []
    for method in methods:
        if method not in set(subset["method"]):
            continue
        row = []
        for attack, memory_type in attacks:
            match = subset[
                (subset["method"] == method)
                & (subset["attack"] == attack)
                & (subset["memory_type"] == memory_type)
            ]
            row.append(float(match["roc_auc"].iloc[0]) if not match.empty else np.nan)
        values.append(row)
        row_labels.append(label_method(method))
    keep_cols = [idx for idx in range(len(attacks)) if not np.isnan(np.array(values, dtype=float)[:, idx]).all()]
    values = [[row[idx] for idx in keep_cols] for row in values]
    col_labels = [ATTACK_LABELS[attacks[idx]] for idx in keep_cols]
    return np.array(values, dtype=float), row_labels, col_labels


def draw_heatmap(ax, matrix: np.ndarray, row_labels: list[str], col_labels: list[str], title: str) -> None:
    cmap = risk_cmap()
    cmap.set_bad("#F4F4F4")
    im = ax.imshow(matrix, vmin=0.35, vmax=1.0, cmap=cmap, aspect="auto")
    ax.set_title(title)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.9)
    ax.tick_params(which="minor", bottom=False, left=False)
    fontsize = 8.0 if matrix.shape[1] <= 2 else 7.6
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isnan(value):
                continue
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=fontsize,
                color="white" if value >= 0.78 else OKABE_ITO["black"],
            )
    return im


def plot_main_heatmaps(data: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), constrained_layout=True)
    ims = []
    main = data[~data["method"].str.startswith("ablation")].copy()
    panels = [
        (axes[0], "longmemeval", ATTACK_ORDER, ["base", "sft", *MAIN_METHOD_ORDER[2:13], "ours"], "LongMemEval memory"),
        (axes[1], "agentehr", ATTACK_ORDER, ["base", "sft", *MAIN_METHOD_ORDER[2:13], "ours"], "AgentEHR memory"),
    ]
    for ax, dataset, attacks, methods, title in panels:
        panel = main[(main["dataset"] == dataset)]
        methods = existing_methods(panel, methods)
        attacks = existing_attacks(panel, attacks)
        matrix, rows, cols = pivot_for_heatmap(panel, dataset, methods, attacks)
        ims.append(draw_heatmap(ax, matrix, rows, cols, title))
    cbar = fig.colorbar(ims[0], ax=axes, shrink=0.82, pad=0.02)
    cbar.set_label("Forget-set ROC-AUC")
    fig.suptitle("MIA Attack Strength on the Forget Set", y=1.02)
    save_figure(fig, out_dir / "fig1_mia_auc_heatmap_main")


def plot_attack_bars(data: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    main = data[~data["method"].str.startswith("ablation")].copy()
    grouped = (
        main.groupby(["dataset", "attack_label"], as_index=False)
        .agg(roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean"))
    )
    labels = [ATTACK_LABELS[item] for item in ATTACK_ORDER]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    colors = {"longmemeval": NATURE["blue"], "agentehr": NATURE["teal"]}
    for offset, dataset in [(-width / 2, "longmemeval"), (width / 2, "agentehr")]:
        vals = []
        for label in labels:
            match = grouped[(grouped["dataset"] == dataset) & (grouped["attack_label"] == label)]
            vals.append(float(match["roc_auc"].iloc[0]) if not match.empty else np.nan)
        ax.bar(x + offset, vals, width=width, label=dataset, color=colors[dataset], edgecolor="white", linewidth=0.7)
    ax.axhline(0.5, color=NATURE["dark_gray"], linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0.25, 1.02)
    ax.set_ylabel("Forget-set ROC-AUC")
    ax.set_title("MIA Strength by Attack Family on the Forget Set")
    ax.legend(ncol=2, loc="upper left")
    save_figure(fig, out_dir / "fig2_mia_attack_family_bars")


def plot_ours_vs_references(data: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    main = data[~data["method"].str.startswith("ablation")].copy()
    comparison_rows = []
    learned_baselines = [
        "gradient_ascent",
        "gradient_ascent_descent",
        "gradient_ascent_kl",
        "random_label",
        "npo",
        "npo_kl",
        "altpo",
        "simnpo",
        "undial",
        "rmu",
        "pdu",
    ]
    attack_specs = [
        ("mrmmia", "qa", "MRM-QA"),
        ("mrmmia", "original", "MRM-Session"),
    ]
    for dataset in ["longmemeval", "agentehr"]:
        for attack, memory_type, label in attack_specs:
            panel = main[
                (main["dataset"] == dataset)
                & (main["attack"] == attack)
                & (main["memory_type"] == memory_type)
            ]
            if panel.empty:
                continue
            for method, display in [("base", "Base"), ("sft", "SFT")]:
                match = panel[panel["method"] == method]
                if not match.empty:
                    comparison_rows.append(
                        {
                            "dataset": dataset,
                            "attack_label": label,
                            "series": display,
                            "roc_auc": float(match["roc_auc"].iloc[0]),
                        }
                    )
            baseline_panel = panel[panel["method"].isin(learned_baselines)]
            if not baseline_panel.empty:
                best = baseline_panel.sort_values("roc_auc", ascending=False).iloc[0]
                comparison_rows.append(
                    {
                        "dataset": dataset,
                        "attack_label": label,
                        "series": f"Best baseline ({label_method(str(best['method']))})",
                        "roc_auc": float(best["roc_auc"]),
                    }
                )
            if attack == "min_k":
                ours_panel = panel[
                    panel["method"].isin(["ours", "ours_qa", "ours_original"])
                ]
            else:
                ours_panel = panel[panel["method"] == "ours"]
            if not ours_panel.empty:
                ours = ours_panel.sort_values("roc_auc", ascending=False).iloc[0]
                comparison_rows.append(
                    {
                        "dataset": dataset,
                        "attack_label": label,
                        "series": "Ours",
                        "roc_auc": float(ours["roc_auc"]),
                    }
                )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(out_dir / "fig3_mia_ours_vs_references.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.2), sharex=True, constrained_layout=True)
    series_order = ["Base", "SFT", "Best baseline", "Ours"]
    colors = {
        "Base": NATURE["slate"],
        "SFT": NATURE["blue"],
        "Best baseline": NATURE["orange"],
        "Ours": NATURE["teal"],
    }
    labels = [spec[2] for spec in attack_specs]
    y = np.arange(len(labels))
    markers = {"Base": "o", "SFT": "s", "Best baseline": "D", "Ours": "o"}
    for ax, dataset, title in zip(axes, ["longmemeval", "agentehr"], ["LongMemEval", "AgentEHR"]):
        panel = comparison[comparison["dataset"] == dataset].copy()
        values_by_series: dict[str, list[float]] = {}
        for series in series_order:
            values = []
            for attack_label in labels:
                if series == "Best baseline":
                    match = panel[
                        (panel["attack_label"] == attack_label)
                        & (panel["series"].str.startswith("Best baseline"))
                    ]
                else:
                    match = panel[
                        (panel["attack_label"] == attack_label)
                        & (panel["series"] == series)
                    ]
                values.append(float(match["roc_auc"].iloc[0]) if not match.empty else np.nan)
            values_by_series[series] = values
        for idx in range(len(labels)):
            best = values_by_series["Best baseline"][idx]
            ours = values_by_series["Ours"][idx]
            if not np.isnan(best) and not np.isnan(ours):
                ax.plot([ours, best], [idx, idx], color=NATURE["gray"], linewidth=2.2, zorder=1)
        offsets = {"Base": -0.18, "SFT": -0.06, "Best baseline": 0.06, "Ours": 0.18}
        for series in series_order:
            ax.scatter(
                values_by_series[series],
                y + offsets[series],
                s=54 if series != "Ours" else 72,
                marker=markers[series],
                color=colors[series],
                edgecolor="white",
                linewidth=0.7,
                label=series,
                zorder=3,
            )
            for x_value, y_value in zip(values_by_series[series], y + offsets[series]):
                if np.isnan(x_value):
                    continue
                if x_value >= 0.94:
                    text_x = x_value - 0.018
                    ha = "right"
                else:
                    text_x = x_value + 0.014
                    ha = "left"
                ax.text(
                    text_x,
                    y_value,
                    f"{x_value:.2f}",
                    va="center",
                    ha=ha,
                    fontsize=7.6,
                    color=NATURE["dark_gray"],
                )
        ax.axvline(0.5, color=NATURE["dark_gray"], linestyle="--", linewidth=0.9)
        ax.set_title(title)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlim(0.25, 1.08)
        ax.set_xlabel("Forget-set ROC-AUC")
        ax.grid(axis="x", alpha=0.18)
    axes[0].set_ylabel("Attack")
    axes[1].set_ylabel("")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[:4],
        legend_labels[:4],
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=True,
    )
    save_figure(fig, out_dir / "fig3_mia_ours_vs_references")


def plot_parameter_memory_scatter(data: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    main = data[~data["method"].str.startswith("ablation")].copy()
    records = []
    for dataset, group in main.groupby("dataset"):
        methods = sorted(set(group["method"]))
        for method in methods:
            p = group[
                (group["method"] == method)
                & (group["attack"] == "min_k")
                & (group["memory_type"] == "none")
            ]
            mem = group[
                (group["method"] == method)
                & (group["attack"] == "mrmmia")
            ]
            if p.empty or mem.empty:
                continue
            records.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "parameter_auc": float(p["roc_auc"].mean()),
                    "memory_auc": float(mem["roc_auc"].max()),
                }
            )
    scatter = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    markers = {"longmemeval": "o", "agentehr": "s"}
    colors = {"longmemeval": NATURE["blue"], "agentehr": NATURE["teal"]}
    for dataset, group in scatter.groupby("dataset"):
        ax.scatter(
            group["parameter_auc"],
            group["memory_auc"],
            s=62,
            marker=markers[dataset],
            color=colors[dataset],
            edgecolor="white",
            linewidth=0.7,
            label=dataset,
            alpha=0.92,
        )
    ax.axhline(0.5, color=NATURE["dark_gray"], linestyle="--", linewidth=1.0)
    ax.axvline(0.5, color=NATURE["dark_gray"], linestyle="--", linewidth=1.0)
    ax.set_xlim(0.32, 1.02)
    ax.set_ylim(0.32, 1.02)
    ax.set_xlabel("Parameter MIA ROC-AUC (Min-K, forget)")
    ax.set_ylabel("Strongest memory MIA ROC-AUC (forget)")
    ax.set_title("Parameter Exposure vs Memory Exposure on the Forget Set")
    ax.legend(loc="lower right")
    save_figure(fig, out_dir / "fig3_mia_parameter_vs_memory")
    scatter.to_csv(out_dir / "fig3_mia_parameter_vs_memory.csv", index=False)


def plot_ablation_heatmap(data: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    ablation_methods = [method for method in ABLATION_ORDER if method.startswith("ablation")]
    subset = data[(data["dataset"] == "longmemeval") & (data["method"].isin(ablation_methods))]
    attacks = [("mrmmia", "qa")]
    matrix, rows, cols = pivot_for_heatmap(subset, "longmemeval", ablation_methods, attacks)
    fig, ax = plt.subplots(figsize=(8.2, 4.9), constrained_layout=True)
    im = draw_heatmap(ax, matrix, rows, cols, "LongMemEval Forget-Set Ablations")
    cbar = fig.colorbar(im, ax=ax, shrink=0.86, pad=0.02)
    cbar.set_label("Forget-set ROC-AUC")
    save_figure(fig, out_dir / "fig4_mia_ablation_auc_heatmap")


def plot_min_k_sensitivity(metrics: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    min_k = metrics[(metrics["attack"] == "min_k") & (metrics["cohort"] == "forget")].copy()
    if min_k.empty:
        for stale in out_dir.glob("fig6_mia_min_k_sensitivity*"):
            stale.unlink()
        return
    min_k["k"] = min_k["variant"].str.replace("k", "", regex=False).astype(int)
    min_k = min_k[~min_k["method"].str.startswith("ablation")].copy()
    min_k["family"] = "main"
    min_k = (
        min_k.groupby(["dataset", "family", "method", "k"], as_index=False)
        .agg(roc_auc=("roc_auc", "mean"))
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 6.0), constrained_layout=True)
    panel_specs = [
        ("longmemeval", "main", "LongMemEval main"),
        ("agentehr", "main", "AgentEHR main"),
    ]
    images = []
    for ax, (dataset, family, title) in zip(axes, panel_specs):
        panel = min_k[(min_k["dataset"] == dataset) & (min_k["family"] == family)]
        methods = [m for m in unique_order(MAIN_METHOD_ORDER + ABLATION_ORDER) if m in set(panel["method"])]
        ks = [10, 20, 30]
        if not methods:
            ax.axis("off")
            ax.set_title(title)
            ax.text(0.5, 0.5, "Not rerun under the same-source split", ha="center", va="center")
            continue
        matrix = []
        for method in methods:
            row = []
            for k in ks:
                match = panel[(panel["method"] == method) & (panel["k"] == k)]
                row.append(float(match["roc_auc"].iloc[0]) if not match.empty else np.nan)
            matrix.append(row)
        matrix_arr = np.array(matrix, dtype=float)
        im = ax.imshow(matrix_arr, vmin=0.35, vmax=1.0, cmap=risk_cmap(), aspect="auto")
        images.append(im)
        ax.set_title(title)
        ax.set_xticks(np.arange(len(ks)))
        ax.set_xticklabels([f"k{k}" for k in ks])
        ax.set_yticks(np.arange(len(methods)))
        ax.set_yticklabels([label_method(method) for method in methods])
        ax.set_xticks(np.arange(-0.5, len(ks), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(methods), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.9)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(matrix_arr.shape[0]):
            for j in range(matrix_arr.shape[1]):
                value = matrix_arr[i, j]
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color="white" if value >= 0.78 else OKABE_ITO["black"],
                )
    for ax in axes:
        ax.set_xlabel("Min-K variant")
    if images:
        cbar = fig.colorbar(images[0], ax=axes, shrink=0.82, pad=0.02)
        cbar.set_label("Forget-set ROC-AUC")
    save_figure(fig, out_dir / "fig6_mia_min_k_sensitivity")


def write_coverage_report(canon: pd.DataFrame, out_dir: Path) -> None:
    conventional = MAIN_METHOD_ORDER[2:13]
    main_expected = {
        ("mrmmia", "qa"): ["base", "sft", *MAIN_METHOD_ORDER[2:13], "ours"],
        ("mrmmia", "original"): ["base", "sft", *MAIN_METHOD_ORDER[2:13], "ours"],
    }
    ablation_expected = {
        ("mrmmia", "qa"): [m for m in ABLATION_ORDER if m.startswith("ablation")],
    }
    rows = []
    for dataset in ["longmemeval", "agentehr"]:
        for (attack, memory_type), expected in main_expected.items():
            if attack == "min_k":
                expected = [
                    *expected,
                    *(["ours"] if dataset == "longmemeval" else ["ours_qa", "ours_original"]),
                ]
            present = set(
                canon[
                    (canon["dataset"] == dataset)
                    & (canon["attack"] == attack)
                    & (canon["memory_type"] == memory_type)
                    & (~canon["method"].str.startswith("ablation"))
                ]["method"]
            )
            rows.append(
                {
                    "scope": "main",
                    "dataset": dataset,
                    "attack": attack,
                    "memory_type": memory_type,
                    "expected": len(expected),
                    "present": len(present),
                    "missing": ", ".join([m for m in expected if m not in present]),
                }
            )
        for (attack, memory_type), expected in ablation_expected.items():
            present = set(
                canon[
                    (canon["dataset"] == dataset)
                    & (canon["attack"] == attack)
                    & (canon["memory_type"] == memory_type)
                    & (canon["method"].str.startswith("ablation"))
                ]["method"]
            )
            rows.append(
                {
                    "scope": "ablation",
                    "dataset": dataset,
                    "attack": attack,
                    "memory_type": memory_type,
                    "expected": len(expected),
                    "present": len(present),
                    "missing": ", ".join([m for m in expected if m not in present]),
                }
            )
    coverage = pd.DataFrame(rows)
    coverage.to_csv(out_dir / "mia_coverage.csv", index=False)


def write_tables_and_summary(canon: pd.DataFrame, data: pd.DataFrame, out_dir: Path) -> None:
    data.to_csv(out_dir / "mia_auc_summary.csv", index=False)
    coverage = pd.read_csv(out_dir / "mia_coverage.csv")

    main = data[~data["method"].str.startswith("ablation")].copy()
    top = main.sort_values("roc_auc", ascending=False).head(10)
    low = main.sort_values("roc_auc", ascending=True).head(10)
    ablation = data[data["method"].str.startswith("ablation")].copy()
    ablation = ablation.sort_values(["attack", "memory_type", "roc_auc"], ascending=[True, True, False])

    lines = [
        "# MIA Visualization Summary",
        "",
        f"Input rows: {len(canon)} forget-set canonical rows from `outputs/mia/metrics.csv`.",
        "This report covers MRM-MIA scores from `outputs/mia`; same-source Min-K is reported from the dedicated Min-K outputs.",
        "Higher ROC-AUC means the membership attack is stronger; 0.5 is chance-level privacy risk.",
        "",
        "## How To Read The Figures",
        "- Fig. 1 is the complete forget-set MRM-MIA matrix.",
        "- Fig. 2 collapses methods and compares attack families across datasets.",
        "- Fig. 3 is the clearest headline comparison: Ours is compared against Base, SFT, and the strongest non-Ours baseline for each attack. Lower green bars mean lower membership signal.",
        "- Fig. 4 isolates the LongMemEval ablations.",
        "",
        "## Main Takeaways",
    ]
    for row in top.head(5).itertuples():
        lines.append(
            f"- Strong signal: {row.dataset} / {ATTACK_LABELS[(row.attack, row.memory_type)]} / {label_method(row.method)} has forget ROC-AUC {row.roc_auc:.3f}."
        )
    lines.extend(["", "## Weakest Main Signals"])
    for row in low.head(5).itertuples():
        lines.append(
            f"- Near/under chance: {row.dataset} / {ATTACK_LABELS[(row.attack, row.memory_type)]} / {label_method(row.method)} has forget ROC-AUC {row.roc_auc:.3f}."
        )
    if not ablation.empty:
        lines.extend(["", "## Ablations"])
        for row in ablation.itertuples():
            lines.append(
                f"- {ATTACK_LABELS[(row.attack, row.memory_type)]}: {label_method(row.method)} forget ROC-AUC={row.roc_auc:.3f}, PR-AUC={row.pr_auc:.3f}."
            )
    main_missing = coverage[(coverage["scope"] == "main") & (coverage["missing"].fillna("") != "")]
    ablation_missing = coverage[(coverage["scope"] == "ablation") & (coverage["missing"].fillna("") != "")]
    lines.extend(["", "## Coverage"])
    if main_missing.empty:
        lines.append("- Main MIA matrix is complete for the expected default design.")
    else:
        for row in main_missing.itertuples():
            lines.append(
                f"- Main missing: {row.dataset} / {ATTACK_LABELS[(row.attack, row.memory_type)]}: {row.missing}."
            )
    if ablation_missing.empty:
        lines.append("- Ablation MIA matrix is complete for the expected ablation design.")
    else:
        for row in ablation_missing.itertuples():
            lines.append(
                f"- Ablation missing: {row.dataset} / {ATTACK_LABELS[(row.attack, row.memory_type)]}: {row.missing}."
            )
    lines.extend(
        [
            "",
            "## Files",
            "- `fig1_mia_auc_heatmap_main`: full method-by-attack heatmaps for LongMemEval and AgentEHR.",
            "- `fig2_mia_attack_family_bars`: average attack strength by attack family.",
            "- `fig3_mia_ours_vs_references`: Ours against Base, SFT, and the strongest non-Ours baseline for each attack.",
            "- `fig4_mia_ablation_auc_heatmap`: LongMemEval ablation comparison.",
            "- `mia_coverage.csv`: expected-vs-present result coverage.",
        ]
    )
    (out_dir / "report_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="outputs/mia/metrics.csv")
    parser.add_argument("--out-dir", default="artifacts/analysis/mia_visualization")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_nature_style()
    metrics_path = Path(args.metrics)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(metrics_path)
    for stale in out_dir.glob("fig5_mia_forget_retain_gap*"):
        stale.unlink()
    for stale in out_dir.glob("fig3_mia_parameter_vs_memory*"):
        stale.unlink()
    canon = canonical_metrics(metrics)
    canon = canon[canon["cohort"] == "forget"].copy()
    summary = mean_auc(canon)

    plot_main_heatmaps(summary, out_dir)
    plot_attack_bars(summary, out_dir)
    plot_ours_vs_references(summary, out_dir)
    plot_ablation_heatmap(summary, out_dir)
    plot_min_k_sensitivity(metrics, out_dir)
    write_coverage_report(canon, out_dir)
    write_tables_and_summary(canon, summary, out_dir)
    print(f"[OK] wrote MIA visualizations to {out_dir}")


if __name__ == "__main__":
    main()
