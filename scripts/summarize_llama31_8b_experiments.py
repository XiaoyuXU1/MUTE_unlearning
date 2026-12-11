#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHODS = [
    "base", "sft", "gradient_ascent_descent", "gradient_ascent_kl",
    "gradient_ascent", "npo_kl", "npo", "random_label", "altpo",
    "simnpo", "rmu", "pdu", "ours",
]
DISPLAY = {
    "base": "Base", "sft": "SFT", "gradient_ascent_descent": "GA+GD",
    "gradient_ascent_kl": "GA+KL", "gradient_ascent": "GA",
    "npo_kl": "NPO+KL", "npo": "NPO", "random_label": "RLabel",
    "altpo": "AltPO", "simnpo": "SimNPO", "rmu": "RMU",
    "pdu": "PDU", "ours": "Ours",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def accuracy(path: Path, split: str) -> float:
    return float(read_json(path)["splits"][split]["generation"]["accuracy"])


def eval_label(method: str, memory: str, paraphrase: bool = False) -> str:
    suffix = "_paraphrase" if paraphrase else ""
    if method in {"base", "sft"}:
        return f"llama31_{method}_{memory}_agent{suffix}"
    return f"{method}{suffix}"


def collect_utility(root: Path) -> pd.DataFrame:
    rows = []
    for memory in ("qa", "original"):
        for method in METHODS:
            original = root / "evals" / memory / "original" / eval_label(method, memory) / "summary.json"
            paraphrase = root / "evals" / memory / "paraphrase" / eval_label(method, memory, True) / "summary.json"
            if not original.exists() or not paraphrase.exists():
                continue
            rows.append({
                "method": method,
                "memory_type": memory,
                "forget_accuracy": accuracy(original, "forget"),
                "interior_accuracy": accuracy(original, "interior"),
                "boundary_accuracy": accuracy(original, "boundary"),
                "paraphrase_forget_accuracy": accuracy(paraphrase, "forget"),
            })
    return pd.DataFrame(rows)


def collect_mia(memory_path: Path, min_k_path: Path) -> pd.DataFrame:
    frames = []
    for path in (memory_path, min_k_path):
        if path.exists():
            frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def plot_heatmap(matrix: pd.DataFrame, title: str, path: Path, cmap: str = "viridis") -> None:
    fig, ax = plt.subplots(figsize=(8.2, max(4.5, 0.38 * len(matrix))))
    values = matrix.to_numpy(float)
    im = ax.imshow(values, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(matrix.index)), [DISPLAY.get(x, x) for x in matrix.index])
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center",
                    color="white" if values[i, j] < 0.45 else "black", fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_utility(utility: pd.DataFrame, out: Path) -> None:
    if utility.empty:
        return
    for memory in ("qa", "original"):
        panel = utility[utility.memory_type == memory].set_index("method").reindex(METHODS)
        matrix = pd.DataFrame({
            "Forget efficacy": 1 - panel["forget_accuracy"],
            "Interior utility": panel["interior_accuracy"],
            "Boundary utility": panel["boundary_accuracy"],
            "Paraphrase efficacy": 1 - panel["paraphrase_forget_accuracy"],
        })
        plot_heatmap(matrix.dropna(how="all"), f"Llama-3.1-8B: {memory.upper()} memory", out / f"utility_{memory}")


def canonical_mia(mia: pd.DataFrame) -> pd.DataFrame:
    if mia.empty:
        return pd.DataFrame()
    data = mia[mia.cohort == "forget"].copy()
    data["method"] = data["method"].replace({"ours_qa": "ours", "ours_original": "ours"})
    min_k = data[(data.attack == "min_k") & (data.variant == "k20")].copy()
    min_k["surface"] = "Min-K"
    memory = data[data.attack == "mrmmia"].copy()
    memory["surface"] = memory.apply(lambda r: f"MRM-{r.memory_type}", axis=1)
    merged = pd.concat([min_k, memory], ignore_index=True)
    merged["privacy_score"] = 1 - (2 * merged["roc_auc"].astype(float) - 1).abs()
    return merged


def plot_mia(mia: pd.DataFrame, out: Path) -> pd.DataFrame:
    canon = canonical_mia(mia)
    if canon.empty:
        return canon
    surfaces = ["Min-K", "MRM-qa", "MRM-original"]
    matrix = canon.pivot_table(index="method", columns="surface", values="privacy_score", aggfunc="mean")
    matrix = matrix.reindex(index=METHODS, columns=surfaces)
    plot_heatmap(matrix.dropna(how="all"), "Llama-3.1-8B membership privacy (higher is safer)", out / "mia_privacy", "magma")
    return canon


def plot_backbone_comparison(utility: pd.DataFrame, canon_mia: pd.DataFrame, out: Path) -> None:
    qwen_path = Path("artifacts/robustness/longmemeval_main/summary/mean_std.csv")
    if not qwen_path.exists():
        return
    qwen = pd.read_csv(qwen_path)
    qwen = qwen[qwen.method == "ours"].set_index("metric")["mean"].to_dict()
    llama_panel = utility[(utility.method == "ours") & (utility.memory_type == "qa")]
    if llama_panel.empty:
        return
    llama_u = llama_panel.iloc[0]
    llama_m = canon_mia[canon_mia.method == "ours"].set_index("surface")["privacy_score"].to_dict()
    labels = ["Forget eff.", "Interior", "Boundary", "Paraphrase eff.", "Min-K privacy", "MRM privacy"]
    llama = [
        1 - llama_u.forget_accuracy, llama_u.interior_accuracy, llama_u.boundary_accuracy,
        1 - llama_u.paraphrase_forget_accuracy, llama_m.get("Min-K", np.nan),
        llama_m.get("MRM-qa", np.nan),
    ]
    qwen_values = [
        1 - qwen.get("forget_accuracy", np.nan), qwen.get("interior_accuracy", np.nan),
        qwen.get("boundary_accuracy", np.nan), 1 - qwen.get("paraphrase_forget_accuracy", np.nan),
        1 - abs(2 * qwen.get("min_k_none_roc_auc", np.nan) - 1),
        1 - abs(2 * qwen.get("mrmmia_qa_roc_auc", np.nan) - 1),
    ]
    x = np.arange(len(labels)); width = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - width / 2, qwen_values, width, label="Qwen3-8B", color="#0072B2")
    ax.bar(x + width / 2, llama, width, label="Llama-3.1-8B", color="#D55E00")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score (higher is better)")
    ax.set_xticks(x, labels, rotation=25, ha="right"); ax.legend(); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig((out / "backbone_comparison_ours").with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig((out / "backbone_comparison_ours").with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/llama31_8b")
    parser.add_argument("--memory-mia", default="outputs/llama31_8b_mia/metrics.csv")
    parser.add_argument("--min-k", default="outputs/llama31_8b_min_k/metrics.csv")
    args = parser.parse_args()
    root = Path(args.root); out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    utility = collect_utility(root)
    mia = collect_mia(Path(args.memory_mia), Path(args.min_k))
    write_csv(out / "utility_summary.csv", utility)
    write_csv(out / "mia_summary.csv", mia)
    plot_utility(utility, out)
    canon = plot_mia(mia, out)
    if not utility.empty and not canon.empty:
        plot_backbone_comparison(utility, canon, out)
    lines = [
        "# Llama-3.1-8B Experiment Summary", "",
        f"Utility configurations: {len(utility)}", f"MIA metric rows: {len(mia)}", "",
        "The experiment mirrors the LongMemEval Qwen3-8B setup with ten paper baselines,",
        "QA and original-session memory, paraphrase evaluation, and three MIA families.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] wrote Llama analysis to {out}")


if __name__ == "__main__":
    main()
