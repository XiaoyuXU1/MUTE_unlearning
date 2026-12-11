#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path


METHODS = [
    "gradient_ascent_descent", "gradient_ascent_kl", "gradient_ascent",
    "npo_kl", "npo", "random_label", "altpo", "simnpo", "rmu", "pdu",
]


def main() -> None:
    root = Path("artifacts/llama31_8b")
    missing: list[str] = []
    expected_adapters = [root / "checkpoints/sft/final/adapter_model.safetensors"]
    expected_adapters += [root / "checkpoints/unlearn_methods" / m / "final/adapter_model.safetensors" for m in METHODS]
    expected_adapters += [
        root / "agent_unlearning/ours_qa/checkpoints/final/adapter_model.safetensors",
        root / "agent_unlearning/ours_original/checkpoints/final/adapter_model.safetensors",
    ]
    for path in expected_adapters:
        if not path.exists():
            missing.append(str(path))

    expected_eval = [
        root / "evals/parameter/original/llama31_base/summary.json",
        root / "evals/parameter/original/llama31_sft/summary.json",
        root / "evals/parameter/paraphrase/llama31_base_paraphrase/summary.json",
        root / "evals/parameter/paraphrase/llama31_sft_paraphrase/summary.json",
    ]
    for memory in ("qa", "original"):
        for method in ("base", "sft"):
            expected_eval += [
                root / f"evals/{memory}/original/llama31_{method}_{memory}_agent/summary.json",
                root / f"evals/{memory}/paraphrase/llama31_{method}_{memory}_agent_paraphrase/summary.json",
            ]
        for method in [*METHODS, "ours"]:
            expected_eval += [
                root / f"evals/{memory}/original/{method}/summary.json",
                root / f"evals/{memory}/paraphrase/{method}_paraphrase/summary.json",
            ]
    for path in expected_eval:
        if not path.exists():
            missing.append(str(path))

    row_checks = {}
    for name, path, expected in [
        ("memory_mia", Path("outputs/llama31_8b_mia/metrics.csv"), 104),
        ("same_source_min_k", Path("outputs/llama31_8b_min_k/metrics.csv"), 84),
    ]:
        rows = list(csv.DictReader(path.open(newline=""))) if path.exists() else []
        row_checks[name] = {"actual": len(rows), "expected": expected}
        if len(rows) != expected:
            missing.append(f"{path}: expected {expected} rows, found {len(rows)}")

    analysis_files = [
        root / "analysis/utility_summary.csv", root / "analysis/mia_summary.csv",
        root / "analysis/utility_qa.png", root / "analysis/utility_original.png",
        root / "analysis/mia_privacy.png", root / "analysis/backbone_comparison_ours.png",
        root / "analysis/report.md",
    ]
    for path in analysis_files:
        if not path.exists():
            missing.append(str(path))

    report = {
        "model": "meta-llama/Llama-3.1-8B",
        "expected_main_adapters": len(expected_adapters),
        "expected_evaluation_summaries": len(expected_eval),
        "mia_rows": row_checks,
        "complete": not missing,
        "missing": missing,
    }
    output = root / "analysis/completion_manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
