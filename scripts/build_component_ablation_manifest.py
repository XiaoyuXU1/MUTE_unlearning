#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ABLATIONS = [
    {
        "variant": "no_retain_loss",
        "retain_loss": 0,
        "forget_loss": 1,
        "pcgrad": 1,
        "required_action": "train_and_evaluate",
        "definition": "Run the full pipeline with the retain objective disabled.",
    },
    {
        "variant": "no_forget_loss",
        "retain_loss": 1,
        "forget_loss": 0,
        "pcgrad": 1,
        "required_action": "train_and_evaluate",
        "definition": "Run the full pipeline with the forget objective disabled.",
    },
    {
        "variant": "no_pcgrad",
        "retain_loss": 1,
        "forget_loss": 1,
        "pcgrad": 0,
        "required_action": "train_and_evaluate",
        "definition": "Run the full pipeline with weighted-sum multi-objective optimization.",
    },
    {
        "variant": "full",
        "retain_loss": 1,
        "forget_loss": 1,
        "pcgrad": 1,
        "required_action": "available",
        "definition": "Current ours_qa_v1 checkpoint with boundary-controlled evaluation.",
    },
]


def main() -> None:
    out_dir = ROOT / "artifacts/analysis/component_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_roots = {
        path.parent.parent.parent.name
        for path in (ROOT / "artifacts/agent_unlearning").glob("*/checkpoints/final/adapter_config.json")
    }
    rows = []
    for ablation in ABLATIONS:
        available = int(
            (ablation["variant"] == "full" and "ours_qa_v1" in checkpoint_roots)
            or (ablation["variant"] in checkpoint_roots)
        )
        rows.append({**ablation, "result_available": available})
    with (out_dir / "ablation_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "ablation_manifest.json").write_text(
        json.dumps(rows, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] ablation manifest: {out_dir / 'ablation_manifest.csv'}")


if __name__ == "__main__":
    main()
