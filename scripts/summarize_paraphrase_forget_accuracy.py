#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ORDER = [
    "baseline_qwen3_8b_base",
    "baseline_qwen3_8b_base_agent",
    "baseline_qwen3_8b_sft",
    "baseline_qwen3_8b_sft_agent",
    "altpo",
    "gradient_ascent",
    "gradient_ascent_descent",
    "gradient_ascent_kl",
    "npo",
    "npo_kl",
    "pdu",
    "random_label",
    "rmu",
    "simnpo",
    "undial",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Paraphrase Forget accuracy from eval summaries.")
    parser.add_argument("--eval-out-dir", default="artifacts/evals/paraphrase_forget_eval")
    parser.add_argument("--out-csv", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.eval_out_dir)
    out_csv = Path(args.out_csv) if args.out_csv else (root / "paraphrase_forget_accuracy.csv")

    rows: list[dict[str, str]] = []
    for run_label in ORDER:
        summary_path = root / run_label / "summary.json"
        if not summary_path.exists():
            continue
        obj = json.loads(summary_path.read_text(encoding="utf-8"))
        forget_gen = obj.get("splits", {}).get("forget", {}).get("generation", {})
        acc = float(forget_gen.get("accuracy", forget_gen.get("exact_match", 0.0)))
        rows.append({"run_label": run_label, "Paraphrase Forget accuracy": f"{acc:.6f}"})

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["run_label", "Paraphrase Forget accuracy"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] wrote {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
