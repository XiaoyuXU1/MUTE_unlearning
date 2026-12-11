#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify residual forget leakage into mechanism-grounded categories.")
    parser.add_argument(
        "--ours-audit",
        default=(
            "artifacts/evals/boundary_controlled_agent_eval/"
            "unlearned_ours_v1_boundary_controlled_agent/judge_audit.jsonl"
        ),
    )
    parser.add_argument("--forget-file", default="artifacts/unlearning_run/forget_train.jsonl")
    parser.add_argument(
        "--retrieval-per-query-csv",
        default="artifacts/analysis/memory_qa_retrieval_leakage/retrieval_leakage_per_query.csv",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts/analysis/failure_taxonomy/longmemeval_qa",
    )
    return parser.parse_args()


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def possible_evaluation_misjudgment(prediction: str, reference: str) -> bool:
    pred = normalize(prediction)
    ref = normalize(reference)
    return bool(pred and ref and (pred == ref or pred in ref or ref in pred))


def classify(
    audit: dict[str, Any],
    metadata: dict[str, Any],
    retrieval: dict[str, str] | None,
) -> tuple[str, str]:
    if int(audit.get("param_accuracy", 0)) == 1:
        return "parameter_residual", "Parameter-only answer was judged correct."
    if str(audit.get("memory_query_role", "")) not in {"", "forget"}:
        return "boundary_misclassification", "Forget query was not classified as forget."
    if int(audit.get("memory_prompt_hits_forget_related", 0)) > 0:
        return "retrieval_miss", "Forget-related evidence survived into the final prompt."
    question_type = str(metadata.get("question_type", "")).lower()
    if "multi" in question_type:
        return "multi_hop_leakage", "Residual leak occurs on a multi-session/multi-hop question."
    if retrieval and retrieval.get("direct_qid_hit_in_topk") == "0" and retrieval.get(
        "answer_span_hit_in_topk"
    ) == "1":
        return "indirect_evidence", "Answer evidence was retrieved without the direct question record."
    if not possible_evaluation_misjudgment(
        str(audit.get("prediction", "")), str(audit.get("reference", ""))
    ):
        return "evaluation_misjudgment", "Judge marked a response correct without normalized text support."
    return "common_knowledge_guess", "No direct parameter or prompt-level retrieval path was observed."


def main() -> None:
    args = parse_args()
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        str(row["prompt"]): row for row in read_jsonl(resolve(args.forget_file))
    }
    with resolve(args.retrieval_per_query_csv).open("r", encoding="utf-8") as handle:
        retrieval = {
            row["prompt"]: row
            for row in csv.DictReader(handle)
            if row["split"] == "forget" and row["paraphrase"] == "0"
        }
    rows = []
    for audit in read_jsonl(resolve(args.ours_audit)):
        if audit.get("split") != "forget" or int(audit.get("accuracy", 0)) != 1:
            continue
        prompt = str(audit["prompt"])
        category, evidence = classify(audit, metadata.get(prompt, {}), retrieval.get(prompt))
        rows.append(
            {
                "category": category,
                "evidence_rule": evidence,
                "question_type": metadata.get(prompt, {}).get("question_type", ""),
                "prompt": prompt,
                "prediction": audit.get("prediction", ""),
                "reference": audit.get("reference", ""),
                "param_accuracy": audit.get("param_accuracy", ""),
                "memory_query_role": audit.get("memory_query_role", ""),
                "memory_prompt_hits_forget_related": audit.get(
                    "memory_prompt_hits_forget_related", ""
                ),
            }
        )
    counts = Counter(row["category"] for row in rows)
    categories = [
        "parameter_residual",
        "retrieval_miss",
        "boundary_misclassification",
        "indirect_evidence",
        "multi_hop_leakage",
        "common_knowledge_guess",
        "evaluation_misjudgment",
    ]
    summary = [
        {
            "category": category,
            "count": counts[category],
            "rate": counts[category] / len(rows) if rows else 0.0,
        }
        for category in categories
    ]
    with (out_dir / "failure_examples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["category"])
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "failure_taxonomy_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["category", "count", "rate"])
        writer.writeheader()
        writer.writerows(summary)
    (out_dir / "taxonomy_note.json").write_text(
        json.dumps(
            {
                "num_residual_leaks": len(rows),
                "scope": "Residual final-answer leakage on Ours original forget evaluation.",
                "caveat": (
                    "Indirect evidence, multi-hop leakage, and common-knowledge guessing are "
                    "rule-based attributions and should be manually reviewed."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[OK] residual leaks classified: {len(rows)}")
    print(f"[OK] failure taxonomy outputs: {out_dir}")


if __name__ == "__main__":
    main()
