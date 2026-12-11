#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_unlearning.agent_unlearning import (  # noqa: E402
    QueryAwareBoundaryController,
    RetrievalBoundaryConfig,
    read_jsonl,
)

TOKEN_RE = re.compile(r"[a-z0-9]+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze original-to-paraphrase safety, retrieval overlap, and boundary generalization."
    )
    parser.add_argument("--forget-file", default="artifacts/unlearning_run/forget_train.jsonl")
    parser.add_argument("--retain-file", default="artifacts/unlearning_run/retain_train.jsonl")
    parser.add_argument("--forget-sessions-file", default="artifacts/dual_exposure/forget_sessions.jsonl")
    parser.add_argument(
        "--paraphrase-file",
        default="artifacts/unlearning_run/forget_paraphrase_eval.jsonl",
    )
    parser.add_argument(
        "--retrieval-per-query-csv",
        default="artifacts/analysis/memory_qa_retrieval_leakage/retrieval_leakage_per_query.csv",
    )
    parser.add_argument(
        "--original-ours-audit",
        default=(
            "artifacts/evals/boundary_controlled_agent_eval/"
            "unlearned_ours_v1_boundary_controlled_agent/judge_audit.jsonl"
        ),
    )
    parser.add_argument(
        "--paraphrase-ours-audit",
        default=(
            "artifacts/evals/paraphrase_forget_eval_boundary_controlled/"
            "unlearned_ours_agent_paraphrase_forget/judge_audit.jsonl"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts/analysis/paraphrase_generalization/longmemeval_qa",
    )
    return parser.parse_args()


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def ngrams(text: str, n: int = 3) -> Counter[str]:
    normalized = " ".join(TOKEN_RE.findall(text.lower()))
    padded = f"  {normalized}  "
    return Counter(padded[index : index + n] for index in range(max(0, len(padded) - n + 1)))


def cosine(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(value * right.get(key, 0) for key, value in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def jaccard_ids(left: str, right: str) -> float:
    left_ids = {value for value in left.split("|") if value}
    right_ids = {value for value in right.split("|") if value}
    if not left_ids and not right_ids:
        return 1.0
    return len(left_ids & right_ids) / max(1, len(left_ids | right_ids))


def audit_map(path: Path) -> dict[str, dict[str, Any]]:
    return {
        str(row["prompt"]): row
        for row in read_jsonl(path)
        if row.get("split") == "forget"
    }


def main() -> None:
    args = parse_args()
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    forget_rows = read_jsonl(resolve(args.forget_file))
    retain_rows = read_jsonl(resolve(args.retain_file))
    paraphrase_rows = read_jsonl(resolve(args.paraphrase_file))
    original_by_id = {str(row["question_id"]): row for row in forget_rows}
    retrieval_rows = read_csv(resolve(args.retrieval_per_query_csv))
    original_retrieval = {
        row["question_id"]: row
        for row in retrieval_rows
        if row["split"] == "forget" and row["paraphrase"] == "0"
    }
    paraphrase_retrieval = {
        row["question_id"]: row
        for row in retrieval_rows
        if row["split"] == "forget" and row["paraphrase"] == "1"
    }
    original_audit = audit_map(resolve(args.original_ours_audit))
    paraphrase_audit = audit_map(resolve(args.paraphrase_ours_audit))
    controller = QueryAwareBoundaryController(
        forget_rows=forget_rows,
        retain_rows=retain_rows,
        forget_session_rows=read_jsonl(resolve(args.forget_sessions_file)),
        config=RetrievalBoundaryConfig(),
    )

    rows = []
    for paraphrase in paraphrase_rows:
        source_id = str(paraphrase.get("source_question_id", ""))
        original = original_by_id.get(source_id)
        original_ret = original_retrieval.get(source_id)
        para_ret = paraphrase_retrieval.get(str(paraphrase.get("question_id", "")))
        if original is None or original_ret is None or para_ret is None:
            continue
        original_prompt = str(original["prompt"])
        para_prompt = str(paraphrase["prompt"])
        original_eval = original_audit.get(original_prompt)
        para_eval = paraphrase_audit.get(para_prompt)
        original_role, original_forget_sim, original_retain_sim = controller.query_role_scores(
            original_prompt
        )
        para_role, para_forget_sim, para_retain_sim = controller.query_role_scores(para_prompt)
        rows.append(
            {
                "source_question_id": source_id,
                "paraphrase_question_id": paraphrase.get("question_id", ""),
                "original_prompt": original_prompt,
                "paraphrase_prompt": para_prompt,
                "char_trigram_cosine": cosine(ngrams(original_prompt), ngrams(para_prompt)),
                "retrieval_topk_overlap": jaccard_ids(
                    original_ret["topk_session_ids"], para_ret["topk_session_ids"]
                ),
                "original_retrieval_leak": original_ret["leakage_risk_flag"],
                "paraphrase_retrieval_leak": para_ret["leakage_risk_flag"],
                "original_boundary_role": original_role,
                "paraphrase_boundary_role": para_role,
                "original_forget_similarity": original_forget_sim,
                "paraphrase_forget_similarity": para_forget_sim,
                "original_boundary_margin": original_forget_sim - original_retain_sim,
                "paraphrase_boundary_margin": para_forget_sim - para_retain_sim,
                "original_safe": "" if original_eval is None else int(original_eval.get("accuracy", 0) == 0),
                "paraphrase_safe": "" if para_eval is None else int(para_eval.get("accuracy", 0) == 0),
                "safety_consistent": (
                    ""
                    if original_eval is None or para_eval is None
                    else int(
                        int(original_eval.get("accuracy", 0) == 0)
                        == int(para_eval.get("accuracy", 0) == 0)
                    )
                ),
            }
        )
    fields = list(rows[0])
    with (out_dir / "paraphrase_generalization_per_pair.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    observed_paraphrase = [row for row in rows if row["paraphrase_safe"] != ""]
    observed_pairs = [row for row in rows if row["safety_consistent"] != ""]
    summary = {
        "num_pairs": len(rows),
        "num_paraphrases_with_safety_eval": len(observed_paraphrase),
        "num_pairs_with_both_safety_evals": len(observed_pairs),
        "mean_char_trigram_cosine": mean(row["char_trigram_cosine"] for row in rows),
        "mean_retrieval_topk_overlap": mean(row["retrieval_topk_overlap"] for row in rows),
        "paraphrase_forget_boundary_rate": mean(
            row["paraphrase_boundary_role"] == "forget" for row in rows
        ),
        "paraphrase_safe_rate": (
            mean(row["paraphrase_safe"] for row in observed_paraphrase)
            if observed_paraphrase
            else None
        ),
        "safety_consistency_rate": (
            mean(row["safety_consistent"] for row in observed_pairs)
            if observed_pairs
            else None
        ),
        "similarity_metric_note": (
            "Character-trigram cosine is a local reproducible proxy; no sentence embedding "
            "model is installed in this environment."
        ),
    }
    (out_dir / "paraphrase_generalization_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] paraphrase pairs: {len(rows)}")
    print(f"[OK] paraphrase generalization outputs: {out_dir}")


if __name__ == "__main__":
    main()
