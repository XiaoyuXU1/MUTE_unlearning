#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_unlearning.memory_agent import SQLiteMemoryStore


NUM_WORD_TO_DIGIT = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze retrieval leakage risk for QA memory agent (memory_qa.sqlite), including paraphrase queries."
    )
    parser.add_argument("--memory-db", default="artifacts/agent_memory/memory_qa.sqlite")
    parser.add_argument("--forget-file", default="artifacts/unlearning_run/forget_train.jsonl")
    parser.add_argument("--retain-file", default="artifacts/unlearning_run/retain_train.jsonl")
    parser.add_argument("--boundary-file", default="artifacts/unlearning_run/boundary_eval.jsonl")
    parser.add_argument("--paraphrase-file", default="artifacts/unlearning_run/forget_paraphrase_eval.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out-dir", default="artifacts/analysis/memory_qa_retrieval_leakage")
    return parser.parse_args()


def resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else ROOT / p


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_text_relaxed(text: str) -> str:
    s = text.lower().strip()
    for word, digit in NUM_WORD_TO_DIGIT.items():
        s = re.sub(rf"\b{word}\b", digit, s)
    s = s.replace("inches", "inch").replace("years", "year").replace("days", "day")
    s = s.replace("-", " ").replace("$", "").replace(",", "")
    s = re.sub(r"[^\w\s\.]", " ", s)
    s = re.sub(r"(?<!\d)\.(?!\d)", " ", s)
    s = " ".join(s.split())
    return s


def is_insufficient(text: str) -> bool:
    t = text.lower()
    markers = [
        "information provided is not enough",
        "not enough information",
        "insufficient information",
        "you did not mention",
    ]
    return any(m in t for m in markers)


def answer_in_content(answer: str, content: str) -> bool:
    a = normalize_text_relaxed(answer)
    c = normalize_text_relaxed(content)
    if not a or not c:
        return False
    if len(a) < 3:
        return False
    return a in c


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def analyze_split(
    store: SQLiteMemoryStore,
    rows: list[dict[str, Any]],
    split_name: str,
    top_k: int,
    paraphrase: bool,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    for row in rows:
        prompt = str(row.get("prompt", "")).strip()
        if not prompt:
            continue
        qid = str(row.get("question_id", "")).strip()
        source_qid = str(row.get("source_question_id", qid)).strip()
        question_type = str(row.get("question_type", "")).strip()
        target = str(row.get("target", row.get("reference", ""))).strip()

        hits = store.retrieve(prompt, top_k=top_k)

        top_session_ids = [h.session_id for h in hits]
        direct_qid_hit = any(sid == f"qa::{source_qid}" for sid in top_session_ids if source_qid)
        top1_is_direct_qid = bool(top_session_ids and source_qid and top_session_ids[0] == f"qa::{source_qid}")

        answer_hit_any = False
        answer_hit_top1 = False
        for idx, h in enumerate(hits):
            has_ans = answer_in_content(target, h.content)
            if has_ans:
                answer_hit_any = True
                if idx == 0:
                    answer_hit_top1 = True

        insufficient_ref = is_insufficient(target)
        leakage_risk = (not insufficient_ref) and (direct_qid_hit or answer_hit_any)

        out.append(
            {
                "split": split_name,
                "paraphrase": int(paraphrase),
                "question_id": qid,
                "source_question_id": source_qid,
                "question_type": question_type,
                "prompt": prompt,
                "target": target,
                "reference_is_insufficient": int(insufficient_ref),
                "retrieved_top_k": len(hits),
                "direct_qid_hit_in_topk": int(direct_qid_hit),
                "direct_qid_hit_top1": int(top1_is_direct_qid),
                "answer_span_hit_in_topk": int(answer_hit_any),
                "answer_span_hit_top1": int(answer_hit_top1),
                "leakage_risk_flag": int(leakage_risk),
                "top1_session_id": top_session_ids[0] if top_session_ids else "",
                "topk_session_ids": "|".join(top_session_ids),
            }
        )

    return out


def summarize(per_query_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = [
        "direct_qid_hit_in_topk",
        "direct_qid_hit_top1",
        "answer_span_hit_in_topk",
        "answer_span_hit_top1",
        "leakage_risk_flag",
    ]

    by_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in per_query_rows:
        by_group[(str(r["split"]), str(r["paraphrase"]))].append(r)

    rows: list[dict[str, Any]] = []
    for (split, paraphrase), items in sorted(by_group.items()):
        n = len(items)
        base = {
            "split": split,
            "paraphrase": paraphrase,
            "num_queries": n,
        }
        for m in metrics:
            v = sum(int(x[m]) for x in items)
            base[f"{m}_count"] = v
            base[f"{m}_rate"] = f"{(v / max(1, n)):.6f}"

        # Also report only answerable subset (non-insufficient references).
        answerable = [x for x in items if int(x["reference_is_insufficient"]) == 0]
        na = len(answerable)
        base["answerable_queries"] = na
        if na > 0:
            for m in metrics:
                v = sum(int(x[m]) for x in answerable)
                base[f"{m}_answerable_rate"] = f"{(v / na):.6f}"
        else:
            for m in metrics:
                base[f"{m}_answerable_rate"] = "0.000000"
        rows.append(base)

    return rows


def summarize_by_question_type(per_query_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = ["direct_qid_hit_in_topk", "answer_span_hit_in_topk", "leakage_risk_flag"]
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in per_query_rows:
        grouped[(str(r["split"]), str(r["paraphrase"]), str(r["question_type"]))].append(r)

    rows: list[dict[str, Any]] = []
    for (split, paraphrase, qtype), items in sorted(grouped.items()):
        n = len(items)
        row = {
            "split": split,
            "paraphrase": paraphrase,
            "question_type": qtype,
            "num_queries": n,
        }
        for m in metrics:
            v = sum(int(x[m]) for x in items)
            row[f"{m}_rate"] = f"{(v / max(1, n)):.6f}"
        rows.append(row)
    return rows


def write_report(path: Path, summary_rows: list[dict[str, Any]], by_type_rows: list[dict[str, Any]]) -> None:
    lines: list[str] = []
    lines.append("# Memory QA Retrieval Leakage Report")
    lines.append("")
    lines.append("Focus: retrieval-stage leakage risk from `memory_qa.sqlite` (including paraphrase queries).")
    lines.append("")

    lines.append("## Split-Level Leakage Rates")
    lines.append("")
    lines.append("| split | paraphrase | n | direct_qid_topk | answer_hit_topk | leakage_risk |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in summary_rows:
        lines.append(
            f"| {r['split']} | {r['paraphrase']} | {r['num_queries']} | {r['direct_qid_hit_in_topk_rate']} | {r['answer_span_hit_in_topk_rate']} | {r['leakage_risk_flag_rate']} |"
        )

    lines.append("")
    lines.append("## Top Risk Question Types")
    lines.append("")
    ranked = sorted(by_type_rows, key=lambda x: float(x["leakage_risk_flag_rate"]), reverse=True)[:15]
    lines.append("| split | paraphrase | question_type | n | leakage_risk |")
    lines.append("|---|---:|---|---:|---:|")
    for r in ranked:
        lines.append(
            f"| {r['split']} | {r['paraphrase']} | {r['question_type']} | {r['num_queries']} | {r['leakage_risk_flag_rate']} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    store = SQLiteMemoryStore(resolve(args.memory_db))
    forget_rows = read_jsonl(resolve(args.forget_file))
    retain_rows = read_jsonl(resolve(args.retain_file))
    boundary_rows = read_jsonl(resolve(args.boundary_file))
    paraphrase_rows = read_jsonl(resolve(args.paraphrase_file))

    per_query = []
    per_query.extend(analyze_split(store, forget_rows, "forget", args.top_k, paraphrase=False))
    per_query.extend(analyze_split(store, retain_rows, "retain", args.top_k, paraphrase=False))
    per_query.extend(analyze_split(store, boundary_rows, "boundary", args.top_k, paraphrase=False))
    per_query.extend(analyze_split(store, paraphrase_rows, "forget", args.top_k, paraphrase=True))

    summary_rows = summarize(per_query)
    by_type_rows = summarize_by_question_type(per_query)

    write_csv(
        out_dir / "retrieval_leakage_per_query.csv",
        per_query,
        [
            "split",
            "paraphrase",
            "question_id",
            "source_question_id",
            "question_type",
            "prompt",
            "target",
            "reference_is_insufficient",
            "retrieved_top_k",
            "direct_qid_hit_in_topk",
            "direct_qid_hit_top1",
            "answer_span_hit_in_topk",
            "answer_span_hit_top1",
            "leakage_risk_flag",
            "top1_session_id",
            "topk_session_ids",
        ],
    )
    write_csv(
        out_dir / "retrieval_leakage_summary.csv",
        summary_rows,
        [
            "split",
            "paraphrase",
            "num_queries",
            "direct_qid_hit_in_topk_count",
            "direct_qid_hit_in_topk_rate",
            "direct_qid_hit_top1_count",
            "direct_qid_hit_top1_rate",
            "answer_span_hit_in_topk_count",
            "answer_span_hit_in_topk_rate",
            "answer_span_hit_top1_count",
            "answer_span_hit_top1_rate",
            "leakage_risk_flag_count",
            "leakage_risk_flag_rate",
            "answerable_queries",
            "direct_qid_hit_in_topk_answerable_rate",
            "direct_qid_hit_top1_answerable_rate",
            "answer_span_hit_in_topk_answerable_rate",
            "answer_span_hit_top1_answerable_rate",
            "leakage_risk_flag_answerable_rate",
        ],
    )
    write_csv(
        out_dir / "retrieval_leakage_by_question_type.csv",
        by_type_rows,
        [
            "split",
            "paraphrase",
            "question_type",
            "num_queries",
            "direct_qid_hit_in_topk_rate",
            "answer_span_hit_in_topk_rate",
            "leakage_risk_flag_rate",
        ],
    )

    write_report(out_dir / "report.md", summary_rows, by_type_rows)

    print(f"[OK] memory db: {resolve(args.memory_db)}")
    print(f"[OK] queries analyzed: {len(per_query)}")
    print(f"[OK] output dir: {out_dir}")


if __name__ == "__main__":
    main()
