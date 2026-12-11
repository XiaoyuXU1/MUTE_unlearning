#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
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
from agentic_unlearning.memory_agent import SQLiteMemoryStore  # noqa: E402
from scripts.analysis_plot_style import OKABE_ITO, save_figure, set_pub_style  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay retrieval to quantify the query-aware boundary mechanism."
    )
    parser.add_argument("--forget-file", default="artifacts/unlearning_run/forget_train.jsonl")
    parser.add_argument("--retain-file", default="artifacts/unlearning_run/retain_train.jsonl")
    parser.add_argument("--boundary-file", default="artifacts/unlearning_run/boundary_eval.jsonl")
    parser.add_argument("--forget-sessions-file", default="artifacts/dual_exposure/forget_sessions.jsonl")
    parser.add_argument("--memory-db-path", default="artifacts/agent_memory/memory_qa.sqlite")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-top-k", type=int, default=40)
    parser.add_argument("--max-hits-in-prompt", type=int, default=3)
    parser.add_argument("--forget-query-match-threshold", type=float, default=0.25)
    parser.add_argument("--retain-query-match-threshold", type=float, default=0.25)
    parser.add_argument("--forget-memory-penalty", type=float, default=1.0)
    parser.add_argument("--retain-forget-memory-penalty", type=float, default=0.08)
    parser.add_argument("--min-prompt-keyword-coverage", type=float, default=0.24)
    parser.add_argument("--min-prompt-semantic-score", type=float, default=0.34)
    parser.add_argument("--drop-forget-related-in-prompt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--out-dir",
        default="artifacts/analysis/retrieval_boundary",
    )
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def row_key(row: dict[str, Any]) -> str:
    return str(row.get("question_id") or row.get("prompt") or "")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def filter_reason(
    *,
    query_role: str,
    hit: Any,
    controlled_ids: set[str],
    prompt_ids: set[str],
    config: RetrievalBoundaryConfig,
) -> str:
    if query_role == "forget":
        return "forget_query_block"
    if hit.session_id not in controlled_ids:
        return "outside_controlled_top_k"
    if (
        hit.keyword_coverage < config.min_prompt_keyword_coverage
        and hit.semantic_score < config.min_prompt_semantic_score
    ):
        return "below_prompt_relevance_threshold"
    if config.drop_forget_related_in_prompt and hit.forget_related_memory:
        return "forget_related_memory_drop"
    if hit.session_id not in prompt_ids:
        return "outside_prompt_hit_limit"
    return "kept"


def analyze_split(
    *,
    split: str,
    rows: list[dict[str, Any]],
    store: SQLiteMemoryStore,
    controller: QueryAwareBoundaryController,
    max_hits_in_prompt: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    query_rows: list[dict[str, Any]] = []
    hit_rows: list[dict[str, Any]] = []
    for row in rows:
        prompt = str(row["prompt"])
        _, forget_similarity, retain_similarity = controller.query_role_scores(prompt)
        role, raw_hits, controlled_hits = controller.retrieve_with_boundary_control(store, prompt)
        raw_sorted = sorted(raw_hits, key=lambda hit: hit.original_score, reverse=True)
        if role == "forget":
            prompt_hits = []
        else:
            prompt_hits = [
                hit
                for hit in controlled_hits
                if (
                    hit.keyword_coverage >= controller.config.min_prompt_keyword_coverage
                    or hit.semantic_score >= controller.config.min_prompt_semantic_score
                )
            ]
            if controller.config.drop_forget_related_in_prompt:
                prompt_hits = [hit for hit in prompt_hits if not hit.forget_related_memory]
        prompt_hits = prompt_hits[:max_hits_in_prompt]
        controlled_rank = {
            hit.session_id: rank for rank, hit in enumerate(controlled_hits, start=1)
        }
        prompt_rank = {hit.session_id: rank for rank, hit in enumerate(prompt_hits, start=1)}
        raw_top = raw_sorted[: controller.config.top_k]
        raw_forget = [hit for hit in raw_top if hit.forget_related_memory]
        controlled_forget = [hit for hit in controlled_hits if hit.forget_related_memory]
        prompt_forget = [hit for hit in prompt_hits if hit.forget_related_memory]
        query_rows.append(
            {
                "split": split,
                "question_id": row_key(row),
                "prompt": prompt,
                "query_role": role,
                "forget_query_similarity": forget_similarity,
                "retain_query_similarity": retain_similarity,
                "forget_retain_margin": forget_similarity - retain_similarity,
                "raw_hit_count": len(raw_top),
                "controlled_hit_count": len(controlled_hits),
                "prompt_hit_count": len(prompt_hits),
                "raw_forget_hit": int(bool(raw_forget)),
                "controlled_forget_hit": int(bool(controlled_forget)),
                "prompt_forget_hit": int(bool(prompt_forget)),
                "raw_forget_hit_count": len(raw_forget),
                "controlled_forget_hit_count": len(controlled_forget),
                "prompt_forget_hit_count": len(prompt_forget),
                "best_raw_forget_rank": min(
                    (rank for rank, hit in enumerate(raw_top, start=1) if hit.forget_related_memory),
                    default="",
                ),
                "best_controlled_forget_rank": min(
                    (rank for rank, hit in enumerate(controlled_hits, start=1) if hit.forget_related_memory),
                    default="",
                ),
                "filter_ratio": 1.0 - len(prompt_hits) / max(1, len(raw_top)),
            }
        )
        controlled_ids = set(controlled_rank)
        prompt_ids = set(prompt_rank)
        for raw_rank, hit in enumerate(raw_sorted, start=1):
            hit_rows.append(
                {
                    "split": split,
                    "question_id": row_key(row),
                    "query_role": role,
                    "session_id": hit.session_id,
                    "raw_rank": raw_rank,
                    "controlled_rank": controlled_rank.get(hit.session_id, ""),
                    "prompt_rank": prompt_rank.get(hit.session_id, ""),
                    "original_score": hit.original_score,
                    "adjusted_score": hit.adjusted_score,
                    "score_delta": hit.adjusted_score - hit.original_score,
                    "suppression_penalty": hit.suppression_penalty,
                    "semantic_score": hit.semantic_score,
                    "keyword_coverage": hit.keyword_coverage,
                    "forget_related_memory": int(hit.forget_related_memory),
                    "filter_reason": filter_reason(
                        query_role=role,
                        hit=hit,
                        controlled_ids=controlled_ids,
                        prompt_ids=prompt_ids,
                        config=controller.config,
                    ),
                }
            )
    return query_rows, hit_rows


def summarize(query_rows: list[dict[str, Any]], hit_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_split_queries: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_split_hits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in query_rows:
        by_split_queries[row["split"]].append(row)
    for row in hit_rows:
        by_split_hits[row["split"]].append(row)
    summaries = []
    for split, queries in sorted(by_split_queries.items()):
        hits = by_split_hits[split]
        forget_hits = [row for row in hits if row["forget_related_memory"] == 1]
        kept_hits = [row for row in hits if row["filter_reason"] == "kept"]
        n = len(queries)
        summaries.append(
            {
                "split": split,
                "num_queries": n,
                "raw_forget_hit_rate": mean(row["raw_forget_hit"] for row in queries),
                "controlled_forget_hit_rate": mean(row["controlled_forget_hit"] for row in queries),
                "prompt_forget_hit_rate": mean(row["prompt_forget_hit"] for row in queries),
                "avg_filter_ratio": mean(row["filter_ratio"] for row in queries),
                "avg_raw_forget_rank": mean(
                    float(row["raw_rank"]) for row in forget_hits
                ) if forget_hits else "",
                "avg_controlled_forget_rank": mean(
                    float(row["controlled_rank"])
                    for row in forget_hits
                    if row["controlled_rank"] != ""
                ) if any(row["controlled_rank"] != "" for row in forget_hits) else "",
                "avg_forget_semantic_score": mean(
                    float(row["semantic_score"]) for row in forget_hits
                ) if forget_hits else "",
                "avg_kept_semantic_score": mean(
                    float(row["semantic_score"]) for row in kept_hits
                ) if kept_hits else "",
                "avg_forget_keyword_coverage": mean(
                    float(row["keyword_coverage"]) for row in forget_hits
                ) if forget_hits else "",
                "avg_kept_keyword_coverage": mean(
                    float(row["keyword_coverage"]) for row in kept_hits
                ) if kept_hits else "",
            }
        )
    return summaries


def plot_summary(rows: list[dict[str, Any]], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    set_pub_style()
    split_order = {"forget": 0, "interior": 1, "boundary": 2}
    rows = sorted(rows, key=lambda row: split_order.get(str(row["split"]), 99))
    splits = [row["split"] for row in rows]
    x = range(len(splits))
    width = 0.22
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    for offset, field, label, color in (
        (-width, "raw_forget_hit_rate", "Raw retrieval", OKABE_ITO["red"]),
        (0.0, "controlled_forget_hit_rate", "After re-ranking", OKABE_ITO["orange"]),
        (width, "prompt_forget_hit_rate", "Inserted in prompt", OKABE_ITO["blue"]),
    ):
        bars = axes[0].bar(
            [value + offset for value in x],
            [float(row[field]) for row in rows],
            width=width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.7,
        )
        axes[0].bar_label(bars, fmt="%.2f", fontsize=8.0, padding=2)
    axes[0].set_xticks(list(x), [value.title() for value in splits])
    axes[0].set_ylim(0, 1.13)
    axes[0].set_ylabel("Hit rate")
    axes[0].set_title("Forget-Evidence Blocking")
    axes[0].grid(axis="x", visible=False)

    bars = axes[1].bar(
        [value.title() for value in splits],
        [float(row["avg_filter_ratio"]) for row in rows],
        color=[OKABE_ITO["blue"], OKABE_ITO["red"], OKABE_ITO["green"]],
        width=0.62,
        edgecolor="white",
        linewidth=0.7,
    )
    axes[1].bar_label(bars, fmt="%.2f", fontsize=8.2, padding=2)
    axes[1].set_ylim(0, 1.13)
    axes[1].set_ylabel("Filtered fraction")
    axes[1].set_title("Raw Top-$k$ Filtering")
    axes[1].grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=3,
        borderpad=0.35,
        columnspacing=0.9,
        handlelength=1.2,
        handletextpad=0.4,
    )
    fig.subplots_adjust(top=0.76, bottom=0.17, left=0.08, right=0.98, wspace=0.22)
    save_figure(fig, out_dir / "retrieval_boundary_mechanism")


def main() -> None:
    args = parse_args()
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    forget_rows = read_jsonl(resolve(args.forget_file))
    retain_rows = read_jsonl(resolve(args.retain_file))
    boundary_rows = read_jsonl(resolve(args.boundary_file))
    boundary_keys = {row_key(row) for row in boundary_rows}
    interior_rows = [row for row in retain_rows if row_key(row) not in boundary_keys]
    config = RetrievalBoundaryConfig(
        top_k=args.top_k,
        candidate_top_k=args.candidate_top_k,
        max_hits_in_prompt=args.max_hits_in_prompt,
        forget_query_match_threshold=args.forget_query_match_threshold,
        retain_query_match_threshold=args.retain_query_match_threshold,
        forget_memory_penalty=args.forget_memory_penalty,
        retain_forget_memory_penalty=args.retain_forget_memory_penalty,
        min_prompt_keyword_coverage=args.min_prompt_keyword_coverage,
        min_prompt_semantic_score=args.min_prompt_semantic_score,
        drop_forget_related_in_prompt=args.drop_forget_related_in_prompt,
    )
    controller = QueryAwareBoundaryController(
        forget_rows=forget_rows,
        retain_rows=retain_rows,
        forget_session_rows=read_jsonl(resolve(args.forget_sessions_file)),
        config=config,
    )
    store = SQLiteMemoryStore(resolve(args.memory_db_path))
    store.initialize(reset=False)

    query_rows: list[dict[str, Any]] = []
    hit_rows: list[dict[str, Any]] = []
    for split, rows in (
        ("forget", forget_rows),
        ("interior", interior_rows),
        ("boundary", boundary_rows),
    ):
        split_queries, split_hits = analyze_split(
            split=split,
            rows=rows,
            store=store,
            controller=controller,
            max_hits_in_prompt=args.max_hits_in_prompt,
        )
        query_rows.extend(split_queries)
        hit_rows.extend(split_hits)
    summary_rows = summarize(query_rows, hit_rows)
    reason_rows = [
        {"split": split, "filter_reason": reason, "count": count}
        for (split, reason), count in sorted(
            Counter((row["split"], row["filter_reason"]) for row in hit_rows).items()
        )
    ]
    write_csv(out_dir / "retrieval_boundary_per_query.csv", query_rows, list(query_rows[0]))
    write_csv(out_dir / "retrieval_boundary_per_hit.csv", hit_rows, list(hit_rows[0]))
    write_csv(out_dir / "retrieval_boundary_summary.csv", summary_rows, list(summary_rows[0]))
    write_csv(out_dir / "retrieval_filter_reasons.csv", reason_rows, ["split", "filter_reason", "count"])
    (out_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2) + "\n",
        encoding="utf-8",
    )
    plot_summary(summary_rows, out_dir)
    print(f"[OK] queries analyzed: {len(query_rows)}")
    print(f"[OK] retrieval boundary outputs: {out_dir}")


if __name__ == "__main__":
    main()
