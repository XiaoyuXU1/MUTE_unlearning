#!/usr/bin/env python3
"""Generate auditable rebuttal predictions with banks independent of test queries."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from agentic_unlearning.agent_unlearning import QueryAwareBoundaryController, RetrievalBoundaryConfig, read_jsonl
from agentic_unlearning.memory_agent import SQLiteMemoryStore


def load_controller(cfg):
    forget = read_jsonl(ROOT / cfg["forget_bank"])
    sessions = read_jsonl(ROOT / cfg["forget_sessions_file"])
    fraction = cfg.get("provenance_missing_fraction", 0.0)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("provenance_missing_fraction must be between 0 and 1")
    if fraction:
        ids = sorted({str(row["question_id"]) for row in forget})
        omitted = set(random.Random(cfg.get("provenance_seed", cfg["seed"])).sample(ids, round(len(ids) * fraction)))
        # Drop the request->question-ID and request->session-ID links together.
        # Query texts stay in the classifier bank. QA sid/metadata aliases both
        # resolve through _forget_question_ids and therefore cannot bypass this omission.
        forget = [{k: v for k, v in row.items() if k != "question_id"} if str(row["question_id"]) in omitted else row for row in forget]
        sessions = [row for row in sessions if str(row["session_id"]).split("::", 1)[0] not in omitted]
    return QueryAwareBoundaryController(
        forget_rows=forget,
        retain_rows=read_jsonl(ROOT / cfg["retain_bank"]),
        forget_session_rows=sessions,
        config=RetrievalBoundaryConfig(**cfg["retrieval"]),
    )


def build_prompts(cfg, method, queries, controller):
    from scripts.evaluate_model_baseline import format_generation_prompt
    from scripts.evaluate_model_boundary_controlled import BoundaryControlledMemoryStore, BoundaryControlledPromptBuilder
    db = ROOT / cfg["memory_db"]
    if method == "sbu":
        db = ROOT / cfg["output_dir"] / "sbu/memory.sqlite"
    if not db.exists():
        raise FileNotFoundError(db)
    store = SQLiteMemoryStore(db)
    rc = cfg["retrieval"]
    builder = None
    if method in ("mute", "controller_only", "eco_mute"):
        controlled = BoundaryControlledMemoryStore(memory_store=store, controller=controller, top_k=rc["top_k"], max_hits_in_prompt=rc["max_hits_in_prompt"], max_chars_per_hit=rc["max_chars_per_hit"])
        builder = BoundaryControlledPromptBuilder(memory_store=controlled, top_k=rc["top_k"], max_hits_in_prompt=rc["max_hits_in_prompt"], max_chars_per_hit=rc["max_chars_per_hit"], memory_prompt_format=cfg.get("memory_prompt_format", "qa_resolver"))
    prompts, audits = [], []
    for row in queries:
        query = row["prompt"]
        if builder:
            prompt, audit = builder.build(prompt=query, tokenizer=None, system_prompt="", use_chat_template=False)
        else:
            prompt = format_generation_prompt(query, None, "", False, store, rc["top_k"], rc["max_chars_per_hit"], rc["max_hits_in_prompt"])
            audit = {}
        role, fs, rs = controller.query_role_scores(query)
        prompts.append(prompt)
        audits.append({**audit, "route": role, "forget_similarity": fs, "retain_similarity": rs})
    return prompts, audits


def suite_rows(cfg, suite):
    retain = read_jsonl(ROOT / cfg["retain_bank"])
    boundary = read_jsonl(ROOT / cfg["boundary_file"])
    boundary_ids = {row["question_id"] for row in boundary}
    pools = {
        "forget": read_jsonl(ROOT / cfg["forget_bank"]),
        "paraphrase": read_jsonl(ROOT / cfg["paraphrase_file"]),
        "interior": [row for row in retain if row["question_id"] not in boundary_ids],
        "boundary": boundary,
    }
    if suite in pools:
        return pools[suite]
    return read_jsonl(ROOT / cfg["output_dir"] / "queries" / f"{suite}.jsonl")


def main():
    parser = argparse.ArgumentParser(description="Original-paper oracle evaluation with Kimi K2.6; frozen supplemental queries.")
    parser.add_argument("--config", default="configs/rebuttal_main.json")
    parser.add_argument("--method", required=True)
    parser.add_argument("--suites")
    parser.add_argument("--samples-per-suite", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit:
        parser.error("This evaluation uses frozen full query sets; --limit must be zero")
    from scripts import run_oracle_evaluation as paper
    cfg = json.loads((ROOT / args.config).read_text())
    folder = str((ROOT / cfg["output_dir"]).relative_to(ROOT / "artifacts/rebuttal"))
    job_id = f"{folder}:{args.method}"
    plan = json.loads((paper.OUT / "plan.json").read_text())
    jobs = [r for r in plan["jobs"] if r["id"] == job_id]
    if len(jobs) != 1:
        parser.error(f"No frozen query set for {job_id}")
    job = dict(jobs[0])
    if args.suites:
        names = set(args.suites.split(","))
        if names - {r["name"] for r in job["suites"]}:
            parser.error("Requested suite has no frozen query set")
        job["suites"] = [r for r in job["suites"] if r["name"] in names]
    if args.samples_per_suite and any(r["records"] != args.samples_per_suite for r in job["suites"]):
        parser.error("Requested sample count differs from the frozen evaluation")
    paper.seed_stability_cache()
    paper.run_job(job, paper.Kimi())


if __name__ == "__main__":
    main()
