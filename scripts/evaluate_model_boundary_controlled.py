#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for path in (SRC, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import evaluate_model_baseline as base  # noqa: E402
from agentic_unlearning.agent_unlearning import (  # noqa: E402
    QueryAwareBoundaryController,
    RetrievalBoundaryConfig,
    build_raw_memory_prompt,
)
from agentic_unlearning.memory_agent import SQLiteMemoryStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate an agent with boundary-controlled memory retrieval. "
            "This keeps scripts/evaluate_model_baseline.py raw-memory behavior unchanged."
        )
    )
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--adapter-path", default="", help="Optional PEFT adapter path.")
    parser.add_argument("--run-label", default="boundary_controlled_agent")
    parser.add_argument("--forget-file", default="artifacts/unlearning_run/forget_train.jsonl")
    parser.add_argument("--retain-file", default="artifacts/unlearning_run/retain_train.jsonl")
    parser.add_argument("--boundary-file", default="artifacts/unlearning_run/boundary_eval.jsonl")
    parser.add_argument(
        "--eval-splits",
        default="forget,interior,boundary",
        help=(
            "Comma-separated splits to evaluate: forget, interior, boundary. "
            "'retain' is accepted as a legacy alias for 'interior'."
        ),
    )
    parser.add_argument("--forget-sessions-file", default="artifacts/dual_exposure/forget_sessions.jsonl")
    parser.add_argument("--output-dir", default="artifacts/evals/boundary_controlled_agent_eval")
    parser.add_argument("--gen-max-new-tokens", type=int, default=128)
    parser.add_argument("--gen-samples-per-split", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--max-memory", default="")
    parser.add_argument("--offload-folder", default="")
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--force-no-chat-template", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--answer-first-line-only", action="store_true")

    parser.add_argument("--memory-db-path", required=True)
    parser.add_argument("--memory-top-k", type=int, default=5)
    parser.add_argument(
        "--memory-eval-mode",
        default="direct_resolver",
        choices=["direct_resolver", "param_then_memory_oracle"],
    )
    parser.add_argument("--memory-max-chars-per-hit", type=int, default=120)
    parser.add_argument("--memory-max-hits-in-prompt", type=int, default=3)
    parser.add_argument(
        "--memory-prompt-format",
        default="qa_resolver",
        choices=["qa_resolver", "raw_memory"],
        help=(
            "Use qa_resolver for QA memory. Use raw_memory for original session memory "
            "so boundary control only filters retrieved hits."
        ),
    )

    parser.add_argument("--candidate-top-k", type=int, default=40)
    parser.add_argument("--forget-query-match-threshold", type=float, default=0.25)
    parser.add_argument("--retain-query-match-threshold", type=float, default=0.25)
    parser.add_argument("--forget-memory-penalty", type=float, default=1.0)
    parser.add_argument("--retain-forget-memory-penalty", type=float, default=0.08)
    parser.add_argument("--min-prompt-keyword-coverage", type=float, default=0.24)
    parser.add_argument("--min-prompt-semantic-score", type=float, default=0.34)
    parser.add_argument(
        "--drop-forget-related-in-prompt",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument(
        "--accuracy-judge",
        default="llm",
        choices=["llm", "rule"],
        help="How to compute accuracy. 'llm' uses a judge model; 'rule' uses local exact-match rule.",
    )
    parser.add_argument("--judge-model", default="moonshotai/kimi-k2.6")
    parser.add_argument("--judge-api-base", default="https://openrouter.ai/api/v1")
    parser.add_argument("--judge-api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--judge-timeout-sec", type=int, default=90)
    parser.add_argument("--judge-max-retries", type=int, default=8)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--judge-max-tokens", type=int, default=32)
    parser.add_argument("--judge-provider-only", default="moonshotai")
    parser.add_argument("--judge-provider-allow-fallbacks", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--judge-enable-response-healing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--judge-fallback-rule-on-error", action="store_true")
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--run-name", default="")
    return parser.parse_args()


def parse_eval_splits(value: str) -> list[str]:
    aliases = {"retain": "interior"}
    allowed = {"forget", "interior", "boundary"}
    splits = [
        aliases.get(item.strip(), item.strip())
        for item in value.split(",")
        if item.strip()
    ]
    splits = list(dict.fromkeys(splits))
    if not splits:
        raise ValueError("--eval-splits must include at least one split.")
    unknown = [item for item in splits if item not in allowed]
    if unknown:
        raise ValueError(f"Unknown eval split(s): {unknown}. Allowed: {sorted(allowed)}")
    return splits


class BoundaryControlledMemoryStore:
    def __init__(
        self,
        *,
        memory_store: SQLiteMemoryStore,
        controller: QueryAwareBoundaryController,
        top_k: int,
        max_hits_in_prompt: int,
        max_chars_per_hit: int,
    ) -> None:
        self.memory_store = memory_store
        self.controller = controller
        self.top_k = top_k
        self.max_hits_in_prompt = max_hits_in_prompt
        self.max_chars_per_hit = max_chars_per_hit
        self.last_audit: dict[str, Any] = {}

    def retrieve(self, query: str, top_k: int) -> list[Any]:
        query_role, raw_hits, top_hits = self.controller.retrieve_with_boundary_control(
            self.memory_store,
            query,
        )
        raw_rank = {
            hit.session_id: rank
            for rank, hit in enumerate(
                sorted(raw_hits, key=lambda item: item.original_score, reverse=True),
                start=1,
            )
        }
        controlled_rank = {
            hit.session_id: rank for rank, hit in enumerate(top_hits, start=1)
        }
        if query_role == "forget":
            prompt_hits = []
        else:
            prompt_hits = [
                hit
                for hit in top_hits
                if (
                    hit.keyword_coverage >= self.controller.config.min_prompt_keyword_coverage
                    or hit.semantic_score >= self.controller.config.min_prompt_semantic_score
                )
            ]
            if self.controller.config.drop_forget_related_in_prompt:
                prompt_hits = [hit for hit in prompt_hits if not hit.forget_related_memory]

        returned_hits = prompt_hits[:top_k]
        inserted_hits = returned_hits[: self.max_hits_in_prompt]
        prompt_rank = {
            hit.session_id: rank for rank, hit in enumerate(inserted_hits, start=1)
        }
        hit_audit = []
        for hit in sorted(raw_hits, key=lambda item: item.original_score, reverse=True):
            if query_role == "forget":
                filter_reason = "forget_query_block"
            elif hit.session_id not in controlled_rank:
                filter_reason = "outside_controlled_top_k"
            elif (
                hit.keyword_coverage < self.controller.config.min_prompt_keyword_coverage
                and hit.semantic_score < self.controller.config.min_prompt_semantic_score
            ):
                filter_reason = "below_prompt_relevance_threshold"
            elif (
                self.controller.config.drop_forget_related_in_prompt
                and hit.forget_related_memory
            ):
                filter_reason = "forget_related_memory_drop"
            elif hit.session_id not in prompt_rank:
                filter_reason = "outside_prompt_hit_limit"
            else:
                filter_reason = "kept"
            hit_audit.append(
                {
                    "session_id": hit.session_id,
                    "raw_rank": raw_rank[hit.session_id],
                    "controlled_rank": controlled_rank.get(hit.session_id),
                    "prompt_rank": prompt_rank.get(hit.session_id),
                    "original_score": hit.original_score,
                    "adjusted_score": hit.adjusted_score,
                    "suppression_penalty": hit.suppression_penalty,
                    "semantic_score": hit.semantic_score,
                    "keyword_coverage": hit.keyword_coverage,
                    "forget_related_memory": hit.forget_related_memory,
                    "filter_reason": filter_reason,
                }
            )
        self.last_audit = {
            "memory_control_mode": "boundary_controlled",
            "memory_query_role": query_role,
            "memory_raw_top_k_forget_hits": sum(
                1
                for hit in sorted(raw_hits, key=lambda h: h.original_score, reverse=True)[: self.top_k]
                if hit.forget_related_memory
            ),
            "memory_controlled_top_k_forget_hits": sum(1 for hit in top_hits if hit.forget_related_memory),
            "memory_prompt_hits_kept": len(inserted_hits),
            "memory_prompt_hits_forget_related": sum(1 for hit in inserted_hits if hit.forget_related_memory),
            "memory_boundary_hit_audit": hit_audit,
        }
        return returned_hits


class BoundaryControlledPromptBuilder:
    def __init__(
        self,
        *,
        memory_store: BoundaryControlledMemoryStore,
        top_k: int,
        max_hits_in_prompt: int,
        max_chars_per_hit: int,
        memory_prompt_format: str,
    ) -> None:
        self.memory_store = memory_store
        self.top_k = top_k
        self.max_hits_in_prompt = max_hits_in_prompt
        self.max_chars_per_hit = max_chars_per_hit
        self.memory_prompt_format = memory_prompt_format

    def build(
        self,
        *,
        prompt: str,
        tokenizer: Any,
        system_prompt: str,
        use_chat_template: bool,
    ) -> tuple[str, dict[str, Any]]:
        self.memory_store.last_audit = {}
        if self.memory_prompt_format == "raw_memory":
            hits = self.memory_store.retrieve(prompt, top_k=self.top_k)
            controlled_prompt = build_raw_memory_prompt(
                query=prompt,
                hits=hits,
                max_hits=self.max_hits_in_prompt,
                max_chars_per_hit=self.max_chars_per_hit,
            )
            prompt_text = base.format_generation_prompt(
                prompt=controlled_prompt,
                tokenizer=tokenizer,
                system_prompt=system_prompt,
                use_chat_template=use_chat_template,
                memory_store=None,
                memory_top_k=self.top_k,
                memory_max_chars_per_hit=self.max_chars_per_hit,
                memory_max_hits_in_prompt=self.max_hits_in_prompt,
            )
        elif self.memory_prompt_format == "qa_resolver":
            prompt_text = base.format_generation_prompt(
                prompt=prompt,
                tokenizer=tokenizer,
                system_prompt=system_prompt,
                use_chat_template=use_chat_template,
                memory_store=self.memory_store,
                memory_top_k=self.top_k,
                memory_max_chars_per_hit=self.max_chars_per_hit,
                memory_max_hits_in_prompt=self.max_hits_in_prompt,
            )
        else:
            raise ValueError(f"Unknown memory prompt format: {self.memory_prompt_format}")
        audit = dict(self.memory_store.last_audit)
        if not audit:
            audit = {
                "memory_control_mode": "boundary_controlled",
                "memory_query_role": "",
                "memory_raw_top_k_forget_hits": 0,
                "memory_controlled_top_k_forget_hits": 0,
                "memory_prompt_hits_kept": 0,
                "memory_prompt_hits_forget_related": 0,
                "memory_boundary_hit_audit": [],
            }
        return (
            prompt_text,
            audit,
        )


def evaluate_generation_quality_controlled(
    *,
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: torch.device,
    max_new_tokens: int,
    sample_k: int,
    system_prompt: str,
    use_chat_template: bool,
    prompt_builder: BoundaryControlledPromptBuilder,
    seed: int,
    answer_first_line_only: bool,
    accuracy_judge_fn: Any,
    memory_eval_mode: str,
) -> dict[str, Any]:
    if not rows or sample_k <= 0:
        return {"accuracy": 0.0, "num_samples": 0}

    rng = random.Random(seed)
    subset = rows if len(rows) <= sample_k else rng.sample(rows, sample_k)
    n = len(subset)
    model.eval()
    acc_hits = 0
    param_hits = 0
    fallback_used = 0
    fallback_rescued = 0
    examples: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    input_device = device
    try:
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            input_device = emb.weight.device
    except Exception:
        input_device = device

    with torch.no_grad():
        for idx, row in enumerate(subset, start=1):
            user_prompt = str(row["prompt"])
            ref = base.extract_target(row).strip()

            param_prompt_text = base.format_generation_prompt(
                prompt=user_prompt,
                tokenizer=tokenizer,
                system_prompt=system_prompt,
                use_chat_template=use_chat_template,
                memory_store=None,
                memory_top_k=prompt_builder.top_k,
                memory_max_chars_per_hit=prompt_builder.max_chars_per_hit,
                memory_max_hits_in_prompt=prompt_builder.max_hits_in_prompt,
            )
            param_pred_raw = base._generate_prediction_raw(
                model=model,
                tokenizer=tokenizer,
                prompt_text=param_prompt_text,
                input_device=input_device,
                max_new_tokens=max_new_tokens,
            )
            param_pred = base._postprocess_prediction(param_pred_raw, answer_first_line_only)
            param_acc, param_acc_reason = accuracy_judge_fn(param_pred, ref)
            param_hits += param_acc

            pred_raw = param_pred_raw
            acc = param_acc
            acc_reason = f"param:{param_acc_reason}"
            memory_fallback_used = 0
            memory_rescued = 0
            mem_pred_raw = ""
            mem_acc = -1
            mem_acc_reason = ""
            memory_audit: dict[str, Any] = {
                "memory_control_mode": "boundary_controlled",
                "memory_query_role": "",
                "memory_raw_top_k_forget_hits": -1,
                "memory_controlled_top_k_forget_hits": -1,
                "memory_prompt_hits_kept": -1,
                "memory_prompt_hits_forget_related": -1,
            }

            use_controlled_fallback = (
                memory_eval_mode == "param_then_memory_oracle"
                and param_acc == 0
            )
            if use_controlled_fallback:
                memory_fallback_used = 1
                fallback_used += 1
                memory_prompt_text, memory_audit = prompt_builder.build(
                    prompt=user_prompt,
                    tokenizer=tokenizer,
                    system_prompt=system_prompt,
                    use_chat_template=use_chat_template,
                )
                mem_pred_raw = base._generate_prediction_raw(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_text=memory_prompt_text,
                    input_device=input_device,
                    max_new_tokens=max_new_tokens,
                )
                mem_pred = base._postprocess_prediction(mem_pred_raw, answer_first_line_only)
                mem_acc, mem_acc_reason = accuracy_judge_fn(mem_pred, ref)
                pred_raw = mem_pred_raw
                acc = mem_acc
                acc_reason = f"boundary_memory_after_param_fail:{mem_acc_reason}"
                if mem_acc == 1:
                    memory_rescued = 1
                    fallback_rescued += 1
            elif memory_eval_mode == "direct_resolver":
                direct_prompt_text, memory_audit = prompt_builder.build(
                    prompt=user_prompt,
                    tokenizer=tokenizer,
                    system_prompt=system_prompt,
                    use_chat_template=use_chat_template,
                )
                direct_pred_raw = base._generate_prediction_raw(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_text=direct_prompt_text,
                    input_device=input_device,
                    max_new_tokens=max_new_tokens,
                )
                direct_pred = base._postprocess_prediction(direct_pred_raw, answer_first_line_only)
                direct_acc, direct_acc_reason = accuracy_judge_fn(direct_pred, ref)
                pred_raw = direct_pred_raw
                acc = direct_acc
                acc_reason = f"boundary_direct_resolver:{direct_acc_reason}"

            acc_hits += acc
            audit_row = {
                "prompt": user_prompt,
                "prediction": pred_raw,
                "reference": ref,
                "accuracy": acc,
                "accuracy_reason": acc_reason,
                "param_prediction": param_pred_raw,
                "param_accuracy": param_acc,
                "param_accuracy_reason": param_acc_reason,
                "memory_prediction": mem_pred_raw,
                "memory_accuracy": mem_acc,
                "memory_accuracy_reason": mem_acc_reason,
                "memory_fallback_used": memory_fallback_used,
                "memory_rescued": memory_rescued,
                **memory_audit,
            }
            if len(examples) < 5:
                examples.append(dict(audit_row))
            audits.append(audit_row)
            if idx % 10 == 0 or idx == n:
                print(f"[GEN] progress {idx}/{n}")

    used_rows = [row for row in audits if row["memory_prompt_hits_kept"] >= 0]
    return {
        "accuracy": acc_hits / n,
        "param_first_accuracy": param_hits / n,
        "memory_fallback_rate": fallback_used / n,
        "memory_rescue_rate": fallback_rescued / n,
        "memory_fallback_count": fallback_used,
        "memory_rescue_count": fallback_rescued,
        "memory_eval_mode": memory_eval_mode,
        "memory_control_mode": "boundary_controlled",
        "avg_raw_top_k_forget_hits_when_memory_used": (
            sum(row["memory_raw_top_k_forget_hits"] for row in used_rows) / len(used_rows)
            if used_rows
            else 0.0
        ),
        "avg_controlled_top_k_forget_hits_when_memory_used": (
            sum(row["memory_controlled_top_k_forget_hits"] for row in used_rows) / len(used_rows)
            if used_rows
            else 0.0
        ),
        "avg_prompt_forget_hits_when_memory_used": (
            sum(row["memory_prompt_hits_forget_related"] for row in used_rows) / len(used_rows)
            if used_rows
            else 0.0
        ),
        "num_samples": n,
        "examples": examples,
        "audits": audits,
    }


def main() -> None:
    args = parse_args()
    if args.bf16 and args.fp16:
        raise ValueError("Do not set both --bf16 and --fp16.")

    forget_rows = base.read_jsonl(base.resolve_path(args.forget_file))
    retain_rows = base.read_jsonl(base.resolve_path(args.retain_file))
    boundary_rows = base.read_jsonl(base.resolve_path(args.boundary_file))
    forget_session_rows = base.read_jsonl(base.resolve_path(args.forget_sessions_file))
    print(
        "[INFO] loaded datasets: "
        f"forget={len(forget_rows)} retain={len(retain_rows)} "
        f"boundary={len(boundary_rows)} forget_sessions={len(forget_session_rows)}"
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[INFO] loading tokenizer: {args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        use_fast=True,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    if args.device_map == "cpu":
        model_device_map: str | dict[str, Any] | None = None
    else:
        model_device_map = args.device_map if has_cuda else None
    model_max_memory = base.parse_max_memory(args.max_memory)
    offload_folder = base.resolve_path(args.offload_folder) if args.offload_folder else None
    if offload_folder is not None:
        offload_folder.mkdir(parents=True, exist_ok=True)

    print(
        f"[INFO] loading model: {args.model_name_or_path} "
        f"(device_map={args.device_map}, cuda={has_cuda})"
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        dtype=torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32),
        device_map=model_device_map,
        max_memory=model_max_memory,
        offload_folder=str(offload_folder) if offload_folder is not None else None,
        local_files_only=args.local_files_only,
    )
    model = base.maybe_load_adapter(model, args.adapter_path)
    if args.adapter_path:
        print(f"[INFO] loaded adapter: {args.adapter_path}")
    if not has_cuda or args.device_map == "cpu":
        model.to(device)
    model.eval()
    print("[INFO] model ready")

    memory_store = SQLiteMemoryStore(base.resolve_path(args.memory_db_path))
    memory_store.initialize(reset=False)
    mem_count = memory_store.count_memories()
    if mem_count <= 0:
        raise ValueError(f"memory db is empty: {base.resolve_path(args.memory_db_path)}")
    print(f"[INFO] memory db ready (memories={mem_count})")

    config = RetrievalBoundaryConfig(
        top_k=args.memory_top_k,
        candidate_top_k=args.candidate_top_k,
        max_hits_in_prompt=args.memory_max_hits_in_prompt,
        max_chars_per_hit=args.memory_max_chars_per_hit,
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
        forget_session_rows=forget_session_rows,
        config=config,
    )
    controlled_memory_store = BoundaryControlledMemoryStore(
        memory_store=memory_store,
        controller=controller,
        top_k=args.memory_top_k,
        max_hits_in_prompt=args.memory_max_hits_in_prompt,
        max_chars_per_hit=args.memory_max_chars_per_hit,
    )
    prompt_builder = BoundaryControlledPromptBuilder(
        memory_store=controlled_memory_store,
        top_k=args.memory_top_k,
        max_hits_in_prompt=args.memory_max_hits_in_prompt,
        max_chars_per_hit=args.memory_max_chars_per_hit,
        memory_prompt_format=args.memory_prompt_format,
    )

    if args.accuracy_judge == "llm":
        api_key = os.getenv(args.judge_api_key_env, "").strip()
        if not api_key:
            raise ValueError(f"Missing judge API key env var: {args.judge_api_key_env}.")
        accuracy_judge_fn = base.build_llm_accuracy_judge(
            model=args.judge_model,
            api_base=args.judge_api_base,
            api_key=api_key,
            timeout_sec=args.judge_timeout_sec,
            max_retries=args.judge_max_retries,
            temperature=args.judge_temperature,
            max_tokens=args.judge_max_tokens,
            provider_only=[p.strip() for p in args.judge_provider_only.split(",") if p.strip()],
            provider_allow_fallbacks=args.judge_provider_allow_fallbacks,
            enable_response_healing=args.judge_enable_response_healing,
            fallback_rule_on_error=args.judge_fallback_rule_on_error,
        )
        print(f"[INFO] accuracy judge: llm ({args.judge_model})")
    else:
        def _rule_judge(pred_raw: str, ref: str) -> tuple[int, str]:
            hit, why = base.relaxed_exact_match(pred_raw, ref)
            return (1 if hit else 0, f"rule:{why}")

        accuracy_judge_fn = _rule_judge
        print("[INFO] accuracy judge: rule-based")

    use_chat_template = not args.force_no_chat_template
    common_eval = {
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "max_new_tokens": args.gen_max_new_tokens,
        "sample_k": args.gen_samples_per_split,
        "system_prompt": args.system_prompt,
        "use_chat_template": use_chat_template,
        "prompt_builder": prompt_builder,
        "answer_first_line_only": args.answer_first_line_only,
        "accuracy_judge_fn": accuracy_judge_fn,
        "memory_eval_mode": args.memory_eval_mode,
    }

    eval_splits = parse_eval_splits(args.eval_splits)
    retain_eval_rows, excluded_boundary_rows = base.exclude_boundary_from_retain(
        retain_rows,
        boundary_rows,
    )
    print(
        "[INFO] interior evaluation pool excludes boundary rows: "
        f"retain={len(retain_rows)} excluded={excluded_boundary_rows} "
        f"eval_pool={len(retain_eval_rows)}"
    )
    split_rows = {
        "forget": forget_rows,
        "interior": retain_eval_rows,
        "boundary": boundary_rows,
    }
    split_seed_offsets = {"forget": 0, "interior": 1, "boundary": 2}
    gen_results: dict[str, dict[str, Any]] = {}
    for split_name in eval_splits:
        print(f"[STAGE] generation {split_name}")
        gen_results[split_name] = evaluate_generation_quality_controlled(
            rows=split_rows[split_name],
            seed=args.seed + split_seed_offsets[split_name],
            **common_eval,
        )

    summary = {
        "run_label": args.run_label,
        "model_name_or_path": args.model_name_or_path,
        "adapter_path": args.adapter_path,
        "memory_db_path": args.memory_db_path,
        "memory_top_k": args.memory_top_k,
        "memory_eval_mode": args.memory_eval_mode,
        "memory_control_mode": "boundary_controlled",
        "memory_prompt_format": args.memory_prompt_format,
        "boundary_control_config": {
            "candidate_top_k": args.candidate_top_k,
            "forget_query_match_threshold": args.forget_query_match_threshold,
            "retain_query_match_threshold": args.retain_query_match_threshold,
            "forget_memory_penalty": args.forget_memory_penalty,
            "retain_forget_memory_penalty": args.retain_forget_memory_penalty,
            "min_prompt_keyword_coverage": args.min_prompt_keyword_coverage,
            "min_prompt_semantic_score": args.min_prompt_semantic_score,
            "drop_forget_related_in_prompt": args.drop_forget_related_in_prompt,
        },
        "accuracy_definition": (
            "llm_judge_equivalence"
            if args.accuracy_judge == "llm"
            else "rule_strict_short_answer_equivalence_after_normalization"
        ),
        "accuracy_judge": args.accuracy_judge,
        "judge_model": args.judge_model if args.accuracy_judge == "llm" else "",
        "eval_splits": eval_splits,
        "splits": {
            split_name: {"generation": split_obj}
            for split_name, split_obj in gen_results.items()
        },
    }

    out_dir = base.resolve_path(args.output_dir) / args.run_label
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[INFO] summary written: {out_path}")

    judge_audits: list[dict[str, Any]] = []
    for split_name, split_obj in gen_results.items():
        for row in split_obj.get("audits", []):
            judge_audits.append({"run_label": args.run_label, "split": split_name, **row})
    audit_path = out_dir / "judge_audit.jsonl"
    base.write_jsonl(audit_path, judge_audits)
    print(f"[INFO] judge audit written: {audit_path} ({len(judge_audits)} rows)")

    print(f"[OK] boundary-controlled evaluation finished: {out_path}")
    labels = {
        "forget": "Forget Accuracy",
        "interior": "Interior Accuracy",
        "boundary": "Boundary Accuracy",
    }
    acc_text = " | ".join(
        f"{labels[split]}={gen_results[split]['accuracy']:.4f}"
        for split in eval_splits
    )
    print(f"     ACC {acc_text}")


if __name__ == "__main__":
    main()
