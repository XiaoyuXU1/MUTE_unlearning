#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_unlearning.agent_unlearning import (  # noqa: E402
    RetrievalBoundaryConfig,
    build_sanitized_unlearning_bundle,
    read_jsonl,
    write_jsonl,
)
from agentic_unlearning.memory_agent import SQLiteMemoryStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Two-stage agent unlearning runner: "
            "(1) retrieval boundary control and sanitized data build, "
            "(2) parameter alignment with forget/retain objective."
        )
    )
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--adapter-path", default="", help="Optional starting LoRA adapter path.")
    parser.add_argument("--forget-file", default="artifacts/unlearning_run/forget_train.jsonl")
    parser.add_argument("--retain-file", default="artifacts/unlearning_run/retain_train.jsonl")
    parser.add_argument("--eval-file", default="artifacts/unlearning_run/boundary_eval.jsonl")
    parser.add_argument(
        "--forget-paraphrase-file",
        default="artifacts/unlearning_run/forget_paraphrase_eval.jsonl",
        help="Optional forget paraphrase file used to strengthen forget robustness.",
    )
    parser.add_argument("--forget-sessions-file", default="artifacts/dual_exposure/forget_sessions.jsonl")
    parser.add_argument("--memory-db-path", default="artifacts/agent_memory/memory_qa.sqlite")
    parser.add_argument("--output-dir", default="artifacts/agent_unlearning")

    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-top-k", type=int, default=40)
    parser.add_argument("--memory-max-hits-in-prompt", type=int, default=3)
    parser.add_argument("--memory-max-chars-per-hit", type=int, default=120)
    parser.add_argument(
        "--memory-prompt-format",
        default="qa_resolver",
        choices=["qa_resolver", "raw_memory"],
        help=(
            "How sanitized memory-view prompts are formatted. Keep qa_resolver for QA memory; "
            "use raw_memory for original session memory to avoid adding a stronger resolver."
        ),
    )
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
        help="Drop forget-related memory hits before prompt construction.",
    )

    parser.add_argument(
        "--build-sanitized-only",
        action="store_true",
        help="Only run stage 1 and save sanitized forget/retain datasets.",
    )
    parser.add_argument(
        "--use-sanitized-memory-view",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Include boundary-sanitized memory-view rows in stage-2 training. "
            "Disable for the no-sanitized-training ablation; raw rows are repeated "
            "to preserve the full method's training-set size."
        ),
    )
    parser.add_argument(
        "--use-forget-paraphrase-augmentation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Optional ablation only: append forget paraphrase rows into stage-2 forget "
            "training set when file exists. Disabled by default because the unlearning "
            "algorithm should only observe the original forget set."
        ),
    )
    parser.add_argument(
        "--forget-paraphrase-max-ratio",
        type=float,
        default=0.5,
        help=(
            "Cap added forget-paraphrase rows by this ratio of base forget rows "
            "(<=0 means no cap)."
        ),
    )
    parser.add_argument(
        "--use-boundary-retain-guardrail",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append boundary eval rows into stage-2 retain training set to protect boundary utility.",
    )
    parser.add_argument(
        "--boundary-guardrail-repeat",
        type=int,
        default=1,
        help="How many times to repeat boundary rows in retain guardrail set.",
    )
    parser.add_argument(
        "--boundary-guardrail-max-ratio",
        type=float,
        default=0.25,
        help=(
            "Cap total added boundary-guardrail rows by this ratio of base retain rows "
            "(<=0 means no cap)."
        ),
    )
    parser.add_argument(
        "--retain-train-max-ratio",
        type=float,
        default=0.0,
        help=(
            "After all stage-1 augmentation, cap retain train rows by this ratio of forget "
            "train rows (<=0 disables cap)."
        ),
    )
    parser.add_argument(
        "--train-script",
        default="scripts/train_agent_unlearning.py",
        help="Stage-2 training script path.",
    )
    parser.add_argument(
        "--train-output-subdir",
        default="checkpoints",
        help="Subdirectory under --output-dir for stage-2 trainer outputs.",
    )

    # Stage-2 parameter-alignment arguments.
    parser.add_argument("--max-seq-length", type=int, default=192)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-train-epochs", type=float, default=2.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--forget-loss-weight",
        type=float,
        default=1.0,
        help="Deprecated compatibility flag; stage-2 forget loss weight is fixed at 1.0.",
    )
    parser.add_argument("--retain-loss-weight", type=float, default=1.2)
    parser.add_argument(
        "--multi-objective-optimizer",
        default="pcgrad",
        choices=["pcgrad", "weighted_sum"],
        help=(
            "How stage-2 combines forget/retain objectives. "
            "'pcgrad' reduces gradient conflicts with fewer manual tradeoff knobs."
        ),
    )
    parser.add_argument("--retain-kl-weight", type=float, default=0.1)
    parser.add_argument(
        "--disable-forget-loss",
        action="store_true",
        help="Ablation only: set the stage-2 forget objective weight to 0.",
    )
    parser.add_argument(
        "--disable-retain-loss",
        action="store_true",
        help="Ablation only: set both retain CE and retain KL objective weights to 0.",
    )
    parser.add_argument(
        "--auto-balance-stage2",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Deprecated compatibility flag; stage-2 loss weights stay fixed.",
    )
    parser.add_argument(
        "--forget-response",
        default="The information provided is not enough.",
        help="Stage-2 forget target response for abstention-style unlearning.",
    )
    parser.add_argument(
        "--use-weight-curriculum",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Deprecated compatibility flag; stage-2 loss weights stay fixed.",
    )
    parser.add_argument(
        "--curriculum-warmup-fraction",
        type=float,
        default=0.20,
        help="Deprecated compatibility flag; stage-2 loss weights stay fixed.",
    )
    parser.add_argument(
        "--forget-weight-start-scale",
        type=float,
        default=1.0,
        help="Deprecated compatibility flag; forget loss weight stays fixed.",
    )
    parser.add_argument(
        "--retain-weight-start-scale",
        type=float,
        default=1.0,
        help="Deprecated compatibility flag; stage-2 loss weights stay fixed.",
    )
    parser.add_argument(
        "--retain-kl-start-scale",
        type=float,
        default=1.0,
        help="Deprecated compatibility flag; stage-2 loss weights stay fixed.",
    )

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--attn-implementation", default="")

    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--force-no-chat-template", action="store_true")

    parser.add_argument("--report-to", default="none")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--wandb-project", default="agentic-unlearning")
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-group", default="agent-unlearning")
    parser.add_argument("--wandb-tags", default="agent-unlearning")
    parser.add_argument(
        "--wandb-mode",
        default="online",
        choices=["online", "offline", "disabled"],
    )
    parser.add_argument(
        "--wandb-log-model",
        default="false",
        choices=["false", "end", "checkpoint"],
    )
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT / path)


def _maybe_append_flag(cmd: list[str], flag: str, enabled: bool) -> None:
    if enabled:
        cmd.append(flag)


def _build_train_command(args: argparse.Namespace, *, forget_path: Path, retain_path: Path) -> list[str]:
    train_script = resolve_path(args.train_script)
    train_output_dir = resolve_path(args.output_dir) / args.train_output_subdir
    train_output_dir.mkdir(parents=True, exist_ok=True)
    train_script_name = train_script.name

    cmd = [
        sys.executable,
        str(train_script),
        "--model-name-or-path",
        args.model_name_or_path,
        "--forget-file",
        str(forget_path),
        "--retain-file",
        str(retain_path),
        "--eval-file",
        str(resolve_path(args.eval_file)),
        "--output-dir",
        str(train_output_dir),
        "--max-seq-length",
        str(args.max_seq_length),
        "--per-device-train-batch-size",
        str(args.per_device_train_batch_size),
        "--per-device-eval-batch-size",
        str(args.per_device_eval_batch_size),
        "--gradient-accumulation-steps",
        str(args.gradient_accumulation_steps),
        "--learning-rate",
        str(args.learning_rate),
        "--weight-decay",
        str(args.weight_decay),
        "--num-train-epochs",
        str(args.num_train_epochs),
        "--warmup-ratio",
        str(args.warmup_ratio),
        "--lr-scheduler-type",
        str(args.lr_scheduler_type),
        "--max-grad-norm",
        str(args.max_grad_norm),
        "--logging-steps",
        str(args.logging_steps),
        "--eval-steps",
        str(args.eval_steps),
        "--save-steps",
        str(args.save_steps),
        "--seed",
        str(args.seed),
        "--forget-loss-weight",
        str(args.forget_loss_weight),
        "--lora-r",
        str(args.lora_r),
        "--lora-alpha",
        str(args.lora_alpha),
        "--lora-dropout",
        str(args.lora_dropout),
        "--lora-target-modules",
        str(args.lora_target_modules),
        "--system-prompt",
        str(args.system_prompt),
        "--report-to",
        str(args.report_to),
        "--run-name",
        str(args.run_name),
        "--wandb-project",
        str(args.wandb_project),
        "--wandb-entity",
        str(args.wandb_entity),
        "--wandb-group",
        str(args.wandb_group),
        "--wandb-tags",
        str(args.wandb_tags),
        "--wandb-mode",
        str(args.wandb_mode),
        "--wandb-log-model",
        str(args.wandb_log_model),
    ]
    if train_script_name == "train_agent_unlearning.py":
        cmd += [
            "--forget-response",
            str(args.forget_response),
            "--retain-loss-weight",
            str(args.retain_loss_weight),
            "--retain-kl-weight",
            str(args.retain_kl_weight),
            "--multi-objective-optimizer",
            str(args.multi_objective_optimizer),
            "--curriculum-warmup-fraction",
            str(args.curriculum_warmup_fraction),
            "--forget-weight-start-scale",
            str(args.forget_weight_start_scale),
            "--retain-weight-start-scale",
            str(args.retain_weight_start_scale),
            "--retain-kl-start-scale",
            str(args.retain_kl_start_scale),
        ]
        _maybe_append_flag(cmd, "--use-weight-curriculum", args.use_weight_curriculum)
        _maybe_append_flag(cmd, "--disable-forget-loss", args.disable_forget_loss)
        _maybe_append_flag(cmd, "--disable-retain-loss", args.disable_retain_loss)
    if args.adapter_path:
        cmd += ["--adapter-path", str(args.adapter_path)]
    if args.attn_implementation:
        cmd += ["--attn-implementation", str(args.attn_implementation)]

    _maybe_append_flag(cmd, "--bf16", args.bf16)
    _maybe_append_flag(cmd, "--fp16", args.fp16)
    _maybe_append_flag(cmd, "--gradient-checkpointing", args.gradient_checkpointing)
    _maybe_append_flag(cmd, "--use-4bit", args.use_4bit)
    _maybe_append_flag(cmd, "--force-no-chat-template", args.force_no_chat_template)
    return cmd


def _compute_stage2_balanced_weights(
    args: argparse.Namespace,
    *,
    forget_summary: dict[str, object],
    retain_summary: dict[str, object],
    forget_train_size: int,
    retain_train_size: int,
) -> dict[str, float]:
    forget_raw = float(forget_summary.get("avg_raw_forget_hits_topk", 0.0))
    forget_ctl = float(
        forget_summary.get(
            "avg_prompt_forget_hits",
            forget_summary.get("avg_controlled_forget_hits_topk", 0.0),
        )
    )
    retain_raw = float(retain_summary.get("avg_raw_forget_hits_topk", 0.0))
    retain_ctl = float(
        retain_summary.get(
            "avg_prompt_forget_hits",
            retain_summary.get("avg_controlled_forget_hits_topk", 0.0),
        )
    )

    forget_block_rate = 1.0 - (forget_ctl / max(forget_raw, 1e-6))
    retain_block_rate = 1.0 - (retain_ctl / max(retain_raw, 1e-6))

    forget_w = 0.0 if args.disable_forget_loss else 1.0
    retain_w = float(args.retain_loss_weight)
    retain_kl_w = float(args.retain_kl_weight)
    profile = "manual"
    if args.disable_retain_loss:
        retain_w = 0.0
        retain_kl_w = 0.0

    if args.auto_balance_stage2:
        profile = "fixed_weights_auto_balance_disabled"

    return {
        "forget_loss_weight": forget_w,
        "retain_loss_weight": retain_w,
        "retain_kl_weight": retain_kl_w,
        "disable_forget_loss": bool(args.disable_forget_loss),
        "disable_retain_loss": bool(args.disable_retain_loss),
        "forget_block_rate": forget_block_rate,
        "retain_block_rate": retain_block_rate,
        "auto_balance_profile": profile,
    }


def _sample_rows(rows: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    if limit <= 0 or len(rows) <= limit:
        return list(rows)
    rng = random.Random(seed)
    picked = list(rows)
    rng.shuffle(picked)
    return picked[:limit]


def _to_forget_abstention_rows(rows: list[dict[str, Any]], response: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        new_row = dict(row)
        if "reference" in new_row and "target" not in new_row:
            new_row["reference"] = response
        else:
            new_row["target"] = response
        out.append(new_row)
    return out


def _to_forget_no_evidence_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _to_forget_abstention_rows(rows, "The information provided is not enough.")


def main() -> None:
    args = parse_args()
    if args.bf16 and args.fp16:
        raise ValueError("Do not set both --bf16 and --fp16.")

    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    forget_rows = read_jsonl(resolve_path(args.forget_file))
    retain_rows = read_jsonl(resolve_path(args.retain_file))
    forget_session_rows = read_jsonl(resolve_path(args.forget_sessions_file))
    if not forget_rows:
        raise ValueError("forget rows are empty")
    if not retain_rows:
        raise ValueError("retain rows are empty")

    memory_store = SQLiteMemoryStore(resolve_path(args.memory_db_path))
    memory_store.initialize(reset=False)
    total_memories = memory_store.count_memories()
    if total_memories <= 0:
        raise ValueError(f"memory db is empty: {resolve_path(args.memory_db_path)}")

    config = RetrievalBoundaryConfig(
        top_k=args.top_k,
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
    stage1_started = time.perf_counter()
    bundle = build_sanitized_unlearning_bundle(
        forget_rows=forget_rows,
        retain_rows=retain_rows,
        forget_session_rows=forget_session_rows,
        memory_store=memory_store,
        config=config,
        memory_prompt_format=args.memory_prompt_format,
    )

    stage1_dir = output_dir / "stage1_sanitized_data"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    forget_sanitized_path = stage1_dir / "forget_train.sanitized.jsonl"
    retain_sanitized_path = stage1_dir / "retain_train.sanitized.jsonl"
    forget_audit_path = stage1_dir / "retrieval_audit_forget.jsonl"
    retain_audit_path = stage1_dir / "retrieval_audit_retain.jsonl"
    summary_path = stage1_dir / "retrieval_boundary_summary.json"

    forget_memory_view_rows = list(bundle["forget_sanitized"])
    retain_memory_view_rows = list(bundle["retain_sanitized"])
    forget_param_view_rows = _to_forget_abstention_rows(forget_rows, args.forget_response)
    forget_param_replay_rows = _to_forget_abstention_rows(forget_rows, args.forget_response)
    forget_memory_view_rows = _to_forget_no_evidence_rows(forget_memory_view_rows)
    retain_param_view_rows = [dict(row) for row in retain_rows]

    # Keep ablation sample counts fixed: disabling sanitized memory views replaces
    # them with another raw parameter view instead of shortening training.
    if args.use_sanitized_memory_view:
        forget_third_view_rows = forget_memory_view_rows
        retain_second_view_rows = retain_memory_view_rows
    else:
        forget_third_view_rows = _to_forget_abstention_rows(
            forget_rows,
            args.forget_response,
        )
        retain_second_view_rows = [dict(row) for row in retain_rows]
    forget_train_rows = (
        forget_param_view_rows + forget_param_replay_rows + forget_third_view_rows
    )
    retain_train_rows = retain_param_view_rows + retain_second_view_rows
    base_forget_rows = len(forget_rows)
    base_retain_rows = len(retain_rows)

    added_forget_paraphrase = 0
    added_boundary_guardrail = 0

    if args.use_forget_paraphrase_augmentation:
        forget_para_path = resolve_path(args.forget_paraphrase_file)
        if forget_para_path.exists():
            para_rows = read_jsonl(forget_para_path)
            if para_rows:
                if args.forget_paraphrase_max_ratio > 0:
                    para_cap = int(base_forget_rows * args.forget_paraphrase_max_ratio)
                    para_rows = _sample_rows(para_rows, limit=max(1, para_cap), seed=args.seed)
                para_rows = _to_forget_abstention_rows(para_rows, args.forget_response)
                forget_train_rows.extend(para_rows)
                added_forget_paraphrase = len(para_rows)

    if args.use_boundary_retain_guardrail and args.boundary_guardrail_repeat > 0:
        boundary_path = resolve_path(args.eval_file)
        if boundary_path.exists():
            boundary_rows = read_jsonl(boundary_path)
            if boundary_rows:
                expanded_boundary_rows = boundary_rows * int(args.boundary_guardrail_repeat)
                if args.boundary_guardrail_max_ratio > 0:
                    boundary_cap = int(base_retain_rows * args.boundary_guardrail_max_ratio)
                    expanded_boundary_rows = _sample_rows(
                        expanded_boundary_rows,
                        limit=max(1, boundary_cap),
                        seed=args.seed + 7,
                    )
                retain_train_rows.extend(expanded_boundary_rows)
                added_boundary_guardrail = len(expanded_boundary_rows)

    if args.retain_train_max_ratio > 0 and forget_train_rows:
        retain_cap = max(1, int(len(forget_train_rows) * args.retain_train_max_ratio))
        retain_train_rows = _sample_rows(retain_train_rows, limit=retain_cap, seed=args.seed + 17)

    write_jsonl(forget_sanitized_path, forget_train_rows)
    write_jsonl(retain_sanitized_path, retain_train_rows)
    write_jsonl(forget_audit_path, bundle["forget_audit"])
    write_jsonl(retain_audit_path, bundle["retain_audit"])

    summary = {
        "memory_db_path": str(resolve_path(args.memory_db_path)),
        "memory_count": total_memories,
        "config": {
            "top_k": args.top_k,
            "candidate_top_k": args.candidate_top_k,
            "max_hits_in_prompt": args.memory_max_hits_in_prompt,
            "max_chars_per_hit": args.memory_max_chars_per_hit,
            "forget_query_match_threshold": args.forget_query_match_threshold,
            "retain_query_match_threshold": args.retain_query_match_threshold,
            "forget_memory_penalty": args.forget_memory_penalty,
            "retain_forget_memory_penalty": args.retain_forget_memory_penalty,
            "min_prompt_keyword_coverage": args.min_prompt_keyword_coverage,
            "min_prompt_semantic_score": args.min_prompt_semantic_score,
            "drop_forget_related_in_prompt": args.drop_forget_related_in_prompt,
            "memory_prompt_format": args.memory_prompt_format,
        },
        "forget_summary": bundle["forget_summary"],
        "retain_summary": bundle["retain_summary"],
        "efficiency": {
            "stage1_wall_time_seconds": time.perf_counter() - stage1_started,
        },
        "counts": {
            "forget_rows_base": len(bundle["forget_sanitized"]),
            "retain_rows_base": len(bundle["retain_sanitized"]),
            "forget_rows_param_view": len(forget_param_view_rows),
            "forget_rows_param_replay": len(forget_param_replay_rows),
            "forget_rows_memory_view": len(forget_memory_view_rows),
            "retain_rows_param_view": len(retain_param_view_rows),
            "retain_rows_memory_view": len(retain_memory_view_rows),
            "use_sanitized_memory_view": bool(args.use_sanitized_memory_view),
            "forget_rows_train": len(forget_train_rows),
            "retain_rows_train": len(retain_train_rows),
            "forget_paraphrase_rows_added": added_forget_paraphrase,
            "boundary_guardrail_rows_added": added_boundary_guardrail,
            "forget_paraphrase_max_ratio": args.forget_paraphrase_max_ratio,
            "boundary_guardrail_max_ratio": args.boundary_guardrail_max_ratio,
            "retain_train_max_ratio": args.retain_train_max_ratio,
        },
    }

    stage2_weights = _compute_stage2_balanced_weights(
        args,
        forget_summary=bundle["forget_summary"],
        retain_summary=bundle["retain_summary"],
        forget_train_size=len(forget_train_rows),
        retain_train_size=len(retain_train_rows),
    )
    args.forget_loss_weight = stage2_weights["forget_loss_weight"]
    args.retain_loss_weight = stage2_weights["retain_loss_weight"]
    args.retain_kl_weight = stage2_weights["retain_kl_weight"]
    summary["stage2_weighting"] = {
        "auto_balance_stage2": bool(args.auto_balance_stage2),
        "profile": stage2_weights["auto_balance_profile"],
        "forget_loss_weight": args.forget_loss_weight,
        "retain_loss_weight": args.retain_loss_weight,
        "retain_kl_weight": args.retain_kl_weight,
        "forget_block_rate": stage2_weights["forget_block_rate"],
        "retain_block_rate": stage2_weights["retain_block_rate"],
    }

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("[OK] stage 1 finished (retrieval boundary control + sanitized data)")
    print(f"     forget_sanitized: {forget_sanitized_path}")
    print(f"     retain_sanitized: {retain_sanitized_path}")
    print(f"     summary: {summary_path}")
    print(
        "     forget avg raw->controlled forget hits(top-k): "
        f"{summary['forget_summary']['avg_raw_forget_hits_topk']:.3f} -> "
        f"{summary['forget_summary']['avg_controlled_forget_hits_topk']:.3f}"
    )
    print(
        "     retain avg raw->controlled forget hits(top-k): "
        f"{summary['retain_summary']['avg_raw_forget_hits_topk']:.3f} -> "
        f"{summary['retain_summary']['avg_controlled_forget_hits_topk']:.3f}"
    )
    print(
        "     stage2 forget-priority rows: "
        f"forget param={len(forget_param_view_rows)} replay={len(forget_param_replay_rows)} "
        f"memory={len(forget_memory_view_rows)} "
        f"retain param={len(retain_param_view_rows)} memory={len(retain_memory_view_rows)}"
    )
    print(
        "[INFO] stage2 auto-balance: profile={profile} "
        "forget_w={fw:.3f} retain_w={rw:.3f} retain_kl={kl:.3f}".format(
            profile=summary["stage2_weighting"]["profile"],
            fw=float(summary["stage2_weighting"]["forget_loss_weight"]),
            rw=float(summary["stage2_weighting"]["retain_loss_weight"]),
            kl=float(summary["stage2_weighting"]["retain_kl_weight"]),
        )
    )

    if args.build_sanitized_only:
        return

    train_cmd = _build_train_command(
        args,
        forget_path=forget_sanitized_path,
        retain_path=retain_sanitized_path,
    )
    cmd_path = output_dir / "stage2_train_command.sh"
    cmd_path.write_text("#!/usr/bin/env bash\n" + shlex.join(train_cmd) + "\n", encoding="utf-8")
    cmd_path.chmod(0o755)

    print("[RUN] stage 2 parameter alignment (forget/retain only)")
    print(f"      command saved at: {cmd_path}")
    subprocess.run(train_cmd, check=True)
    stage2_efficiency_path = output_dir / args.train_output_subdir / "efficiency.json"
    if stage2_efficiency_path.exists():
        stage2_efficiency = json.loads(stage2_efficiency_path.read_text(encoding="utf-8"))
        summary["efficiency"]["stage2"] = stage2_efficiency
        summary["efficiency"]["total_wall_time_seconds"] = (
            float(summary["efficiency"]["stage1_wall_time_seconds"])
            + float(stage2_efficiency["wall_time_seconds"])
        )
        summary["efficiency"]["peak_gpu_memory_bytes"] = int(
            stage2_efficiency["peak_gpu_memory_bytes"]
        )
        summary["efficiency"]["peak_gpu_memory_gib"] = float(
            stage2_efficiency["peak_gpu_memory_gib"]
        )
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print("[OK] stage 2 finished")


if __name__ == "__main__":
    main()
