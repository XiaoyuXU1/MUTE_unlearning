#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any
import sys

import torch
from torch.optim import AdamW


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_unlearning.logging_utils import (
    configure_wandb_env,
    maybe_init_wandb,
    parse_csv_arg,
    parse_report_to,
)
from agentic_unlearning.unlearning_methods import (
    METHOD_REGISTRY,
    UnlearningConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run unlearning algorithm from registry and evaluate forget/retain/boundary."
    )
    parser.add_argument("--method", required=True, choices=sorted(METHOD_REGISTRY.keys()))
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument(
        "--adapter-path",
        default="",
        help="Optional SFT adapter path for starting point.",
    )
    parser.add_argument(
        "--forget-file",
        default="artifacts/unlearning_run/forget_train.jsonl",
    )
    parser.add_argument(
        "--retain-file",
        default="artifacts/unlearning_run/retain_train.jsonl",
    )
    parser.add_argument(
        "--boundary-file",
        default="artifacts/unlearning_run/boundary_eval.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/checkpoints/unlearn_methods",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--system-prompt",
        default="",
        help="Optional system prompt used to format training/eval texts.",
    )
    parser.add_argument("--force-no-chat-template", action="store_true")

    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--retain-weight", type=float, default=1.0)
    parser.add_argument("--npo-beta", type=float, default=0.1)
    parser.add_argument("--npo-scale", type=float, default=2.0)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--simnpo-gamma", type=float, default=0.0)
    parser.add_argument("--rmu-alpha", type=float, default=100.0)
    parser.add_argument("--rmu-c", type=float, default=6.5)
    parser.add_argument("--rmu-layer", type=int, default=-1)
    parser.add_argument("--undial-gamma", type=float, default=1.0)
    parser.add_argument("--pdu-epsilon", type=float, default=1.5)
    parser.add_argument("--pdu-dual-lr", type=float, default=0.01)
    parser.add_argument("--pdu-lambda-init", type=float, default=1.0)
    parser.add_argument("--pdu-warmup-epochs", type=int, default=5)

    parser.add_argument("--report-to", default="none")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--wandb-project", default="agentic-unlearning")
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-group", default="unlearn-methods")
    parser.add_argument("--wandb-tags", default="unlearn,methods")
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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_target(row: dict[str, Any]) -> str:
    if row.get("target") is not None:
        return str(row["target"])
    if row.get("reference") is not None:
        return str(row["reference"])
    raise ValueError("Row must contain target or reference.")


def format_row_to_text(
    row: dict[str, Any],
    tokenizer: Any,
    system_prompt: str,
    use_chat_template: bool,
) -> str:
    prompt = str(row["prompt"])
    target = extract_target(row)
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        messages.append({"role": "assistant", "content": target})
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    prefix = f"System: {system_prompt}\n\n" if system_prompt else ""
    return f"{prefix}User: {prompt}\nAssistant: {target}{tokenizer.eos_token or ''}"


def build_texts(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    system_prompt: str,
    use_chat_template: bool,
) -> list[str]:
    return [
        format_row_to_text(row, tokenizer, system_prompt, use_chat_template)
        for row in rows
    ]


def maybe_load_adapter(model: Any, adapter_path: str) -> Any:
    if not adapter_path:
        return model
    from peft import PeftModel

    return PeftModel.from_pretrained(model, adapter_path, is_trainable=True)


def maybe_load_frozen_reference(
    model_name_or_path: str,
    adapter_path: str,
    bf16: bool,
    fp16: bool,
    device: torch.device,
) -> Any:
    from transformers import AutoModelForCausalLM

    ref = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if bf16 else (torch.float16 if fp16 else torch.float32),
    )
    if adapter_path:
        from peft import PeftModel

        ref = PeftModel.from_pretrained(ref, adapter_path, is_trainable=False)
    ref.to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False
    return ref


def main() -> None:
    args = parse_args()
    if args.bf16 and args.fp16:
        raise ValueError("Do not set both --bf16 and --fp16.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    report_to = parse_report_to(args.report_to)
    wandb_tags = parse_csv_arg(args.wandb_tags)
    configure_wandb_env(
        report_to=report_to,
        project=args.wandb_project,
        entity=args.wandb_entity,
        run_name=args.run_name,
        group=args.wandb_group,
        tags=wandb_tags,
        mode=args.wandb_mode,
        log_model=args.wandb_log_model,
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

    forget_rows = read_jsonl(resolve_path(args.forget_file))
    retain_rows = read_jsonl(resolve_path(args.retain_file))
    boundary_rows = read_jsonl(resolve_path(args.boundary_file))
    if not forget_rows:
        raise ValueError("Forget data is empty.")
    if not retain_rows:
        raise ValueError("Retain data is empty.")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    use_chat_template = not args.force_no_chat_template
    forget_texts = build_texts(forget_rows, tokenizer, args.system_prompt, use_chat_template)
    retain_texts = build_texts(retain_rows, tokenizer, args.system_prompt, use_chat_template)
    boundary_texts = build_texts(boundary_rows, tokenizer, args.system_prompt, use_chat_template)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32),
    )
    model = maybe_load_adapter(model, args.adapter_path)
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)
    model.train()

    infer_model = maybe_load_frozen_reference(
        model_name_or_path=args.model_name_or_path,
        adapter_path=args.adapter_path,
        bf16=args.bf16,
        fp16=args.fp16,
        device=device,
    )

    method_fn = METHOD_REGISTRY[args.method]
    config = UnlearningConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        retain_weight=args.retain_weight,
        npo_beta=args.npo_beta,
        npo_scale=args.npo_scale,
        dpo_beta=args.dpo_beta,
        simnpo_gamma=args.simnpo_gamma,
        rmu_alpha=args.rmu_alpha,
        rmu_c=args.rmu_c,
        rmu_layer=args.rmu_layer,
        undial_gamma=args.undial_gamma,
        pdu_epsilon=args.pdu_epsilon,
        pdu_dual_lr=args.pdu_dual_lr,
        pdu_lambda_init=args.pdu_lambda_init,
        pdu_warmup_epochs=args.pdu_warmup_epochs,
    )

    steps_per_epoch = max(1, (len(forget_texts) + args.batch_size - 1) // args.batch_size)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)

    optimizer = AdamW(
        params=[p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    wandb_run = maybe_init_wandb(
        report_to=report_to,
        project=args.wandb_project,
        entity=args.wandb_entity,
        run_name=args.run_name,
        group=args.wandb_group,
        tags=wandb_tags,
        job_type=f"unlearn-{args.method}",
        config=vars(args),
    )
    wandb = None
    if wandb_run is not None:
        import wandb as _wandb

        wandb = _wandb

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    train_started = time.perf_counter()
    history = method_fn(
        model=model,
        infer_model=infer_model,
        tokenizer=tokenizer,
        forget_data=forget_texts,
        retain_data=retain_texts,
        config=config,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
    )
    out_dir = resolve_path(args.output_dir) / args.method
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir / "final"))
    tokenizer.save_pretrained(str(out_dir / "final"))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_wall_seconds = time.perf_counter() - train_started
    peak_gpu_memory_bytes = (
        int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    )

    summary = {
        "method": args.method,
        "history": history,
        "num_forget_samples": len(forget_texts),
        "num_retain_samples": len(retain_texts),
        "num_boundary_samples": len(boundary_texts),
        "efficiency": {
            "scope": "training_loop_and_checkpoint_save",
            "wall_time_seconds": train_wall_seconds,
            "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
            "peak_gpu_memory_gib": peak_gpu_memory_bytes / (1024**3),
            "num_update_steps": total_steps,
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if wandb is not None:
        for point in history:
            step = int(point.get("epoch", 0))
            payload = {f"train/{k}": v for k, v in point.items()}
            wandb.log(payload, step=step)
        wandb_run.finish()

    print(f"[OK] unlearning method finished: {args.method}")
    print(f"     summary: {summary_path}")
    print(f"     epochs_logged={len(history)}")


if __name__ == "__main__":
    main()
