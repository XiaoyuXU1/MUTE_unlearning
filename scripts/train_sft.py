#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_unlearning.logging_utils import configure_wandb_env, parse_csv_arg, parse_report_to


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SFT training script for Llama/Qwen using TRL + LoRA."
    )
    parser.add_argument("--model-name-or-path", required=True, help="Base model path or HF repo id.")
    parser.add_argument(
        "--train-file",
        default="artifacts/contaminated_agent/parameter_contaminated_train.jsonl",
        help="JSONL training file. Expected fields: prompt + target/reference.",
    )
    parser.add_argument(
        "--eval-file",
        default="",
        help="Optional JSONL eval file. Expected fields: prompt + target/reference.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/checkpoints/sft_lora",
        help="Output checkpoint directory.",
    )
    parser.add_argument("--max-seq-length", type=int, default=192)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-train-epochs", type=float, default=2.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--use-4bit",
        action="store_true",
        help="Enable QLoRA base model loading in 4-bit (bitsandbytes).",
    )
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 training.")
    parser.add_argument("--fp16", action="store_true", help="Use float16 training.")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--attn-implementation",
        default="",
        help="Optional attention impl, e.g. flash_attention_2.",
    )

    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated target modules for LoRA.",
    )

    parser.add_argument(
        "--system-prompt",
        default="",
        help="Optional system prompt prepended to all samples.",
    )
    parser.add_argument(
        "--response-only-loss",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train with completion-only loss (prompt tokens masked out).",
    )
    parser.add_argument(
        "--short-answer-target",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize targets to short-answer style for SFT.",
    )
    parser.add_argument(
        "--max-target-words",
        type=int,
        default=24,
        help="When short-answer-target is enabled, cap target length to this many words.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load model/tokenizer only from local cache/files.",
    )
    parser.add_argument(
        "--force-no-chat-template",
        action="store_true",
        help="Disable tokenizer chat template and use plain prompt format.",
    )
    parser.add_argument(
        "--report-to",
        default="none",
        help="Comma-separated trackers, e.g. 'wandb' or 'none'.",
    )
    parser.add_argument("--run-name", default="", help="Run name for trainer logs/checkpoints.")
    parser.add_argument("--wandb-project", default="agentic-unlearning", help="W&B project name.")
    parser.add_argument("--wandb-entity", default="", help="W&B entity/team name.")
    parser.add_argument("--wandb-group", default="", help="W&B run group.")
    parser.add_argument("--wandb-tags", default="sft", help="Comma-separated W&B tags.")
    parser.add_argument(
        "--wandb-mode",
        default="online",
        choices=["online", "offline", "disabled"],
        help="W&B mode.",
    )
    parser.add_argument(
        "--wandb-log-model",
        default="false",
        choices=["false", "end", "checkpoint"],
        help="W&B model artifact logging mode.",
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
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _extract_target(row: dict[str, Any]) -> str:
    if "target" in row and row["target"] is not None:
        return str(row["target"])
    if "reference" in row and row["reference"] is not None:
        return str(row["reference"])
    raise ValueError("Row must contain `target` or `reference` field.")


def _normalize_short_target(target: str, max_words: int) -> str:
    text = " ".join(target.strip().split())
    if not text:
        return text
    if "also acceptable" in text.lower():
        text = text.split(".", 1)[0].strip()
    # Keep short-answer style while preserving "not enough information" semantics.
    if text.lower().startswith("the information provided is not enough"):
        sentences = re.split(r"(?<=[.!?])\s+", text)
        if len(sentences) >= 2 and sentences[1].lower().startswith("you mentioned"):
            text = f"{sentences[0]} {sentences[1]}".strip()
        else:
            text = sentences[0].strip()
    words = text.split()
    if max_words > 0 and len(words) > max_words:
        text = " ".join(words[:max_words]).strip()
    return text


def _format_prompt(
    row: dict[str, Any],
    system_prompt: str,
    use_chat_template: bool,
) -> str | list[dict[str, str]]:
    prompt = str(row["prompt"])

    if use_chat_template:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    prefix = f"System: {system_prompt}\n\n" if system_prompt else ""
    return f"{prefix}User: {prompt}\nAssistant:"


def _format_completion(
    target: str,
    tokenizer: Any,
    use_chat_template: bool,
) -> str | list[dict[str, str]]:
    if use_chat_template:
        return [{"role": "assistant", "content": target}]
    return f" {target}{tokenizer.eos_token or ''}"


def build_prompt_completion_dataset(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    system_prompt: str,
    use_chat_template: bool,
    short_answer_target: bool,
    max_target_words: int,
) -> Any:
    from datasets import Dataset

    records: list[dict[str, Any]] = []
    for row in rows:
        target = _extract_target(row)
        if short_answer_target:
            target = _normalize_short_target(target, max_words=max_target_words)
        records.append(
            {
                "prompt": _format_prompt(
                    row=row,
                    system_prompt=system_prompt,
                    use_chat_template=use_chat_template,
                ),
                "completion": _format_completion(
                    target=target,
                    tokenizer=tokenizer,
                    use_chat_template=use_chat_template,
                ),
            }
        )
    return Dataset.from_list(records)


def print_trainable_parameters(model: Any) -> None:
    trainable_params = 0
    all_params = 0
    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    ratio = 100 * trainable_params / all_params if all_params else 0.0
    print(
        f"[INFO] trainable params: {trainable_params:,d} | all params: {all_params:,d} | trainable%: {ratio:.4f}"
    )


def main() -> None:
    args = parse_args()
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

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_path = resolve_path(args.train_file)
    eval_path = resolve_path(args.eval_file) if args.eval_file else None
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.bf16 and args.fp16:
        raise ValueError("Do not set both --bf16 and --fp16.")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        use_fast=True,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quantization_config = None
    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
    }

    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation

    if args.use_4bit:
        compute_dtype = torch.bfloat16 if args.bf16 else torch.float16
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["quantization_config"] = quantization_config
        model_kwargs["device_map"] = "auto"
    else:
        if args.bf16:
            model_kwargs["dtype"] = torch.bfloat16
        elif args.fp16:
            model_kwargs["dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        local_files_only=args.local_files_only,
        **model_kwargs,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            module.strip() for module in args.lora_target_modules.split(",") if module.strip()
        ],
    )

    train_rows = read_jsonl(train_path)
    if not train_rows:
        raise ValueError(f"Training file is empty: {train_path}")
    use_chat_template = (not args.force_no_chat_template) and bool(
        getattr(tokenizer, "chat_template", None)
    )
    train_dataset = build_prompt_completion_dataset(
        rows=train_rows,
        tokenizer=tokenizer,
        system_prompt=args.system_prompt,
        use_chat_template=use_chat_template,
        short_answer_target=args.short_answer_target,
        max_target_words=args.max_target_words,
    )

    eval_dataset = None
    evaluation_strategy = "no"
    if eval_path is not None and eval_path.exists():
        eval_rows = read_jsonl(eval_path)
        eval_dataset = build_prompt_completion_dataset(
            rows=eval_rows,
            tokenizer=tokenizer,
            system_prompt=args.system_prompt,
            use_chat_template=use_chat_template,
            short_answer_target=args.short_answer_target,
            max_target_words=args.max_target_words,
        )
        evaluation_strategy = "steps"

    sft_args = SFTConfig(
        output_dir=str(output_dir),
        dataset_text_field="text",
        max_length=args.max_seq_length,
        packing=False,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_train_epochs=args.num_train_epochs,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_ratio=args.warmup_ratio,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy=evaluation_strategy,
        eval_steps=args.eval_steps if evaluation_strategy == "steps" else None,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        run_name=args.run_name or None,
        report_to=report_to,
        seed=args.seed,
        completion_only_loss=args.response_only_loss,
        assistant_only_loss=args.response_only_loss and use_chat_template,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    print(f"[INFO] model: {args.model_name_or_path}")
    print(f"[INFO] train_file: {train_path}")
    if eval_path is not None:
        print(f"[INFO] eval_file: {eval_path}")
    print(f"[INFO] output_dir: {output_dir}")
    print(f"[INFO] train_examples: {len(train_dataset)}")
    print(f"[INFO] use_chat_template: {use_chat_template}")
    print(f"[INFO] response_only_loss: {args.response_only_loss}")
    print(f"[INFO] short_answer_target: {args.short_answer_target}")
    print(f"[INFO] report_to: {report_to}")
    print_trainable_parameters(trainer.model)

    trainer.train()
    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(str(output_dir / "final"))
    print(f"[OK] finished SFT. model saved to: {output_dir / 'final'}")


if __name__ == "__main__":
    main()
