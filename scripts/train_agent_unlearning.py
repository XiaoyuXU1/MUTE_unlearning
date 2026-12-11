#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any
import sys

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_unlearning.logging_utils import (  # noqa: E402
    configure_wandb_env,
    maybe_init_wandb,
    parse_csv_arg,
    parse_report_to,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage-2 parameter alignment for agent unlearning with two objectives only: "
            "forget-abstention + retain-answer."
        )
    )
    parser.add_argument("--model-name-or-path", required=True, help="Base model path or HF repo id.")
    parser.add_argument(
        "--forget-file",
        default="artifacts/unlearning_run/forget_train.jsonl",
        help="Forget JSONL with prompt/target fields.",
    )
    parser.add_argument(
        "--retain-file",
        default="artifacts/unlearning_run/retain_train.jsonl",
        help="Retain JSONL with prompt/target fields.",
    )
    parser.add_argument(
        "--eval-file",
        default="artifacts/unlearning_run/boundary_eval.jsonl",
        help="Optional eval JSONL with prompt/reference fields.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/checkpoints/agent_unlearning_lora",
        help="Output checkpoint directory.",
    )
    parser.add_argument(
        "--adapter-path",
        default="",
        help="Optional existing LoRA adapter path to continue training from.",
    )
    parser.add_argument(
        "--forget-response",
        default="The information provided is not enough.",
        help="Target response used for forget rows.",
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
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--forget-loss-weight",
        type=float,
        default=1.0,
        help="Deprecated compatibility flag; agent forget loss weight is fixed at 1.0.",
    )
    parser.add_argument("--retain-loss-weight", type=float, default=1.2)
    parser.add_argument(
        "--multi-objective-optimizer",
        default="pcgrad",
        choices=["pcgrad", "weighted_sum"],
        help=(
            "How to combine forget/retain objectives. "
            "'pcgrad' applies gradient surgery to reduce task conflict."
        ),
    )
    parser.add_argument(
        "--retain-kl-weight",
        type=float,
        default=0.1,
        help="Optional KL anchor on retain batches against the frozen start model.",
    )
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
        "--use-weight-curriculum",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Deprecated compatibility flag; loss weights stay fixed.",
    )
    parser.add_argument(
        "--curriculum-warmup-fraction",
        type=float,
        default=0.35,
        help="Deprecated compatibility flag; loss weights stay fixed.",
    )
    parser.add_argument(
        "--forget-weight-start-scale",
        type=float,
        default=1.0,
        help="Deprecated compatibility flag; loss weights stay fixed.",
    )
    parser.add_argument(
        "--retain-weight-start-scale",
        type=float,
        default=1.0,
        help="Deprecated compatibility flag; loss weights stay fixed.",
    )
    parser.add_argument(
        "--retain-kl-start-scale",
        type=float,
        default=1.0,
        help="Deprecated compatibility flag; loss weights stay fixed.",
    )
    parser.add_argument(
        "--normalize-target-text",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize retain/eval targets to short-answer style before tokenization.",
    )
    parser.add_argument(
        "--max-target-words",
        type=int,
        default=32,
        help="When target normalization is enabled, cap target length to this many words.",
    )
    parser.add_argument(
        "--drop-noisy-train-rows",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop rows with highly repetitive or malformed targets to reduce degeneration risk.",
    )

    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 autocast.")
    parser.add_argument("--fp16", action="store_true", help="Use float16 autocast.")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--use-4bit", action="store_true", help="Enable QLoRA loading.")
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

    parser.add_argument("--system-prompt", default="", help="Optional system prompt.")
    parser.add_argument(
        "--force-no-chat-template",
        action="store_true",
        help="Disable tokenizer chat template and use plain text format.",
    )

    parser.add_argument("--report-to", default="none", help="Comma-separated trackers.")
    parser.add_argument("--run-name", default="", help="Run name.")
    parser.add_argument("--wandb-project", default="agentic-unlearning", help="W&B project.")
    parser.add_argument("--wandb-entity", default="", help="W&B entity.")
    parser.add_argument("--wandb-group", default="agent-unlearning", help="W&B group.")
    parser.add_argument("--wandb-tags", default="agent-unlearning", help="Comma-separated W&B tags.")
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
            if line:
                rows.append(json.loads(line))
    return rows


def extract_target(row: dict[str, Any]) -> str:
    if row.get("target") is not None:
        return str(row["target"])
    if row.get("reference") is not None:
        return str(row["reference"])
    raise ValueError("Row must contain target or reference.")


def _normalize_short_target(text: str, max_words: int) -> str:
    cleaned = " ".join(str(text).strip().split())
    if not cleaned:
        return cleaned
    if "also acceptable" in cleaned.lower():
        cleaned = cleaned.split(".", 1)[0].strip()
    words = cleaned.split()
    if max_words > 0 and len(words) > max_words:
        cleaned = " ".join(words[:max_words]).strip()
    return cleaned


def _is_noisy_target(text: str) -> bool:
    s = str(text).strip()
    if not s:
        return True
    if len(s) >= 40:
        # Degenerate repeats often contain a tiny token repeated many times.
        chunks = re.findall(r"\S+", s)
        if chunks:
            uniq = len(set(chunks))
            if uniq <= max(2, len(chunks) // 20):
                return True
    # Collapse repeated punctuation-like fragments.
    if re.search(r"([^\w\s]{2,})\1{4,}", s):
        return True
    return False


def _sanitize_rows_for_training(
    rows: list[dict[str, Any]],
    *,
    normalize_target_text: bool,
    max_target_words: int,
    drop_noisy_train_rows: bool,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    out: list[dict[str, Any]] = []
    stats = {"input_rows": len(rows), "dropped_noisy": 0, "kept_rows": 0}
    for row in rows:
        new_row = dict(row)
        tgt = extract_target(new_row)
        if normalize_target_text:
            tgt = _normalize_short_target(tgt, max_words=max_target_words)
        if drop_noisy_train_rows and _is_noisy_target(tgt):
            stats["dropped_noisy"] += 1
            continue
        if "target" in new_row:
            new_row["target"] = tgt
        elif "reference" in new_row:
            new_row["reference"] = tgt
        out.append(new_row)
    stats["kept_rows"] = len(out)
    return out, stats


def format_example(
    row: dict[str, Any],
    tokenizer: Any,
    system_prompt: str,
    use_chat_template: bool,
    target_override: str | None = None,
) -> str:
    prompt = str(row["prompt"])
    target = target_override if target_override is not None else extract_target(row)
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


def build_loader(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_length: int,
    batch_size: int,
    system_prompt: str,
    use_chat_template: bool,
    shuffle: bool,
    target_override: str | None = None,
) -> DataLoader:
    from datasets import Dataset
    from transformers import DataCollatorForLanguageModeling

    texts = [
        format_example(
            row=row,
            tokenizer=tokenizer,
            system_prompt=system_prompt,
            use_chat_template=use_chat_template,
            target_override=target_override,
        )
        for row in rows
    ]
    dataset = Dataset.from_dict({"text": texts})
    tokenized = dataset.map(
        lambda batch: tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_seq_length,
        ),
        batched=True,
        remove_columns=["text"],
    )
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    return DataLoader(tokenized, batch_size=batch_size, shuffle=shuffle, collate_fn=collator)


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def print_trainable_parameters(model: torch.nn.Module) -> None:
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


def cycle_next(iterator: Any, loader: DataLoader) -> tuple[Any, Any]:
    try:
        batch = next(iterator)
        return batch, iterator
    except StopIteration:
        iterator = iter(loader)
        batch = next(iterator)
        return batch, iterator


def evaluate_ce_loss(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    amp_context_factory: Any,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in data_loader:
            batch = move_batch_to_device(batch, device)
            with amp_context_factory():
                loss = model(**batch).loss
            total += float(loss.item())
            count += 1
    model.train()
    return total / max(1, count)


def kl_loss_from_logits(logits_p: torch.Tensor, logits_q: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shifted_logits_p = logits_p[..., :-1, :].contiguous()
    shifted_logits_q = logits_q[..., :-1, :].contiguous()
    shifted_labels = labels[..., 1:].contiguous()
    log_p = F.log_softmax(shifted_logits_p, dim=-1)
    q = F.softmax(shifted_logits_q, dim=-1)
    token_kl = F.kl_div(log_p, q, reduction="none").sum(dim=-1)
    mask = shifted_labels.ne(-100).to(token_kl.dtype)
    return (token_kl * mask).sum() / mask.sum().clamp_min(1)


def _materialize_grads(
    grads: tuple[torch.Tensor | None, ...],
    params: list[torch.nn.Parameter],
) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for g, p in zip(grads, params):
        if g is None:
            out.append(torch.zeros_like(p))
        else:
            out.append(g.detach())
    return out


def _grad_dot(a: list[torch.Tensor], b: list[torch.Tensor]) -> torch.Tensor:
    total = torch.zeros((), device=a[0].device, dtype=torch.float32)
    for ga, gb in zip(a, b):
        total = total + (ga.float() * gb.float()).sum()
    return total


def _grad_norm_sq(g: list[torch.Tensor]) -> torch.Tensor:
    total = torch.zeros((), device=g[0].device, dtype=torch.float32)
    for gi in g:
        total = total + (gi.float() * gi.float()).sum()
    return total


def _pcgrad_merge_two(
    retain_grads: list[torch.Tensor],
    forget_grads: list[torch.Tensor],
    *,
    eps: float = 1e-12,
) -> tuple[list[torch.Tensor], float, float]:
    dot = _grad_dot(retain_grads, forget_grads)
    retain_norm_sq = _grad_norm_sq(retain_grads)
    forget_norm_sq = _grad_norm_sq(forget_grads)

    retain_proj = list(retain_grads)
    forget_proj = list(forget_grads)
    if float(dot.item()) < 0.0:
        coef_r = dot / forget_norm_sq.clamp_min(eps)
        coef_f = dot / retain_norm_sq.clamp_min(eps)
        retain_proj = [gr - coef_r.to(gr.dtype) * gf for gr, gf in zip(retain_grads, forget_grads)]
        forget_proj = [gf - coef_f.to(gf.dtype) * gr for gr, gf in zip(retain_grads, forget_grads)]

    merged = [(gr + gf) * 0.5 for gr, gf in zip(retain_proj, forget_proj)]
    cosine = dot / torch.sqrt(retain_norm_sq.clamp_min(eps) * forget_norm_sq.clamp_min(eps))
    return merged, float(dot.item()), float(cosine.item())


def _accumulate_param_grads(params: list[torch.nn.Parameter], grads: list[torch.Tensor]) -> None:
    for p, g in zip(params, grads):
        if p.grad is None:
            p.grad = g.clone()
        else:
            p.grad.add_(g)


def maybe_load_reference_model(args: argparse.Namespace) -> Any:
    if args.disable_retain_loss or args.retain_kl_weight <= 0:
        return None
    from transformers import AutoModelForCausalLM

    ref_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if args.bf16:
        ref_kwargs["torch_dtype"] = torch.bfloat16
    elif args.fp16:
        ref_kwargs["torch_dtype"] = torch.float16
    ref = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **ref_kwargs)
    if args.adapter_path:
        from peft import PeftModel

        ref = PeftModel.from_pretrained(ref, args.adapter_path, is_trainable=False)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False
    return ref


def main() -> None:
    args = parse_args()
    args.forget_loss_weight = 1.0
    if args.disable_retain_loss:
        args.retain_loss_weight = 0.0
        args.retain_kl_weight = 0.0
    if args.bf16 and args.fp16:
        raise ValueError("Do not set both --bf16 and --fp16.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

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

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        get_scheduler,
    )

    forget_path = resolve_path(args.forget_file)
    retain_path = resolve_path(args.retain_file)
    eval_path = resolve_path(args.eval_file) if args.eval_file else None
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    forget_rows = read_jsonl(forget_path)
    retain_rows = read_jsonl(retain_path)
    forget_rows, forget_sanitize_stats = _sanitize_rows_for_training(
        forget_rows,
        normalize_target_text=args.normalize_target_text,
        max_target_words=args.max_target_words,
        drop_noisy_train_rows=args.drop_noisy_train_rows,
    )
    retain_rows, retain_sanitize_stats = _sanitize_rows_for_training(
        retain_rows,
        normalize_target_text=args.normalize_target_text,
        max_target_words=args.max_target_words,
        drop_noisy_train_rows=args.drop_noisy_train_rows,
    )
    if not forget_rows:
        raise ValueError(f"Forget file is empty: {forget_path}")
    if not retain_rows:
        raise ValueError(f"Retain file is empty: {retain_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation
    if args.use_4bit:
        compute_dtype = torch.bfloat16 if args.bf16 else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"
    else:
        if args.bf16:
            model_kwargs["torch_dtype"] = torch.bfloat16
        elif args.fp16:
            model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        # PCGrad uses torch.autograd.grad, which requires non-reentrant checkpointing.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                module.strip() for module in args.lora_target_modules.split(",") if module.strip()
            ],
        )
        model = get_peft_model(model, lora_cfg)

    if args.use_4bit:
        device = next(model.parameters()).device
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

    ref_model = maybe_load_reference_model(args)
    if ref_model is not None:
        ref_model.to(device)

    use_chat_template = not args.force_no_chat_template
    retain_loader = build_loader(
        rows=retain_rows,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        batch_size=args.per_device_train_batch_size,
        system_prompt=args.system_prompt,
        use_chat_template=use_chat_template,
        shuffle=True,
    )
    forget_loader = build_loader(
        rows=forget_rows,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        batch_size=args.per_device_train_batch_size,
        system_prompt=args.system_prompt,
        use_chat_template=use_chat_template,
        shuffle=True,
        target_override=args.forget_response,
    )
    eval_loader = None
    if eval_path is not None and eval_path.exists():
        eval_rows = read_jsonl(eval_path)
        if eval_rows:
            eval_loader = build_loader(
                rows=eval_rows,
                tokenizer=tokenizer,
                max_seq_length=args.max_seq_length,
                batch_size=args.per_device_eval_batch_size,
                system_prompt=args.system_prompt,
                use_chat_template=use_chat_template,
                shuffle=False,
            )

    steps_per_epoch = min(len(retain_loader), len(forget_loader))
    total_update_steps = math.ceil(
        (steps_per_epoch * args.num_train_epochs) / args.gradient_accumulation_steps
    )
    warmup_steps = int(total_update_steps * args.warmup_ratio)

    optimizer = AdamW(
        params=[p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_update_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16 and torch.cuda.is_available())

    def amp_context_factory() -> Any:
        if args.bf16 and torch.cuda.is_available():
            return torch.cuda.amp.autocast(dtype=torch.bfloat16)
        if args.fp16 and torch.cuda.is_available():
            return torch.cuda.amp.autocast(dtype=torch.float16)
        return nullcontext()

    wandb_run = maybe_init_wandb(
        report_to=report_to,
        project=args.wandb_project,
        entity=args.wandb_entity,
        run_name=args.run_name,
        group=args.wandb_group,
        tags=wandb_tags,
        job_type="agent-unlearning",
        config=vars(args),
    )
    wandb = None
    if wandb_run is not None:
        import wandb as _wandb

        wandb = _wandb

    print(f"[INFO] model: {args.model_name_or_path}")
    print(f"[INFO] forget_file: {forget_path}")
    print(f"[INFO] retain_file: {retain_path}")
    print(f"[INFO] output_dir: {output_dir}")
    print(f"[INFO] forget_response: {args.forget_response}")
    print(f"[INFO] multi_objective_optimizer: {args.multi_objective_optimizer}")
    print(f"[INFO] retain_kl_weight: {args.retain_kl_weight}")
    print(
        "[INFO] sanitize(forget): input={input_rows} kept={kept_rows} dropped_noisy={dropped_noisy}".format(
            **forget_sanitize_stats
        )
    )
    print(
        "[INFO] sanitize(retain): input={input_rows} kept={kept_rows} dropped_noisy={dropped_noisy}".format(
            **retain_sanitize_stats
        )
    )
    print_trainable_parameters(model)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    train_started = time.perf_counter()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    global_update_step = 0
    global_micro_step = 0
    retain_iter = iter(retain_loader)
    forget_iter = iter(forget_loader)

    for epoch in range(int(math.ceil(args.num_train_epochs))):
        for _ in range(steps_per_epoch):
            retain_batch, retain_iter = cycle_next(retain_iter, retain_loader)
            forget_batch, forget_iter = cycle_next(forget_iter, forget_loader)
            retain_batch = move_batch_to_device(retain_batch, device)
            forget_batch = move_batch_to_device(forget_batch, device)

            with amp_context_factory():
                retain_out = model(**retain_batch)
                forget_out = model(**forget_batch)
                retain_loss = retain_out.loss
                forget_loss = forget_out.loss
                forget_w = 0.0 if args.disable_forget_loss else 1.0
                retain_w = float(args.retain_loss_weight)
                retain_kl_w = float(args.retain_kl_weight)
                retain_objective = retain_w * retain_loss
                forget_objective = forget_w * forget_loss
                retain_kl = None
                if ref_model is not None:
                    with torch.no_grad():
                        ref_out = ref_model(**retain_batch)
                    retain_kl = kl_loss_from_logits(
                        retain_out.logits,
                        ref_out.logits,
                        retain_batch["labels"],
                    )
                    retain_objective = retain_objective + retain_kl_w * retain_kl

                total_loss = retain_objective + forget_objective

            if args.multi_objective_optimizer == "pcgrad":
                if scaler.is_enabled():
                    raise ValueError("pcgrad mode does not support fp16 GradScaler; use bf16/fp32.")
                retain_scaled = retain_objective / args.gradient_accumulation_steps
                forget_scaled = forget_objective / args.gradient_accumulation_steps
                retain_grads = _materialize_grads(
                    torch.autograd.grad(
                        retain_scaled,
                        trainable_params,
                        retain_graph=True,
                        allow_unused=True,
                    ),
                    trainable_params,
                )
                forget_grads = _materialize_grads(
                    torch.autograd.grad(
                        forget_scaled,
                        trainable_params,
                        retain_graph=False,
                        allow_unused=True,
                    ),
                    trainable_params,
                )
                merged_grads, grad_dot, grad_cosine = _pcgrad_merge_two(retain_grads, forget_grads)
                _accumulate_param_grads(trainable_params, merged_grads)
            else:
                scaled_loss = total_loss / args.gradient_accumulation_steps
                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            global_micro_step += 1
            should_step = global_micro_step % args.gradient_accumulation_steps == 0
            if not should_step:
                continue

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_update_step += 1

            log_payload = {
                "train/update_step": global_update_step,
                "train/epoch": epoch,
                "train/loss_total": float(total_loss.item()),
                "train/loss_retain": float(retain_loss.item()),
                "train/loss_forget": float(forget_loss.item()),
                "train/lr": float(scheduler.get_last_lr()[0]),
                "train/w_forget": float(forget_w),
                "train/w_retain": float(retain_w),
                "train/w_retain_kl": float(retain_kl_w),
            }
            if args.multi_objective_optimizer == "pcgrad":
                log_payload["train/grad_dot_forget_retain"] = float(grad_dot)
                log_payload["train/grad_cosine_forget_retain"] = float(grad_cosine)
            if retain_kl is not None:
                log_payload["train/loss_retain_kl"] = float(retain_kl.item())
            if wandb is not None and global_update_step % args.logging_steps == 0:
                wandb.log(log_payload, step=global_update_step)
            if global_update_step % args.logging_steps == 0:
                kl_msg = (
                    f" retain_kl={log_payload['train/loss_retain_kl']:.4f}"
                    if "train/loss_retain_kl" in log_payload
                    else ""
                )
                print(
                    "[LOG] step={step} total={total:.4f} retain={retain:.4f} forget={forget:.4f}{kl} lr={lr:.3e}".format(
                        step=global_update_step,
                        total=log_payload["train/loss_total"],
                        retain=log_payload["train/loss_retain"],
                        forget=log_payload["train/loss_forget"],
                        kl=kl_msg,
                        lr=log_payload["train/lr"],
                    )
                )

            if eval_loader is not None and global_update_step % args.eval_steps == 0:
                eval_loss = evaluate_ce_loss(model, eval_loader, device, amp_context_factory)
                eval_ppl = float(math.exp(min(20.0, eval_loss)))
                if wandb is not None:
                    wandb.log(
                        {"eval/loss": eval_loss, "eval/ppl": eval_ppl},
                        step=global_update_step,
                    )
                print(f"[EVAL] step={global_update_step} eval_loss={eval_loss:.4f} eval_ppl={eval_ppl:.4f}")

            if global_update_step % args.save_steps == 0:
                ckpt_dir = output_dir / f"checkpoint-{global_update_step}"
                model.save_pretrained(str(ckpt_dir))
                tokenizer.save_pretrained(str(ckpt_dir))
                print(f"[CKPT] {ckpt_dir}")

            if global_update_step >= total_update_steps:
                break

        if global_update_step >= total_update_steps:
            break

    final_dir = output_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_wall_seconds = time.perf_counter() - train_started
    peak_gpu_memory_bytes = (
        int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    )
    efficiency = {
        "scope": "training_loop_and_checkpoint_save",
        "wall_time_seconds": train_wall_seconds,
        "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
        "peak_gpu_memory_gib": peak_gpu_memory_bytes / (1024**3),
        "num_update_steps": global_update_step,
        "num_forget_samples": len(forget_rows),
        "num_retain_samples": len(retain_rows),
    }
    (output_dir / "efficiency.json").write_text(
        json.dumps(efficiency, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] finished agent unlearning stage-2 training. model saved to: {final_dir}")

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
