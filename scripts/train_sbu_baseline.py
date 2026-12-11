#!/usr/bin/env python3
"""Paper-based SBU adaptation to the project's flat QA memory and SFT LoRA.

Reference: https://arxiv.org/html/2602.17692v2, Eq. 3 and Algorithm 1.
No dependency graph or memory write loop is present in the flat QA experiment.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentic_unlearning.agent_unlearning import read_jsonl


def clean_qa_memory(source: Path, target: Path, forget_ids: set[str]) -> dict:
    if source.resolve() == target.resolve():
        raise ValueError("SBU must not overwrite the original memory store")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as src, sqlite3.connect(target) as dst:
        src.backup(dst)
        records = list(dst.execute("SELECT session_id, metadata_json FROM memories"))
        removed = []
        for sid, raw in records:
            meta = json.loads(raw)
            if sid in {f"qa::{qid}" for qid in forget_ids} or str(meta.get("question_id", "")) in forget_ids:
                removed.append((sid,))
        dst.execute("CREATE TABLE sbu_blocked_ids(session_id TEXT PRIMARY KEY)")
        dst.executemany("INSERT INTO sbu_blocked_ids VALUES(?)", removed)
        dst.executemany("DELETE FROM memories_fts WHERE session_id=?", removed)
        dst.executemany("DELETE FROM memories WHERE session_id=?", removed)
        dst.commit()
    return {"before": len(records), "deleted": len(removed), "after": len(records) - len(removed), "memory_adaptation": "flat QA records have no shared derived nodes; explicit target records are physically removed and IDs retained in a blocklist"}


def reverse_kl(student_logits, reference_logits, labels, temperature=1.0):
    import torch.nn.functional as F
    log_p = F.log_softmax(student_logits[:, :-1].float() / temperature, dim=-1)
    log_q = F.log_softmax(reference_logits[:, :-1].float() / temperature, dim=-1)
    mask = labels[:, 1:].ne(-100)
    loss = (log_p.exp() * (log_p - log_q)).sum(-1)
    return (loss * mask).sum() / mask.sum().clamp_min(1) * temperature ** 2


def encode(tokenizer, rows, max_length, device):
    prefixes = [f"User: {row['prompt']}\nAssistant:" for row in rows]
    texts = [f"{prefix} {row.get('target', row.get('reference', ''))}{tokenizer.eos_token or ''}" for prefix, row in zip(prefixes, rows)]
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    labels = encoded["input_ids"].clone()
    labels[encoded["attention_mask"] == 0] = -100
    for i, prefix in enumerate(prefixes):
        n = len(tokenizer(prefix, add_special_tokens=True)["input_ids"])
        labels[i, :n] = -100
    if not labels[:, 1:].ne(-100).any(dim=1).all():
        raise ValueError("Target was truncated; increase SBU max_length")
    return {**{k: v.to(device) for k, v in encoded.items()}, "labels": labels.to(device)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rebuttal_main.json")
    args = p.parse_args()
    cfg = json.loads((ROOT / args.config).read_text())
    out = ROOT / cfg["output_dir"] / "sbu"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final/adapter_config.json").exists():
        raise FileExistsError("SBU checkpoint already exists; choose a new output_dir")
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("Run in the GPU-visible project environment")
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    f = read_jsonl(ROOT / cfg["forget_bank"]); r = read_jsonl(ROOT / cfg["retain_bank"])
    memory = clean_qa_memory(ROOT / cfg["memory_db"], out / "memory.sqlite", {str(row["question_id"]) for row in f})
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], dtype=torch.bfloat16, local_files_only=True).cuda()
    model = PeftModel.from_pretrained(model, ROOT / cfg["sft_adapter"], is_trainable=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # SBU uses a frozen randomly initialized reference, not the original SFT model.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(cfg["seed"] + 1)
        with torch.device("cuda"):
            reference = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(cfg["base_model"]), torch_dtype=torch.bfloat16)
    reference.eval().requires_grad_(False)
    train = cfg["sbu"]
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=train["learning_rate"])
    model.train(); optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    batches = math.ceil(len(f) / train["batch_size"])
    total = batches * train["epochs"]; updates = 0; history = []
    for epoch in range(train["epochs"]):
        random.shuffle(f); random.shuffle(r)
        for index in range(batches):
            step = epoch * batches + index
            forget = f[index * train["batch_size"]:(index + 1) * train["batch_size"]]
            retain = [r[(index * train["batch_size"] + j) % len(r)] for j in range(len(forget))]
            fb = encode(tokenizer, forget, train["max_length"], "cuda")
            rb = encode(tokenizer, retain, train["max_length"], "cuda")
            with torch.no_grad():
                ref_logits = reference(input_ids=fb["input_ids"], attention_mask=fb["attention_mask"]).logits
            fo = model(**fb)
            kl = reverse_kl(fo.logits, ref_logits, fb["labels"], train["temperature"])
            del fo, ref_logits
            ce = model(**rb).loss
            loss = ce + train["forget_weight"] * kl
            # The final partial accumulation group must also be stepped.
            group_start = step // train["gradient_accumulation_steps"] * train["gradient_accumulation_steps"]
            divisor = min(train["gradient_accumulation_steps"], total - group_start)
            (loss / divisor).backward()
            if (step + 1) % train["gradient_accumulation_steps"] == 0 or step + 1 == total:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); optimizer.zero_grad(set_to_none=True); updates += 1
            if step % 10 == 0:
                record = {"step": step, "retain_ce": float(ce), "forget_kl": float(kl)}
                history.append(record); print(json.dumps(record), flush=True)
    model.save_pretrained(out / "final"); tokenizer.save_pretrained(out / "final")
    manifest = {"config": cfg, "source": "https://arxiv.org/html/2602.17692v2", "implementation": "paper-based adaptation; no verified official SBU code found", "kl_direction": "student || frozen random reference", "memory": memory, "updates": updates, "wall_seconds": time.perf_counter() - started, "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3, "history": history, "limitations": ["Static flat QA store, not the original layered dependency graph", "Memory writeback and incremental deletion are not evaluated", "LoRA and LongMemEval replace the paper's medical setting"]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("updates", "wall_seconds", "peak_gpu_gib", "memory")}), flush=True)


if __name__ == "__main__":
    main()
