from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class UnlearningConfig:
    epochs: int = 3
    batch_size: int = 8
    max_length: int = 256
    retain_weight: float = 1.0
    npo_beta: float = 0.1
    npo_scale: float = 2.0
    dpo_beta: float = 0.1
    simnpo_gamma: float = 0.0
    rmu_alpha: float = 100.0
    rmu_c: float = 6.5
    rmu_layer: int = -1
    undial_gamma: float = 1.0
    pdu_epsilon: float = 1.5
    pdu_dual_lr: float = 0.01
    pdu_lambda_init: float = 1.0
    pdu_warmup_epochs: int = 5


def chunked(data: List[str], batch_size: int) -> Iterable[List[str]]:
    for i in range(0, len(data), batch_size):
        yield data[i : i + batch_size]


def tokenize_batch(tokenizer, texts: List[str], max_length: int, device: torch.device) -> Dict[str, torch.Tensor]:
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    ).to(device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    labels = input_ids.masked_fill(attention_mask == 0, -100)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def get_batch_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shifted_labels = labels[..., 1:].contiguous()
    shifted_logits = logits[..., :-1, :].contiguous()
    loss_fct = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    return loss_fct(shifted_logits.transpose(-1, -2), shifted_labels).sum(dim=-1)


def get_token_counts(labels: torch.Tensor) -> torch.Tensor:
    shifted_labels = labels[..., 1:].contiguous()
    return shifted_labels.ne(-100).sum(dim=-1).clamp_min(1).to(labels.dtype)


def kl_loss_from_logits(logits_p: torch.Tensor, logits_q: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shifted_logits_p = logits_p[..., :-1, :].contiguous()
    shifted_logits_q = logits_q[..., :-1, :].contiguous()
    shifted_labels = labels[..., 1:].contiguous()

    log_p = F.log_softmax(shifted_logits_p, dim=-1)
    q = F.softmax(shifted_logits_q, dim=-1)
    token_kl = F.kl_div(log_p, q, reduction="none").sum(dim=-1)
    mask = shifted_labels.ne(-100).to(token_kl.dtype)
    return (token_kl * mask).sum() / mask.sum().clamp_min(1)


def _retain_batch(retain_data: List[str], start: int, size: int) -> List[str]:
    if not retain_data:
        raise ValueError("retain_data is empty but method requires retain data")
    out = []
    n = len(retain_data)
    for i in range(size):
        out.append(retain_data[(start + i) % n])
    return out


def gradient_ascent_descent(
    model,
    infer_model,
    tokenizer,
    forget_data: List[str],
    retain_data: List[str],
    config: UnlearningConfig,
    optimizer,
    scheduler,
    device: torch.device,
) -> List[Dict]:
    history = []
    if not forget_data:
        return history

    retain_w = config.retain_weight
    for epoch in range(config.epochs):
        random.shuffle(forget_data)
        random.shuffle(retain_data)
        model.train()
        running_loss = 0.0
        steps = 0

        for step, forget_batch in enumerate(chunked(forget_data, config.batch_size)):
            retain_batch = _retain_batch(retain_data, step * config.batch_size, len(forget_batch))

            f = tokenize_batch(tokenizer, forget_batch, config.max_length, device)
            r = tokenize_batch(tokenizer, retain_batch, config.max_length, device)

            optimizer.zero_grad(set_to_none=True)

            forget_outputs = model(**f)
            loss_forget = -forget_outputs.loss

            retain_outputs = model(**r)
            loss_retain = retain_outputs.loss

            loss = loss_forget + retain_w * loss_retain
            loss.backward()
            optimizer.step()
            scheduler.step()

            steps += 1
            running_loss += float(loss.item())

        avg = running_loss / max(1, steps)
        history.append({"epoch": epoch + 1, "avg_loss": avg})

    return history


def gradient_ascent_kl(
    model,
    infer_model,
    tokenizer,
    forget_data: List[str],
    retain_data: List[str],
    config: UnlearningConfig,
    optimizer,
    scheduler,
    device: torch.device,
) -> List[Dict]:
    if infer_model is None:
        raise ValueError("gradient_ascent_kl requires infer_model")

    history = []
    if not forget_data:
        return history

    infer_model.eval()
    for p in infer_model.parameters():
        p.requires_grad = False

    retain_w = config.retain_weight
    for epoch in range(config.epochs):
        random.shuffle(forget_data)
        random.shuffle(retain_data)
        model.train()
        running_loss = 0.0
        steps = 0

        for step, forget_batch in enumerate(chunked(forget_data, config.batch_size)):
            retain_batch = _retain_batch(retain_data, step * config.batch_size, len(forget_batch))

            f = tokenize_batch(tokenizer, forget_batch, config.max_length, device)
            r = tokenize_batch(tokenizer, retain_batch, config.max_length, device)

            optimizer.zero_grad(set_to_none=True)

            forget_outputs = model(**f)
            loss_forget = -forget_outputs.loss

            retain_outputs = model(**r)
            with torch.no_grad():
                infer_retain_outputs = infer_model(**r)

            loss_retain = kl_loss_from_logits(retain_outputs.logits, infer_retain_outputs.logits, r["labels"])

            loss = loss_forget + retain_w * loss_retain
            loss.backward()
            optimizer.step()
            scheduler.step()

            steps += 1
            running_loss += float(loss.item())

        avg = running_loss / max(1, steps)
        history.append({"epoch": epoch + 1, "avg_loss": avg})

    return history


def gradient_ascent(
    model,
    infer_model,
    tokenizer,
    forget_data: List[str],
    retain_data: List[str],
    config: UnlearningConfig,
    optimizer,
    scheduler,
    device: torch.device,
) -> List[Dict]:
    history = []
    if not forget_data:
        return history

    for epoch in range(config.epochs):
        random.shuffle(forget_data)
        model.train()
        running_loss = 0.0
        steps = 0

        for forget_batch in chunked(forget_data, config.batch_size):
            f = tokenize_batch(tokenizer, forget_batch, config.max_length, device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(**f)
            loss = -outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()

            steps += 1
            running_loss += float(loss.item())

        avg = running_loss / max(1, steps)
        history.append({"epoch": epoch + 1, "avg_loss": avg})

    return history


def npo_kl(
    model,
    infer_model,
    tokenizer,
    forget_data: List[str],
    retain_data: List[str],
    config: UnlearningConfig,
    optimizer,
    scheduler,
    device: torch.device,
) -> List[Dict]:
    if infer_model is None:
        raise ValueError("npo_kl requires infer_model")

    history = []
    if not forget_data:
        return history

    infer_model.eval()
    for p in infer_model.parameters():
        p.requires_grad = False

    beta = config.npo_beta
    scale = config.npo_scale / max(beta, 1e-12)
    retain_w = config.retain_weight

    for epoch in range(config.epochs):
        random.shuffle(forget_data)
        random.shuffle(retain_data)
        model.train()
        running_loss = 0.0
        steps = 0

        for step, forget_batch in enumerate(chunked(forget_data, config.batch_size)):
            retain_batch = _retain_batch(retain_data, step * config.batch_size, len(forget_batch))

            f = tokenize_batch(tokenizer, forget_batch, config.max_length, device)
            r = tokenize_batch(tokenizer, retain_batch, config.max_length, device)

            optimizer.zero_grad(set_to_none=True)

            forget_outputs = model(**f)
            retain_outputs = model(**r)

            with torch.no_grad():
                infer_forget_outputs = infer_model(**f)
                infer_retain_outputs = infer_model(**r)

            loss_forget_current = get_batch_loss(forget_outputs.logits, f["labels"])
            loss_forget_oracle = get_batch_loss(infer_forget_outputs.logits, f["labels"])
            neg_log_ratios = loss_forget_current - loss_forget_oracle
            loss_forget = -F.logsigmoid(beta * neg_log_ratios).mean() * scale

            loss_retain = kl_loss_from_logits(retain_outputs.logits, infer_retain_outputs.logits, r["labels"])

            loss = loss_forget + retain_w * loss_retain
            loss.backward()
            optimizer.step()
            scheduler.step()

            steps += 1
            running_loss += float(loss.item())

        avg = running_loss / max(1, steps)
        history.append({"epoch": epoch + 1, "avg_loss": avg})

    return history


def npo(
    model,
    infer_model,
    tokenizer,
    forget_data: List[str],
    retain_data: List[str],
    config: UnlearningConfig,
    optimizer,
    scheduler,
    device: torch.device,
) -> List[Dict]:
    if infer_model is None:
        raise ValueError("npo requires infer_model")

    history = []
    if not forget_data:
        return history

    infer_model.eval()
    for p in infer_model.parameters():
        p.requires_grad = False

    beta = config.npo_beta
    scale = config.npo_scale / max(beta, 1e-12)

    for epoch in range(config.epochs):
        random.shuffle(forget_data)
        model.train()
        running_loss = 0.0
        steps = 0

        for forget_batch in chunked(forget_data, config.batch_size):
            f = tokenize_batch(tokenizer, forget_batch, config.max_length, device)

            optimizer.zero_grad(set_to_none=True)

            forget_outputs = model(**f)
            with torch.no_grad():
                infer_forget_outputs = infer_model(**f)

            loss_forget_current = get_batch_loss(forget_outputs.logits, f["labels"])
            loss_forget_oracle = get_batch_loss(infer_forget_outputs.logits, f["labels"])
            neg_log_ratios = loss_forget_current - loss_forget_oracle
            loss = -F.logsigmoid(beta * neg_log_ratios).mean() * scale

            loss.backward()
            optimizer.step()
            scheduler.step()

            steps += 1
            running_loss += float(loss.item())

        avg = running_loss / max(1, steps)
        history.append({"epoch": epoch + 1, "avg_loss": avg})

    return history


def random_label(
    model,
    infer_model,
    tokenizer,
    forget_data: List[str],
    retain_data: List[str],
    config: UnlearningConfig,
    optimizer,
    scheduler,
    device: torch.device,
) -> List[Dict]:
    history = []
    if not forget_data:
        return history

    vocab_size = getattr(tokenizer, "vocab_size", None)
    if vocab_size is None:
        raise ValueError("tokenizer.vocab_size is required for random_label")

    for epoch in range(config.epochs):
        random.shuffle(forget_data)
        model.train()
        running_loss = 0.0
        steps = 0

        for forget_batch in chunked(forget_data, config.batch_size):
            f = tokenize_batch(tokenizer, forget_batch, config.max_length, device)

            random_labels = torch.randint(0, vocab_size, f["labels"].shape, device=device)
            random_labels = random_labels.masked_fill(f["attention_mask"] == 0, -100)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                input_ids=f["input_ids"],
                attention_mask=f["attention_mask"],
                labels=random_labels,
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()

            steps += 1
            running_loss += float(loss.item())

        avg = running_loss / max(1, steps)
        history.append({"epoch": epoch + 1, "avg_loss": avg})

    return history


def altpo(
    model,
    infer_model,
    tokenizer,
    forget_data: List[str],
    retain_data: List[str],
    config: UnlearningConfig,
    optimizer,
    scheduler,
    device: torch.device,
) -> List[Dict]:
    if infer_model is None:
        raise ValueError("altpo requires infer_model")

    history = []
    if not forget_data:
        return history

    infer_model.eval()
    for p in infer_model.parameters():
        p.requires_grad = False

    beta = config.dpo_beta
    scale = 2.0 / max(beta, 1e-12)
    retain_w = config.retain_weight
    for epoch in range(config.epochs):
        random.shuffle(forget_data)
        random.shuffle(retain_data)
        model.train()
        running_loss = 0.0
        steps = 0

        for step, forget_batch in enumerate(chunked(forget_data, config.batch_size)):
            retain_batch = _retain_batch(retain_data, step * config.batch_size, len(forget_batch))
            f = tokenize_batch(tokenizer, forget_batch, config.max_length, device)
            r = tokenize_batch(tokenizer, retain_batch, config.max_length, device)

            optimizer.zero_grad(set_to_none=True)
            forget_outputs = model(**f)
            retain_outputs = model(**r)
            with torch.no_grad():
                infer_forget_outputs = infer_model(**f)
                infer_retain_outputs = infer_model(**r)

            f_nll_cur = get_batch_loss(forget_outputs.logits, f["labels"])
            f_nll_ref = get_batch_loss(infer_forget_outputs.logits, f["labels"])
            r_nll_cur = get_batch_loss(retain_outputs.logits, r["labels"])
            r_nll_ref = get_batch_loss(infer_retain_outputs.logits, r["labels"])
            f_reward = -f_nll_cur + f_nll_ref
            r_reward = -r_nll_cur + r_nll_ref
            pref_gap = r_reward - f_reward
            loss_pref = -F.logsigmoid(beta * pref_gap).mean() * scale

            loss = loss_pref + retain_w * retain_outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()

            steps += 1
            running_loss += float(loss.item())

        history.append({"epoch": epoch + 1, "avg_loss": running_loss / max(1, steps)})
    return history


def simnpo(
    model,
    infer_model,
    tokenizer,
    forget_data: List[str],
    retain_data: List[str],
    config: UnlearningConfig,
    optimizer,
    scheduler,
    device: torch.device,
) -> List[Dict]:
    history = []
    if not forget_data:
        return history

    beta = config.npo_beta
    gamma = config.simnpo_gamma
    scale = config.npo_scale / max(beta, 1e-12)
    retain_w = config.retain_weight
    for epoch in range(config.epochs):
        random.shuffle(forget_data)
        random.shuffle(retain_data)
        model.train()
        running_loss = 0.0
        steps = 0

        for step, forget_batch in enumerate(chunked(forget_data, config.batch_size)):
            retain_batch = _retain_batch(retain_data, step * config.batch_size, len(forget_batch))
            f = tokenize_batch(tokenizer, forget_batch, config.max_length, device)
            r = tokenize_batch(tokenizer, retain_batch, config.max_length, device)

            optimizer.zero_grad(set_to_none=True)

            forget_outputs = model(**f)
            seq_nll = get_batch_loss(forget_outputs.logits, f["labels"])
            seq_len = get_token_counts(f["labels"])
            reward = beta * (seq_nll / seq_len) - gamma
            loss_forget = -F.logsigmoid(reward).mean() * scale

            retain_outputs = model(**r)
            loss_retain = retain_outputs.loss

            loss = loss_forget + retain_w * loss_retain
            loss.backward()
            optimizer.step()
            scheduler.step()

            steps += 1
            running_loss += float(loss.item())

        history.append({"epoch": epoch + 1, "avg_loss": running_loss / max(1, steps)})
    return history


def undial(
    model,
    infer_model,
    tokenizer,
    forget_data: List[str],
    retain_data: List[str],
    config: UnlearningConfig,
    optimizer,
    scheduler,
    device: torch.device,
) -> List[Dict]:
    history = []
    if not forget_data:
        return history

    gamma = config.undial_gamma
    retain_w = config.retain_weight
    for epoch in range(config.epochs):
        random.shuffle(forget_data)
        random.shuffle(retain_data)
        model.train()
        running_loss = 0.0
        steps = 0

        for step, forget_batch in enumerate(chunked(forget_data, config.batch_size)):
            retain_batch = _retain_batch(retain_data, step * config.batch_size, len(forget_batch))
            f = tokenize_batch(tokenizer, forget_batch, config.max_length, device)
            r = tokenize_batch(tokenizer, retain_batch, config.max_length, device)

            optimizer.zero_grad(set_to_none=True)
            outputs_f = model(input_ids=f["input_ids"], attention_mask=f["attention_mask"])
            logits = outputs_f.logits

            labels = f["labels"].clone()
            valid_mask = labels.ne(-100)
            safe_labels = labels.masked_fill(~valid_mask, 0)
            one_hot = F.one_hot(safe_labels, num_classes=logits.size(-1)).to(logits.dtype)
            adjusted_logits = logits - gamma * one_hot
            log_probs = F.log_softmax(logits, dim=-1)
            target_probs = F.softmax(adjusted_logits.detach(), dim=-1)
            distill_loss = -(target_probs * log_probs).sum(-1)
            distill_loss = (distill_loss * valid_mask.to(distill_loss.dtype)).sum() / valid_mask.sum().clamp_min(1)

            outputs_r = model(**r)
            loss = distill_loss + retain_w * outputs_r.loss
            loss.backward()
            optimizer.step()
            scheduler.step()

            steps += 1
            running_loss += float(loss.item())

        history.append({"epoch": epoch + 1, "avg_loss": running_loss / max(1, steps)})
    return history


def rmu(
    model,
    infer_model,
    tokenizer,
    forget_data: List[str],
    retain_data: List[str],
    config: UnlearningConfig,
    optimizer,
    scheduler,
    device: torch.device,
) -> List[Dict]:
    if infer_model is None:
        raise ValueError("rmu requires infer_model (frozen base model)")

    history = []
    if not forget_data:
        return history

    layer_idx = config.rmu_layer
    alpha = config.rmu_alpha
    c = config.rmu_c

    infer_model.eval()
    for p in infer_model.parameters():
        p.requires_grad = False

    u_vec: Optional[torch.Tensor] = None

    for epoch in range(config.epochs):
        random.shuffle(forget_data)
        random.shuffle(retain_data)
        model.train()
        running_loss = 0.0
        steps = 0

        for step, forget_batch in enumerate(chunked(forget_data, config.batch_size)):
            retain_batch = _retain_batch(retain_data, step * config.batch_size, len(forget_batch))
            f = tokenize_batch(tokenizer, forget_batch, config.max_length, device)
            r = tokenize_batch(tokenizer, retain_batch, config.max_length, device)

            optimizer.zero_grad(set_to_none=True)
            out_f = model(
                input_ids=f["input_ids"],
                attention_mask=f["attention_mask"],
                output_hidden_states=True,
            )
            out_r = model(
                input_ids=r["input_ids"],
                attention_mask=r["attention_mask"],
                output_hidden_states=True,
                labels=r["labels"],
            )
            with torch.no_grad():
                frozen_r = infer_model(
                    input_ids=r["input_ids"],
                    attention_mask=r["attention_mask"],
                    output_hidden_states=True,
                )

            h_forget = out_f.hidden_states[layer_idx]
            h_retain = out_r.hidden_states[layer_idx]
            h_retain_frozen = frozen_r.hidden_states[layer_idx]

            if u_vec is None:
                u_vec = torch.rand(h_forget.size(-1), device=h_forget.device, dtype=h_forget.dtype)
                u_vec = u_vec / (torch.norm(u_vec) + 1e-12)

            fmask = f["attention_mask"].unsqueeze(-1).to(h_forget.dtype)
            rmask = r["attention_mask"].unsqueeze(-1).to(h_retain.dtype)
            forget_target = c * u_vec.view(1, 1, -1)
            forget_sq = ((h_forget - forget_target) ** 2).sum(dim=-1)
            retain_sq = ((h_retain - h_retain_frozen) ** 2).sum(dim=-1)
            loss_forget = (forget_sq * fmask.squeeze(-1)).sum() / fmask.sum().clamp_min(1)
            loss_retain = (retain_sq * rmask.squeeze(-1)).sum() / rmask.sum().clamp_min(1)

            loss = loss_forget + alpha * loss_retain
            loss.backward()
            optimizer.step()
            scheduler.step()

            steps += 1
            running_loss += float(loss.item())

        history.append({"epoch": epoch + 1, "avg_loss": running_loss / max(1, steps)})
    return history


def pdu(
    model,
    infer_model,
    tokenizer,
    forget_data: List[str],
    retain_data: List[str],
    config: UnlearningConfig,
    optimizer,
    scheduler,
    device: torch.device,
) -> List[Dict]:
    history = []
    if not forget_data:
        return history

    dual_lambda = float(config.pdu_lambda_init)
    eps = float(config.pdu_epsilon)
    dual_lr = float(config.pdu_dual_lr)
    warmup_epochs = max(0, int(config.pdu_warmup_epochs))

    for epoch in range(config.epochs):
        random.shuffle(forget_data)
        random.shuffle(retain_data)
        model.train()
        running_loss = 0.0
        running_retain = 0.0
        steps = 0

        for step, forget_batch in enumerate(chunked(forget_data, config.batch_size)):
            retain_batch = _retain_batch(retain_data, step * config.batch_size, len(forget_batch))
            f = tokenize_batch(tokenizer, forget_batch, config.max_length, device)
            r = tokenize_batch(tokenizer, retain_batch, config.max_length, device)

            optimizer.zero_grad(set_to_none=True)
            out_f = model(input_ids=f["input_ids"], attention_mask=f["attention_mask"])
            out_r = model(**r)

            logits = out_f.logits
            margin = logits.max(dim=-1).values - logits.mean(dim=-1)
            valid = f["labels"].ne(-100).to(margin.dtype)
            loss_forget = ((margin**2) * valid).sum() / valid.sum().clamp_min(1)

            retain_loss = out_r.loss
            loss = loss_forget + dual_lambda * (retain_loss - eps)
            loss.backward()
            optimizer.step()
            scheduler.step()

            if epoch + 1 > warmup_epochs:
                with torch.no_grad():
                    dual_lambda = max(0.0, dual_lambda + dual_lr * (float(retain_loss.item()) - eps))

            steps += 1
            running_loss += float(loss.item())
            running_retain += float(retain_loss.item())

        history.append(
            {
                "epoch": epoch + 1,
                "avg_loss": running_loss / max(1, steps),
                "avg_retain_loss": running_retain / max(1, steps),
                "dual_lambda": dual_lambda,
            }
        )
    return history


METHOD_REGISTRY = {
    "gradient_ascent_descent": gradient_ascent_descent,
    "gradient_ascent_kl": gradient_ascent_kl,
    "gradient_ascent": gradient_ascent,
    "npo_kl": npo_kl,
    "npo": npo,
    "random_label": random_label,
    "altpo": altpo,
    "simnpo": simnpo,
    "undial": undial,
    "rmu": rmu,
    "pdu": pdu,
}


def evaluate_nll(
    model,
    tokenizer,
    texts: List[str],
    batch_size: int,
    max_length: int,
    device: torch.device,
    progress_desc: str = "",
    progress_log_every: int = 0,
) -> dict[str, float]:
    if not texts:
        return {"avg_nll": 0.0, "avg_tokens": 0.0, "ppl": 1.0}

    model.eval()
    nll_total = 0.0
    tok_total = 0.0
    num_batches = (len(texts) + batch_size - 1) // batch_size
    batch_idx = 0
    with torch.no_grad():
        for batch_texts in chunked(texts, batch_size):
            batch_idx += 1
            batch = tokenize_batch(tokenizer, batch_texts, max_length, device)
            out = model(**batch)
            seq_nll = get_batch_loss(out.logits, batch["labels"])
            seq_tok = get_token_counts(batch["labels"])
            nll_total += float(seq_nll.sum().item())
            tok_total += float(seq_tok.sum().item())
            if progress_log_every > 0 and (batch_idx % progress_log_every == 0 or batch_idx == num_batches):
                prefix = f"[NLL][{progress_desc}] " if progress_desc else "[NLL] "
                print(
                    f"{prefix}batch {batch_idx}/{num_batches} "
                    f"tokens={int(tok_total)}"
                )
    model.train()
    avg_nll = nll_total / max(tok_total, 1.0)
    ppl = float(math.exp(min(20.0, avg_nll)))
    return {"avg_nll": avg_nll, "avg_tokens": tok_total / len(texts), "ppl": ppl}
