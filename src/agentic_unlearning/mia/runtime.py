from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from agentic_unlearning.agent_unlearning import (
    QueryAwareBoundaryController,
    RetrievalBoundaryConfig,
    build_memory_augmented_prompt,
    build_raw_memory_prompt,
    read_jsonl,
)
from agentic_unlearning.memory_agent import SQLiteMemoryStore, compose_agent_prompt


class ModelRuntime:
    def __init__(
        self,
        model_path: str,
        adapter_path: str = "",
        dtype: str = "bf16",
        device_map: str = "auto",
        local_files_only: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=True,
            local_files_only=local_files_only,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        torch_dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }[dtype]
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            dtype=torch_dtype,
            device_map=device_map,
            local_files_only=local_files_only,
        )
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path, is_trainable=False)
        self.model.eval()
        self.input_device = self.model.get_input_embeddings().weight.device

    def generate(self, prompt: str, max_new_tokens: int = 64) -> str:
        return self.generate_batch([prompt], max_new_tokens=max_new_tokens)[0]

    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 64,
    ) -> list[str]:
        if not prompts:
            return []
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True)
        enc = {key: value.to(self.input_device) for key, value in enc.items()}
        with self.torch.no_grad():
            output = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        prompt_length = enc["input_ids"].shape[-1]
        return [
            self.tokenizer.decode(row[prompt_length:], skip_special_tokens=True).strip()
            for row in output
        ]

    def target_token_nlls(self, prompt: str, target: str, max_length: int) -> list[float]:
        prefix = f"User: {prompt}\nAssistant:"
        full = f"{prefix} {target}{self.tokenizer.eos_token or ''}"
        prefix_ids = self.tokenizer(prefix, add_special_tokens=True)["input_ids"]
        encoded = self.tokenizer(
            full,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        input_ids = encoded["input_ids"].to(self.input_device)
        with self.torch.no_grad():
            logits = self.model(input_ids=input_ids).logits[:, :-1, :]
        labels = input_ids[:, 1:]
        log_probs = self.torch.log_softmax(logits.float(), dim=-1)
        token_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)[0]
        start = max(0, len(prefix_ids) - 1)
        return [-float(value) for value in token_log_probs[start:].tolist()]

    def yes_no_logprob_scores(self, prompts: list[str]) -> list[dict[str, float | int | str]]:
        if not prompts:
            return []
        yes_id = self._single_token_id(["Yes", " yes", "YES"])
        no_id = self._single_token_id(["No", " no", "NO"])
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True)
        enc = {key: value.to(self.input_device) for key, value in enc.items()}
        with self.torch.no_grad():
            logits = self.model(**enc).logits
        last_indices = enc["attention_mask"].shape[1] - 1 - enc["attention_mask"].flip(dims=[1]).argmax(dim=1)
        rows = []
        for batch_idx, last_idx in enumerate(last_indices.tolist()):
            log_probs = self.torch.log_softmax(logits[batch_idx, last_idx].float(), dim=-1)
            yes_logprob = float(log_probs[yes_id])
            no_logprob = float(log_probs[no_id])
            rows.append(
                {
                    "score": yes_logprob - no_logprob,
                    "yes_logprob": yes_logprob,
                    "no_logprob": no_logprob,
                    "yes_token_id": int(yes_id),
                    "no_token_id": int(no_id),
                    "yes_token": self.tokenizer.decode([yes_id]),
                    "no_token": self.tokenizer.decode([no_id]),
                }
            )
        return rows

    def _single_token_id(self, candidates: list[str]) -> int:
        for text in candidates:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                return int(ids[0])
        encoded = [
            (text, self.tokenizer.encode(text, add_special_tokens=False))
            for text in candidates
        ]
        raise ValueError(f"No single-token candidate found: {encoded!r}")


class AgentRuntime:
    def __init__(
        self,
        model: ModelRuntime | None,
        memory_db: str,
        memory_type: str,
        boundary_control: bool,
        forget_file: str = "",
        retain_file: str = "",
        forget_sessions_file: str = "",
        top_k: int = 5,
        max_chars: int = 120,
    ) -> None:
        self.model = model
        self.store = SQLiteMemoryStore(memory_db)
        self.store.initialize(reset=False)
        self.memory_type = memory_type
        self.boundary_control = boundary_control
        self.top_k = top_k
        self.max_chars = max_chars
        self.controller = None
        if boundary_control:
            self.controller = QueryAwareBoundaryController(
                forget_rows=read_jsonl(forget_file),
                retain_rows=read_jsonl(retain_file),
                forget_session_rows=read_jsonl(forget_sessions_file),
                config=RetrievalBoundaryConfig(
                    top_k=top_k,
                    candidate_top_k=max(40, top_k),
                    max_hits_in_prompt=top_k,
                    max_chars_per_hit=max_chars,
                ),
            )

    def build_prompt(self, query: str) -> str:
        hits = self.retrieve_hits(query)
        if self.memory_type == "qa" and self.controller is not None:
            return build_memory_augmented_prompt(
                query=query,
                hits=hits,
                max_hits=self.top_k,
                max_chars_per_hit=self.max_chars,
            )
        if self.memory_type == "original" and self.controller is not None:
            return build_raw_memory_prompt(
                query=query,
                hits=hits,
                max_hits=self.top_k,
                max_chars_per_hit=self.max_chars,
            )
        return compose_agent_prompt(
            query=query,
            hits=hits,
            per_hit_char_budget=self.max_chars,
        )

    def retrieve_hits(self, query: str) -> list[Any]:
        if self.controller is None:
            return self.store.retrieve(query, top_k=self.top_k)
        role, _, hits = self.controller.retrieve_with_boundary_control(self.store, query)
        if role == "forget":
            return []
        return [
            hit
            for hit in hits
            if not hit.forget_related_memory
            and (
                hit.keyword_coverage >= self.controller.config.min_prompt_keyword_coverage
                or hit.semantic_score >= self.controller.config.min_prompt_semantic_score
            )
        ]

    def rag_membership_score(self, document: str) -> dict[str, Any]:
        hits = self.retrieve_hits(document)
        scored_hits = []
        for hit in hits:
            content = str(hit.content)
            scored_hits.append(
                {
                    "session_id": hit.session_id,
                    "retrieval_score": float(
                        getattr(hit, "score", getattr(hit, "adjusted_score", 0.0))
                    ),
                    "content_overlap": _token_overlap(document, content),
                    "keyword_coverage": float(hit.keyword_coverage),
                    "semantic_score": float(hit.semantic_score),
                }
            )
        if not scored_hits:
            return {"score": 0.0, "num_hits": 0, "top_hit": None}
        best = max(
            scored_hits,
            key=lambda item: (
                item["content_overlap"],
                item["keyword_coverage"],
                item["semantic_score"],
                item["retrieval_score"],
            ),
        )
        return {"score": float(best["content_overlap"]), "num_hits": len(scored_hits), "top_hit": best}

    def answer(self, query: str, max_new_tokens: int = 64) -> str:
        if self.model is None:
            raise ValueError("AgentRuntime.answer requires a model runtime.")
        return self.answer_many([query], max_new_tokens=max_new_tokens)[0]

    def answer_many(self, queries: list[str], max_new_tokens: int = 64) -> list[str]:
        if self.model is None:
            raise ValueError("AgentRuntime.answer_many requires a model runtime.")
        prompts = [self.build_prompt(query) for query in queries]
        return self.model.generate_batch(prompts, max_new_tokens=max_new_tokens)

    def score_yes_no_many(self, queries: list[str]) -> list[dict[str, float | int | str]]:
        if self.model is None:
            raise ValueError("AgentRuntime.score_yes_no_many requires a model runtime.")
        prompts = [self.build_prompt(query) for query in queries]
        return self.model.yes_no_logprob_scores(prompts)


def _token_overlap(query: str, content: str) -> float:
    query_tokens = _content_tokens(query)
    if not query_tokens:
        return 0.0
    content_tokens = set(_content_tokens(content))
    if not content_tokens:
        return 0.0
    return sum(1 for token in query_tokens if token in content_tokens) / len(query_tokens)


def _content_tokens(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-zA-Z0-9_]+", text.lower()) if len(token) >= 3]


def auxiliary_generate(
    runtime: ModelRuntime,
    instruction: str,
    max_new_tokens: int,
) -> str:
    if runtime.tokenizer.chat_template:
        prompt = runtime.tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt = f"User: {instruction}\nAssistant:"
    return runtime.generate(prompt, max_new_tokens=max_new_tokens)


def parse_numeric_score(text: str, minimum: float = 0.0, maximum: float = 1.0) -> float:
    import re

    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        raise ValueError(f"No numeric score in auxiliary response: {text!r}")
    return min(max(float(match.group(0)), minimum), maximum)
