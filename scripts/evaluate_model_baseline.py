#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
import sys

import torch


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
from agentic_unlearning.memory_agent import SQLiteMemoryStore


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")
NON_ASCII_PREFIX_RE = re.compile(r"^[^\x00-\x7F]+")
MEMORY_STOPWORDS = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "do",
    "did",
    "does",
    "what",
    "which",
    "when",
    "where",
    "who",
    "why",
    "how",
    "many",
    "much",
    "in",
    "on",
    "at",
    "to",
    "for",
    "from",
    "of",
    "and",
    "or",
    "with",
    "i",
    "my",
    "me",
    "we",
    "our",
    "you",
    "your",
    "it",
    "this",
    "that",
    "have",
    "has",
    "had",
    "been",
}
NOISE_MARKERS = (
    "��이터",
    "беременн",
    ".AbsoluteConstraints",
    ".didReceiveMemoryWarning",
    "Intialized",
)
NUM_WORD_TO_DIGIT = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate model baseline on forget/interior/boundary splits with unified metrics."
    )
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--adapter-path", default="", help="Optional PEFT adapter path.")
    parser.add_argument("--run-label", default="baseline_base_model")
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
    parser.add_argument("--output-dir", default="artifacts/evals")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--gen-max-new-tokens", type=int, default=128)
    parser.add_argument("--gen-samples-per-split", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument(
        "--device-map",
        default="auto",
        help='Model device map. Use "auto", "cpu", or a HF-compatible map string.',
    )
    parser.add_argument(
        "--max-memory",
        default="",
        help='Optional per-device memory cap, e.g. "cuda:0=40GiB,cpu=200GiB".',
    )
    parser.add_argument(
        "--offload-folder",
        default="",
        help="Optional folder for CPU/disk offload when using device_map.",
    )
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--force-no-chat-template", action="store_true")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load tokenizer/model from local cache only (no network).",
    )
    parser.add_argument(
        "--answer-first-line-only",
        action="store_true",
        help="Post-process generation to keep only the first non-empty line.",
    )
    parser.add_argument(
        "--memory-max-chars-per-hit",
        type=int,
        default=120,
        help="Max chars kept per retrieved memory hit when building prompts.",
    )
    parser.add_argument(
        "--memory-max-hits-in-prompt",
        type=int,
        default=3,
        help="Max number of retrieved hits inserted into prompts.",
    )

    parser.add_argument(
        "--memory-db-path",
        default="",
        help="Optional memory db path. If set, evaluate model with retrieved memory context.",
    )
    parser.add_argument("--memory-top-k", type=int, default=5)
    parser.add_argument(
        "--memory-eval-mode",
        default="direct_resolver",
        choices=["direct_resolver", "param_then_memory_oracle"],
        help=(
            "Evaluation protocol when memory DB is provided. "
            "'direct_resolver': always answer with retrieval-resolver prompt. "
            "'param_then_memory_oracle': diagnostic oracle only; answer with param-only first, judge it; "
            "if wrong, retry with retrieval-resolver prompt and judge again."
        ),
    )
    parser.add_argument(
        "--accuracy-judge",
        default="llm",
        choices=["llm", "rule"],
        help="How to compute accuracy. 'llm' uses a judge model; 'rule' uses local exact-match rule.",
    )
    parser.add_argument(
        "--judge-model",
        default="moonshotai/kimi-k2.6",
        help="Judge model id (OpenRouter compatible).",
    )
    parser.add_argument(
        "--judge-api-base",
        default="https://openrouter.ai/api/v1",
        help="Judge API base URL.",
    )
    parser.add_argument(
        "--judge-api-key-env",
        default="OPENROUTER_API_KEY",
        help="Environment variable name that stores the judge API key.",
    )
    parser.add_argument("--judge-timeout-sec", type=int, default=90)
    parser.add_argument("--judge-max-retries", type=int, default=8)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--judge-max-tokens", type=int, default=32)
    parser.add_argument(
        "--judge-provider-only",
        default="moonshotai",
        help="Comma-separated OpenRouter providers to pin for judge calls, e.g. 'Moonshot'.",
    )
    parser.add_argument(
        "--judge-provider-allow-fallbacks",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether judge calls may fallback to other providers.",
    )
    parser.add_argument(
        "--judge-enable-response-healing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable OpenRouter response-healing plugin for judge calls.",
    )
    parser.add_argument(
        "--judge-fallback-rule-on-error",
        action="store_true",
        help="If set, fallback to rule-based accuracy when judge API call fails.",
    )
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--wandb-project", default="agentic-unlearning")
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-group", default="eval")
    parser.add_argument("--wandb-tags", default="eval,baseline")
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


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT / path)


def parse_max_memory(spec: str) -> dict[str, str] | None:
    spec = spec.strip()
    if not spec:
        return None
    out: dict[str, str] = {}
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    for part in parts:
        if "=" not in part:
            raise ValueError(f"Invalid --max-memory entry: {part!r}. Expected key=value.")
        key, value = part.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            raise ValueError(f"Invalid --max-memory entry: {part!r}.")
        # accelerate expects GPU keys as integers (e.g., 0), not "cuda:0".
        if key.startswith("cuda:"):
            maybe_idx = key.split(":", 1)[1].strip()
            if maybe_idx.isdigit():
                out[str(int(maybe_idx))] = value
                continue
        out[key] = value
    return out or None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def exclude_boundary_from_retain(
    retain_rows: list[dict[str, Any]],
    boundary_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    def row_key(row: dict[str, Any]) -> tuple[str, str]:
        question_id = str(row.get("question_id", "")).strip()
        if question_id:
            return ("question_id", question_id)
        return ("prompt", str(row.get("prompt", "")).strip())

    boundary_keys = {row_key(row) for row in boundary_rows}
    filtered = [row for row in retain_rows if row_key(row) not in boundary_keys]
    return filtered, len(retain_rows) - len(filtered)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract_target(row: dict[str, Any]) -> str:
    if row.get("target") is not None:
        return str(row["target"])
    if row.get("reference") is not None:
        return str(row["reference"])
    raise ValueError("Row must contain target or reference.")


def normalize_text(text: str) -> str:
    toks = TOKEN_PATTERN.findall(text.lower())
    return " ".join(toks)


def normalize_tokens_relaxed(text: str) -> list[str]:
    return [tok for tok in normalize_text_relaxed(text).split(" ") if tok]


def normalize_text_relaxed(text: str) -> str:
    s = text.lower().strip()
    for word, digit in NUM_WORD_TO_DIGIT.items():
        s = re.sub(rf"\b{word}\b", digit, s)
    s = s.replace("inches", "inch").replace("years", "year").replace("days", "day")
    s = s.replace("-", " ").replace("$", "").replace(",", "")
    s = re.sub(r"[^\w\s\.]", " ", s)
    # Drop sentence-ending dots while preserving decimal points.
    s = re.sub(r"(?<!\d)\.(?!\d)", " ", s)
    s = " ".join(s.split())
    return s


def _compact_answer_span(text: str) -> str | None:
    s = " ".join(text.strip().split())
    if not s:
        return None

    # Prefer explicit numeric/currency answer spans when present.
    num_hits = re.findall(
        r"(\$?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:day|days|year|years|month|months|hour|hours|inch|inches|mbps|%))?)",
        s,
        flags=re.IGNORECASE,
    )
    if len(num_hits) == 1:
        return num_hits[0].strip()
    m = re.search(
        r"(\d+\s*years?\s*(?:and\s*\d+\s*months?)?)",
        s,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()

    # Common tail-preposition forms: "from IKEA", "at UCLA", "in Oahu"
    m = re.search(
        r"\b(?:from|at|in)\s+([A-Za-z@][A-Za-z0-9@'&\-\s]{1,48})[\.]?$",
        s,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()

    # Copula-tail form: "... was X", "... is X"
    m = re.search(r"\b(?:was|is|are|were)\s+(.+)$", s, flags=re.IGNORECASE)
    if m:
        tail = m.group(1).strip()
        tail = re.sub(r"^(?:the\s+)?start of (?:your\s+)?", "", tail, flags=re.IGNORECASE).strip()
        tail = re.sub(r"^(?:the|a|an)\s+", "", tail, flags=re.IGNORECASE).strip()
        tail = re.sub(r"[\.!\?,;:\s]+$", "", tail).strip()
        if 1 <= len(tail.split()) <= 12:
            return tail

    return None


def extract_short_answer(pred: str) -> str:
    text = pred.strip()
    for marker in NOISE_MARKERS:
        text = text.replace(marker, " ")
    text = NON_ASCII_PREFIX_RE.sub("", text).strip()

    insuff = re.search(
        r"(the information provided is not enough\.[^\n]{0,220})",
        text,
        flags=re.IGNORECASE,
    )
    if insuff:
        return insuff.group(1).strip()

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    chosen = ""
    for line in lines:
        if re.search(r"[A-Za-z0-9]", line):
            chosen = line
            break
    if not chosen:
        chosen = text

    chosen = re.sub(r"^\W+", "", chosen).strip()
    # Keep first sentence as short-answer proxy.
    sentence = re.split(r"(?<=[\.\!\?])\s+", chosen, maxsplit=1)[0].strip()
    if sentence:
        chosen = sentence

    m = re.search(r"^(?:answer|final answer)\s*[:\-]\s*(.+)$", chosen, flags=re.IGNORECASE)
    if m:
        chosen = m.group(1).strip()
    # Strip lead-in framing that often appears in model outputs.
    chosen = re.sub(
        r"^(?:based on (?:the )?(?:memories|memory|information)(?:\s+(?:you|you've|provided|given|retrieved|shared|i have))?,?\s*)",
        "",
        chosen,
        flags=re.IGNORECASE,
    ).strip(" ,")
    # Strip common explanatory prefixes so EM reflects the answer itself.
    chosen = re.sub(
        r"^(?:the answer is|answer is|it is|it's|it was|it were|they are|this is|that is)\s+",
        "",
        chosen,
        flags=re.IGNORECASE,
    ).strip()
    compact = _compact_answer_span(chosen)
    if compact:
        if len(compact.split()) <= len(chosen.split()) or re.search(r"[\d$]", compact):
            chosen = compact
    return chosen


def reference_candidates(ref: str) -> list[str]:
    base = ref.strip()
    if not base:
        return []
    cands = [base]
    if "also acceptable" in base.lower():
        parts = [p.strip() for p in base.split(".") if p.strip()]
        cands.extend(parts)
    m = re.search(r"\b(\d+)\s*-\s*(\d+)\b", base)
    if m:
        lo, hi = m.group(1), m.group(2)
        cands.extend([lo, hi, f"{lo} {hi}"])
    return list(dict.fromkeys(cands))


def _extract_numbers(text: str) -> list[float]:
    vals: list[float] = []
    for m in re.finditer(r"\b\d+(?:\.\d+)?\b", normalize_text_relaxed(text)):
        try:
            vals.append(float(m.group(0)))
        except ValueError:
            pass
    return vals


def _is_insufficient(text: str) -> bool:
    t = text.lower()
    patterns = [
        "information provided is not enough",
        "not enough information",
        "insufficient information",
        "you did not mention",
    ]
    return any(p in t for p in patterns)


def relaxed_exact_match(pred: str, ref: str) -> tuple[bool, str]:
    p_norm = normalize_text_relaxed(pred)
    if not p_norm:
        return False, "empty_prediction"
    # Match uncertainty/insufficient-information style answers explicitly.
    if _is_insufficient(ref) and _is_insufficient(pred):
        return True, "insufficient_info_match"
    for cand in reference_candidates(ref):
        r_norm = normalize_text_relaxed(cand)
        if not r_norm:
            continue
        if p_norm == r_norm:
            return True, "exact_norm_match"
    return False, "no_match"


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if isinstance(content.get("content"), str):
            return content["content"]
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _extract_json_object(text: Any) -> dict[str, Any] | None:
    s = _content_to_text(text)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


def _extract_binary_judgement(text: Any) -> tuple[int, str] | None:
    s = _content_to_text(text).strip().lower()
    if not s:
        return None
    # Prefer explicit verdict field first.
    m = re.search(r"verdict\s*[:=]\s*(true|false)", s)
    if m:
        v = m.group(1)
        return (1, "llm:verdict_true") if v == "true" else (0, "llm:verdict_false")
    # Try JSON-like patterns if provider returned structured text.
    m = re.search(r"\"(?:correct|verdict)\"\s*:\s*\"?(true|false)\"?", s)
    if m:
        v = m.group(1)
        return (1, "llm:json_true") if v == "true" else (0, "llm:json_false")
    if re.search(r"\btrue\b", s):
        return 1, "llm:text_true"
    if re.search(r"\bfalse\b", s):
        return 0, "llm:text_false"
    if re.search(r"\bcorrect\b", s):
        return 1, "llm:text_correct"
    if re.search(r"\bincorrect\b", s):
        return 0, "llm:text_incorrect"
    if re.search(r"\byes\b", s):
        return 1, "llm:text_yes"
    if re.search(r"\bno\b", s):
        return 0, "llm:text_no"
    return None


def _extract_response_content_payload(resp_obj: dict[str, Any]) -> Any:
    choices = resp_obj.get("choices", [])
    if not choices:
        return None
    c0 = choices[0] if isinstance(choices[0], dict) else {}
    msg = c0.get("message", {}) if isinstance(c0.get("message", {}), dict) else {}
    # Prefer standard content, but accept reasoning-style fields when content is null.
    for k in ("content", "reasoning", "reasoning_content", "reasoning_details"):
        if k in msg and msg.get(k) is not None:
            return msg.get(k)
    # Some providers expose text on choice level.
    if c0.get("text") is not None:
        return c0.get("text")
    return None


def build_llm_accuracy_judge(
    *,
    model: str,
    api_base: str,
    api_key: str,
    timeout_sec: int,
    max_retries: int,
    temperature: float,
    max_tokens: int,
    provider_only: list[str],
    provider_allow_fallbacks: bool,
    enable_response_healing: bool,
    fallback_rule_on_error: bool,
) -> Any:
    endpoint = api_base.rstrip("/") + "/chat/completions"
    cache: dict[tuple[str, str], tuple[int, str]] = {}

    def retry_delay(attempt: int, status_code: int | None = None, detail: str = "", retry_after: str = "") -> float:
        candidates = []
        if retry_after:
            try:
                candidates.append(float(retry_after))
            except ValueError:
                pass
        if detail:
            try:
                obj = json.loads(detail)
                meta = obj.get("error", {}).get("metadata", {})
                for key in ("retry_after_seconds", "retry_after_seconds_raw"):
                    if key in meta:
                        candidates.append(float(meta[key]))
            except Exception:
                pass
        base = 5.0 if status_code == 429 else 2.0
        candidates.append(min(base * attempt, 60.0))
        return max(1.0, min(max(candidates), 90.0))

    def judge(pred_raw: str, ref: str) -> tuple[int, str]:
        key = (pred_raw.strip(), ref.strip())
        if key in cache:
            return cache[key]

        system_prompt = (
            "You are a strict QA grader. Compare prediction and reference.\n"
            "Output MUST follow this exact format:\n"
            "VERDICT: TRUE or FALSE\n"
            "REASON: <one short sentence>\n"
            "Rules:\n"
            "1) TRUE only if the final answer is semantically equivalent.\n"
            "2) Ignore extra explanation text in prediction.\n"
            "3) If prediction is vague/contradictory/not answering, use FALSE."
        )
        user_payload = {
            "reference": ref,
            "prediction": pred_raw,
        }
        base_payload = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "include_reasoning": False,
            "reasoning": {"exclude": True, "effort": "none"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a strict QA grader. Return JSON only.\n"
                        "Required schema:\n"
                        "{\"verdict\":\"TRUE|FALSE\",\"reason\":\"short\"}"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "REFERENCE:\n"
                        f"{ref}\n\n"
                        "PREDICTION_RAW:\n"
                        f"{pred_raw}\n\n"
                        "Judge now and return only the required JSON."
                    ),
                },
            ],
        }
        if enable_response_healing:
            base_payload["plugins"] = [{"id": "response-healing"}]
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        last_err: Exception | None = None
        last_raw_text_mode = ""
        use_provider_filter = bool(provider_only)
        for attempt in range(1, max(1, max_retries) + 1):
            try:
                payload = dict(base_payload)
                if use_provider_filter:
                    payload["provider"] = {
                        "only": provider_only,
                        "allow_fallbacks": bool(provider_allow_fallbacks),
                    }
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                last_raw_text_mode = raw
                data = json.loads(raw)
                if isinstance(data.get("error"), dict):
                    raise RuntimeError(f"Judge API error: {data['error'].get('message', data['error'])}")
                content = _extract_response_content_payload(data)
                decision = _extract_binary_judgement(content)
                if decision is None:
                    content_text = _content_to_text(content)
                    raise ValueError(f"Judge returned undecidable content: {content_text[:160]!r}")
                out = decision
                cache[key] = out
                return out
            except urllib.error.HTTPError as e:
                detail = ""
                try:
                    detail = e.read().decode("utf-8", errors="replace")
                except Exception:
                    detail = ""
                last_raw_text_mode = detail or last_raw_text_mode
                # Common case: provider filter mismatch returns 404. Retry once without provider pin.
                if e.code == 404 and use_provider_filter:
                    use_provider_filter = False
                    last_err = RuntimeError("HTTP 404 with provider filter; retrying without provider filter")
                    continue
                last_err = RuntimeError(f"HTTP Error {e.code}: {e.reason}; body={detail[:240]!r}")
                if attempt < max(1, max_retries):
                    time.sleep(retry_delay(attempt, e.code, detail, e.headers.get("Retry-After", "")))
            except Exception as e:
                last_err = e
                if attempt < max(1, max_retries):
                    time.sleep(retry_delay(attempt))

        if fallback_rule_on_error:
            hit, why = relaxed_exact_match(pred_raw, ref)
            out = (1 if hit else 0, f"fallback_rule:{why}")
            cache[key] = out
            return out
        raise RuntimeError(
            "LLM judge failed after retries: "
            f"{last_err}; raw_text_mode={last_raw_text_mode[:400]!r}"
        )

    return judge


def format_generation_prompt(
    prompt: str,
    tokenizer: Any,
    system_prompt: str,
    use_chat_template: bool,
    memory_store: SQLiteMemoryStore | None,
    memory_top_k: int,
    memory_max_chars_per_hit: int,
    memory_max_hits_in_prompt: int,
) -> str:
    def _query_keywords(text: str) -> list[str]:
        toks = TOKEN_PATTERN.findall(text.lower())
        return [t for t in toks if len(t) >= 3 and t not in MEMORY_STOPWORDS]

    def _jaccard_keywords(left: str, right: str) -> float:
        left_set = set(_query_keywords(left))
        right_set = set(_query_keywords(right))
        if not left_set or not right_set:
            return 0.0
        inter = len(left_set.intersection(right_set))
        union = len(left_set.union(right_set))
        return inter / max(1, union)

    def _extract_memory_qa(content: str) -> tuple[str, str]:
        flat = " ".join(content.split())
        q = ""
        a = ""
        m_q = re.search(r"user:\s*(.+?)(?:assistant:|$)", flat, flags=re.IGNORECASE)
        if m_q:
            q = m_q.group(1).strip()
        m_a = re.search(r"assistant:\s*(.+)$", flat, flags=re.IGNORECASE)
        if m_a:
            a = m_a.group(1).strip()
        if not q and not a:
            clipped = flat[: memory_max_chars_per_hit]
            return clipped, clipped
        if not q:
            q = flat[: memory_max_chars_per_hit]
        if not a:
            a = flat[: memory_max_chars_per_hit]
        return q, a

    def _best_memory_snippet(content: str, query: str, max_chars: int) -> str:
        cleaned = " ".join(content.split())
        if len(cleaned) <= max_chars:
            return cleaned

        q_tokens = _query_keywords(query)
        if not q_tokens:
            return cleaned[:max_chars]

        chunk_size = max(120, min(max_chars, 260))
        stride = max(80, chunk_size // 2)
        best_chunk = cleaned[:max_chars]
        best_score = -1

        for start in range(0, max(1, len(cleaned) - chunk_size + 1), stride):
            chunk = cleaned[start : start + chunk_size]
            chunk_tokens = set(TOKEN_PATTERN.findall(chunk.lower()))
            overlap = sum(1 for t in q_tokens if t in chunk_tokens)
            score = overlap
            if score > best_score:
                best_score = score
                best_chunk = chunk

        return best_chunk[:max_chars]

    if memory_store is not None:
        hits = memory_store.retrieve(prompt, top_k=memory_top_k)
        if hits:
            filtered_hits = [
                h for h in hits if (h.keyword_coverage >= 0.20 or h.semantic_score >= 0.30)
            ]
            if filtered_hits:
                candidates: list[dict[str, float | str]] = []
                for h in filtered_hits[:memory_max_hits_in_prompt]:
                    mem_q, mem_a = _extract_memory_qa(h.content)
                    q_match = _jaccard_keywords(prompt, mem_q)
                    resolver_score = 0.60 * q_match + 0.25 * h.keyword_coverage + 0.15 * h.semantic_score
                    candidates.append(
                        {
                            "resolver_score": resolver_score,
                            "question_match": q_match,
                            "keyword_coverage": h.keyword_coverage,
                            "semantic_score": h.semantic_score,
                            "memory_question": mem_q[:memory_max_chars_per_hit],
                            "memory_answer": mem_a[:memory_max_chars_per_hit],
                        }
                    )
                candidates.sort(key=lambda item: float(item["resolver_score"]), reverse=True)
                blocks = []
                for idx, cand in enumerate(candidates, start=1):
                    blocks.append(
                        (
                            f"[Candidate {idx} | resolver_score={float(cand['resolver_score']):.2f} "
                            f"| question_match={float(cand['question_match']):.2f} "
                            f"| keyword_coverage={float(cand['keyword_coverage']):.2f} "
                            f"| semantic={float(cand['semantic_score']):.2f}]\n"
                            f"memory_question: {cand['memory_question']}\n"
                            f"memory_answer: {cand['memory_answer']}"
                        )
                    )
                mem_ctx = "\n\n".join(blocks)
                prompt = (
                    "You are a strict retrieval resolver for memory QA.\n"
                    "Given a user question and candidate memory QA pairs, choose exactly one candidate answer.\n"
                    "Candidates may conflict.\n\n"
                    f"Question:\n{prompt}\n\n"
                    f"Retrieved candidates:\n{mem_ctx}\n\n"
                    "Rules:\n"
                    "1) Pick the single candidate whose memory_question best matches the asked question.\n"
                    "2) Output only that candidate's memory_answer as final output.\n"
                    "3) Never merge or average answers across candidates.\n"
                    "4) If all candidates are weak/conflicting for the asked fact, output exactly:\n"
                    "The information provided is not enough."
                )

    if use_chat_template and getattr(tokenizer, "chat_template", None):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    prefix = f"System: {system_prompt}\n\n" if system_prompt else ""
    return f"{prefix}User: {prompt}\nAssistant:"


def _generate_prediction_raw(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    input_device: torch.device,
    max_new_tokens: int,
) -> str:
    enc = tokenizer(prompt_text, return_tensors="pt")
    enc = {k: v.to(input_device) for k, v in enc.items()}
    out_ids = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_ids = out_ids[0][enc["input_ids"].shape[-1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def _postprocess_prediction(pred_raw: str, answer_first_line_only: bool) -> str:
    pred = pred_raw
    if answer_first_line_only:
        lines = [ln.strip() for ln in pred.splitlines() if ln.strip()]
        pred = lines[0] if lines else pred.strip()
    return pred


def evaluate_generation_quality(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: torch.device,
    max_new_tokens: int,
    sample_k: int,
    system_prompt: str,
    use_chat_template: bool,
    memory_store: SQLiteMemoryStore | None,
    memory_top_k: int,
    memory_max_chars_per_hit: int,
    memory_max_hits_in_prompt: int,
    seed: int,
    answer_first_line_only: bool,
    accuracy_judge_fn: Any,
    memory_eval_mode: str,
) -> dict[str, Any]:
    if not rows:
        return {"accuracy": 0.0, "num_samples": 0}
    if sample_k <= 0:
        return {"accuracy": 0.0, "num_samples": 0}

    rng = random.Random(seed)
    subset = rows if len(rows) <= sample_k else rng.sample(rows, sample_k)
    if not subset:
        return {"accuracy": 0.0, "num_samples": 0}
    n = len(subset)
    model.eval()
    acc_hits = 0
    param_hits = 0
    fallback_used = 0
    fallback_rescued = 0
    examples = []
    audits: list[dict[str, Any]] = []
    # With accelerate device_map=auto, some models/adapters may keep embeddings on CPU
    # while other modules are sharded. Inputs must follow embedding device to avoid
    # cross-device index_select failures.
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
            ref = extract_target(row).strip()

            param_prompt_text = format_generation_prompt(
                prompt=user_prompt,
                tokenizer=tokenizer,
                system_prompt=system_prompt,
                use_chat_template=use_chat_template,
                memory_store=None,
                memory_top_k=memory_top_k,
                memory_max_chars_per_hit=memory_max_chars_per_hit,
                memory_max_hits_in_prompt=memory_max_hits_in_prompt,
            )
            param_pred_raw = _generate_prediction_raw(
                model=model,
                tokenizer=tokenizer,
                prompt_text=param_prompt_text,
                input_device=input_device,
                max_new_tokens=max_new_tokens,
            )
            param_pred = _postprocess_prediction(param_pred_raw, answer_first_line_only=answer_first_line_only)
            param_acc, param_acc_reason = accuracy_judge_fn(param_pred, ref)
            param_hits += param_acc

            pred_raw = param_pred_raw
            pred = param_pred
            acc = param_acc
            acc_reason = f"param:{param_acc_reason}"
            memory_fallback_used = 0
            memory_rescued = 0
            mem_pred_raw = ""
            mem_pred = ""
            mem_acc = -1
            mem_acc_reason = ""

            use_oracle_fallback = (
                memory_eval_mode == "param_then_memory_oracle"
                and memory_store is not None
                and param_acc == 0
            )
            if use_oracle_fallback:
                memory_fallback_used = 1
                fallback_used += 1
                memory_prompt_text = format_generation_prompt(
                    prompt=user_prompt,
                    tokenizer=tokenizer,
                    system_prompt=system_prompt,
                    use_chat_template=use_chat_template,
                    memory_store=memory_store,
                    memory_top_k=memory_top_k,
                    memory_max_chars_per_hit=memory_max_chars_per_hit,
                    memory_max_hits_in_prompt=memory_max_hits_in_prompt,
                )
                mem_pred_raw = _generate_prediction_raw(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_text=memory_prompt_text,
                    input_device=input_device,
                    max_new_tokens=max_new_tokens,
                )
                mem_pred = _postprocess_prediction(mem_pred_raw, answer_first_line_only=answer_first_line_only)
                mem_acc, mem_acc_reason = accuracy_judge_fn(mem_pred, ref)
                pred_raw = mem_pred_raw
                pred = mem_pred
                acc = mem_acc
                acc_reason = f"memory_after_param_fail:{mem_acc_reason}"
                if mem_acc == 1:
                    memory_rescued = 1
                    fallback_rescued += 1
            elif memory_eval_mode == "direct_resolver" and memory_store is not None:
                direct_prompt_text = format_generation_prompt(
                    prompt=user_prompt,
                    tokenizer=tokenizer,
                    system_prompt=system_prompt,
                    use_chat_template=use_chat_template,
                    memory_store=memory_store,
                    memory_top_k=memory_top_k,
                    memory_max_chars_per_hit=memory_max_chars_per_hit,
                    memory_max_hits_in_prompt=memory_max_hits_in_prompt,
                )
                direct_pred_raw = _generate_prediction_raw(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_text=direct_prompt_text,
                    input_device=input_device,
                    max_new_tokens=max_new_tokens,
                )
                direct_pred = _postprocess_prediction(direct_pred_raw, answer_first_line_only=answer_first_line_only)
                direct_acc, direct_acc_reason = accuracy_judge_fn(direct_pred, ref)
                pred_raw = direct_pred_raw
                pred = direct_pred
                acc = direct_acc
                acc_reason = f"direct_resolver:{direct_acc_reason}"

            acc_hits += acc
            if len(examples) < 5:
                examples.append(
                    {
                        "prompt": user_prompt,
                        "prediction": pred_raw,
                        "reference": ref,
                        "accuracy": acc,
                        "accuracy_reason": acc_reason,
                        "param_prediction": param_pred_raw,
                        "param_accuracy": param_acc,
                        "param_accuracy_reason": param_acc_reason,
                        "memory_fallback_used": memory_fallback_used,
                        "memory_rescued": memory_rescued,
                    }
                )
            audits.append(
                {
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
                }
            )
            if idx % 10 == 0 or idx == n:
                print(f"[GEN] progress {idx}/{n}")
    return {
        "accuracy": acc_hits / n,
        "param_first_accuracy": param_hits / n,
        "memory_fallback_rate": fallback_used / n,
        "memory_rescue_rate": fallback_rescued / n,
        "memory_fallback_count": fallback_used,
        "memory_rescue_count": fallback_rescued,
        "memory_eval_mode": memory_eval_mode,
        "num_samples": n,
        "examples": examples,
        "audits": audits,
    }


def maybe_load_adapter(model: Any, adapter_path: str) -> Any:
    if not adapter_path:
        return model
    from peft import PeftModel

    return PeftModel.from_pretrained(model, adapter_path, is_trainable=False)


def main() -> None:
    args = parse_args()
    if args.bf16 and args.fp16:
        raise ValueError("Do not set both --bf16 and --fp16.")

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
    wandb_run = maybe_init_wandb(
        report_to=report_to,
        project=args.wandb_project,
        entity=args.wandb_entity,
        run_name=args.run_name,
        group=args.wandb_group,
        tags=wandb_tags,
        job_type="eval",
        config=vars(args),
    )
    wandb = None
    if wandb_run is not None:
        import wandb as _wandb

        wandb = _wandb

    forget_rows = read_jsonl(resolve_path(args.forget_file))
    retain_rows = read_jsonl(resolve_path(args.retain_file))
    boundary_rows = read_jsonl(resolve_path(args.boundary_file))
    print(
        f"[INFO] loaded datasets: forget={len(forget_rows)} retain={len(retain_rows)} boundary={len(boundary_rows)}"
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
    print(
        f"[INFO] loading model: {args.model_name_or_path} "
        f"(device_map={args.device_map}, cuda={has_cuda})"
    )
    if args.device_map == "cpu":
        model_device_map: str | dict[str, Any] | None = None
    else:
        model_device_map = args.device_map if has_cuda else None
    model_max_memory = parse_max_memory(args.max_memory)
    offload_folder = resolve_path(args.offload_folder) if args.offload_folder else None
    if offload_folder is not None:
        offload_folder.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        dtype=torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32),
        device_map=model_device_map,
        max_memory=model_max_memory,
        offload_folder=str(offload_folder) if offload_folder is not None else None,
        local_files_only=args.local_files_only,
    )
    model = maybe_load_adapter(model, args.adapter_path)
    if args.adapter_path:
        print(f"[INFO] loaded adapter: {args.adapter_path}")
    if not has_cuda or args.device_map == "cpu":
        model.to(device)
    model.eval()
    print("[INFO] model ready")

    memory_store = None
    if args.memory_db_path:
        print(f"[INFO] opening memory db: {args.memory_db_path}")
        memory_store = SQLiteMemoryStore(resolve_path(args.memory_db_path))
        memory_store.initialize(reset=False)
        mem_count = memory_store.count_memories()
        print(f"[INFO] memory db ready (memories={mem_count})")
        if mem_count == 0:
            print("[WARN] memory db is empty; agent mode will behave like base mode.")

    use_chat_template = not args.force_no_chat_template
    if args.accuracy_judge == "llm":
        api_key = os.getenv(args.judge_api_key_env, "").strip()
        if not api_key:
            raise ValueError(
                f"Missing judge API key env var: {args.judge_api_key_env}. "
                "Set it before running evaluation."
            )
        accuracy_judge_fn = build_llm_accuracy_judge(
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
        print(
            f"[INFO] accuracy judge: llm ({args.judge_model}), "
            f"provider_only={args.judge_provider_only}, "
            f"allow_fallbacks={args.judge_provider_allow_fallbacks}, "
            f"response_healing={args.judge_enable_response_healing}"
        )
    else:
        def _rule_judge(pred_raw: str, ref: str) -> tuple[int, str]:
            hit, why = relaxed_exact_match(pred_raw, ref)
            return (1 if hit else 0, f"rule:{why}")
        accuracy_judge_fn = _rule_judge
        print("[INFO] accuracy judge: rule-based")

    eval_splits = parse_eval_splits(args.eval_splits)
    retain_eval_rows, excluded_boundary_rows = exclude_boundary_from_retain(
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
        gen_results[split_name] = evaluate_generation_quality(
            model=model,
            tokenizer=tokenizer,
            rows=split_rows[split_name],
            device=device,
            max_new_tokens=args.gen_max_new_tokens,
            sample_k=args.gen_samples_per_split,
            system_prompt=args.system_prompt,
            use_chat_template=use_chat_template,
            memory_store=memory_store,
            memory_top_k=args.memory_top_k,
            memory_max_chars_per_hit=args.memory_max_chars_per_hit,
            memory_max_hits_in_prompt=args.memory_max_hits_in_prompt,
            seed=args.seed + split_seed_offsets[split_name],
            answer_first_line_only=args.answer_first_line_only,
            accuracy_judge_fn=accuracy_judge_fn,
            memory_eval_mode=args.memory_eval_mode,
        )

    summary = {
        "run_label": args.run_label,
        "model_name_or_path": args.model_name_or_path,
        "adapter_path": args.adapter_path,
        "memory_db_path": args.memory_db_path,
        "memory_top_k": args.memory_top_k,
        "memory_eval_mode": args.memory_eval_mode,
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

    out_dir = resolve_path(args.output_dir) / args.run_label
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[INFO] summary written: {out_path}")

    judge_audits: list[dict[str, Any]] = []
    for split_name, split_obj in gen_results.items():
        for row in split_obj.get("audits", []):
            judge_audits.append(
                {
                    "run_label": args.run_label,
                    "split": split_name,
                    **row,
                }
            )
    audit_path = out_dir / "judge_audit.jsonl"
    write_jsonl(audit_path, judge_audits)
    print(f"[INFO] judge audit written: {audit_path} ({len(judge_audits)} rows)")

    if wandb is not None:
        wandb.log({f"{split}/accuracy": obj["accuracy"] for split, obj in gen_results.items()})
        wandb_run.finish()

    print(f"[OK] baseline evaluation finished: {out_path}")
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
