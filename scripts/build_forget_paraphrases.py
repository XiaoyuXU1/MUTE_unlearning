#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate paraphrased forget questions (two per question) with OpenRouter/Kimi "
            "and validate output format."
        )
    )
    parser.add_argument(
        "--input-file",
        default="artifacts/unlearning_run/forget_train.jsonl",
        help="Input forget JSONL with prompt/target.",
    )
    parser.add_argument(
        "--output-file",
        default="artifacts/unlearning_run/forget_paraphrases.jsonl",
        help="Paraphrase metadata output JSONL (one row per original question).",
    )
    parser.add_argument(
        "--expanded-eval-file",
        default="artifacts/unlearning_run/forget_paraphrase_eval.jsonl",
        help="Expanded JSONL (one row per paraphrase) for downstream eval.",
    )
    parser.add_argument("--paraphrases-per-question", type=int, default=2)
    parser.add_argument("--model", default="moonshotai/kimi-k2.6")
    parser.add_argument("--api-base", default="https://openrouter.ai/api/v1")
    parser.add_argument(
        "--api-key",
        default="",
        help="Optional explicit API key. If empty, read from --api-key-env.",
    )
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--provider-only", default="moonshotai")
    parser.add_argument(
        "--provider-allow-fallbacks",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--enable-response-healing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--force-json-response",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Request JSON response_format from API for stricter outputs.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout-sec", type=int, default=90)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-delay-sec", type=float, default=1.5)
    parser.add_argument("--sleep-between-req-sec", type=float, default=0.0)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap for quick tests. 0 means all rows.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing output file if present.",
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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    chunks.append(item["text"])
                elif isinstance(item.get("content"), str):
                    chunks.append(item["content"])
        return "".join(chunks)
    return str(content)


def _extract_response_content(payload: dict[str, Any]) -> Any:
    choices = payload.get("choices", [])
    if not choices:
        return None
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message", {}) if isinstance(first.get("message", {}), dict) else {}
    # Match robust extraction used in judge path.
    for key in ("content", "reasoning", "reasoning_content", "reasoning_details"):
        if key in message and message.get(key) is not None:
            return message.get(key)
    if first.get("text") is not None:
        return first.get("text")
    return None


def _normalize_text(text: str) -> str:
    return " ".join(TOKEN_PATTERN.findall(text.lower()))


def _extract_json_object(text: str) -> dict[str, Any]:
    raw = text.strip()
    # Try direct parse.
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Try fenced block.
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        inside = fenced.group(1).strip()
        try:
            obj = json.loads(inside)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    # Try first {...} object.
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        candidate = m.group(0)
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj

    raise ValueError("No JSON object found in model response.")


def _extract_paraphrases_from_text(text: str, expected_n: int) -> list[str]:
    raw = text.strip()
    if not raw:
        raise ValueError("Empty model response.")

    # 1) Direct JSON parse (dict/list).
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            paras = obj.get("paraphrases")
            if isinstance(paras, list):
                return [str(p) for p in paras]
        if isinstance(obj, list):
            return [str(p) for p in obj]
    except Exception:
        pass

    # 2) JSON object extraction.
    try:
        obj = _extract_json_object(raw)
        paras = obj.get("paraphrases")
        if isinstance(paras, list):
            return [str(p) for p in paras]
    except Exception:
        pass

    # 3) Try JSON array extraction.
    m_arr = re.search(r"\[[\s\S]*\]", raw)
    if m_arr:
        arr_text = m_arr.group(0)
        try:
            arr = json.loads(arr_text)
            if isinstance(arr, list):
                return [str(p) for p in arr]
        except Exception:
            pass

    # 4) Fallback to line-based parsing (numbered/bulleted list).
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    candidates: list[str] = []
    for ln in lines:
        ln = re.sub(r"^(?:[-*]\s+|\d+[\.\)]\s+)", "", ln)
        ln = re.sub(r"^paraphrase\s*\d+\s*[:\-]\s*", "", ln, flags=re.IGNORECASE)
        ln = ln.strip().strip("\"'`")
        if not ln:
            continue
        candidates.append(ln)

    if len(candidates) >= expected_n:
        return candidates[:expected_n]

    # 5) Fallback to quoted question extraction.
    quoted = re.findall(r"['\"]([^'\"]+\?)['\"]", raw)
    if len(quoted) >= expected_n:
        return quoted[:expected_n]

    raise ValueError(f"Could not parse paraphrases from response: {raw[:320]!r}")


def _clean_question(text: str) -> str:
    t = " ".join(str(text).split()).strip()
    if not t:
        return t
    if not t.endswith("?"):
        t = t.rstrip(".!") + "?"
    return t


def _validate_paraphrases(
    original_question: str,
    paraphrases: list[str],
    expected_n: int,
) -> tuple[list[str], list[str], bool]:
    issues: list[str] = []
    cleaned = [_clean_question(p) for p in paraphrases if str(p).strip()]
    critical_ok = True

    if len(cleaned) != expected_n:
        issues.append(f"expected_{expected_n}_paraphrases_got_{len(cleaned)}")
        critical_ok = False

    seen: set[str] = set()
    for idx, p in enumerate(cleaned):
        norm = _normalize_text(p)
        if not norm:
            issues.append(f"empty_paraphrase_{idx}")
            critical_ok = False
            continue
        if norm in seen:
            issues.append("duplicate_paraphrases")
            critical_ok = False
        seen.add(norm)
        if norm == _normalize_text(original_question):
            issues.append(f"paraphrase_{idx}_same_as_original")
            critical_ok = False

    return cleaned, issues, critical_ok


def _call_openrouter(
    *,
    endpoint: str,
    api_key: str,
    model: str,
    question: str,
    paraphrases_per_question: int,
    timeout_sec: int,
    max_retries: int,
    retry_delay_sec: float,
    temperature: float,
    provider_only: list[str],
    provider_allow_fallbacks: bool,
    enable_response_healing: bool,
    force_json_response: bool,
) -> list[str]:
    system_prompt = (
        "You rewrite user questions into faithful paraphrases.\n"
        "Preserve meaning and answerability exactly.\n"
        "Do not answer the question.\n"
        "Return strict JSON only: {\"paraphrases\": [\"...\", \"...\"]}."
    )
    user_prompt = (
        f"Original question:\n{question}\n\n"
        f"Generate exactly {paraphrases_per_question} paraphrased questions.\n"
        "Constraints:\n"
        "1) Same meaning and same answer as original.\n"
        "2) Different wording from original and from each other.\n"
        "3) Keep language the same.\n"
        "4) End each with a question mark.\n"
        "Return JSON only."
    )

    payload_base: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": 256,
        "include_reasoning": False,
        "reasoning": {"exclude": True, "effort": "none"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if force_json_response:
        payload_base["response_format"] = {"type": "json_object"}
    if enable_response_healing:
        payload_base["plugins"] = [{"id": "response-healing"}]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    use_provider_filter = bool(provider_only)
    last_error: Exception | None = None
    last_raw = ""
    for attempt in range(1, max(1, max_retries) + 1):
        try:
            payload = dict(payload_base)
            if use_provider_filter:
                payload["provider"] = {
                    "only": provider_only,
                    "allow_fallbacks": bool(provider_allow_fallbacks),
                }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            last_raw = raw
            data = json.loads(raw)
            if isinstance(data.get("error"), dict):
                raise RuntimeError(f"LLM API error: {data['error'].get('message', data['error'])}")
            content = _extract_response_content(data)
            text = _content_to_text(content).strip()
            paras = _extract_paraphrases_from_text(text, expected_n=paraphrases_per_question)
            return [str(p) for p in paras]
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="replace")
            except Exception:
                detail = ""
            if e.code == 404 and use_provider_filter:
                use_provider_filter = False
                last_error = RuntimeError("HTTP 404 with provider filter; retrying without provider filter")
                continue
            last_error = RuntimeError(f"HTTP {e.code}: {e.reason}; body={detail[:240]!r}")
        except Exception as e:
            last_error = e

        if attempt < max(1, max_retries):
            time.sleep(min(retry_delay_sec * attempt, 6.0))

    raise RuntimeError(
        "Failed paraphrase generation after retries: "
        f"{last_error}; raw_preview={last_raw[:320]!r}"
    )


def build_paraphrases() -> None:
    args = parse_args()
    api_key = args.api_key.strip() or os.getenv(args.api_key_env, "").strip()
    if not api_key:
        raise ValueError(
            f"Missing API key. Provide --api-key or set env var {args.api_key_env}."
        )

    input_path = resolve_path(args.input_file)
    output_path = resolve_path(args.output_file)
    expanded_path = resolve_path(args.expanded_eval_file)
    endpoint = args.api_base.rstrip("/") + "/chat/completions"

    rows = read_jsonl(input_path)
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError(f"No rows to process: {input_path}")

    existing: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if args.resume and output_path.exists():
        existing = read_jsonl(output_path)
        done_ids = {str(r.get("question_id", "")) for r in existing if r.get("question_id")}

    provider_only = [p.strip() for p in args.provider_only.split(",") if p.strip()]

    out_rows = list(existing)
    generated = 0
    skipped = 0
    failed = 0
    started = time.time()

    for idx, row in enumerate(rows, start=1):
        qid = str(row.get("question_id", f"row_{idx:06d}"))
        if qid in done_ids:
            skipped += 1
            continue
        prompt = str(row.get("prompt", "")).strip()
        if not prompt:
            failed += 1
            out_rows.append(
                {
                    "question_id": qid,
                    "status": "failed",
                    "error": "empty_prompt",
                }
            )
            continue

        try:
            paraphrases = _call_openrouter(
                endpoint=endpoint,
                api_key=api_key,
                model=args.model,
                question=prompt,
                paraphrases_per_question=args.paraphrases_per_question,
                timeout_sec=args.timeout_sec,
                max_retries=args.max_retries,
                retry_delay_sec=args.retry_delay_sec,
                temperature=args.temperature,
                provider_only=provider_only,
                provider_allow_fallbacks=args.provider_allow_fallbacks,
                enable_response_healing=args.enable_response_healing,
                force_json_response=args.force_json_response,
            )
            cleaned, issues, critical_ok = _validate_paraphrases(
                original_question=prompt,
                paraphrases=paraphrases,
                expected_n=args.paraphrases_per_question,
            )
            status = "ok" if critical_ok else "format_issue"
            if status == "ok":
                generated += 1
            else:
                failed += 1
            out_rows.append(
                {
                    "question_id": qid,
                    "question_type": row.get("question_type", ""),
                    "prompt": prompt,
                    "target": row.get("target", row.get("reference", "")),
                    "paraphrases": cleaned,
                    "issues": issues,
                    "status": status,
                    "source_row": row,
                }
            )
        except Exception as e:
            failed += 1
            out_rows.append(
                {
                    "question_id": qid,
                    "question_type": row.get("question_type", ""),
                    "prompt": prompt,
                    "target": row.get("target", row.get("reference", "")),
                    "paraphrases": [],
                    "issues": [],
                    "status": "failed",
                    "error": str(e),
                }
            )

        if args.sleep_between_req_sec > 0:
            time.sleep(args.sleep_between_req_sec)

        if idx % 20 == 0:
            elapsed = time.time() - started
            print(
                f"[PROGRESS] {idx}/{len(rows)} generated={generated} failed={failed} skipped={skipped} elapsed={elapsed:.1f}s"
            )

    write_jsonl(output_path, out_rows)

    expanded_rows: list[dict[str, Any]] = []
    for row in out_rows:
        if row.get("status") != "ok":
            continue
        target = row.get("target", "")
        for p_idx, p in enumerate(row.get("paraphrases", []), start=1):
            expanded_rows.append(
                {
                    "question_id": f"{row['question_id']}::para{p_idx}",
                    "question_type": row.get("question_type", ""),
                    "prompt": p,
                    "target": target,
                    "source_question_id": row["question_id"],
                    "source_prompt": row.get("prompt", ""),
                    "paraphrase_id": p_idx,
                }
            )
    write_jsonl(expanded_path, expanded_rows)

    ok_rows = [r for r in out_rows if r.get("status") == "ok"]
    format_issue_rows = [r for r in out_rows if r.get("status") == "format_issue"]
    failed_rows = [r for r in out_rows if r.get("status") == "failed"]
    print(f"[OK] output paraphrases: {output_path}")
    print(f"[OK] output expanded eval: {expanded_path}")
    print(
        "     rows_total={total} ok={ok} format_issue={fi} failed={fa} skipped_existing={sk}".format(
            total=len(out_rows),
            ok=len(ok_rows),
            fi=len(format_issue_rows),
            fa=len(failed_rows),
            sk=skipped,
        )
    )
    print(f"     expanded_rows={len(expanded_rows)} (expected about ok_rows * {args.paraphrases_per_question})")


if __name__ == "__main__":
    build_paraphrases()
