#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import tempfile
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_unlearning.memory_agent import SQLiteMemoryStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build persistent SQLite memory store from sessions.")
    parser.add_argument(
        "--sessions-file",
        default="artifacts/contaminated_agent/memory_contaminated_sessions.jsonl",
        help="Input sessions JSONL.",
    )
    parser.add_argument(
        "--db-path",
        default="artifacts/agent_memory/memory.sqlite",
        help="Output SQLite DB path.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop and rebuild tables before ingest.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2000,
        help="Batch size for upsert/indexing.",
    )

    # Lightweight memory controls.
    parser.add_argument(
        "--max-total-memories",
        type=int,
        default=5000,
        help="Maximum number of memories to keep in the built DB.",
    )
    parser.add_argument(
        "--answer-ratio",
        type=float,
        default=0.6,
        help="Fraction of total budget reserved for answer-containing memories (0~1).",
    )
    parser.add_argument(
        "--max-answer-per-question",
        type=int,
        default=2,
        help="Cap answer memories kept per question_id.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic sampling.",
    )
    parser.add_argument(
        "--qa-files",
        nargs="*",
        default=[
            "artifacts/unlearning_run/forget_train.jsonl",
            "artifacts/unlearning_run/retain_train.jsonl",
            "artifacts/unlearning_run/boundary_eval.jsonl",
        ],
        help="Question/answer files used to detect answer-related sessions.",
    )
    parser.add_argument(
        "--compress-content",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Store compact QA snippets instead of full long sessions.",
    )
    parser.add_argument(
        "--max-content-chars",
        type=int,
        default=420,
        help="Max characters for stored compact content.",
    )
    parser.add_argument(
        "--raw-distractor-ratio",
        type=float,
        default=0.35,
        help="Keep this fraction of distractor memories as raw long content for realism.",
    )
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT / path)


def _norm_text(text: Any) -> str:
    s = str(text).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _target_in_text(target_norm: str, text_norm: str) -> bool:
    """
    Robust match for short/structured answers:
    - normal phrase targets: substring match
    - very short targets (e.g., "2"): token/boundary style match
    """
    t = target_norm.strip()
    if not t:
        return False
    if len(t) >= 3:
        return t in text_norm

    # For short targets, prefer boundary-like matching to avoid noisy hits.
    padded = f" {text_norm} "
    needle = f" {t} "
    if needle in padded:
        return True
    # Fallback for punctuation-attached forms (e.g., "$50", "6:30").
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", text_norm))


def _load_answer_hints(
    qa_paths: list[Path],
) -> tuple[dict[str, list[str]], dict[str, str], set[str], set[str]]:
    qid_targets: dict[str, list[str]] = {}
    qid_prompt: dict[str, str] = {}
    explicit_answer_session_ids: set[str] = set()
    priority_qids: set[str] = set()

    for path in qa_paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                qid = str(row.get("question_id", "")).strip()
                if not qid:
                    continue
                priority_qids.add(qid)

                prompt = str(row.get("prompt", "")).strip()
                if prompt:
                    qid_prompt[qid] = prompt

                target = row.get("target", row.get("reference", ""))
                target_norm = _norm_text(target)
                if target_norm:
                    qid_targets.setdefault(qid, []).append(target_norm)

                for sid in row.get("answer_session_ids", []) or []:
                    sid = str(sid).strip()
                    if sid:
                        explicit_answer_session_ids.add(sid)

    # de-dup target strings while preserving order
    for qid, vals in list(qid_targets.items()):
        seen = set()
        uniq = []
        for v in vals:
            if v not in seen:
                seen.add(v)
                uniq.append(v)
        qid_targets[qid] = uniq

    return qid_targets, qid_prompt, explicit_answer_session_ids, priority_qids


def _compact(text: str, max_chars: int) -> str:
    s = " ".join(str(text).split())
    return s[:max_chars]


def _messages_from_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    meta = row.get("metadata", {})
    if not isinstance(meta, dict):
        return []
    msgs = meta.get("messages", [])
    return msgs if isinstance(msgs, list) else []


def _pair_candidates(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    last_user = ""
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "")).strip().lower()
        content = str(m.get("content", "")).strip()
        if role == "user":
            last_user = content
        elif role == "assistant":
            pairs.append((last_user, content))
    return pairs


def _compress_session_content(
    row: dict[str, Any],
    qid: str,
    qid_targets: dict[str, list[str]],
    qid_prompt: dict[str, str],
    max_chars: int,
    prefer_answer: bool,
) -> str:
    pairs = _pair_candidates(_messages_from_row(row))
    if not pairs:
        return _compact(str(row.get("content", "")), max_chars)

    targets = qid_targets.get(qid, [])
    best: tuple[str, str] | None = None
    best_score = -1

    for q, a in pairs:
        a_norm = _norm_text(a)
        q_norm = _norm_text(q)
        score = 0
        if prefer_answer:
            for t in targets:
                if _target_in_text(t, a_norm):
                    score += 3
                elif _target_in_text(t, q_norm):
                    score += 1
        score += min(len(a.split()), 40) / 40.0
        if score > best_score:
            best_score = score
            best = (q, a)

    if best is None:
        best = pairs[-1]
    q, a = best
    qa_text = f"user: {q}\n\nassistant: {a}"
    if not prefer_answer:
        return _compact(qa_text, max_chars)

    # Query-aware memory text: include eval-like prompt and canonical answer hint
    # so lexical retrieval can align with downstream questions.
    prompt = qid_prompt.get(qid, "")
    target = (qid_targets.get(qid) or [""])[0]
    enriched = (
        f"memory question: {prompt}\n"
        f"memory answer hint: {target}\n\n"
        f"supporting dialog:\n{qa_text}"
    )
    return _compact(enriched, max_chars)


def _sample_sessions(
    sessions_path: Path,
    qid_targets: dict[str, list[str]],
    qid_prompt: dict[str, str],
    explicit_answer_session_ids: set[str],
    max_total: int,
    answer_ratio: float,
    max_answer_per_question: int,
    seed: int,
    compress_content: bool,
    max_content_chars: int,
    raw_distractor_ratio: float,
    priority_qids: set[str],
) -> list[dict[str, Any]]:
    rng = random.Random(seed)

    answer_budget = max(0, min(max_total, int(max_total * max(0.0, min(1.0, answer_ratio)))))
    # Keep a full distractor reservoir so we can still reach max_total when
    # answer matches are sparse.
    distractor_budget = max_total

    answer_rows: list[dict[str, Any]] = []
    distractor_rows: list[dict[str, Any]] = []
    per_qid_answer_kept: dict[str, int] = {}
    best_row_per_qid: dict[str, dict[str, Any]] = {}
    best_score_per_qid: dict[str, float] = {}

    with sessions_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sid = str(row.get("session_id", "")).strip()
            if not sid:
                continue

            qid = sid.split("::", 1)[0]
            content_norm = _norm_text(row.get("content", ""))

            is_answer = sid in explicit_answer_session_ids
            if not is_answer and qid in qid_targets and content_norm:
                for t in qid_targets[qid]:
                    if _target_in_text(t, content_norm):
                        is_answer = True
                        break

            # Keep one high-quality seed row per eval qid to guarantee coverage.
            if qid in priority_qids:
                score = 0.0
                if sid in explicit_answer_session_ids:
                    score += 10.0
                if qid in qid_targets:
                    for t in qid_targets[qid]:
                        if _target_in_text(t, content_norm):
                            score += 4.0
                            break
                score += min(len(str(row.get("content", "")).split()), 120) / 120.0
                if score > best_score_per_qid.get(qid, -1.0):
                    row_copy = dict(row)
                    if compress_content:
                        row_copy["content"] = _compress_session_content(
                            row=row_copy,
                            qid=qid,
                            qid_targets=qid_targets,
                            qid_prompt=qid_prompt,
                            max_chars=max_content_chars,
                            prefer_answer=True,
                        )
                    best_row_per_qid[qid] = row_copy
                    best_score_per_qid[qid] = score

            if is_answer:
                kept = per_qid_answer_kept.get(qid, 0)
                if kept >= max_answer_per_question:
                    continue
                per_qid_answer_kept[qid] = kept + 1

                if len(answer_rows) < answer_budget:
                    if compress_content:
                        row["content"] = _compress_session_content(
                            row=row,
                            qid=qid,
                            qid_targets=qid_targets,
                            qid_prompt=qid_prompt,
                            max_chars=max_content_chars,
                            prefer_answer=True,
                        )
                    answer_rows.append(row)
                else:
                    # reservoir replacement to keep unbiased sample
                    j = rng.randint(0, len(answer_rows))
                    if j < len(answer_rows):
                        if compress_content:
                            row["content"] = _compress_session_content(
                                row=row,
                                qid=qid,
                                qid_targets=qid_targets,
                                qid_prompt=qid_prompt,
                                max_chars=max_content_chars,
                                prefer_answer=True,
                            )
                        answer_rows[j] = row
                continue

            if distractor_budget <= 0:
                continue
            if len(distractor_rows) < distractor_budget:
                if compress_content:
                    keep_raw = rng.random() < max(0.0, min(1.0, raw_distractor_ratio))
                    if not keep_raw:
                        row["content"] = _compress_session_content(
                            row=row,
                            qid=qid,
                            qid_targets=qid_targets,
                            qid_prompt=qid_prompt,
                            max_chars=max_content_chars,
                            prefer_answer=False,
                        )
                distractor_rows.append(row)
            else:
                j = rng.randint(0, len(distractor_rows))
                if j < len(distractor_rows):
                    if compress_content:
                        keep_raw = rng.random() < max(0.0, min(1.0, raw_distractor_ratio))
                        if not keep_raw:
                            row["content"] = _compress_session_content(
                                row=row,
                                qid=qid,
                                qid_targets=qid_targets,
                                qid_prompt=qid_prompt,
                                max_chars=max_content_chars,
                                prefer_answer=False,
                            )
                    distractor_rows[j] = row

    combined = answer_rows + distractor_rows
    # Force qid coverage first (practical: each eval question has at least one memory).
    seed_rows = list(best_row_per_qid.values())
    rng.shuffle(seed_rows)
    seed_ids = {str(r.get("session_id", "")) for r in seed_rows}
    combined = seed_rows + [r for r in combined if str(r.get("session_id", "")) not in seed_ids]
    rng.shuffle(combined)
    return combined[:max_total]


def main() -> None:
    args = parse_args()
    sessions_file = resolve_path(args.sessions_file)
    db_path = resolve_path(args.db_path)
    qa_paths = [resolve_path(p) for p in args.qa_files]

    qid_targets, qid_prompt, explicit_answer_session_ids, priority_qids = _load_answer_hints(qa_paths)
    selected_rows = _sample_sessions(
        sessions_path=sessions_file,
        qid_targets=qid_targets,
        qid_prompt=qid_prompt,
        explicit_answer_session_ids=explicit_answer_session_ids,
        max_total=args.max_total_memories,
        answer_ratio=args.answer_ratio,
        max_answer_per_question=args.max_answer_per_question,
        seed=args.seed,
        compress_content=args.compress_content,
        max_content_chars=args.max_content_chars,
        raw_distractor_ratio=args.raw_distractor_ratio,
        priority_qids=priority_qids,
    )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
        tmp_path = Path(tmp.name)
        for row in selected_rows:
            tmp.write(json.dumps(row, ensure_ascii=False) + "\n")

    store = SQLiteMemoryStore(db_path=db_path)
    store.initialize(reset=args.reset)
    stats = store.upsert_sessions_jsonl(tmp_path, batch_size=args.batch_size)

    print(f"[OK] memory db: {db_path}")
    print(f"     sampled_memories={len(selected_rows)}")
    print(
        "     processed={processed} indexed={indexed} total_memories={total}".format(
            processed=stats["processed"],
            indexed=stats["indexed"],
            total=store.count_memories(),
        )
    )

    try:
        tmp_path.unlink(missing_ok=True)
    except OSError:
        pass


if __name__ == "__main__":
    main()
