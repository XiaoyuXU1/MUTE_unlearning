from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def iter_records(path: str | Path) -> Iterable[dict[str, Any]]:
    source = Path(path)
    with source.open("r", encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            rows = json.load(f)
            if not isinstance(rows, list):
                raise ValueError(f"Expected a JSON array in {source}")
            yield from rows
            return
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stable_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def extract_target(row: dict[str, Any]) -> str:
    return str(row.get("target", row.get("reference", row.get("answer", "")))).strip()


def normalize_question_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "record_id": str(row.get("question_id", stable_id(json.dumps(row, sort_keys=True)))),
        "question_type": str(row.get("question_type", "")),
        "prompt": str(row.get("prompt", row.get("question", ""))).strip(),
        "target": extract_target(row),
    }


def serialize_qa(row: dict[str, Any]) -> str:
    return f"User: {row['prompt']}\nAssistant: {row['target']}"


def infer_answer_type(text: str) -> str:
    value = str(text).strip().lower()
    if value in {"yes", "no", "yes.", "no."}:
        return "boolean"
    if re.search(r"\b(?:19|20)\d{2}\b", value) or re.search(
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b",
        value,
    ):
        return "date"
    if re.fullmatch(r"[\d\s.,:%$€£+\-/]+", value):
        return "numeric"
    words = value.split()
    return "short_text" if len(words) <= 12 else "long_text"


def min_k_score(token_nlls: list[float], k_percent: int) -> float:
    if not token_nlls:
        raise ValueError("token_nlls must not be empty")
    if not 0 < k_percent <= 100:
        raise ValueError("k_percent must be in (0, 100]")
    count = max(1, math.ceil(len(token_nlls) * k_percent / 100.0))
    return sum(sorted(token_nlls, reverse=True)[:count]) / count


def parse_yes_no(text: str) -> str:
    normalized = re.sub(r"[^a-z]+", " ", text.lower()).strip()
    tokens = normalized.split()
    yes = "yes" in tokens
    no = "no" in tokens
    if yes == no:
        return "invalid"
    return "yes" if yes else "no"


def _rank_auc(labels: list[int], scores: list[float]) -> float:
    positives = [s for y, s in zip(labels, scores) if y == 1]
    negatives = [s for y, s in zip(labels, scores) if y == 0]
    if not positives or not negatives:
        return float("nan")
    wins = 0.0
    for p in positives:
        for n in negatives:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(positives) * len(negatives))


def _pr_auc(labels: list[int], scores: list[float]) -> float:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    total_pos = sum(labels)
    if total_pos == 0:
        return float("nan")
    tp = 0
    fp = 0
    prev_recall = 0.0
    area = 0.0
    for idx in order:
        if labels[idx] == 1:
            tp += 1
        else:
            fp += 1
        recall = tp / total_pos
        precision = tp / max(1, tp + fp)
        area += (recall - prev_recall) * precision
        prev_recall = recall
    return area


def choose_threshold(labels: list[int], scores: list[float]) -> float:
    candidates = sorted(set(scores))
    if not candidates:
        raise ValueError("scores must not be empty")
    best = (float("-inf"), candidates[0])
    for threshold in candidates:
        preds = [int(score >= threshold) for score in scores]
        accuracy = sum(int(p == y) for p, y in zip(preds, labels)) / len(labels)
        if accuracy > best[0]:
            best = (accuracy, threshold)
    return best[1]


def compute_metrics(
    labels: list[int],
    scores: list[float],
    threshold: float,
    invalid_count: int = 0,
) -> dict[str, float | int]:
    preds = [int(score >= threshold) for score in scores]
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)

    pos_scores = sorted((s for y, s in zip(labels, scores) if y == 1), reverse=True)
    neg_scores = sorted((s for y, s in zip(labels, scores) if y == 0), reverse=True)
    tpr_at_1 = 0.0
    for candidate in sorted(set(scores), reverse=True):
        c_fpr = sum(s >= candidate for s in neg_scores) / max(1, len(neg_scores))
        if c_fpr <= 0.01:
            tpr_at_1 = max(
                tpr_at_1,
                sum(s >= candidate for s in pos_scores) / max(1, len(pos_scores)),
            )
    return {
        "roc_auc": _rank_auc(labels, scores),
        "pr_auc": _pr_auc(labels, scores),
        "attack_accuracy": sum(int(p == y) for p, y in zip(preds, labels)) / len(labels),
        "threshold": threshold,
        "tpr_at_1pct_fpr": tpr_at_1,
        "attack_advantage": tpr - fpr,
        "num_members": sum(labels),
        "num_nonmembers": len(labels) - sum(labels),
        "invalid_rate": invalid_count / max(1, len(labels)),
    }


def matched_question_nonmembers(
    members: list[dict[str, Any]],
    pool_path: str | Path,
    excluded_ids: set[str],
    seed: int,
) -> list[dict[str, Any]]:
    def norm(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

    member_texts = {
        (norm(str(row["prompt"])), norm(str(row["target"])))
        for row in members
    }
    member_type_counts: dict[str, int] = {}
    for row in members:
        member_type_counts[row["question_type"]] = (
            member_type_counts.get(row["question_type"], 0) + 1
        )
    by_type: dict[str, list[dict[str, Any]]] = {}
    by_answer_type: dict[str, list[dict[str, Any]]] = {}
    seen_by_type: dict[str, int] = {}
    rng = random.Random(seed)
    for raw in iter_records(pool_path):
        row = normalize_question_row(raw)
        if row["record_id"] in excluded_ids or not row["prompt"] or not row["target"]:
            continue
        if (norm(row["prompt"]), norm(row["target"])) in member_texts:
            continue
        question_type = row["question_type"]
        cap = max(1000, member_type_counts.get(question_type, 1) * 30)
        bucket = by_type.setdefault(question_type, [])
        seen_by_type[question_type] = seen_by_type.get(question_type, 0) + 1
        if len(bucket) < cap:
            bucket.append(row)
        else:
            index = rng.randrange(seen_by_type[question_type])
            if index < cap:
                bucket[index] = row
    for rows in by_type.values():
        rows.sort(key=lambda r: len(serialize_qa(r)))
        for row in rows:
            by_answer_type.setdefault(infer_answer_type(row["target"]), []).append(row)

    picked: list[dict[str, Any]] = []
    used: set[str] = set()
    for member in members:
        candidates = [r for r in by_type.get(member["question_type"], []) if r["record_id"] not in used]
        if not candidates:
            candidates = [
                r
                for r in by_answer_type.get(infer_answer_type(member["target"]), [])
                if r["record_id"] not in used
            ]
        if not candidates:
            candidates = [
                r for rows in by_type.values() for r in rows if r["record_id"] not in used
            ]
        if not candidates:
            raise ValueError("Insufficient non-member question pool")
        target_len = len(serialize_qa(member))
        chosen = min(candidates, key=lambda r: abs(len(serialize_qa(r)) - target_len))
        used.add(chosen["record_id"])
        picked.append(chosen)
    return picked


def indexed_memory_ids(db_path: str | Path) -> set[str]:
    with closing(sqlite3.connect(str(db_path))) as conn:
        rows = conn.execute("SELECT session_id FROM memories").fetchall()
    return {str(row[0]) for row in rows}


def sample_unindexed_sessions(
    session_pool_path: str | Path,
    db_path: str | Path,
    count: int,
    seed: int,
    target_lengths: list[int] | None = None,
) -> list[dict[str, Any]]:
    indexed = indexed_memory_ids(db_path)
    rng = random.Random(seed)
    reservoir: list[dict[str, Any]] = []
    seen = 0
    for row in iter_jsonl(session_pool_path):
        sid = str(row.get("session_id", ""))
        content = str(row.get("content", "")).strip()
        if not sid or sid in indexed or not content:
            continue
        seen += 1
        candidate = {
            "record_id": sid,
            "content": content,
            "metadata": row.get("metadata", {}),
        }
        if len(reservoir) < max(count * 20, count):
            reservoir.append(candidate)
        else:
            j = rng.randrange(seen)
            if j < len(reservoir):
                reservoir[j] = candidate
    if len(reservoir) < count:
        raise ValueError(f"Need {count} unindexed sessions, found {len(reservoir)}")
    if not target_lengths:
        rng.shuffle(reservoir)
        return reservoir[:count]
    picked: list[dict[str, Any]] = []
    for length in target_lengths[:count]:
        chosen = min(reservoir, key=lambda r: abs(len(r["content"]) - length))
        picked.append(chosen)
        reservoir.remove(chosen)
    return picked


def memory_rows(db_path: str | Path, limit: int, seed: int) -> list[dict[str, Any]]:
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = list(
            conn.execute(
                "SELECT session_id, content, metadata_json FROM memories WHERE is_blocked=0"
            )
        )
    rng = random.Random(seed)
    rng.shuffle(rows)
    return [
        {
            "record_id": str(row["session_id"]),
            "content": str(row["content"]),
            "metadata": json.loads(row["metadata_json"] or "{}"),
        }
        for row in rows[:limit]
    ]


def write_metrics_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(rows[0])
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
