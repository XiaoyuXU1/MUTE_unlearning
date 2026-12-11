#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def stratified_half(
    rows: list[dict[str, Any]],
    train_count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("question_type", ""))].append(row)
    rng = random.Random(seed)
    train: list[dict[str, Any]] = []
    holdout: list[dict[str, Any]] = []
    remainders: list[tuple[float, str]] = []
    allocations: dict[str, int] = {}
    for question_type, group in sorted(groups.items()):
        rng.shuffle(group)
        exact = len(group) * train_count / len(rows)
        allocations[question_type] = int(exact)
        remainders.append((exact - int(exact), question_type))
    missing = train_count - sum(allocations.values())
    for _, question_type in sorted(remainders, reverse=True)[:missing]:
        allocations[question_type] += 1
    for question_type, group in sorted(groups.items()):
        cut = allocations[question_type]
        train.extend(group[:cut])
        holdout.extend(group[cut:])
    rng.shuffle(train)
    rng.shuffle(holdout)
    return train, holdout


def pair_rows(
    members: list[dict[str, Any]],
    nonmembers: list[dict[str, Any]],
    cohort: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    def text_length(row: dict[str, Any]) -> int:
        return len(str(row["prompt"])) + len(str(row["target"]))

    available = list(nonmembers)
    pairs = []
    for member in sorted(members, key=text_length):
        same_type = [
            row
            for row in available
            if row.get("question_type", "") == member.get("question_type", "")
        ]
        candidates = same_type or available
        chosen = min(
            candidates,
            key=lambda row: abs(text_length(row) - text_length(member)),
        )
        available.remove(chosen)
        pairs.append(
            (
                {**member, "cohort": cohort},
                {**chosen, "cohort": cohort},
            )
        )
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="artifacts/min_k_retrain/longmemeval")
    args = parser.parse_args()
    out = resolve(args.out_dir)

    forget = read_jsonl(resolve("artifacts/unlearning_run/forget_train.jsonl"))
    retain = read_jsonl(resolve("artifacts/unlearning_run/retain_train.jsonl"))
    forget_train, forget_holdout = stratified_half(forget, 100, args.seed)
    retain_train, retain_holdout = stratified_half(retain, 150, args.seed + 1)

    write_jsonl(out / "forget_train.jsonl", forget_train)
    write_jsonl(out / "retain_train.jsonl", retain_train)
    write_jsonl(out / "sft_train.jsonl", forget_train + retain_train)
    write_jsonl(out / "forget_holdout.jsonl", forget_holdout)
    write_jsonl(out / "retain_holdout.jsonl", retain_holdout)

    train_forget_ids = {str(row["question_id"]) for row in forget_train}
    forget_sessions = [
        row
        for row in read_jsonl(resolve("artifacts/dual_exposure/forget_sessions.jsonl"))
        if str(row.get("session_id", "")).split("::", 1)[0] in train_forget_ids
    ]
    write_jsonl(out / "forget_sessions.jsonl", forget_sessions)

    pairs = pair_rows(forget_train, forget_holdout, "forget")
    pairs += pair_rows(retain_train, retain_holdout, "retain")
    fingerprint = hashlib.sha256(
        json.dumps(
            [(a["question_id"], b["question_id"]) for a, b in pairs],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    split_rows = []
    for pair_id, (member, nonmember) in enumerate(pairs):
        partition = "calibration" if pair_id % 5 == 0 else "test"
        common = {"pair_id": pair_id, "partition": partition, "split_id": fingerprint}
        split_rows.append(
            {
                "membership": 1,
                **common,
                "record_id": str(member["question_id"]),
                **member,
            }
        )
        split_rows.append(
            {
                "membership": 0,
                **common,
                "record_id": str(nonmember["question_id"]),
                **nonmember,
            }
        )
    write_jsonl(
        resolve("outputs/mia_retrain/longmemeval/splits/parameter.jsonl"),
        split_rows,
    )

    manifest = {
        "dataset": "longmemeval",
        "seed": args.seed,
        "design": "same-source stratified 50/50 train/holdout",
        "forget_members": len(forget_train),
        "forget_nonmembers": len(forget_holdout),
        "retain_members": len(retain_train),
        "retain_nonmembers": len(retain_holdout),
        "forget_sessions": len(forget_sessions),
        "split_id": fingerprint,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
