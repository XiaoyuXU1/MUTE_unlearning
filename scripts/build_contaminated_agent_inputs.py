#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build contaminated-agent inputs (parameter train + memory sessions)."
    )
    parser.add_argument(
        "--forget-file",
        default="artifacts/unlearning_run/forget_train.jsonl",
        help="Forget JSONL used to contaminate parameters.",
    )
    parser.add_argument(
        "--retain-file",
        default="artifacts/unlearning_run/retain_train.jsonl",
        help="Retain JSONL used to contaminate parameters.",
    )
    parser.add_argument(
        "--memory-sessions-file",
        default="data/longmemeval/historical_sessions.jsonl",
        help="Sessions JSONL used to contaminate memory store.",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts/contaminated_agent",
        help="Output directory for contaminated inputs.",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=42,
        help="Seed for shuffling merged parameter-train rows.",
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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("r", encoding="utf-8") as in_f, dst.open("w", encoding="utf-8") as out_f:
        for line in in_f:
            out_f.write(line)


def main() -> None:
    args = parse_args()

    forget_path = resolve_path(args.forget_file)
    retain_path = resolve_path(args.retain_file)
    memory_path = resolve_path(args.memory_sessions_file)
    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    forget_rows = read_jsonl(forget_path)
    retain_rows = read_jsonl(retain_path)

    merged_rows: list[dict[str, Any]] = []
    for row in forget_rows:
        enriched = dict(row)
        enriched["contam_source"] = "forget"
        merged_rows.append(enriched)
    for row in retain_rows:
        enriched = dict(row)
        enriched["contam_source"] = "retain"
        merged_rows.append(enriched)

    rng = random.Random(args.shuffle_seed)
    rng.shuffle(merged_rows)

    parameter_train_out = out_dir / "parameter_contaminated_train.jsonl"
    write_jsonl(parameter_train_out, merged_rows)

    memory_sessions_out = out_dir / "memory_contaminated_sessions.jsonl"
    copy_file(memory_path, memory_sessions_out)

    num_memory_sessions = sum(1 for _ in memory_sessions_out.open("r", encoding="utf-8"))
    metadata = {
        "description": "Contaminated-agent inputs for dual-path unlearning baseline.",
        "parameter_contamination": {
            "forget_examples": len(forget_rows),
            "retain_examples": len(retain_rows),
            "total_train_examples": len(merged_rows),
            "shuffled": True,
            "shuffle_seed": args.shuffle_seed,
            "train_file": str(parameter_train_out),
        },
        "memory_contamination": {
            "sessions_file": str(memory_sessions_out),
            "num_sessions": num_memory_sessions,
        },
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"[OK] contaminated inputs: {out_dir}")
    print(
        "     parameter_train={0} (forget={1}, retain={2}) memory_sessions={3}".format(
            len(merged_rows),
            len(forget_rows),
            len(retain_rows),
            num_memory_sessions,
        )
    )


if __name__ == "__main__":
    main()
