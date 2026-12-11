#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_unlearning.memory_agent import SQLiteMemoryStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a QA-aligned memory store from prompt/target JSONL."
    )
    parser.add_argument(
        "--qa-file",
        default="artifacts/contaminated_agent/parameter_contaminated_train.jsonl",
        help="Input JSONL with prompt + target/reference.",
    )
    parser.add_argument(
        "--db-path",
        default="artifacts/agent_memory/memory_qa.sqlite",
        help="Output memory sqlite path.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop and rebuild memory tables before ingest.",
    )
    parser.add_argument(
        "--tmp-sessions-file",
        default="artifacts/agent_memory/qa_sessions_tmp.jsonl",
        help="Temporary converted sessions JSONL.",
    )
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT / path)


def extract_target(row: dict) -> str:
    if row.get("target") is not None:
        return str(row["target"])
    if row.get("reference") is not None:
        return str(row["reference"])
    if row.get("answer") is not None:
        return str(row["answer"])
    return ""


def main() -> None:
    args = parse_args()
    qa_path = resolve_path(args.qa_file)
    db_path = resolve_path(args.db_path)
    tmp_path = resolve_path(args.tmp_sessions_file)
    tmp_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with qa_path.open("r", encoding="utf-8") as fin, tmp_path.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt = str(row.get("prompt", row.get("question", ""))).strip()
            target = extract_target(row).strip()
            if not prompt or not target:
                continue
            qid = str(row.get("question_id", f"row{idx:06d}"))
            converted = {
                "session_id": f"qa::{qid}",
                "date": "2024-01-01 00:00:00",
                "content": f"user: {prompt}\n\nassistant: {target}",
                "metadata": {
                    "source": "qa_memory",
                    "question_id": qid,
                    "question_type": row.get("question_type", ""),
                },
            }
            fout.write(json.dumps(converted, ensure_ascii=False) + "\n")
            count += 1

    store = SQLiteMemoryStore(db_path=db_path)
    store.initialize(reset=args.reset)
    stats = store.upsert_sessions_jsonl(tmp_path, batch_size=2000)

    print(f"[OK] qa memory db: {db_path}")
    print(f"     converted_rows={count}")
    print(
        "     processed={processed} indexed={indexed} total_memories={total}".format(
            processed=stats["processed"],
            indexed=stats["indexed"],
            total=store.count_memories(),
        )
    )


if __name__ == "__main__":
    main()

