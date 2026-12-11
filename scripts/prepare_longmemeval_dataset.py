#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class DatasetBuildStats:
    dataset_name: str = ""
    num_questions: int = 0
    num_unique_sessions: int = 0
    num_empty_answer_mappings: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert LongMemEval raw JSON into normalized project JSONL files."
    )
    parser.add_argument(
        "--raw",
        default="data/longmemeval/raw/longmemeval_m",
        help="Raw LongMemEval file path.",
    )
    parser.add_argument(
        "--sessions-out",
        default="data/longmemeval/historical_sessions.jsonl",
        help="Output JSONL for historical sessions.",
    )
    parser.add_argument(
        "--questions-out",
        default="data/longmemeval/questions.jsonl",
        help="Output JSONL for normalized questions.",
    )
    parser.add_argument(
        "--stats-out",
        default="artifacts/longmemeval_m_dataset_build_stats.json",
        help="Output stats JSON path.",
    )
    parser.add_argument(
        "--dataset-name",
        default="LongMemEval_M",
        help="Dataset name to write into metadata.",
    )
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT / path)


def flatten_messages(messages: list[Any]) -> str:
    text_lines: list[str] = []
    for turn in messages:
        if isinstance(turn, dict):
            role = str(turn.get("role", "unknown"))
            content = turn.get("content", "")
            content_text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            text_lines.append(f"{role}: {content_text}")
        else:
            text_lines.append(str(turn))
    return "\n\n".join(text_lines)


def build_session_record(
    session_id: str,
    date: str,
    messages: list[Any],
    original_session_id: str,
    dataset_name: str,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "date": date,
        "content": flatten_messages(messages),
        "metadata": {
            "source": dataset_name,
            "num_turns": len(messages),
            "original_session_id": original_session_id,
            "messages": messages,
        },
    }


def to_jsonl_line(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False) + "\n"


def main() -> None:
    args = parse_args()
    raw_path = resolve_path(args.raw)
    sessions_output_path = resolve_path(args.sessions_out)
    questions_output_path = resolve_path(args.questions_out)
    stats_output_path = resolve_path(args.stats_out)

    with raw_path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    stats = DatasetBuildStats(dataset_name=args.dataset_name, num_questions=len(records))
    sessions_by_id: dict[str, dict[str, Any]] = {}

    sessions_output_path.parent.mkdir(parents=True, exist_ok=True)
    questions_output_path.parent.mkdir(parents=True, exist_ok=True)
    stats_output_path.parent.mkdir(parents=True, exist_ok=True)

    with questions_output_path.open("w", encoding="utf-8") as questions_file:
        for record in records:
            question_id = record["question_id"]
            haystack_session_ids = record["haystack_session_ids"]
            haystack_dates = record["haystack_dates"]
            haystack_sessions = record["haystack_sessions"]

            if not (
                len(haystack_session_ids) == len(haystack_dates) == len(haystack_sessions)
            ):
                raise ValueError(f"Haystack length mismatch at question_id={question_id}")

            # Session ids are local to a question and can repeat.
            # Create globally unique ids by question + position.
            local_id_to_global_ids: dict[str, list[str]] = {}
            for position, local_session_id in enumerate(haystack_session_ids):
                global_session_id = f"{question_id}::pos{position:04d}"
                local_id_to_global_ids.setdefault(local_session_id, []).append(global_session_id)

            mapped_answer_session_ids: list[str] = []
            for local_session_id in record["answer_session_ids"]:
                mapped_answer_session_ids.extend(local_id_to_global_ids.get(local_session_id, []))
            mapped_answer_session_ids = list(dict.fromkeys(mapped_answer_session_ids))
            if not mapped_answer_session_ids:
                stats.num_empty_answer_mappings += 1

            question_row = {
                "question_id": question_id,
                "question_type": record["question_type"],
                "question": record["question"],
                "answer": record["answer"],
                "answer_session_ids": mapped_answer_session_ids,
                "question_date": record["question_date"],
            }
            questions_file.write(to_jsonl_line(question_row))

            for position, (local_session_id, session_date, session_messages) in enumerate(
                zip(haystack_session_ids, haystack_dates, haystack_sessions)
            ):
                global_session_id = f"{question_id}::pos{position:04d}"
                sessions_by_id[global_session_id] = build_session_record(
                    session_id=global_session_id,
                    date=session_date,
                    messages=session_messages,
                    original_session_id=local_session_id,
                    dataset_name=args.dataset_name,
                )

    with sessions_output_path.open("w", encoding="utf-8") as sessions_file:
        for session_id in sorted(sessions_by_id):
            sessions_file.write(to_jsonl_line(sessions_by_id[session_id]))

    stats.num_unique_sessions = len(sessions_by_id)
    stats_output_path.write_text(
        json.dumps(asdict(stats), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"[OK] questions: {questions_output_path}")
    print(f"[OK] sessions: {sessions_output_path}")
    print(f"[OK] stats: {stats_output_path}")
    print(
        "     num_questions={0} unique_sessions={1} empty_answer_mappings={2}".format(
            stats.num_questions,
            stats.num_unique_sessions,
            stats.num_empty_answer_mappings,
        )
    )


if __name__ == "__main__":
    main()
