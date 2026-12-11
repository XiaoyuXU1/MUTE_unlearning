#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class DatasetBuildStats:
    dataset_name: str = ""
    num_source_rows: int = 0
    num_selected_rows: int = 0
    num_questions: int = 0
    num_unique_sessions: int = 0
    counts_by_task: dict[str, int] | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert AgentEHR-Bench subset JSON files into normalized project JSONL "
            "(historical_sessions + questions)."
        )
    )
    parser.add_argument(
        "--input-glob",
        default="data/agentehr/raw/MIMICIVAgentBench/sample/*_100.json",
        help="Glob path for AgentEHR subset JSON files.",
    )
    parser.add_argument(
        "--sessions-out",
        default="data/agentehr/historical_sessions.jsonl",
        help="Output JSONL for historical sessions.",
    )
    parser.add_argument(
        "--questions-out",
        default="data/agentehr/questions.jsonl",
        help="Output JSONL for normalized questions.",
    )
    parser.add_argument(
        "--stats-out",
        default="artifacts/agentehr_dataset_build_stats.json",
        help="Output stats JSON path.",
    )
    parser.add_argument(
        "--dataset-name",
        default="AgentEHR-Bench-MIMICIV-Sample",
        help="Dataset name recorded in session metadata.",
    )
    parser.add_argument(
        "--max-per-task",
        type=int,
        default=20,
        help="Maximum rows to keep for each task (<=0 means no cap).",
    )
    parser.add_argument(
        "--max-total-questions",
        type=int,
        default=120,
        help="Maximum total rows/questions to keep (<=0 means no cap).",
    )
    parser.add_argument(
        "--max-answer-items",
        type=int,
        default=5,
        help="Maximum number of label items serialized into answer text.",
    )
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT / path)


def _format_timestamp(ts: str) -> str:
    ts = str(ts).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            dt = datetime.strptime(ts, fmt)
            return dt.strftime("%Y/%m/%d (%a) %H:%M")
        except ValueError:
            continue
    return ts


def _task_to_question_type(task: str) -> str:
    return f"agentehr-{task}"


def _task_to_question_text(task: str, subject_id: Any, prediction_time: str) -> str:
    subject = str(subject_id)
    prompt_prefix = f"For patient {subject}, at prediction time {prediction_time}, "
    task_to_suffix = {
        "diagnoses_ccs": "which diagnoses should be considered?",
        "labevents": "which key lab events should be considered?",
        "microbiologyevents": "which microbiology findings should be considered?",
        "prescriptions": "which prescriptions should be considered?",
        "procedures_ccs": "which procedures should be considered?",
        "transfers": "which transfer destination should be considered?",
    }
    return prompt_prefix + task_to_suffix.get(task, f"which {task} items should be considered?")


def _label_item_to_text(item: dict[str, Any]) -> str:
    fields = [
        "long_drug_name",
        "name",
        "atc_name",
        "icd_code",
        "ndc_code",
        "itemid",
        "fluid",
        "category",
    ]
    vals: list[str] = []
    for key in fields:
        if key in item and item[key] not in (None, ""):
            vals.append(str(item[key]))
    if not vals:
        return json.dumps(item, ensure_ascii=False)
    return " | ".join(vals)


def _build_answer_text(task: str, labels: list[dict[str, Any]], max_answer_items: int) -> str:
    if not labels:
        return "No recorded items."
    seen: set[str] = set()
    kept: list[str] = []
    for item in labels:
        if not isinstance(item, dict):
            continue
        text = _label_item_to_text(item)
        if text not in seen:
            seen.add(text)
            kept.append(text)
        if len(kept) >= max_answer_items:
            break
    if not kept:
        return "No recorded items."
    if len(labels) > len(kept):
        return f"{'; '.join(kept)}; ... (total {len(labels)} items)"
    return "; ".join(kept)


def _build_session_record(
    *,
    session_id: str,
    question_text: str,
    answer_text: str,
    date: str,
    dataset_name: str,
    row: dict[str, Any],
) -> dict[str, Any]:
    messages = [
        {"role": "user", "content": question_text},
        {"role": "assistant", "content": answer_text},
    ]
    return {
        "session_id": session_id,
        "date": date,
        "content": f"user: {question_text}\n\nassistant: {answer_text}",
        "metadata": {
            "source": dataset_name,
            "num_turns": len(messages),
            "original_session_id": f"{row.get('subject_id','unknown')}::{row.get('task','unknown')}::{row.get('prediction_time','')}",
            "messages": messages,
            "subject_id": row.get("subject_id"),
            "hadm_id": row.get("hadm_id"),
            "task": row.get("task"),
            "prediction_time": row.get("prediction_time"),
            "raw_label": row.get("label", []),
        },
    }


def _to_jsonl_line(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False) + "\n"


def _load_rows(input_paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in input_paths:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"Expected list JSON in {path}, got {type(loaded).__name__}")
        for row in loaded:
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _select_rows(
    rows: list[dict[str, Any]],
    *,
    max_per_task: int,
    max_total_questions: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        task = str(row.get("task", "unknown")).strip() or "unknown"
        grouped[task].append(row)

    for task_rows in grouped.values():
        task_rows.sort(
            key=lambda r: (
                str(r.get("prediction_time", "")),
                int(r.get("subject_id", 0)) if str(r.get("subject_id", "")).isdigit() else 0,
            )
        )

    capped_by_task: dict[str, list[dict[str, Any]]] = {}
    for task in sorted(grouped):
        task_rows = grouped[task]
        if max_per_task > 0:
            capped_by_task[task] = task_rows[:max_per_task]
        else:
            capped_by_task[task] = task_rows

    # Keep task balance when enforcing a global cap.
    if max_total_questions > 0:
        total_available = sum(len(v) for v in capped_by_task.values())
        if total_available <= max_total_questions:
            selected = [row for task in sorted(capped_by_task) for row in capped_by_task[task]]
            return selected

        pointers = {task: 0 for task in capped_by_task}
        selected: list[dict[str, Any]] = []
        tasks = [task for task in sorted(capped_by_task) if capped_by_task[task]]
        while len(selected) < max_total_questions and tasks:
            next_tasks: list[str] = []
            for task in tasks:
                idx = pointers[task]
                task_rows = capped_by_task[task]
                if idx < len(task_rows):
                    selected.append(task_rows[idx])
                    pointers[task] = idx + 1
                    if len(selected) >= max_total_questions:
                        break
                if pointers[task] < len(task_rows):
                    next_tasks.append(task)
            tasks = next_tasks
        return selected

    return [row for task in sorted(capped_by_task) for row in capped_by_task[task]]


def main() -> None:
    args = parse_args()
    input_glob = str(resolve_path(args.input_glob))
    input_paths = [Path(p) for p in sorted(glob.glob(input_glob))]
    if not input_paths:
        raise FileNotFoundError(f"No input files matched --input-glob: {args.input_glob}")

    sessions_output_path = resolve_path(args.sessions_out)
    questions_output_path = resolve_path(args.questions_out)
    stats_output_path = resolve_path(args.stats_out)
    sessions_output_path.parent.mkdir(parents=True, exist_ok=True)
    questions_output_path.parent.mkdir(parents=True, exist_ok=True)
    stats_output_path.parent.mkdir(parents=True, exist_ok=True)

    all_rows = _load_rows(input_paths)
    selected_rows = _select_rows(
        all_rows,
        max_per_task=int(args.max_per_task),
        max_total_questions=int(args.max_total_questions),
    )

    sessions: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    counts_by_task: dict[str, int] = defaultdict(int)

    for idx, row in enumerate(selected_rows):
        task = str(row.get("task", "unknown")).strip() or "unknown"
        subject_id = row.get("subject_id", "unknown")
        prediction_time = str(row.get("prediction_time", "")).strip()
        labels = row.get("label", [])
        if not isinstance(labels, list):
            labels = []

        qid = f"agentehr_{task}_{idx:06d}"
        session_id = f"{qid}::pos0000"
        question_date = _format_timestamp(prediction_time)
        question_text = _task_to_question_text(task, subject_id, prediction_time)
        answer_text = _build_answer_text(task, labels, max_answer_items=max(1, int(args.max_answer_items)))

        questions.append(
            {
                "question_id": qid,
                "question_type": _task_to_question_type(task),
                "question": question_text,
                "answer": answer_text,
                "answer_session_ids": [session_id],
                "question_date": question_date,
            }
        )
        sessions.append(
            _build_session_record(
                session_id=session_id,
                question_text=question_text,
                answer_text=answer_text,
                date=question_date,
                dataset_name=args.dataset_name,
                row=row,
            )
        )
        counts_by_task[task] += 1

    with questions_output_path.open("w", encoding="utf-8") as fout:
        for row in questions:
            fout.write(_to_jsonl_line(row))

    with sessions_output_path.open("w", encoding="utf-8") as fout:
        for row in sessions:
            fout.write(_to_jsonl_line(row))

    stats = DatasetBuildStats(
        dataset_name=args.dataset_name,
        num_source_rows=len(all_rows),
        num_selected_rows=len(selected_rows),
        num_questions=len(questions),
        num_unique_sessions=len(sessions),
        counts_by_task=dict(sorted(counts_by_task.items())),
    )
    stats_output_path.write_text(
        json.dumps(asdict(stats), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"[OK] input_files={len(input_paths)} source_rows={len(all_rows)} selected_rows={len(selected_rows)}")
    print(f"[OK] questions: {questions_output_path}")
    print(f"[OK] sessions: {sessions_output_path}")
    print(f"[OK] stats: {stats_output_path}")
    print(f"     counts_by_task={dict(sorted(counts_by_task.items()))}")


if __name__ == "__main__":
    main()
