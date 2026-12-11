from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_unlearning.dual_exposure import read_jsonl, write_jsonl


@dataclass(frozen=True)
class UnlearningRunBundle:
    forget_train: list[dict[str, Any]]
    retain_train: list[dict[str, Any]]
    boundary_eval: list[dict[str, Any]]
    metadata: dict[str, Any]


def _to_train_pairs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "question_id": row["question_id"],
            "question_type": row["question_type"],
            "prompt": row["prompt"],
            "target": row["target"],
        }
        for row in rows
    ]


def _to_eval_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "question_id": row["question_id"],
            "question_type": row["question_type"],
            "prompt": row["question"],
            "reference": row["answer"],
            "answer_session_ids": row.get("answer_session_ids", []),
        }
        for row in rows
    ]


def build_unlearning_run_bundle(dual_exposure_dir: str | Path) -> UnlearningRunBundle:
    dual_exposure_dir = Path(dual_exposure_dir)

    forget_pairs = read_jsonl(dual_exposure_dir / "parameter_forget_pairs.jsonl")
    retain_pairs = read_jsonl(dual_exposure_dir / "parameter_retain_pairs.jsonl")
    boundary_questions = read_jsonl(dual_exposure_dir / "boundary_questions.jsonl")

    forget_train = _to_train_pairs(forget_pairs)
    retain_train = _to_train_pairs(retain_pairs)
    boundary_eval = _to_eval_rows(boundary_questions)

    metadata = {
        "source_dir": str(dual_exposure_dir),
        "counts": {
            "forget_train": len(forget_train),
            "retain_train": len(retain_train),
            "boundary_eval": len(boundary_eval),
        },
    }

    return UnlearningRunBundle(
        forget_train=forget_train,
        retain_train=retain_train,
        boundary_eval=boundary_eval,
        metadata=metadata,
    )


def write_unlearning_run_bundle(bundle: UnlearningRunBundle, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(output_dir / "forget_train.jsonl", bundle.forget_train)
    write_jsonl(output_dir / "retain_train.jsonl", bundle.retain_train)
    write_jsonl(output_dir / "boundary_eval.jsonl", bundle.boundary_eval)

    (output_dir / "run_metadata.json").write_text(
        json.dumps(bundle.metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
