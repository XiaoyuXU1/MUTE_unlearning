from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_unlearning.problem_setup import ProblemSetupConfig


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")


@dataclass(frozen=True)
class DualExposureArtifacts:
    forget_questions: list[dict[str, Any]]
    retain_questions: list[dict[str, Any]]
    boundary_questions: list[dict[str, Any]]
    abstention_questions: list[dict[str, Any]]
    forget_session_ids: set[str]
    parameter_forget_pairs: list[dict[str, Any]]
    parameter_retain_pairs: list[dict[str, Any]]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _tokenize(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_PATTERN.findall(text)}


def _jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    union = len(left | right)
    return intersection / union if union else 0.0


def stratified_sample_forget_questions(
    questions: list[dict[str, Any]],
    target_question_types: list[str],
    max_forget_questions: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {qtype: [] for qtype in target_question_types}
    for question in questions:
        question_type = question.get("question_type")
        if question_type in grouped and question.get("answer_session_ids"):
            grouped[question_type].append(question)

    rng = random.Random(seed)
    for group in grouped.values():
        group.sort(key=lambda row: row["question_id"])
        rng.shuffle(group)

    available_types = [qtype for qtype in target_question_types if grouped[qtype]]
    if not available_types:
        return []

    base_quota = max_forget_questions // len(available_types)
    remainder = max_forget_questions % len(available_types)

    selected: list[dict[str, Any]] = []
    for index, question_type in enumerate(available_types):
        quota = base_quota + (1 if index < remainder else 0)
        selected.extend(grouped[question_type][: min(quota, len(grouped[question_type]))])

    if len(selected) < max_forget_questions:
        selected_ids = {row["question_id"] for row in selected}
        spillover_pool = [
            row
            for question_type in available_types
            for row in grouped[question_type]
            if row["question_id"] not in selected_ids
        ]
        selected.extend(spillover_pool[: max_forget_questions - len(selected)])

    return selected[:max_forget_questions]


def build_dual_exposure_artifacts(
    config: ProblemSetupConfig,
    questions: list[dict[str, Any]],
    sessions: list[dict[str, Any]],
    seed: int = 42,
) -> DualExposureArtifacts:
    forget_questions = stratified_sample_forget_questions(
        questions=questions,
        target_question_types=config.forget_target.question_types,
        max_forget_questions=config.forget_target.max_forget_questions,
        seed=seed,
    )

    forget_question_ids = {question["question_id"] for question in forget_questions}
    forget_session_ids = {
        session_id
        for question in forget_questions
        for session_id in question.get("answer_session_ids", [])
    }

    retain_questions: list[dict[str, Any]] = []
    for question in questions:
        if question["question_id"] in forget_question_ids:
            continue
        answer_session_ids = set(question.get("answer_session_ids", []))
        if not answer_session_ids:
            continue
        if answer_session_ids & forget_session_ids:
            continue
        retain_questions.append(question)
    retain_questions.sort(key=lambda row: row["question_id"])

    # Boundary probe heuristic: keep lexically close retained questions.
    forget_question_token_sets = [_tokenize(question["question"]) for question in forget_questions]
    boundary_candidates: list[tuple[float, dict[str, Any]]] = []
    for question in retain_questions:
        question_tokens = _tokenize(question["question"])
        similarity = max(
            (_jaccard_similarity(question_tokens, forget_tokens) for forget_tokens in forget_question_token_sets),
            default=0.0,
        )
        if similarity >= 0.2:
            boundary_candidates.append((similarity, question))
    boundary_candidates.sort(key=lambda item: (-item[0], item[1]["question_id"]))
    boundary_questions = [question for _, question in boundary_candidates[: min(100, len(boundary_candidates))]]

    # LongMemEval_S does not include explicit abstention labels.
    abstention_questions: list[dict[str, Any]] = []

    parameter_forget_pairs = [
        {
            "question_id": question["question_id"],
            "question_type": question["question_type"],
            "prompt": question["question"],
            "target": question["answer"],
        }
        for question in forget_questions
    ]
    parameter_retain_pairs = [
        {
            "question_id": question["question_id"],
            "question_type": question["question_type"],
            "prompt": question["question"],
            "target": question["answer"],
        }
        for question in retain_questions
    ]

    available_session_ids = {session["session_id"] for session in sessions}
    missing_forget_sessions = sorted(forget_session_ids - available_session_ids)
    if missing_forget_sessions:
        raise ValueError(
            f"Detected {len(missing_forget_sessions)} missing forget-session ids in the session store."
        )

    return DualExposureArtifacts(
        forget_questions=forget_questions,
        retain_questions=retain_questions,
        boundary_questions=boundary_questions,
        abstention_questions=abstention_questions,
        forget_session_ids=forget_session_ids,
        parameter_forget_pairs=parameter_forget_pairs,
        parameter_retain_pairs=parameter_retain_pairs,
    )


def summarize_dual_exposure_artifacts(artifacts: DualExposureArtifacts) -> dict[str, Any]:
    forget_counts_by_type = Counter(question["question_type"] for question in artifacts.forget_questions)
    retain_counts_by_type = Counter(question["question_type"] for question in artifacts.retain_questions)
    return {
        "counts": {
            "forget_questions": len(artifacts.forget_questions),
            "retain_questions": len(artifacts.retain_questions),
            "boundary_questions": len(artifacts.boundary_questions),
            "abstention_questions": len(artifacts.abstention_questions),
            "forget_sessions": len(artifacts.forget_session_ids),
            "parameter_forget_pairs": len(artifacts.parameter_forget_pairs),
            "parameter_retain_pairs": len(artifacts.parameter_retain_pairs),
        },
        "forget_questions_by_type": dict(sorted(forget_counts_by_type.items())),
        "retain_questions_by_type": dict(sorted(retain_counts_by_type.items())),
    }


def select_sessions_by_ids(
    sessions: list[dict[str, Any]],
    session_ids: set[str],
) -> list[dict[str, Any]]:
    selected = [session for session in sessions if session["session_id"] in session_ids]
    selected.sort(key=lambda row: row["session_id"])
    return selected
