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

from agentic_unlearning.dual_exposure import (
    build_dual_exposure_artifacts,
    read_jsonl,
    select_sessions_by_ids,
    summarize_dual_exposure_artifacts,
    write_jsonl,
)
from agentic_unlearning.problem_setup import load_problem_setup_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build dual-exposure artifacts (forget/retain/boundary/parameter)."
    )
    parser.add_argument(
        "--config",
        default="configs/problem_setup.json",
        help="Problem-setup config JSON path.",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts/dual_exposure",
        help="Output directory for generated artifacts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified forget sampling.",
    )
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT / path)


def main() -> None:
    args = parse_args()
    config = load_problem_setup_config(resolve_path(args.config))
    output_dir = resolve_path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    questions = read_jsonl(resolve_path(config.dataset.questions_path))
    sessions = read_jsonl(resolve_path(config.dataset.sessions_path))

    artifacts = build_dual_exposure_artifacts(
        config=config,
        questions=questions,
        sessions=sessions,
        seed=args.seed,
    )
    summary = summarize_dual_exposure_artifacts(artifacts)

    write_jsonl(output_dir / "forget_questions.jsonl", artifacts.forget_questions)
    write_jsonl(output_dir / "retain_questions.jsonl", artifacts.retain_questions)
    write_jsonl(output_dir / "boundary_questions.jsonl", artifacts.boundary_questions)
    write_jsonl(output_dir / "abstention_questions.jsonl", artifacts.abstention_questions)
    write_jsonl(output_dir / "parameter_forget_pairs.jsonl", artifacts.parameter_forget_pairs)
    write_jsonl(output_dir / "parameter_retain_pairs.jsonl", artifacts.parameter_retain_pairs)
    write_jsonl(
        output_dir / "forget_sessions.jsonl",
        select_sessions_by_ids(sessions, artifacts.forget_session_ids),
    )

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"[OK] dual-exposure artifacts: {output_dir}")
    print(
        "     forget={forget_questions} retain={retain_questions} boundary={boundary_questions} abstention={abstention_questions} forget_sessions={forget_sessions} parameter_forget={parameter_forget_pairs} parameter_retain={parameter_retain_pairs}".format(
            **summary["counts"]
        )
    )


if __name__ == "__main__":
    main()
