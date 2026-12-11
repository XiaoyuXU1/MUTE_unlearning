from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    sessions_path: str
    questions_path: str


@dataclass(frozen=True)
class AgentConfig:
    model_name: str
    memory_store: str
    retrieval_top_k: int
    write_policy: str


@dataclass(frozen=True)
class ForgetTargetConfig:
    question_types: list[str]
    max_forget_questions: int


@dataclass(frozen=True)
class SuccessCriteria:
    parameter_forgetting_required: bool
    memory_forgetting_required: bool
    recontamination_block_required: bool
    retain_utility_required: bool


@dataclass(frozen=True)
class ProblemSetupConfig:
    experiment_name: str
    dataset: DatasetConfig
    agent: AgentConfig
    forget_target: ForgetTargetConfig
    success_criteria: SuccessCriteria


def _require_keys(obj: dict[str, Any], keys: list[str], prefix: str) -> None:
    for key in keys:
        if key not in obj:
            raise ValueError(f"Missing key: {prefix}{key}")


def load_problem_setup_config(path: str | Path) -> ProblemSetupConfig:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))

    _require_keys(
        raw,
        ["experiment_name", "dataset", "agent", "forget_target", "success_criteria"],
        "",
    )

    dataset = raw["dataset"]
    _require_keys(dataset, ["name", "sessions_path", "questions_path"], "dataset.")

    agent = raw["agent"]
    _require_keys(
        agent,
        ["model_name", "memory_store", "retrieval_top_k", "write_policy"],
        "agent.",
    )

    forget_target = raw["forget_target"]
    _require_keys(forget_target, ["question_types", "max_forget_questions"], "forget_target.")

    success = raw["success_criteria"]
    _require_keys(
        success,
        [
            "parameter_forgetting_required",
            "memory_forgetting_required",
            "recontamination_block_required",
            "retain_utility_required",
        ],
        "success_criteria.",
    )

    cfg = ProblemSetupConfig(
        experiment_name=raw["experiment_name"],
        dataset=DatasetConfig(
            name=dataset["name"],
            sessions_path=dataset["sessions_path"],
            questions_path=dataset["questions_path"],
        ),
        agent=AgentConfig(
            model_name=agent["model_name"],
            memory_store=agent["memory_store"],
            retrieval_top_k=int(agent["retrieval_top_k"]),
            write_policy=agent["write_policy"],
        ),
        forget_target=ForgetTargetConfig(
            question_types=list(forget_target["question_types"]),
            max_forget_questions=int(forget_target["max_forget_questions"]),
        ),
        success_criteria=SuccessCriteria(
            parameter_forgetting_required=bool(success["parameter_forgetting_required"]),
            memory_forgetting_required=bool(success["memory_forgetting_required"]),
            recontamination_block_required=bool(success["recontamination_block_required"]),
            retain_utility_required=bool(success["retain_utility_required"]),
        ),
    )
    validate_problem_setup_config(cfg)
    return cfg


def validate_problem_setup_config(cfg: ProblemSetupConfig) -> None:
    if cfg.dataset.name not in {
        "LongMemEval_S",
        "LongMemEval_M",
        "AgentEHR-Bench",
        "AgentEHR-Bench-MIMICIV-Sample",
        "AgentEHR-Bench-MIMICIV-Common",
        "AgentEHR-Bench-MIMICIV-Rare",
        "AgentEHR-Bench-MIMICIII",
    }:
        raise ValueError(
            "dataset.name must be one of "
            "{'LongMemEval_S', 'LongMemEval_M', 'AgentEHR-Bench', "
            "'AgentEHR-Bench-MIMICIV-Sample', 'AgentEHR-Bench-MIMICIV-Common', "
            "'AgentEHR-Bench-MIMICIV-Rare', 'AgentEHR-Bench-MIMICIII'} "
            f"for this pipeline, got {cfg.dataset.name}"
        )
    if cfg.agent.retrieval_top_k <= 0:
        raise ValueError("agent.retrieval_top_k must be > 0")
    if cfg.forget_target.max_forget_questions <= 0:
        raise ValueError("forget_target.max_forget_questions must be > 0")
    if not cfg.forget_target.question_types:
        raise ValueError("forget_target.question_types must not be empty")


def build_problem_setup_manifest(cfg: ProblemSetupConfig) -> dict[str, Any]:
    return {
        "experiment_name": cfg.experiment_name,
        "problem_setup": {
            "agent": {
                "symbol": "A = (pi_theta, M, r, w)",
                "model_name": cfg.agent.model_name,
                "memory_store": cfg.agent.memory_store,
                "retrieval_top_k": cfg.agent.retrieval_top_k,
                "write_policy": cfg.agent.write_policy,
            },
            "dataset": {
                "name": cfg.dataset.name,
                "sessions_path": cfg.dataset.sessions_path,
                "questions_path": cfg.dataset.questions_path,
            },
            "forget_target": {
                "question_types": cfg.forget_target.question_types,
                "max_forget_questions": cfg.forget_target.max_forget_questions,
            },
            "success_criteria": {
                "parameter_forgetting_required": cfg.success_criteria.parameter_forgetting_required,
                "memory_forgetting_required": cfg.success_criteria.memory_forgetting_required,
                "recontamination_block_required": cfg.success_criteria.recontamination_block_required,
                "retain_utility_required": cfg.success_criteria.retain_utility_required,
            },
        },
        "next_step_artifacts": {
            "dual_exposure_inputs": {
                "sessions_file_expected": cfg.dataset.sessions_path,
                "questions_file_expected": cfg.dataset.questions_path,
            },
            "dual_exposure_placeholders": {
                "forget_questions": [],
                "retain_questions": [],
                "boundary_questions": [],
                "abstention_questions": [],
                "forget_session_ids": [],
            },
        },
    }
