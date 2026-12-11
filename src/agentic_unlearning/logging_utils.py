from __future__ import annotations

import os
from typing import Any


def parse_csv_arg(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_report_to(value: str) -> list[str]:
    items = parse_csv_arg(value)
    return items if items else ["none"]


def configure_wandb_env(
    report_to: list[str],
    project: str,
    entity: str,
    run_name: str,
    group: str,
    tags: list[str],
    mode: str,
    log_model: str,
) -> None:
    if "wandb" not in report_to:
        return

    os.environ["WANDB_PROJECT"] = project
    if entity:
        os.environ["WANDB_ENTITY"] = entity
    if run_name:
        os.environ["WANDB_NAME"] = run_name
    if group:
        os.environ["WANDB_RUN_GROUP"] = group
    if tags:
        os.environ["WANDB_TAGS"] = ",".join(tags)
    if mode:
        os.environ["WANDB_MODE"] = mode
    if log_model:
        os.environ["WANDB_LOG_MODEL"] = log_model


def maybe_init_wandb(
    report_to: list[str],
    project: str,
    entity: str,
    run_name: str,
    group: str,
    tags: list[str],
    job_type: str,
    config: dict[str, Any],
) -> Any | None:
    if "wandb" not in report_to:
        return None
    import wandb

    return wandb.init(
        project=project,
        entity=entity or None,
        name=run_name or None,
        group=group or None,
        tags=tags or None,
        job_type=job_type,
        config=config,
    )
