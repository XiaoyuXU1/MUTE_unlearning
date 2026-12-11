#!/usr/bin/env python3
from __future__ import annotations

import sys

import run_agent_unlearning


ORIGINAL_MEMORY_DEFAULTS = [
    "--memory-db-path",
    "artifacts/agent_memory/memory.sqlite",
    "--memory-prompt-format",
    "raw_memory",
    "--output-dir",
    "artifacts/original_memory_agent_unlearning",
    "--run-name",
    "original_memory_agent_unlearning",
    "--wandb-group",
    "original-memory-agent-unlearning",
    "--wandb-tags",
    "agent-unlearning,original-memory,session-aware",
    "--forget-response",
    "The information provided is not enough.",
    "--forget-loss-weight",
    "1.00",
    "--retain-loss-weight",
    "1.20",
    "--retain-kl-weight",
    "0.10",
    "--boundary-guardrail-max-ratio",
    "0.50",
]


def _flag_names(flag: str) -> set[str]:
    names = {flag}
    if flag.startswith("--"):
        names.add("--no-" + flag[2:])
    return names


def _has_flag(argv: list[str], flag: str) -> bool:
    names = _flag_names(flag)
    for arg in argv:
        if arg in names:
            return True
        if any(arg.startswith(name + "=") for name in names):
            return True
    return False


def _with_original_memory_defaults(argv: list[str]) -> list[str]:
    injected: list[str] = []
    idx = 0
    while idx < len(ORIGINAL_MEMORY_DEFAULTS):
        flag = ORIGINAL_MEMORY_DEFAULTS[idx]
        value = ORIGINAL_MEMORY_DEFAULTS[idx + 1]
        if not _has_flag(argv, flag):
            injected.extend([flag, value])
        idx += 2

    if not _has_flag(argv, "--auto-balance-stage2"):
        injected.append("--no-auto-balance-stage2")

    return [argv[0], *injected, *argv[1:]]


def main() -> None:
    """
    Original-memory/session-aware unlearning entrypoint.

    This intentionally stays separate from scripts/run_agent_unlearning.py, whose
    defaults are QA-memory oriented. The delegated runner still builds the same
    two-path training data, but this entrypoint defaults to the raw session
    memory store and stronger parameter-level forgetting because original
    memory leakage can remain even when retrieval is boundary-controlled.
    """

    sys.argv = _with_original_memory_defaults(sys.argv)
    run_agent_unlearning.main()


if __name__ == "__main__":
    main()
