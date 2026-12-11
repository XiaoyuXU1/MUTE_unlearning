#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_unlearning.problem_setup import (
    build_problem_setup_manifest,
    load_problem_setup_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate validated problem-setup manifest.")
    parser.add_argument(
        "--config",
        default="configs/problem_setup.json",
        help="Problem-setup config JSON path.",
    )
    parser.add_argument(
        "--out",
        default="artifacts/problem_setup_manifest.json",
        help="Output path for generated manifest JSON.",
    )
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT / path)


def main() -> None:
    args = parse_args()
    config_path = resolve_path(args.config)
    output_path = resolve_path(args.out)

    config = load_problem_setup_config(config_path)
    manifest = build_problem_setup_manifest(config)
    manifest["generated_at_utc"] = datetime.now(timezone.utc).isoformat()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"[OK] Problem setup manifest: {output_path}")
    print(f"     dataset={config.dataset.name}")
    print(f"     model={config.agent.model_name}")
    print(f"     forget_types={len(config.forget_target.question_types)}")


if __name__ == "__main__":
    main()

