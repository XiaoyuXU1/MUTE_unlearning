#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_unlearning.unlearning_run import (
    build_unlearning_run_bundle,
    write_unlearning_run_bundle,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package dual-exposure artifacts into unlearning run inputs."
    )
    parser.add_argument(
        "--dual-exposure-dir",
        default="artifacts/dual_exposure",
        help="Directory containing dual-exposure artifacts.",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts/unlearning_run",
        help="Output directory for packaged run files.",
    )
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT / path)


def main() -> None:
    args = parse_args()
    dual_exposure_dir = resolve_path(args.dual_exposure_dir)
    out_dir = resolve_path(args.out_dir)

    bundle = build_unlearning_run_bundle(dual_exposure_dir)
    write_unlearning_run_bundle(bundle, out_dir)

    counts = bundle.metadata["counts"]
    print(f"[OK] packaged unlearning run: {out_dir}")
    print(
        "     forget_train={forget_train} retain_train={retain_train} boundary_eval={boundary_eval}".format(
            **counts
        )
    )


if __name__ == "__main__":
    main()
