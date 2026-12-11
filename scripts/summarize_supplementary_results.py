#!/usr/bin/env python3
"""Summarize the single formal original-oracle + Kimi supplemental evaluation."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.summarize_oracle_evaluation import main

if __name__ == "__main__":
    main()
