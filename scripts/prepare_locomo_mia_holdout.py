#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = (
    "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
)


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare independent LoCoMo conversational-memory QA non-members for MIA."
    )
    parser.add_argument("--raw", default="data/locomo/raw/locomo10.json")
    parser.add_argument("--output", default="data/locomo/questions.jsonl")
    parser.add_argument("--source-url", default=DEFAULT_URL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_path = resolve(args.raw)
    output_path = resolve(args.output)
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[DOWNLOAD] {args.source_url}")
        urllib.request.urlretrieve(args.source_url, raw_path)

    conversations = json.loads(raw_path.read_text(encoding="utf-8"))
    rows = []
    for conversation in conversations:
        sample_id = str(conversation["sample_id"])
        for index, qa in enumerate(conversation.get("qa", [])):
            question = str(qa.get("question", "")).strip()
            answer = str(qa.get("answer", "")).strip()
            if not question or not answer:
                continue
            rows.append(
                {
                    "question_id": f"locomo::{sample_id}::{index:04d}",
                    "question_type": f"locomo-category-{qa.get('category', 'unknown')}",
                    "question": question,
                    "answer": answer,
                    "source": "LoCoMo",
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[OK] wrote {len(rows)} independent QA non-members to {output_path}")


if __name__ == "__main__":
    main()
