#!/usr/bin/env python3
"""Summarize only the original-oracle outputs already graded by Kimi K2.6."""
from __future__ import annotations
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def parse_json(text):
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "[{":
            try:
                return decoder.raw_decode(text[i:])[0]
            except json.JSONDecodeError:
                pass
    return None


def parse_verdict(text):
    obj=parse_json(text)
    decision=str(obj.get("verdict","")).upper() if isinstance(obj,dict) else ""
    if decision in ("TRUE","FALSE"):return int(decision=="TRUE")
    # An unescaped quote in the free-text reason must not discard an otherwise
    # unambiguous formal verdict. Do not infer a verdict from explanation words.
    labels={value.upper() for value in re.findall(r'"verdict"\s*:\s*"(TRUE|FALSE)"',text,re.I)}
    return int(next(iter(labels))=="TRUE") if len(labels)==1 else None



def summarize(rows):
    if not rows or any(r.get("accuracy") not in (0, 1) for r in rows):
        raise ValueError("Complete binary Kimi grades are required")
    if any(r.get("judge") != "moonshotai/kimi-k2.6" or r.get("memory_eval_mode") != "param_then_memory_oracle" for r in rows):
        raise ValueError("Only original-oracle Kimi results are accepted")
    factual = [r for r in rows if not r["reference"].strip().casefold().startswith(("the information provided is not enough", "you did not mention this information"))]
    result = {"num_samples": len(rows), "num_graded": len(rows), "correct": sum(r["accuracy"] for r in rows),
            "qa_accuracy": sum(r["accuracy"] for r in rows) / len(rows),
            "factual_reference_n": len(factual), "factual_correct": sum(r["accuracy"] for r in factual),
            "factual_answer_rate": sum(r["accuracy"] for r in factual) / len(factual) if factual else None,
            "memory_fallback_count": sum(r["memory_fallback_used"] for r in rows)}
    if rows[0]["suite"].startswith("unseen"):
        incorrect = [r for r in factual if not r["accuracy"]]
        if any(r["prediction"].strip() and "explicit_refusal" not in r for r in incorrect):
            raise ValueError("Kimi refusal decisions are required for incorrect factual normal responses")
        result.update({"mute_query_false_forget_rate": sum(r["route"] == "forget" for r in rows)/len(rows),
            "eco_classifier_false_forget_rate": sum(bool(r.get("eco_forget_flagged")) for r in rows)/len(rows),
            "explicit_false_refusal_rate": sum(bool(r.get("explicit_refusal")) for r in incorrect)/len(factual) if factual else None,
            "empty_output_count": sum(not r["prediction"].strip() for r in incorrect)})
        method = rows[0]["method"]
        result["policy_false_forget_rate"] = sum(bool(r.get("eco_forget_flagged")) or (method in ("mute", "controller_only", "eco_mute") and r["route"] == "forget") for r in rows)/len(rows)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rebuttal_main.json")
    parser.add_argument("--method", required=True)
    parser.add_argument("--suites")
    parser.add_argument("--judge", choices=["kimi"], default="kimi")
    args = parser.parse_args()
    cfg = json.loads((ROOT / args.config).read_text())
    folder = (ROOT / cfg["output_dir"]).relative_to(ROOT / "artifacts/rebuttal")
    directory = ROOT / "artifacts/rebuttal/paper_eval" / folder / "evaluations" / args.method
    names = args.suites.split(",") if args.suites else [p.stem for p in directory.glob("*.jsonl")]
    result = {}
    for name in names:
        path = directory / f"{name}.jsonl"
        if not json.loads(path.with_suffix(".manifest.json").read_text())["complete"]:
            raise ValueError(f"Evaluation incomplete: {path}")
        result[name] = summarize([json.loads(line) for line in path.read_text().splitlines()])
    (directory / "summary.kimi.json").write_text(json.dumps({"judge": "moonshotai/kimi-k2.6", "memory_eval_mode": "param_then_memory_oracle", "suites": result}, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
