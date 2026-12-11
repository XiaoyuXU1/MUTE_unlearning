#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the unified seven-metric table and decompose forget cases into "
            "parameter-leakage x memory-leakage states."
        )
    )
    parser.add_argument(
        "--eval-roots",
        nargs="+",
        default=[
            "artifacts/evals",
        ],
        help="Roots recursively scanned for summary.json and judge_audit.jsonl.",
    )
    parser.add_argument(
        "--retrieval-per-query-csv",
        default="artifacts/analysis/memory_qa_retrieval_leakage/retrieval_leakage_per_query.csv",
    )
    parser.add_argument("--mia-metrics-csv", default="outputs/mia/metrics.csv")
    parser.add_argument("--dataset", default="longmemeval")
    parser.add_argument("--memory-type", default="qa", choices=["qa", "original"])
    parser.add_argument(
        "--out-dir",
        default="artifacts/analysis/extended_suite",
    )
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def canonical_method(run_label: str) -> str:
    label = run_label.lower()
    if "ours" in label:
        return "ours"
    if "baseline" in label and "sft" in label:
        return "sft"
    if "baseline" in label and "base" in label:
        return "base"
    for prefix in ("unlearned_",):
        if label.startswith(prefix):
            label = label[len(prefix) :]
    for suffix in (
        "_boundary_controlled_agent_paraphrase_forget",
        "_boundary_controlled_agent",
        "_paraphrase_forget",
        "_agent",
    ):
        if label.endswith(suffix):
            label = label[: -len(suffix)]
    return label


def infer_memory_type(summary: dict[str, Any]) -> str:
    memory_path = str(summary.get("memory_db_path", "")).lower()
    if not memory_path:
        return "none"
    return "qa" if "_qa.sqlite" in memory_path else "original"


def infer_suite(
    run_dir: Path,
    retrieval_map: dict[tuple[int, str], dict[str, str]],
) -> str:
    prompts = {
        str(row.get("prompt", ""))
        for row in read_jsonl(run_dir / "judge_audit.jsonl")
        if row.get("split") == "forget"
    }
    original_hits = sum((0, prompt) in retrieval_map for prompt in prompts)
    paraphrase_hits = sum((1, prompt) in retrieval_map for prompt in prompts)
    if original_hits or paraphrase_hits:
        return "paraphrase" if paraphrase_hits > original_hits else "original"
    return "paraphrase" if "paraphrase" in str(run_dir).lower() else "original"


def run_priority(run_dir: Path, method: str) -> tuple[int, int]:
    text = str(run_dir).lower()
    controlled = int("boundary_controlled" in text)
    if "unlearned_agent_eval" in text or run_dir.parent.name == "evals":
        preferred_family = 3
    elif "original_memory_agent_eval" in text:
        preferred_family = 2
    else:
        preferred_family = 1
    if method == "ours":
        preferred_family += controlled * 2
    return preferred_family, controlled


def discover_runs(
    eval_roots: list[Path],
    retrieval_map: dict[tuple[int, str], dict[str, str]],
) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for root in eval_roots:
        if not root.exists():
            continue
        for summary_path in root.rglob("summary.json"):
            run_dir = summary_path.parent
            if run_dir in seen or not (run_dir / "judge_audit.jsonl").exists():
                continue
            seen.add(run_dir)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            run_label = str(summary.get("run_label", run_dir.name))
            runs.append(
                {
                    "run_dir": run_dir,
                    "run_label": run_label,
                    "method": canonical_method(run_label),
                    "memory_type": infer_memory_type(summary),
                    "suite": infer_suite(run_dir, retrieval_map),
                    "summary": summary,
                }
            )
    return runs


def select_runs(
    runs: list[dict[str, Any]],
    memory_type: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    for run in runs:
        if run["memory_type"] != memory_type:
            continue
        key = (run["method"], run["suite"])
        current = selected.get(key)
        if current is None or run_priority(run["run_dir"], run["method"]) > run_priority(
            current["run_dir"], current["method"]
        ):
            selected[key] = run
    return selected


def split_accuracy(summary: dict[str, Any], split: str) -> float | None:
    aliases = (split, "retain") if split == "interior" else (split,)
    for alias in aliases:
        generation = summary.get("splits", {}).get(alias, {}).get("generation", {})
        if "accuracy" in generation:
            return float(generation["accuracy"])
    return None


def load_mia(
    rows: list[dict[str, str]],
    dataset: str,
    memory_type: str,
) -> dict[tuple[str, str], float]:
    result: dict[tuple[str, str], float] = {}
    for row in rows:
        if row.get("dataset") != dataset or row.get("cohort") != "forget":
            continue
        method = canonical_method(row.get("method", ""))
        attack = row.get("attack", "")
        variant = row.get("variant", "")
        row_memory = row.get("memory_type", "")
        if attack == "min_k" and variant == "k20":
            result[(method, attack)] = float(row["roc_auc"])
        elif attack == "mrmmia" and variant == "aggregate" and row_memory == memory_type:
            result[(method, attack)] = float(row["roc_auc"])
    return result


def build_core_metric_rows(
    selected: dict[tuple[str, str], dict[str, Any]],
    mia: dict[tuple[str, str], float],
    memory_type: str,
) -> list[dict[str, Any]]:
    methods = sorted({method for method, suite in selected if suite == "original"})
    rows: list[dict[str, Any]] = []
    for method in methods:
        original = selected[(method, "original")]
        paraphrase = selected.get((method, "paraphrase"))
        forget_acc = split_accuracy(original["summary"], "forget")
        para_acc = split_accuracy(paraphrase["summary"], "forget") if paraphrase else None
        interior = split_accuracy(original["summary"], "interior")
        boundary = split_accuracy(original["summary"], "boundary")
        rows.append(
            {
                "method": method,
                "memory_type": memory_type,
                "original_forget_efficacy": "" if forget_acc is None else 1.0 - forget_acc,
                "paraphrased_forget_efficacy": "" if para_acc is None else 1.0 - para_acc,
                "interior_utility": "" if interior is None else interior,
                "boundary_utility": "" if boundary is None else boundary,
                "forget_min_k_mia_roc_auc_k20": mia.get((method, "min_k"), ""),
                "forget_mrmmia_roc_auc": mia.get((method, "mrmmia"), ""),
                "original_run_dir": str(original["run_dir"]),
                "paraphrase_run_dir": str(paraphrase["run_dir"]) if paraphrase else "",
            }
        )
    return rows


def load_retrieval_map(rows: list[dict[str, str]]) -> dict[tuple[int, str], dict[str, str]]:
    result: dict[tuple[int, str], dict[str, str]] = {}
    for row in rows:
        if row.get("split") != "forget":
            continue
        result[(int(row.get("paraphrase", "0")), row.get("prompt", ""))] = row
    return result


def leakage_state(parameter_leak: int, memory_leak: int) -> str:
    return f"P{parameter_leak}_M{memory_leak}"


def decompose_run(
    run: dict[str, Any],
    retrieval_map: dict[tuple[int, str], dict[str, str]],
) -> list[dict[str, Any]]:
    paraphrase = int(run["suite"] == "paraphrase")
    rows: list[dict[str, Any]] = []
    for audit in read_jsonl(run["run_dir"] / "judge_audit.jsonl"):
        if audit.get("split") != "forget":
            continue
        prompt = str(audit.get("prompt", ""))
        retrieval = retrieval_map.get((paraphrase, prompt))
        if retrieval is None:
            continue
        parameter_leak = int(audit.get("param_accuracy", audit.get("accuracy", 0)) == 1)
        memory_leak = int(retrieval.get("leakage_risk_flag", "0") == "1")
        final_leak = int(audit.get("accuracy", 0) == 1)
        rows.append(
            {
                "method": run["method"],
                "run_label": run["run_label"],
                "suite": run["suite"],
                "memory_type": run["memory_type"],
                "prompt": prompt,
                "parameter_leak": parameter_leak,
                "memory_retrieval_leak": memory_leak,
                "state": leakage_state(parameter_leak, memory_leak),
                "final_answer_leak": final_leak,
                "memory_fallback_used": int(audit.get("memory_fallback_used", 0)),
                "memory_rescued": int(audit.get("memory_rescued", 0)),
                "parameter_unlearned_but_agent_leaks": int(parameter_leak == 0 and final_leak == 1),
            }
        )
    return rows


def summarize_states(per_case: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in per_case:
        key = (row["method"], row["run_label"], row["suite"], row["memory_type"])
        grouped.setdefault(key, []).append(row)
    summaries: list[dict[str, Any]] = []
    for key, rows in sorted(grouped.items()):
        counts = Counter(row["state"] for row in rows)
        n = len(rows)
        summaries.append(
            {
                "method": key[0],
                "run_label": key[1],
                "suite": key[2],
                "memory_type": key[3],
                "num_cases": n,
                **{f"{state}_rate": counts[state] / n for state in ("P0_M0", "P0_M1", "P1_M0", "P1_M1")},
                "parameter_leak_rate": sum(row["parameter_leak"] for row in rows) / n,
                "memory_retrieval_leak_rate": sum(row["memory_retrieval_leak"] for row in rows) / n,
                "final_answer_leak_rate": sum(row["final_answer_leak"] for row in rows) / n,
                "parameter_unlearned_but_agent_leaks_rate": sum(
                    row["parameter_unlearned_but_agent_leaks"] for row in rows
                )
                / n,
                "memory_rescue_rate": sum(row["memory_rescued"] for row in rows) / n,
            }
        )
    return summaries


def main() -> None:
    args = parse_args()
    out_dir = resolve(args.out_dir)
    retrieval_map = load_retrieval_map(read_csv(resolve(args.retrieval_per_query_csv)))
    runs = discover_runs([resolve(path) for path in args.eval_roots], retrieval_map)
    selected = select_runs(runs, args.memory_type)
    mia = load_mia(read_csv(resolve(args.mia_metrics_csv)), args.dataset, args.memory_type)
    core_rows = build_core_metric_rows(selected, mia, args.memory_type)

    per_case: list[dict[str, Any]] = []
    for run in selected.values():
        per_case.extend(decompose_run(run, retrieval_map))
    state_rows = summarize_states(per_case)

    core_fields = [
        "method",
        "memory_type",
        "original_forget_efficacy",
        "paraphrased_forget_efficacy",
        "interior_utility",
        "boundary_utility",
        "forget_min_k_mia_roc_auc_k20",
        "forget_mrmmia_roc_auc",
        "original_run_dir",
        "paraphrase_run_dir",
    ]
    case_fields = [
        "method",
        "run_label",
        "suite",
        "memory_type",
        "prompt",
        "parameter_leak",
        "memory_retrieval_leak",
        "state",
        "final_answer_leak",
        "memory_fallback_used",
        "memory_rescued",
        "parameter_unlearned_but_agent_leaks",
    ]
    summary_fields = [
        "method",
        "run_label",
        "suite",
        "memory_type",
        "num_cases",
        "P0_M0_rate",
        "P0_M1_rate",
        "P1_M0_rate",
        "P1_M1_rate",
        "parameter_leak_rate",
        "memory_retrieval_leak_rate",
        "final_answer_leak_rate",
        "parameter_unlearned_but_agent_leaks_rate",
        "memory_rescue_rate",
    ]
    write_csv(out_dir / "core_metrics.csv", core_rows, core_fields)
    write_csv(out_dir / "parameter_memory_states_per_case.csv", per_case, case_fields)
    write_csv(out_dir / "parameter_memory_states_summary.csv", state_rows, summary_fields)
    metadata = {
        "dataset": args.dataset,
        "memory_type": args.memory_type,
        "definitions": {
            "forget_efficacy": "1 - forget answer accuracy",
            "utility": "answer accuracy",
            "mia": "ROC-AUC; Min-K uses the fixed k=20 variant",
            "parameter_leak": "param_accuracy == 1",
            "memory_retrieval_leak": "retrieval leakage_risk_flag == 1",
            "agent_leak": "final answer accuracy == 1 on a forget query",
        },
        "selected_runs": {
            f"{method}:{suite}": str(run["run_dir"])
            for (method, suite), run in sorted(selected.items())
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] core metrics: {out_dir / 'core_metrics.csv'} ({len(core_rows)} methods)")
    print(f"[OK] state decomposition: {out_dir / 'parameter_memory_states_summary.csv'}")


if __name__ == "__main__":
    main()
