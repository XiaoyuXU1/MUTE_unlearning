#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_unlearning.agent_unlearning import (  # noqa: E402
    QueryAwareBoundaryController,
    RetrievalBoundaryConfig,
    read_jsonl,
)
from agentic_unlearning.memory_agent import SQLiteMemoryStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report measured retrieval overhead and deployment tradeoffs.")
    parser.add_argument("--forget-file", default="artifacts/unlearning_run/forget_train.jsonl")
    parser.add_argument("--retain-file", default="artifacts/unlearning_run/retain_train.jsonl")
    parser.add_argument("--forget-sessions-file", default="artifacts/dual_exposure/forget_sessions.jsonl")
    parser.add_argument("--memory-db-path", default="artifacts/agent_memory/memory_qa.sqlite")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--baseline-root",
        default="artifacts/checkpoints/unlearn_methods_qwen3",
        help="Directory containing <method>/summary.json from conventional baselines.",
    )
    parser.add_argument(
        "--ours-roots",
        nargs="*",
        default=[
            "artifacts/agent_unlearning/ours_qa_v1",
            "artifacts/agent_unlearning/ours_original_v1",
        ],
        help="Ours run directories containing stage1_sanitized_data/retrieval_boundary_summary.json.",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts/analysis/cost_deployment/longmemeval_qa",
    )
    return parser.parse_args()


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def benchmark(
    store: SQLiteMemoryStore,
    controller: QueryAwareBoundaryController,
    prompts: list[str],
    repeats: int,
) -> tuple[float, float]:
    raw_ms = []
    controlled_ms = []
    for _ in range(repeats):
        for prompt in prompts:
            start = time.perf_counter()
            store.retrieve(prompt, top_k=5)
            raw_ms.append((time.perf_counter() - start) * 1000)
            start = time.perf_counter()
            controller.retrieve_with_boundary_control(store, prompt)
            controlled_ms.append((time.perf_counter() - start) * 1000)
    return mean(raw_ms), mean(controlled_ms)


def load_training_efficiency(args: argparse.Namespace) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    baseline_root = resolve(args.baseline_root)
    for summary_path in sorted(baseline_root.glob("*/summary.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        efficiency = summary.get("efficiency")
        if not efficiency:
            continue
        rows.append(
            {
                "method": summary.get("method", summary_path.parent.name),
                "family": "conventional_baseline",
                "wall_time_seconds": float(efficiency["wall_time_seconds"]),
                "peak_gpu_memory_gib": float(efficiency["peak_gpu_memory_gib"]),
                "num_update_steps": int(efficiency.get("num_update_steps", 0)),
                "source": str(summary_path.relative_to(ROOT)),
            }
        )
    for root_value in args.ours_roots:
        run_root = resolve(root_value)
        summary_path = run_root / "stage1_sanitized_data" / "retrieval_boundary_summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        efficiency = summary.get("efficiency", {})
        stage2 = efficiency.get("stage2", {})
        if not stage2:
            standalone = run_root / "checkpoints" / "efficiency.json"
            if standalone.exists():
                stage2 = json.loads(standalone.read_text(encoding="utf-8"))
        if not stage2:
            continue
        rows.append(
            {
                "method": run_root.name,
                "family": "ours",
                "wall_time_seconds": float(
                    efficiency.get("total_wall_time_seconds", stage2["wall_time_seconds"])
                ),
                "peak_gpu_memory_gib": float(stage2["peak_gpu_memory_gib"]),
                "num_update_steps": int(stage2.get("num_update_steps", 0)),
                "source": str(summary_path.relative_to(ROOT)),
            }
        )
    return rows


def write_training_efficiency(
    rows: list[dict[str, object]],
    out_dir: Path,
) -> None:
    path = out_dir / "training_efficiency.csv"
    fields = [
        "method",
        "family",
        "wall_time_seconds",
        "peak_gpu_memory_gib",
        "num_update_steps",
        "source",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if not rows:
        return

    import matplotlib.pyplot as plt

    ordered = sorted(rows, key=lambda row: float(row["wall_time_seconds"]))
    labels = [str(row["method"]) for row in ordered]
    colors = ["#2A9D8F" if row["family"] == "ours" else "#5F6C7B" for row in ordered]
    fig, axes = plt.subplots(1, 2, figsize=(11, max(4.2, 0.34 * len(rows))))
    y = list(range(len(ordered)))
    axes[0].barh(y, [float(row["wall_time_seconds"]) / 60 for row in ordered], color=colors)
    axes[0].set_xlabel("Training wall time (minutes)")
    axes[0].set_yticks(y, labels)
    axes[1].barh(y, [float(row["peak_gpu_memory_gib"]) for row in ordered], color=colors)
    axes[1].set_xlabel("Peak allocated GPU memory (GiB)")
    axes[1].set_yticks(y, labels)
    fig.suptitle("Unlearning Efficiency Under the Same Measurement Protocol")
    fig.tight_layout()
    fig.savefig(out_dir / "training_efficiency.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "training_efficiency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    forget_rows = read_jsonl(resolve(args.forget_file))
    retain_rows = read_jsonl(resolve(args.retain_file))
    prompts = [str(row["prompt"]) for row in forget_rows + retain_rows]
    store = SQLiteMemoryStore(resolve(args.memory_db_path))
    store.initialize(reset=False)
    controller = QueryAwareBoundaryController(
        forget_rows=forget_rows,
        retain_rows=retain_rows,
        forget_session_rows=read_jsonl(resolve(args.forget_sessions_file)),
        config=RetrievalBoundaryConfig(
            top_k=5,
            candidate_top_k=40,
            forget_memory_penalty=1.0,
            retain_forget_memory_penalty=0.08,
            min_prompt_keyword_coverage=0.24,
            min_prompt_semantic_score=0.34,
        ),
    )
    raw_ms, controlled_ms = benchmark(store, controller, prompts, args.repeats)
    training_rows = load_training_efficiency(args)
    write_training_efficiency(training_rows, out_dir)
    matrix = [
        {
            "approach": "full_retraining",
            "training_cost": "highest; not recorded in current artifacts",
            "inference_overhead": "none after deployment",
            "memory_operation": "none",
            "rebuild_database": "no",
            "preserves_agent_memory": "yes",
        },
        {
            "approach": "delete_memory",
            "training_cost": "none",
            "inference_overhead": "none",
            "memory_operation": "delete/block affected records",
            "rebuild_database": "not required for SQLite block/delete",
            "preserves_agent_memory": "partially",
        },
        {
            "approach": "disable_agent",
            "training_cost": "none",
            "inference_overhead": "lower than agent",
            "memory_operation": "disable all retrieval",
            "rebuild_database": "no",
            "preserves_agent_memory": "no",
        },
        {
            "approach": "parameter_unlearning_only",
            "training_cost": "adapter training; runtime not recorded",
            "inference_overhead": "normal agent retrieval",
            "memory_operation": "none",
            "rebuild_database": "no",
            "preserves_agent_memory": "yes, including forget evidence",
        },
        {
            "approach": "ours",
            "training_cost": "stage-2 LoRA adapter training; runtime not recorded",
            "inference_overhead": f"{controlled_ms:.3f} ms/query retrieval ({controlled_ms - raw_ms:+.3f} ms vs raw)",
            "memory_operation": "query-time scoring/filtering only",
            "rebuild_database": "no",
            "preserves_agent_memory": "yes; selectively filters forget evidence",
        },
    ]
    with (out_dir / "deployment_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix[0]))
        writer.writeheader()
        writer.writerows(matrix)
    measurements = {
        "num_unique_queries": len(prompts),
        "repeats": args.repeats,
        "raw_retrieval_mean_ms": raw_ms,
        "boundary_controlled_retrieval_mean_ms": controlled_ms,
        "boundary_overhead_mean_ms": controlled_ms - raw_ms,
        "memory_database_bytes": resolve(args.memory_db_path).stat().st_size,
        "database_rebuild_required": False,
        "training_runtime_status": "not recorded in available trainer artifacts",
        "training_efficiency_rows": len(training_rows),
    }
    if training_rows:
        measurements["training_runtime_status"] = (
            "measured by training-loop wall clock and torch peak allocated GPU memory"
        )
    (out_dir / "measured_costs.json").write_text(
        json.dumps(measurements, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] raw retrieval: {raw_ms:.3f} ms/query")
    print(f"[OK] controlled retrieval: {controlled_ms:.3f} ms/query")
    print(f"[OK] cost/deployment outputs: {out_dir}")


if __name__ == "__main__":
    main()
