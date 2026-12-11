#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "${ROOT}"
export PYTHONPATH="src:."

"${PYTHON_BIN}" scripts/run_mia.py --config configs/mia.json report
"${PYTHON_BIN}" scripts/analyze_memory_qa_retrieval_leakage.py \
  --out-dir artifacts/analysis/memory_qa_retrieval_leakage
"${PYTHON_BIN}" scripts/analyze_extended_suite.py \
  --dataset longmemeval \
  --memory-type qa \
  --out-dir artifacts/analysis/extended_suite/longmemeval_qa
"${PYTHON_BIN}" scripts/analyze_state_transitions.py \
  --method npo \
  --out-dir artifacts/analysis/state_transitions/npo
"${PYTHON_BIN}" scripts/analyze_retrieval_boundary.py \
  --out-dir artifacts/analysis/retrieval_boundary/longmemeval_qa
"${PYTHON_BIN}" scripts/analyze_parameter_memory_interaction.py \
  --memory-type qa \
  --out-dir artifacts/analysis/parameter_memory_interaction/longmemeval_qa
"${PYTHON_BIN}" scripts/build_component_ablation_manifest.py
"${PYTHON_BIN}" scripts/analyze_query_distributions.py
"${PYTHON_BIN}" scripts/analyze_paraphrase_generalization.py
"${PYTHON_BIN}" scripts/analyze_failure_taxonomy.py
"${PYTHON_BIN}" scripts/analyze_pareto.py
"${PYTHON_BIN}" scripts/analyze_cost_deployment.py

echo "[OK] Extended analysis suite finished."
