#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICE="${CUDA_DEVICE:-2}"
ROOT="${ROOT:-artifacts/llama31_8b_agentehr}"
OUT="${OUT:-outputs/llama31_8b_agentehr_mia}"
CONFIG="${CONFIG:-${ROOT}/configs/mia.json}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B}"
METHODS="${METHODS:-base sft gradient_ascent_descent gradient_ascent_kl gradient_ascent npo_kl npo random_label altpo simnpo rmu pdu undial ours}"
MEMORY_TYPES="${MEMORY_TYPES:-qa original}"
ATTACKS="${ATTACKS:-min_k mrmmia}"
LIMIT="${LIMIT:-0}"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"
export PYTHONPATH="src:."
mkdir -p "${ROOT}/configs" "${OUT}" logs/llama31_8b_agentehr/mia

"${PYTHON_BIN}" - "${CONFIG}" "${OUT}" "${ROOT}" "${MODEL}" <<'PY'
import json
import sys
from pathlib import Path

config_path, output_dir, root, model = sys.argv[1:]
config = json.loads(Path("configs/mia.json").read_text(encoding="utf-8"))
config["base_model"] = model
config["output_dir"] = output_dir
config["methods"] = [
    "gradient_ascent_descent", "gradient_ascent_kl", "gradient_ascent",
    "npo_kl", "npo", "random_label", "altpo", "simnpo", "rmu", "pdu", "undial",
]
config["custom_methods"] = {}
config["datasets"] = {"agentehr": config["datasets"]["agentehr"]}
ds = config["datasets"]["agentehr"]
ds["sft_adapter"] = f"{root}/checkpoints/sft/final"
ds["unlearning_root"] = f"{root}/checkpoints/unlearn_methods"
ds["ours_adapters"] = {
    "qa": f"{root}/agent_unlearning/ours_qa/checkpoints/final",
    "original": f"{root}/agent_unlearning/ours_original/checkpoints/final",
}
Path(config_path).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY

"${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" audit
"${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" split --dataset agentehr --seed 42

if [[ "${ATTACKS}" == *"min_k"* ]]; then
  for method in base sft gradient_ascent_descent gradient_ascent_kl gradient_ascent npo_kl npo random_label altpo simnpo rmu pdu undial; do
    "${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" \
      min-k --dataset agentehr --method "${method}" --limit "${LIMIT}" --resume
  done
  for variant in qa original; do
    "${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" \
      min-k --dataset agentehr --method ours --ours-variant "${variant}" --limit "${LIMIT}" --resume
  done
fi

for memory_type in ${MEMORY_TYPES}; do
  for method in ${METHODS}; do
    if [[ "${ATTACKS}" == *"mrmmia"* ]]; then
      "${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" \
        mrmmia --dataset agentehr --memory-type "${memory_type}" \
        --method "${method}" --limit "${LIMIT}" --resume \
        2>&1 | tee -a "logs/llama31_8b_agentehr/mia/${memory_type}_mrmmia.log"
    fi
  done
done

"${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" report
echo "[OK] Llama AgentEHR MIA complete"
