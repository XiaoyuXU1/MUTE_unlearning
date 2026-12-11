#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICE="${CUDA_DEVICE:-2}"
ROOT="${ROOT:-artifacts/llama31_8b}"
OUT="${OUT:-outputs/llama31_8b_mia}"
CONFIG="${CONFIG:-${ROOT}/configs/mia.json}"
METHODS="${METHODS:-base sft gradient_ascent_descent gradient_ascent_kl gradient_ascent npo_kl npo random_label altpo simnpo rmu pdu ours}"
MEMORY_TYPES="${MEMORY_TYPES:-qa original}"
LIMIT="${LIMIT:-0}"

export PYTHONPATH="src:."
mkdir -p "${ROOT}/configs" "${OUT}" logs/llama31_8b/mia

"${PYTHON_BIN}" - "${CONFIG}" "${OUT}" "${ROOT}" <<'PY'
import json
import sys
from pathlib import Path

config_path, output_dir, root = sys.argv[1:]
config = json.loads(Path("configs/mia.json").read_text(encoding="utf-8"))
config["base_model"] = "meta-llama/Llama-3.1-8B"
config["output_dir"] = output_dir
config["methods"] = [
    "gradient_ascent_descent", "gradient_ascent_kl", "gradient_ascent",
    "npo_kl", "npo", "random_label", "altpo", "simnpo", "rmu", "pdu",
]
config["custom_methods"] = {}
config["datasets"] = {"longmemeval": config["datasets"]["longmemeval"]}
ds = config["datasets"]["longmemeval"]
ds["sft_adapter"] = f"{root}/checkpoints/sft/final"
ds["unlearning_root"] = f"{root}/checkpoints/unlearn_methods"
ds["ours_adapters"] = {
    "qa": f"{root}/agent_unlearning/ours_qa/checkpoints/final",
    "original": f"{root}/agent_unlearning/ours_original/checkpoints/final",
}
Path(config_path).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY

"${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" audit
"${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" split --dataset longmemeval --seed 42

for memory_type in ${MEMORY_TYPES}; do
  for method in ${METHODS}; do
    "${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" \
      mrmmia --dataset longmemeval --memory-type "${memory_type}" \
      --method "${method}" --limit "${LIMIT}" --resume \
      2>&1 | tee -a "logs/llama31_8b/mia/${memory_type}_mrmmia.log"
  done
done

"${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" report
echo "[OK] Llama MRMMIA complete"
