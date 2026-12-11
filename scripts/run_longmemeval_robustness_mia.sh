#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICE="${CUDA_DEVICE:-4}"
ROOT="${ROOT:-artifacts/robustness/longmemeval_main}"
OUT_ROOT="${OUT_ROOT:-outputs/robustness_mia}"
SEEDS="${SEEDS:-42 123 2026}"
METHODS="${METHODS:-base sft npo rmu simnpo ours}"
MIA_LIMIT="${MIA_LIMIT:-0}"

export PYTHONPATH="src:."
mkdir -p "${ROOT}/configs" "${OUT_ROOT}" logs/robustness

adapter_for() {
  local seed="$1" method="$2"
  if [[ "${seed}" == "42" ]]; then
    case "${method}" in
      sft) echo "artifacts/checkpoints/qwen3_8b_sft_lora/final" ;;
      ours) echo "artifacts/agent_unlearning/ours_qa_v1/checkpoints/final" ;;
      *) echo "artifacts/checkpoints/unlearn_methods_qwen3/${method}/final" ;;
    esac
  else
    case "${method}" in
      sft) echo "${ROOT}/seed_${seed}/checkpoints/sft/final" ;;
      ours) echo "${ROOT}/seed_${seed}/ours_qa/checkpoints/final" ;;
      *) echo "${ROOT}/seed_${seed}/checkpoints/unlearn_methods/${method}/final" ;;
    esac
  fi
}

write_config() {
  local seed="$1" output_dir="$2" config_path="$3" sft="$4" unlearn_root="$5" ours="$6"
  "${PYTHON_BIN}" - "${output_dir}" "${config_path}" "${sft}" "${unlearn_root}" "${ours}" <<'PY'
import json
import sys
from pathlib import Path

output_dir, config_path, sft, unlearn_root, ours = sys.argv[1:]
config = json.loads(Path("configs/mia.json").read_text(encoding="utf-8"))
config["output_dir"] = output_dir
config["methods"] = ["npo", "rmu", "simnpo"]
config["datasets"] = {"longmemeval": config["datasets"]["longmemeval"]}
ds = config["datasets"]["longmemeval"]
ds.update(
    {
        "forget_file": "artifacts/unlearning_run/forget_train.jsonl",
        "retain_file": "artifacts/unlearning_run/retain_train.jsonl",
        "forget_sessions_file": "artifacts/dual_exposure/forget_sessions.jsonl",
        "memory_dbs": {
            "qa": "artifacts/agent_memory/memory_qa.sqlite",
            "original": "artifacts/agent_memory/memory.sqlite",
        },
        "sft_adapter": sft,
        "unlearning_root": unlearn_root,
        "ours_adapters": {"qa": ours, "original": ours},
    }
)
Path(config_path).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
}

run_matrix() {
  local config="$1" tag="$2"
  "${PYTHON_BIN}" scripts/run_mia.py --config "${config}" --cuda-device "${CUDA_DEVICE}" \
    split --dataset longmemeval --seed 42
  for method in ${METHODS}; do
    "${PYTHON_BIN}" scripts/run_mia.py --config "${config}" --cuda-device "${CUDA_DEVICE}" \
      mrmmia --dataset longmemeval --memory-type qa --method "${method}" --limit "${MIA_LIMIT}"
  done
  "${PYTHON_BIN}" scripts/run_mia.py --config "${config}" report
}

for seed in ${SEEDS}; do
  sft="$(adapter_for "${seed}" sft)"
  ours="$(adapter_for "${seed}" ours)"
  if [[ "${seed}" == "42" ]]; then
    unlearn_root="artifacts/checkpoints/unlearn_methods_qwen3"
  else
    unlearn_root="${ROOT}/seed_${seed}/checkpoints/unlearn_methods"
  fi
  if [[ ! -f "${sft}/adapter_model.safetensors" || ! -f "${ours}/adapter_model.safetensors" ]]; then
    echo "[WAIT] seed=${seed} checkpoints incomplete"
    continue
  fi
  config="${ROOT}/configs/mia_seed_${seed}.json"
  write_config "${seed}" "${OUT_ROOT}/seed_${seed}" "${config}" "${sft}" "${unlearn_root}" "${ours}"
  run_matrix "${config}" "seed_${seed}"
done

echo "[OK] robustness MRMMIA evaluation complete"
