#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICE="${CUDA_DEVICE:-4}"
MODEL="${MODEL:-Qwen/Qwen3-8B-Base}"
ROOT="${ROOT:-artifacts/robustness/longmemeval_same_source_min_k}"
OUT_ROOT="${OUT_ROOT:-outputs/robustness_min_k}"
DATA="artifacts/min_k_retrain/longmemeval"
MEMORY_DB="artifacts/min_k_retrain/memory_qa.sqlite"
SEEDS="${SEEDS:-42 123 2026}"
METHODS="${METHODS:-npo rmu simnpo}"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"
export PYTHONPATH="src:."
mkdir -p "${ROOT}" "${OUT_ROOT}" logs/robustness_min_k

for path in "${DATA}/forget_train.jsonl" "${DATA}/retain_train.jsonl" \
  "${DATA}/sft_train.jsonl" "${DATA}/retain_holdout.jsonl" \
  "${DATA}/forget_sessions.jsonl" "${MEMORY_DB}" \
  outputs/mia_retrain/longmemeval/splits/parameter.jsonl; do
  [[ -e "${path}" ]] || { echo "[ERROR] missing: ${path}" >&2; exit 1; }
done

for seed in ${SEEDS}; do
  if [[ "${seed}" == "42" ]]; then
    sft="artifacts/min_k_retrain/checkpoints/sft/final"
    unlearn_root="artifacts/min_k_retrain/checkpoints/unlearn_methods"
    ours="artifacts/min_k_retrain/ours_qa/checkpoints/final"
  else
    seed_root="${ROOT}/seed_${seed}"
    sft="${seed_root}/checkpoints/sft/final"
    unlearn_root="${seed_root}/checkpoints/unlearn_methods"
    ours="${seed_root}/ours_qa/checkpoints/final"
    mkdir -p "${seed_root}/checkpoints"
    if [[ ! -f "${sft}/adapter_model.safetensors" ]]; then
      "${PYTHON_BIN}" scripts/train_sft.py \
        --model-name-or-path "${MODEL}" --train-file "${DATA}/sft_train.jsonl" \
        --output-dir "${seed_root}/checkpoints/sft" --seed "${seed}" \
        --max-seq-length 192 --per-device-train-batch-size 2 \
        --gradient-accumulation-steps 1 --num-train-epochs 2 \
        --bf16 --local-files-only --force-no-chat-template --report-to none \
        2>&1 | tee "logs/robustness_min_k/seed_${seed}_sft.log"
    fi
    for method in ${METHODS}; do
      if [[ ! -f "${unlearn_root}/${method}/final/adapter_model.safetensors" ]]; then
        "${PYTHON_BIN}" scripts/run_unlearning_methods.py \
          --method "${method}" --model-name-or-path "${MODEL}" --adapter-path "${sft}" \
          --forget-file "${DATA}/forget_train.jsonl" --retain-file "${DATA}/retain_train.jsonl" \
          --boundary-file "${DATA}/retain_holdout.jsonl" --output-dir "${unlearn_root}" \
          --seed "${seed}" --batch-size 2 --max-length 192 --epochs 2 \
          --bf16 --report-to none --force-no-chat-template \
          2>&1 | tee "logs/robustness_min_k/seed_${seed}_${method}.log"
      fi
    done
    if [[ ! -f "${ours}/adapter_model.safetensors" ]]; then
      "${PYTHON_BIN}" scripts/run_agent_unlearning.py \
        --model-name-or-path "${MODEL}" --adapter-path "${sft}" \
        --forget-file "${DATA}/forget_train.jsonl" --retain-file "${DATA}/retain_train.jsonl" \
        --eval-file "${DATA}/retain_holdout.jsonl" --forget-sessions-file "${DATA}/forget_sessions.jsonl" \
        --memory-db-path "${MEMORY_DB}" --output-dir "${seed_root}/ours_qa" \
        --forget-response "The information provided is not enough." \
        --seed "${seed}" --num-train-epochs 2 \
        --bf16 --force-no-chat-template --report-to none \
        2>&1 | tee "logs/robustness_min_k/seed_${seed}_ours.log"
    fi
  fi

  config="${ROOT}/mia_seed_${seed}.json"
  "${PYTHON_BIN}" - "${config}" "${OUT_ROOT}/seed_${seed}" "${sft}" "${unlearn_root}" "${ours}" <<'PY'
import json
import sys
from pathlib import Path

config_path, output_dir, sft, unlearn_root, ours = sys.argv[1:]
config = json.loads(Path("configs/mia_retrain.json").read_text(encoding="utf-8"))
config["output_dir"] = output_dir
config["methods"] = ["npo", "rmu", "simnpo"]
ds = config["datasets"]["longmemeval"]
ds["sft_adapter"] = sft
ds["unlearning_root"] = unlearn_root
ds["ours_adapters"] = {"qa": ours, "original": ours}
Path(config_path).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
  mkdir -p "${OUT_ROOT}/seed_${seed}/longmemeval/splits"
  cp outputs/mia_retrain/longmemeval/splits/parameter.jsonl \
    "${OUT_ROOT}/seed_${seed}/longmemeval/splits/parameter.jsonl"
  for method in base sft ${METHODS}; do
    "${PYTHON_BIN}" scripts/run_mia.py --config "${config}" --cuda-device "${CUDA_DEVICE}" \
      min-k --dataset longmemeval --method "${method}"
  done
  "${PYTHON_BIN}" scripts/run_mia.py --config "${config}" --cuda-device "${CUDA_DEVICE}" \
    min-k --dataset longmemeval --method ours --ours-variant qa
  "${PYTHON_BIN}" scripts/run_mia.py --config "${config}" report
done

echo "[OK] same-source Min-K robustness complete"
