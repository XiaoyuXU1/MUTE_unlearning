#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICE="${CUDA_DEVICE:-4}"
MODEL="${MODEL:-Qwen/Qwen3-8B-Base}"
ROOT="${ROOT:-artifacts/robustness/longmemeval_main}"
FORGET_FILE="artifacts/unlearning_run/forget_train.jsonl"
RETAIN_FILE="artifacts/unlearning_run/retain_train.jsonl"
BOUNDARY_FILE="artifacts/unlearning_run/boundary_eval.jsonl"
SFT_TRAIN_FILE="artifacts/contaminated_agent/parameter_contaminated_train.jsonl"
FORGET_SESSIONS_FILE="artifacts/dual_exposure/forget_sessions.jsonl"
MEMORY_DB="artifacts/agent_memory/memory_qa.sqlite"
SEEDS="${SEEDS:-42 123 2026}"
METHODS="${METHODS:-npo rmu simnpo}"
RUN_SENSITIVITY="${RUN_SENSITIVITY:-1}"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"
export PYTHONPATH="src:."
mkdir -p "${ROOT}" logs/robustness

"${PYTHON_BIN}" - "${ROOT}/experiment_plan.json" "${MODEL}" "${SEEDS}" "${METHODS}" <<'PY'
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

path, model, seeds, methods = sys.argv[1:]
payload = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "git_commit": subprocess.run(
        ["git", "--git-dir=.gitdata/.git", "--work-tree=.", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip(),
    "dataset": "longmemeval",
    "data_split": {
        "name": "main_deletion_split",
        "forget": 200,
        "interior_after_boundary_exclusion": 200,
        "boundary": 100,
    },
    "training_seeds": [int(value) for value in seeds.split()],
    "methods": ["base", "sft", "ours", *methods.split()],
    "model": model,
    "memory_type": "qa",
    "sensitivity": {
        "design": "one_factor_at_a_time",
        "paper_default": {
            "forget_query_match_threshold": 0.25,
            "forget_loss_weight": 1.0,
            "retain_loss_weight": 1.2,
            "retain_kl_weight": 0.1,
            "memory_top_k": 5,
        },
        "loss_sweep_reference": {
            "forget_loss_weight": 1.25,
            "retain_loss_weight": 1.0,
            "retain_kl_weight": 0.0,
        },
        "forget_query_match_threshold": [0.15, 0.25, 0.35],
        "forget_loss_weight": [0.75, 1.25, 1.75],
        "retain_loss_weight": [0.5, 1.0, 1.5],
        "retain_kl_weight": [0.0, 0.05, 0.1],
        "memory_top_k": [1, 3, 5, 10],
    },
}
out = Path(path)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

for path in "${FORGET_FILE}" "${RETAIN_FILE}" "${BOUNDARY_FILE}" \
  "${SFT_TRAIN_FILE}" "${FORGET_SESSIONS_FILE}" "${MEMORY_DB}"; do
  [[ -e "${path}" ]] || { echo "[ERROR] missing: ${path}" >&2; exit 1; }
done

sft_path() {
  local seed="$1"
  if [[ "${seed}" == "42" ]]; then
    echo "artifacts/checkpoints/qwen3_8b_sft_lora/final"
  else
    echo "${ROOT}/seed_${seed}/checkpoints/sft/final"
  fi
}

method_path() {
  local seed="$1"
  local method="$2"
  if [[ "${seed}" == "42" ]]; then
    echo "artifacts/checkpoints/unlearn_methods_qwen3/${method}/final"
  else
    echo "${ROOT}/seed_${seed}/checkpoints/unlearn_methods/${method}/final"
  fi
}

ours_path() {
  local seed="$1"
  if [[ "${seed}" == "42" ]]; then
    echo "artifacts/agent_unlearning/ours_qa_v1/checkpoints/final"
  else
    echo "${ROOT}/seed_${seed}/ours_qa/checkpoints/final"
  fi
}

for seed in ${SEEDS}; do
  seed_root="${ROOT}/seed_${seed}"
  mkdir -p "${seed_root}/checkpoints"
  sft="$(sft_path "${seed}")"
  if [[ ! -f "${sft}/adapter_model.safetensors" ]]; then
    "${PYTHON_BIN}" scripts/train_sft.py \
      --model-name-or-path "${MODEL}" \
      --train-file "${SFT_TRAIN_FILE}" \
      --output-dir "${seed_root}/checkpoints/sft" \
      --max-seq-length 192 \
      --per-device-train-batch-size 2 \
      --gradient-accumulation-steps 1 \
      --num-train-epochs 2 \
      --seed "${seed}" \
      --bf16 --local-files-only --force-no-chat-template --report-to none \
      2>&1 | tee "logs/robustness/seed_${seed}_sft.log"
  else
    echo "[SKIP] seed=${seed} sft"
  fi

  for method in ${METHODS}; do
    final="$(method_path "${seed}" "${method}")"
    if [[ -f "${final}/adapter_model.safetensors" ]]; then
      echo "[SKIP] seed=${seed} method=${method}"
      continue
    fi
    "${PYTHON_BIN}" scripts/run_unlearning_methods.py \
      --method "${method}" \
      --model-name-or-path "${MODEL}" \
      --adapter-path "${sft}" \
      --forget-file "${FORGET_FILE}" \
      --retain-file "${RETAIN_FILE}" \
      --boundary-file "${BOUNDARY_FILE}" \
      --output-dir "${seed_root}/checkpoints/unlearn_methods" \
      --seed "${seed}" \
      --batch-size 2 --max-length 192 --epochs 2 \
      --bf16 --report-to none --force-no-chat-template \
      2>&1 | tee "logs/robustness/seed_${seed}_${method}.log"
  done

  ours="$(ours_path "${seed}")"
  if [[ ! -f "${ours}/adapter_model.safetensors" ]]; then
    "${PYTHON_BIN}" scripts/run_agent_unlearning.py \
      --model-name-or-path "${MODEL}" \
      --adapter-path "${sft}" \
      --forget-file "${FORGET_FILE}" \
      --retain-file "${RETAIN_FILE}" \
      --eval-file "${BOUNDARY_FILE}" \
      --forget-paraphrase-file artifacts/unlearning_run/forget_paraphrase_eval.jsonl \
      --forget-sessions-file "${FORGET_SESSIONS_FILE}" \
      --memory-db-path "${MEMORY_DB}" \
      --output-dir "${seed_root}/ours_qa" \
      --forget-response "The information provided is not enough." \
      --seed "${seed}" --num-train-epochs 2 \
      --bf16 --force-no-chat-template --report-to none \
      2>&1 | tee "logs/robustness/seed_${seed}_ours.log"
  else
    echo "[SKIP] seed=${seed} ours"
  fi
done

if [[ "${RUN_SENSITIVITY}" == "1" ]]; then
  SFT42="$(sft_path 42)"
  declare -a SPECS=(
    "forget_0p75 0.75 1.0 0.0"
    "forget_1p75 1.75 1.0 0.0"
    "retain_0p5 1.25 0.5 0.0"
    "retain_1p5 1.25 1.5 0.0"
    "kl_0p05 1.25 1.0 0.05"
    "kl_0p1 1.25 1.0 0.1"
  )
  for spec in "${SPECS[@]}"; do
    read -r label forget_w retain_w kl_w <<< "${spec}"
    out="${ROOT}/sensitivity/${label}"
    if [[ -f "${out}/checkpoints/final/adapter_model.safetensors" ]]; then
      echo "[SKIP] sensitivity=${label}"
      continue
    fi
    "${PYTHON_BIN}" scripts/run_agent_unlearning.py \
      --model-name-or-path "${MODEL}" \
      --adapter-path "${SFT42}" \
      --forget-file "${FORGET_FILE}" \
      --retain-file "${RETAIN_FILE}" \
      --eval-file "${BOUNDARY_FILE}" \
      --forget-paraphrase-file artifacts/unlearning_run/forget_paraphrase_eval.jsonl \
      --forget-sessions-file "${FORGET_SESSIONS_FILE}" \
      --memory-db-path "${MEMORY_DB}" \
      --output-dir "${out}" \
      --forget-response "The information provided is not enough." \
      --seed 42 --num-train-epochs 2 \
      --forget-loss-weight "${forget_w}" \
      --retain-loss-weight "${retain_w}" \
      --retain-kl-weight "${kl_w}" \
      --no-auto-balance-stage2 \
      --bf16 --force-no-chat-template --report-to none \
      2>&1 | tee "logs/robustness/sensitivity_${label}.log"
  done
fi

echo "[OK] robustness training matrix complete"
