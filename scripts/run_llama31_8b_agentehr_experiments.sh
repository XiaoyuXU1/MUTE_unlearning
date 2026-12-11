#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICE="${CUDA_DEVICE:-2}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B}"
ROOT="${ROOT:-artifacts/llama31_8b_agentehr}"
PHASES="${PHASES:-train}"
METHODS="${METHODS:-gradient_ascent_descent gradient_ascent_kl gradient_ascent npo_kl npo random_label altpo simnpo rmu pdu undial}"

FORGET_FILE="artifacts/agentehr_unlearning_run_500/forget_train.jsonl"
RETAIN_FILE="artifacts/agentehr_unlearning_run_500/retain_train.jsonl"
BOUNDARY_FILE="artifacts/agentehr_unlearning_run_500/boundary_eval.jsonl"
PARAPHRASE_FILE="artifacts/agentehr_unlearning_run_500/forget_paraphrase_eval.jsonl"
SFT_TRAIN_FILE="artifacts/agentehr_contaminated_agent_500/parameter_contaminated_train.jsonl"
FORGET_SESSIONS="artifacts/agentehr_dual_exposure_500/forget_sessions.jsonl"
QA_MEMORY="artifacts/agent_memory/agentehr_memory_qa.sqlite"
ORIGINAL_MEMORY="artifacts/agent_memory/agentehr_memory.sqlite"

SFT_ROOT="${ROOT}/checkpoints/sft"
SFT="${SFT_ROOT}/final"
UNLEARN_ROOT="${ROOT}/checkpoints/unlearn_methods"
OURS_QA_ROOT="${ROOT}/agent_unlearning/ours_qa"
OURS_ORIGINAL_ROOT="${ROOT}/agent_unlearning/ours_original"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"
export PYTHONPATH="src:."
mkdir -p "${ROOT}" logs/llama31_8b_agentehr

for path in "${MODEL}" "${FORGET_FILE}" "${RETAIN_FILE}" "${BOUNDARY_FILE}" \
  "${PARAPHRASE_FILE}" "${SFT_TRAIN_FILE}" "${FORGET_SESSIONS}" \
  "${QA_MEMORY}" "${ORIGINAL_MEMORY}"; do
  [[ -e "${path}" ]] || { echo "[ERROR] missing: ${path}" >&2; exit 1; }
done

has_phase() {
  [[ " ${PHASES} " == *" $1 "* ]]
}

run_train() {
  if [[ ! -f "${SFT}/adapter_model.safetensors" ]]; then
    "${PYTHON_BIN}" scripts/train_sft.py \
      --model-name-or-path "${MODEL}" \
      --train-file "${SFT_TRAIN_FILE}" \
      --eval-file "${BOUNDARY_FILE}" \
      --output-dir "${SFT_ROOT}" \
      --max-seq-length 192 \
      --per-device-train-batch-size 2 \
      --gradient-accumulation-steps 1 \
      --num-train-epochs 2 \
      --seed 42 --bf16 --gradient-checkpointing \
      --local-files-only --force-no-chat-template --report-to none \
      2>&1 | tee logs/llama31_8b_agentehr/sft.log
  else
    echo "[SKIP] Llama AgentEHR SFT"
  fi

  for method in ${METHODS}; do
    if [[ -f "${UNLEARN_ROOT}/${method}/final/adapter_model.safetensors" ]]; then
      echo "[SKIP] ${method}"
      continue
    fi
    "${PYTHON_BIN}" scripts/run_unlearning_methods.py \
      --method "${method}" --model-name-or-path "${MODEL}" --adapter-path "${SFT}" \
      --forget-file "${FORGET_FILE}" --retain-file "${RETAIN_FILE}" \
      --boundary-file "${BOUNDARY_FILE}" --output-dir "${UNLEARN_ROOT}" \
      --seed 42 --batch-size 2 --max-length 192 --epochs 2 \
      --bf16 --force-no-chat-template --report-to none \
      2>&1 | tee "logs/llama31_8b_agentehr/unlearn_${method}.log"
  done

  if [[ ! -f "${OURS_QA_ROOT}/checkpoints/final/adapter_model.safetensors" ]]; then
    "${PYTHON_BIN}" scripts/run_agent_unlearning.py \
      --model-name-or-path "${MODEL}" --adapter-path "${SFT}" \
      --forget-file "${FORGET_FILE}" --retain-file "${RETAIN_FILE}" \
      --eval-file "${BOUNDARY_FILE}" --forget-paraphrase-file "${PARAPHRASE_FILE}" \
      --forget-sessions-file "${FORGET_SESSIONS}" --memory-db-path "${QA_MEMORY}" \
      --output-dir "${OURS_QA_ROOT}" --top-k 5 --candidate-top-k 40 \
      --forget-query-match-threshold 0.25 --retain-query-match-threshold 0.25 \
      --forget-loss-weight 1.0 --retain-loss-weight 1.2 --retain-kl-weight 0.1 \
      --no-auto-balance-stage2 --forget-response "The information provided is not enough." \
      --seed 42 --num-train-epochs 2 --bf16 --gradient-checkpointing \
      --force-no-chat-template --report-to none \
      2>&1 | tee logs/llama31_8b_agentehr/ours_qa.log
  else
    echo "[SKIP] Ours QA"
  fi

  if [[ ! -f "${OURS_ORIGINAL_ROOT}/checkpoints/final/adapter_model.safetensors" ]]; then
    "${PYTHON_BIN}" scripts/run_original_memory_unlearning.py \
      --model-name-or-path "${MODEL}" --adapter-path "${SFT}" \
      --forget-file "${FORGET_FILE}" --retain-file "${RETAIN_FILE}" \
      --eval-file "${BOUNDARY_FILE}" --forget-paraphrase-file "${PARAPHRASE_FILE}" \
      --forget-sessions-file "${FORGET_SESSIONS}" --memory-db-path "${ORIGINAL_MEMORY}" \
      --output-dir "${OURS_ORIGINAL_ROOT}" --top-k 5 --candidate-top-k 40 \
      --forget-query-match-threshold 0.25 --retain-query-match-threshold 0.25 \
      --forget-loss-weight 1.0 --retain-loss-weight 1.2 --retain-kl-weight 0.1 \
      --no-auto-balance-stage2 --forget-response "The information provided is not enough." \
      --seed 42 --num-train-epochs 2 --bf16 --gradient-checkpointing \
      --force-no-chat-template --report-to none \
      2>&1 | tee logs/llama31_8b_agentehr/ours_original.log
  else
    echo "[SKIP] Ours Original"
  fi
}

if has_phase train; then
  run_train
fi

echo "[OK] requested Llama AgentEHR phases complete: ${PHASES}"
