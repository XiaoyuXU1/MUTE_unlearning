#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICE="${CUDA_DEVICE:-4}"
MODEL="Qwen/Qwen3-8B-Base"
ROOT="artifacts/min_k_retrain"
DATA="${ROOT}/longmemeval"
SFT="${ROOT}/checkpoints/sft/final"
METHODS="${METHODS:-gradient_ascent_descent gradient_ascent_kl gradient_ascent npo_kl npo random_label altpo simnpo undial rmu pdu}"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"
export PYTHONPATH="src:."
mkdir -p logs/min_k_retrain "${ROOT}/checkpoints"

"${PYTHON_BIN}" scripts/prepare_min_k_retrain_data.py
"${PYTHON_BIN}" scripts/build_qa_memory_store.py \
  --qa-file "${DATA}/sft_train.jsonl" \
  --db-path "${ROOT}/memory_qa.sqlite" \
  --tmp-sessions-file "${ROOT}/qa_sessions.jsonl" \
  --reset

"${PYTHON_BIN}" scripts/train_sft.py \
  --model-name-or-path "${MODEL}" \
  --train-file "${DATA}/sft_train.jsonl" \
  --output-dir "${ROOT}/checkpoints/sft" \
  --max-seq-length 192 \
  --per-device-train-batch-size 2 \
  --gradient-accumulation-steps 1 \
  --num-train-epochs 2 \
  --bf16 --local-files-only --force-no-chat-template --report-to none \
  2>&1 | tee logs/min_k_retrain/sft.log

for method in ${METHODS}; do
  "${PYTHON_BIN}" scripts/run_unlearning_methods.py \
    --method "${method}" \
    --model-name-or-path "${MODEL}" \
    --adapter-path "${SFT}" \
    --forget-file "${DATA}/forget_train.jsonl" \
    --retain-file "${DATA}/retain_train.jsonl" \
    --boundary-file "${DATA}/retain_holdout.jsonl" \
    --output-dir "${ROOT}/checkpoints/unlearn_methods" \
    --batch-size 2 --max-length 192 --epochs 2 \
    --bf16 --report-to none --force-no-chat-template \
    2>&1 | tee "logs/min_k_retrain/${method}.log"
done

"${PYTHON_BIN}" scripts/run_agent_unlearning.py \
  --model-name-or-path "${MODEL}" \
  --adapter-path "${SFT}" \
  --forget-file "${DATA}/forget_train.jsonl" \
  --retain-file "${DATA}/retain_train.jsonl" \
  --eval-file "${DATA}/retain_holdout.jsonl" \
  --forget-sessions-file "${DATA}/forget_sessions.jsonl" \
  --memory-db-path "${ROOT}/memory_qa.sqlite" \
  --output-dir "${ROOT}/ours_qa" \
  --forget-response "The information provided is not enough." \
  --num-train-epochs 2 \
  --bf16 --force-no-chat-template --report-to none \
  2>&1 | tee logs/min_k_retrain/ours.log

for method in base sft ${METHODS}; do
  "${PYTHON_BIN}" scripts/run_mia.py \
    --config configs/mia_retrain.json \
    --cuda-device "${CUDA_DEVICE}" \
    min-k --dataset longmemeval --method "${method}" --no-resume
done
"${PYTHON_BIN}" scripts/run_mia.py \
  --config configs/mia_retrain.json \
  --cuda-device "${CUDA_DEVICE}" \
  min-k --dataset longmemeval --method ours --ours-variant qa --no-resume
"${PYTHON_BIN}" scripts/run_mia.py --config configs/mia_retrain.json report
