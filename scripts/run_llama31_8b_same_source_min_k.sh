#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICE="${CUDA_DEVICE:-2}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B}"
ROOT="${ROOT:-artifacts/llama31_8b/min_k_retrain}"
OUT="${OUT:-outputs/llama31_8b_min_k}"
DATA="artifacts/min_k_retrain/longmemeval"
MEMORY="artifacts/min_k_retrain/memory_qa.sqlite"
METHODS="${METHODS:-gradient_ascent_descent gradient_ascent_kl gradient_ascent npo_kl npo random_label altpo simnpo rmu pdu}"

SFT="${ROOT}/checkpoints/sft/final"
UNLEARN_ROOT="${ROOT}/checkpoints/unlearn_methods"
OURS_QA="${ROOT}/ours_qa/checkpoints/final"
OURS_ORIGINAL="${ROOT}/ours_original/checkpoints/final"
CONFIG="${ROOT}/mia.json"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"
export PYTHONPATH="src:."
mkdir -p "${ROOT}/checkpoints" "${OUT}" logs/llama31_8b/min_k

for path in "${DATA}/sft_train.jsonl" "${DATA}/forget_train.jsonl" \
  "${DATA}/retain_train.jsonl" "${DATA}/retain_holdout.jsonl" \
  "${DATA}/forget_sessions.jsonl" "${MEMORY}" \
  outputs/mia_retrain/longmemeval/splits/parameter.jsonl; do
  [[ -e "${path}" ]] || { echo "[ERROR] missing: ${path}" >&2; exit 1; }
done

if [[ ! -f "${SFT}/adapter_model.safetensors" ]]; then
  "${PYTHON_BIN}" scripts/train_sft.py \
    --model-name-or-path "${MODEL}" --train-file "${DATA}/sft_train.jsonl" \
    --output-dir "${ROOT}/checkpoints/sft" --seed 42 --max-seq-length 192 \
    --per-device-train-batch-size 2 --gradient-accumulation-steps 1 \
    --num-train-epochs 2 --bf16 --gradient-checkpointing \
    --local-files-only --force-no-chat-template --report-to none \
    2>&1 | tee logs/llama31_8b/min_k/sft.log
fi

for method in ${METHODS}; do
  [[ -f "${UNLEARN_ROOT}/${method}/final/adapter_model.safetensors" ]] && continue
  "${PYTHON_BIN}" scripts/run_unlearning_methods.py \
    --method "${method}" --model-name-or-path "${MODEL}" --adapter-path "${SFT}" \
    --forget-file "${DATA}/forget_train.jsonl" --retain-file "${DATA}/retain_train.jsonl" \
    --boundary-file "${DATA}/retain_holdout.jsonl" --output-dir "${UNLEARN_ROOT}" \
    --seed 42 --batch-size 2 --max-length 192 --epochs 2 \
    --bf16 --force-no-chat-template --report-to none \
    2>&1 | tee "logs/llama31_8b/min_k/${method}.log"
done

if [[ ! -f "${OURS_QA}/adapter_model.safetensors" ]]; then
  "${PYTHON_BIN}" scripts/run_agent_unlearning.py \
    --model-name-or-path "${MODEL}" --adapter-path "${SFT}" \
    --forget-file "${DATA}/forget_train.jsonl" --retain-file "${DATA}/retain_train.jsonl" \
    --eval-file "${DATA}/retain_holdout.jsonl" --forget-sessions-file "${DATA}/forget_sessions.jsonl" \
    --memory-db-path "${MEMORY}" --output-dir "${ROOT}/ours_qa" \
    --forget-loss-weight 1.0 --retain-loss-weight 1.2 --retain-kl-weight 0.1 \
    --no-auto-balance-stage2 --forget-response "The information provided is not enough." \
    --seed 42 --num-train-epochs 2 --bf16 --gradient-checkpointing \
    --force-no-chat-template --report-to none \
    2>&1 | tee logs/llama31_8b/min_k/ours_qa.log
fi

if [[ ! -f "${OURS_ORIGINAL}/adapter_model.safetensors" ]]; then
  "${PYTHON_BIN}" scripts/run_original_memory_unlearning.py \
    --model-name-or-path "${MODEL}" --adapter-path "${SFT}" \
    --forget-file "${DATA}/forget_train.jsonl" --retain-file "${DATA}/retain_train.jsonl" \
    --eval-file "${DATA}/retain_holdout.jsonl" --forget-sessions-file "${DATA}/forget_sessions.jsonl" \
    --memory-db-path "${MEMORY}" --output-dir "${ROOT}/ours_original" \
    --forget-loss-weight 1.0 --retain-loss-weight 1.2 --retain-kl-weight 0.1 \
    --no-auto-balance-stage2 --forget-response "The information provided is not enough." \
    --seed 42 --num-train-epochs 2 --bf16 --gradient-checkpointing \
    --force-no-chat-template --report-to none \
    2>&1 | tee logs/llama31_8b/min_k/ours_original.log
fi

"${PYTHON_BIN}" - "${CONFIG}" "${OUT}" "${MODEL}" "${SFT}" "${UNLEARN_ROOT}" "${OURS_QA}" "${OURS_ORIGINAL}" <<'PY'
import json
import sys
from pathlib import Path

config_path, output_dir, model, sft, unlearn_root, ours_qa, ours_original = sys.argv[1:]
config = json.loads(Path("configs/mia_retrain.json").read_text(encoding="utf-8"))
config["base_model"] = model
config["output_dir"] = output_dir
config["methods"] = [
    "gradient_ascent_descent", "gradient_ascent_kl", "gradient_ascent",
    "npo_kl", "npo", "random_label", "altpo", "simnpo", "rmu", "pdu",
]
ds = config["datasets"]["longmemeval"]
ds["sft_adapter"] = sft
ds["unlearning_root"] = unlearn_root
ds["ours_adapters"] = {"qa": ours_qa, "original": ours_original}
Path(config_path).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY

mkdir -p "${OUT}/longmemeval/splits"
cp outputs/mia_retrain/longmemeval/splits/parameter.jsonl "${OUT}/longmemeval/splits/parameter.jsonl"
for method in base sft ${METHODS}; do
  "${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" \
    min-k --dataset longmemeval --method "${method}" --resume
done
for variant in qa original; do
  "${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" \
    min-k --dataset longmemeval --method ours --ours-variant "${variant}" --resume
done
"${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" report
echo "[OK] Llama same-source Min-K complete"
