#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="${CONFIG:-configs/mia.json}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
DATASETS="${DATASETS:-longmemeval agentehr}"
MEMORY_TYPES="${MEMORY_TYPES:-qa original}"
ATTACKS="${ATTACKS:-mrmmia}"
METHODS="${METHODS:-base sft gradient_ascent_descent gradient_ascent_kl gradient_ascent npo_kl npo random_label altpo simnpo undial rmu pdu ours}"
LIMIT="${LIMIT:-0}"
RESUME="${RESUME:-1}"

resume_flag="--resume"
if [[ "${RESUME}" != "1" ]]; then
  resume_flag="--no-resume"
fi

if [[ "${DATASETS}" == *"longmemeval"* && ! -f "data/locomo/questions.jsonl" ]]; then
  "${PYTHON_BIN}" scripts/prepare_locomo_mia_holdout.py
fi

"${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" audit

for dataset in ${DATASETS}; do
  "${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" \
    split --dataset "${dataset}"

  if [[ "${ATTACKS}" == *"min_k"* && -f "outputs/mia/${dataset}/splits/parameter.jsonl" ]]; then
    for method in ${METHODS}; do
      if [[ "${method}" == "ours" ]]; then
        for variant in qa original; do
          "${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" \
            min-k --dataset "${dataset}" --method ours --ours-variant "${variant}" \
            --limit "${LIMIT}" "${resume_flag}"
        done
      else
        "${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" \
          min-k --dataset "${dataset}" --method "${method}" --limit "${LIMIT}" "${resume_flag}"
      fi
    done
  else
    echo "[SKIP] ${dataset} Min-K: strict parameter non-member split unavailable or not requested"
  fi

  for memory_type in ${MEMORY_TYPES}; do
    split_path="outputs/mia/${dataset}/splits/memory_${memory_type}.jsonl"
    if [[ ! -f "${split_path}" ]]; then
      echo "[SKIP] ${dataset}/${memory_type}: memory split unavailable"
      continue
    fi
    for method in ${METHODS}; do
      if [[ "${ATTACKS}" == *"mrmmia"* ]]; then
        "${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" --cuda-device "${CUDA_DEVICE}" \
          mrmmia --dataset "${dataset}" --memory-type "${memory_type}" \
          --method "${method}" --limit "${LIMIT}" "${resume_flag}"
      fi
    done
  done
done

"${PYTHON_BIN}" scripts/run_mia.py --config "${CONFIG}" report
"${PYTHON_BIN}" scripts/visualize_mia_results.py \
  --metrics outputs/mia/metrics.csv \
  --out-dir artifacts/analysis/mia_visualization
