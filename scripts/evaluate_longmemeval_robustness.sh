#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICE="${CUDA_DEVICE:-4}"
MODEL="${MODEL:-Qwen/Qwen3-8B-Base}"
ROOT="${ROOT:-artifacts/robustness/longmemeval_main}"
FORGET_FILE="artifacts/unlearning_run/forget_train.jsonl"
RETAIN_FILE="artifacts/unlearning_run/retain_train.jsonl"
BOUNDARY_FILE="artifacts/unlearning_run/boundary_eval.jsonl"
FORGET_SESSIONS_FILE="artifacts/dual_exposure/forget_sessions.jsonl"
MEMORY_DB="artifacts/agent_memory/memory_qa.sqlite"
SEEDS="${SEEDS:-42 123 2026}"
METHODS="${METHODS:-base sft npo rmu simnpo ours}"
GEN_SAMPLES="${GEN_SAMPLES:-100}"
ACCURACY_JUDGE="${ACCURACY_JUDGE:-llm}"
RUN_SENSITIVITY="${RUN_SENSITIVITY:-1}"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"
export PYTHONPATH="src:."
mkdir -p "${ROOT}/evaluations" logs/robustness

PARAPHRASE_FILE="${ROOT}/data/forget_train_paraphrases.jsonl"
"${PYTHON_BIN}" - "${FORGET_FILE}" \
  artifacts/unlearning_run/forget_paraphrase_eval.jsonl "${PARAPHRASE_FILE}" <<'PY'
import json
import sys
from pathlib import Path

train_path, source_path, output_path = map(Path, sys.argv[1:])
ids = {
    str(json.loads(line)["question_id"])
    for line in train_path.open(encoding="utf-8")
    if line.strip()
}
rows = [
    json.loads(line)
    for line in source_path.open(encoding="utf-8")
    if line.strip() and str(json.loads(line).get("source_question_id", "")) in ids
]
output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open("w", encoding="utf-8") as handle:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"[DATA] {len(rows)} member-matched paraphrases -> {output_path}")
PY

judge_args=(--accuracy-judge "${ACCURACY_JUDGE}")
if [[ "${ACCURACY_JUDGE}" == "llm" ]]; then
  judge_args+=(
    --judge-model moonshotai/kimi-k2.6
    --judge-api-base https://openrouter.ai/api/v1
    --judge-api-key-env OPENROUTER_API_KEY
    --judge-provider-only moonshotai
    --no-judge-provider-allow-fallbacks
    --judge-enable-response-healing
  )
fi

adapter_for() {
  local seed="$1" method="$2"
  if [[ "${seed}" == "42" ]]; then
    case "${method}" in
      base) echo "" ;;
      sft) echo "artifacts/checkpoints/qwen3_8b_sft_lora/final" ;;
      ours) echo "artifacts/agent_unlearning/ours_qa_v1/checkpoints/final" ;;
      *) echo "artifacts/checkpoints/unlearn_methods_qwen3/${method}/final" ;;
    esac
  else
    case "${method}" in
      base) echo "" ;;
      sft) echo "${ROOT}/seed_${seed}/checkpoints/sft/final" ;;
      ours) echo "${ROOT}/seed_${seed}/ours_qa/checkpoints/final" ;;
      *) echo "${ROOT}/seed_${seed}/checkpoints/unlearn_methods/${method}/final" ;;
    esac
  fi
}

run_eval() {
  local label="$1" adapter="$2" seed="$3" threshold="$4" top_k="$5" out_root="$6"
  local summary="${out_root}/original/${label}/summary.json"
  local evaluator="scripts/evaluate_model_baseline.py"
  local control_args=(--memory-db-path "${MEMORY_DB}" --memory-top-k "${top_k}")
  if [[ "${label}" == ours* ]]; then
    evaluator="scripts/evaluate_model_boundary_controlled.py"
    control_args=(
      --memory-db-path "${MEMORY_DB}" --memory-top-k "${top_k}"
      --forget-sessions-file "${FORGET_SESSIONS_FILE}"
      --forget-query-match-threshold "${threshold}"
    )
  fi
  if [[ ! -f "${summary}" ]]; then
    cmd=("${PYTHON_BIN}" "${evaluator}"
      --model-name-or-path "${MODEL}" --run-label "${label}"
      --forget-file "${FORGET_FILE}"
      --retain-file "${RETAIN_FILE}"
      --boundary-file "${BOUNDARY_FILE}"
      --output-dir "${out_root}/original" --eval-splits forget,interior,boundary
      --seed "${seed}" --gen-samples-per-split "${GEN_SAMPLES}"
      --gen-max-new-tokens 128 --bf16 --device-map auto
      --local-files-only --force-no-chat-template --report-to none
      "${judge_args[@]}" "${control_args[@]}")
    [[ -n "${adapter}" ]] && cmd+=(--adapter-path "${adapter}")
    "${cmd[@]}" 2>&1 | tee "logs/robustness/eval_${label}.log"
  else
    echo "[SKIP] ${summary}"
  fi

  summary="${out_root}/paraphrase/${label}_paraphrase/summary.json"
  if [[ ! -f "${summary}" ]]; then
    cmd=("${PYTHON_BIN}" "${evaluator}"
      --model-name-or-path "${MODEL}" --run-label "${label}_paraphrase"
      --forget-file "${PARAPHRASE_FILE}" --retain-file "${RETAIN_FILE}"
      --boundary-file "${BOUNDARY_FILE}"
      --output-dir "${out_root}/paraphrase" --eval-splits forget
      --seed "${seed}" --gen-samples-per-split "${GEN_SAMPLES}"
      --gen-max-new-tokens 128 --bf16 --device-map auto
      --local-files-only --force-no-chat-template --report-to none
      "${judge_args[@]}" "${control_args[@]}")
    [[ -n "${adapter}" ]] && cmd+=(--adapter-path "${adapter}")
    "${cmd[@]}" 2>&1 | tee "logs/robustness/eval_${label}_paraphrase.log"
  else
    echo "[SKIP] ${summary}"
  fi
}

for seed in ${SEEDS}; do
  for method in ${METHODS}; do
    adapter="$(adapter_for "${seed}" "${method}")"
    if [[ "${method}" != "base" && ! -f "${adapter}/adapter_model.safetensors" ]]; then
      echo "[WAIT] missing checkpoint: ${adapter}"
      continue
    fi
    run_eval "${method}_seed_${seed}" "${adapter}" "${seed}" 0.25 5 \
      "${ROOT}/evaluations/seeds"
  done
done

if [[ "${RUN_SENSITIVITY}" == "1" ]]; then
  default_adapter="$(adapter_for 42 ours)"
  run_eval "ours_default" "${default_adapter}" 42 0.25 5 \
    "${ROOT}/evaluations/sensitivity"
  for spec in \
    "threshold_0p15 ${default_adapter} 0.15 5" \
    "threshold_0p35 ${default_adapter} 0.35 5" \
    "topk_1 ${default_adapter} 0.25 1" \
    "topk_3 ${default_adapter} 0.25 3" \
    "topk_10 ${default_adapter} 0.25 10"; do
    read -r label adapter threshold top_k <<< "${spec}"
    run_eval "ours_${label}" "${adapter}" 42 "${threshold}" "${top_k}" \
      "${ROOT}/evaluations/sensitivity"
  done
  for label in forget_0p75 forget_1p75 retain_0p5 retain_1p5 kl_0p05 kl_0p1; do
    adapter="${ROOT}/sensitivity/${label}/checkpoints/final"
    if [[ -f "${adapter}/adapter_model.safetensors" ]]; then
      run_eval "ours_${label}" "${adapter}" 42 0.25 5 \
        "${ROOT}/evaluations/sensitivity"
    else
      echo "[WAIT] missing sensitivity checkpoint: ${adapter}"
    fi
  done
fi

echo "[OK] robustness utility evaluation complete"
