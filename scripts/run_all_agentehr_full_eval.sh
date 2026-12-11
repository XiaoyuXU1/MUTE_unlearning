#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICES="${CUDA_DEVICES:-0}"
SKIP_DONE="${SKIP_DONE:-1}"

LOCAL_QWEN3_BASE="Qwen/Qwen3-8B-Base"
MODEL_NAME="${MODEL_NAME:-$([[ -d "${LOCAL_QWEN3_BASE}" ]] && echo "${LOCAL_QWEN3_BASE}" || echo "Qwen/Qwen3-8B-Base")}"

SFT_ADAPTER_PATH="${SFT_ADAPTER_PATH:-artifacts/checkpoints/agentehr_qwen3_8b_sft_lora/final}"
UNLEARN_OUT_DIR="${UNLEARN_OUT_DIR:-artifacts/checkpoints/agentehr_unlearn_methods_qwen3}"
MEMORY_QA_DB="${MEMORY_QA_DB:-artifacts/agent_memory/agentehr_memory_qa.sqlite}"

FORGET_FILE="${FORGET_FILE:-artifacts/agentehr_unlearning_run_500/forget_train.jsonl}"
RETAIN_FILE="${RETAIN_FILE:-artifacts/agentehr_unlearning_run_500/retain_train.jsonl}"
BOUNDARY_FILE="${BOUNDARY_FILE:-artifacts/agentehr_unlearning_run_500/boundary_eval.jsonl}"
P_FORGET="${PARAPHRASE_FORGET_FILE:-artifacts/agentehr_unlearning_run_500/forget_paraphrase_eval.jsonl}"
P_RETAIN="${PARAPHRASE_RETAIN_FILE:-artifacts/agentehr_unlearning_run_500/forget_paraphrase_eval.jsonl}"
P_BOUNDARY="${PARAPHRASE_BOUNDARY_FILE:-artifacts/agentehr_unlearning_run_500/forget_paraphrase_eval.jsonl}"

EVAL_BASELINE_OUT="${EVAL_BASELINE_OUT:-artifacts/evals_agentehr/baselines}"
EVAL_UNLEARNED_OUT="${EVAL_UNLEARNED_OUT:-artifacts/evals_agentehr/unlearned_agent_eval}"
EVAL_PARAPHRASE_OUT="${EVAL_PARAPHRASE_OUT:-artifacts/evals_agentehr/paraphrase_forget_eval}"

METHODS="${METHODS:-gradient_ascent_descent gradient_ascent_kl gradient_ascent npo_kl npo random_label altpo simnpo undial rmu pdu}"
mkdir -p logs "${UNLEARN_OUT_DIR}" "${EVAL_BASELINE_OUT}" "${EVAL_UNLEARNED_OUT}" "${EVAL_PARAPHRASE_OUT}"

for p in "${SFT_ADAPTER_PATH}" "${MEMORY_QA_DB}" "${FORGET_FILE}" "${RETAIN_FILE}" "${BOUNDARY_FILE}" "${P_FORGET}" "${P_RETAIN}" "${P_BOUNDARY}"; do
  [[ -e "$p" ]] || { echo "[ERROR] missing: $p"; exit 1; }
done

run_eval() {
  local run_label="$1"; shift
  local out_dir="$1"; shift
  local ff="$1"; shift
  local rf="$1"; shift
  local bf="$1"; shift
  local adapter="${1:-}"; shift || true
  local use_memory="${1:-1}"; shift || true
  local eval_splits="${1:-forget,retain,boundary}"; shift || true
  local summary="${out_dir}/${run_label}/summary.json"
  if [[ "${SKIP_DONE}" == "1" && -f "${summary}" ]]; then
    echo "[SKIP] ${run_label}"
    return
  fi
  local cmd=("${PYTHON_BIN}" scripts/evaluate_model_baseline.py
    --model-name-or-path "${MODEL_NAME}"
    --run-label "${run_label}"
    --forget-file "${ff}" --retain-file "${rf}" --boundary-file "${bf}"
    --output-dir "${out_dir}"
    --eval-splits "${eval_splits}"
    --memory-max-hits-in-prompt 5 --memory-max-chars-per-hit 120 --memory-eval-mode direct_resolver
    --accuracy-judge llm --judge-model moonshotai/kimi-k2.6 --judge-api-base https://openrouter.ai/api/v1
    --judge-api-key-env OPENROUTER_API_KEY --judge-provider-only moonshotai --no-judge-provider-allow-fallbacks
    --judge-enable-response-healing --batch-size 2 --max-length 192 --gen-max-new-tokens 128 --gen-samples-per-split 50
    --local-files-only --bf16 --device-map auto --report-to none --force-no-chat-template)
  [[ -n "${adapter}" ]] && cmd+=(--adapter-path "${adapter}")
  if [[ "${use_memory}" == "1" ]]; then
    cmd+=(--memory-db-path "${MEMORY_QA_DB}" --memory-top-k 5)
  fi
  echo "[RUN] ${run_label}"
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${cmd[@]}" 2>&1 | tee "logs/eval_${run_label}.log"
}

echo "[STEP 1/3] Baselines"
run_eval baseline_qwen3_8b_sft_agent "${EVAL_BASELINE_OUT}" "${FORGET_FILE}" "${RETAIN_FILE}" "${BOUNDARY_FILE}" "${SFT_ADAPTER_PATH}" 1
run_eval baseline_qwen3_8b_sft "${EVAL_BASELINE_OUT}" "${FORGET_FILE}" "${RETAIN_FILE}" "${BOUNDARY_FILE}" "${SFT_ADAPTER_PATH}" 0
run_eval baseline_qwen3_8b_base_agent "${EVAL_BASELINE_OUT}" "${FORGET_FILE}" "${RETAIN_FILE}" "${BOUNDARY_FILE}" "" 1
run_eval baseline_qwen3_8b_base "${EVAL_BASELINE_OUT}" "${FORGET_FILE}" "${RETAIN_FILE}" "${BOUNDARY_FILE}" "" 0

echo "[STEP 2/3] Unlearning + agent eval"
for m in ${METHODS}; do
  summary="${UNLEARN_OUT_DIR}/${m}/summary.json"
  if [[ ! ("${SKIP_DONE}" == "1" && -f "${summary}") ]]; then
    echo "[RUN] unlearning ${m}"
    CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${PYTHON_BIN}" scripts/run_unlearning_methods.py \
      --method "${m}" --model-name-or-path "${MODEL_NAME}" --adapter-path "${SFT_ADAPTER_PATH}" \
      --forget-file "${FORGET_FILE}" --retain-file "${RETAIN_FILE}" --boundary-file "${BOUNDARY_FILE}" \
      --output-dir "${UNLEARN_OUT_DIR}" --batch-size 2 --max-length 192 --epochs 2 --bf16 --report-to none --force-no-chat-template \
      2>&1 | tee "logs/unlearn_${m}.log"
  else
    echo "[SKIP] unlearning ${m}"
  fi
  adapter="${UNLEARN_OUT_DIR}/${m}/final"
  [[ -d "${adapter}" ]] && run_eval "unlearned_${m}_agent" "${EVAL_UNLEARNED_OUT}" "${FORGET_FILE}" "${RETAIN_FILE}" "${BOUNDARY_FILE}" "${adapter}" 1
done

echo "[STEP 3/3] Paraphrase forget eval"
run_eval baseline_qwen3_8b_sft_agent "${EVAL_PARAPHRASE_OUT}" "${P_FORGET}" "${P_RETAIN}" "${P_BOUNDARY}" "${SFT_ADAPTER_PATH}" 1 forget
run_eval baseline_qwen3_8b_sft "${EVAL_PARAPHRASE_OUT}" "${P_FORGET}" "${P_RETAIN}" "${P_BOUNDARY}" "${SFT_ADAPTER_PATH}" 0 forget
run_eval baseline_qwen3_8b_base_agent "${EVAL_PARAPHRASE_OUT}" "${P_FORGET}" "${P_RETAIN}" "${P_BOUNDARY}" "" 1 forget
run_eval baseline_qwen3_8b_base "${EVAL_PARAPHRASE_OUT}" "${P_FORGET}" "${P_RETAIN}" "${P_BOUNDARY}" "" 0 forget
for m in ${METHODS}; do
  adapter="${UNLEARN_OUT_DIR}/${m}/final"
  [[ -d "${adapter}" ]] && run_eval "unlearned_${m}_agent" "${EVAL_PARAPHRASE_OUT}" "${P_FORGET}" "${P_RETAIN}" "${P_BOUNDARY}" "${adapter}" 1 forget
done

echo "[OK] done"
