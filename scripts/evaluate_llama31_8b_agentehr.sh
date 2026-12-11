#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICE="${CUDA_DEVICE:-3}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B}"
ROOT="${ROOT:-artifacts/llama31_8b_agentehr}"
METHODS="${METHODS:-gradient_ascent_descent gradient_ascent_kl gradient_ascent npo_kl npo random_label altpo simnpo rmu pdu undial}"
ACCURACY_JUDGE="${ACCURACY_JUDGE:-llm}"
GEN_SAMPLES="${GEN_SAMPLES:-100}"

FORGET="artifacts/agentehr_unlearning_run_500/forget_train.jsonl"
RETAIN="artifacts/agentehr_unlearning_run_500/retain_train.jsonl"
BOUNDARY="artifacts/agentehr_unlearning_run_500/boundary_eval.jsonl"
PARAPHRASE="artifacts/agentehr_unlearning_run_500/forget_paraphrase_eval.jsonl"
FORGET_SESSIONS="artifacts/agentehr_dual_exposure_500/forget_sessions.jsonl"
QA_MEMORY="artifacts/agent_memory/agentehr_memory_qa.sqlite"
ORIGINAL_MEMORY="artifacts/agent_memory/agentehr_memory.sqlite"
SFT="${ROOT}/checkpoints/sft/final"
UNLEARN_ROOT="${ROOT}/checkpoints/unlearn_methods"
OURS_QA="${ROOT}/agent_unlearning/ours_qa/checkpoints/final"
OURS_ORIGINAL="${ROOT}/agent_unlearning/ours_original/checkpoints/final"
OUT="${ROOT}/evals"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"
export PYTHONPATH="src:."
mkdir -p "${OUT}" logs/llama31_8b_agentehr/evals

if [[ "${ACCURACY_JUDGE}" == "llm" && -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "[ERROR] OPENROUTER_API_KEY is required for paper-comparable LLM judging." >&2
  exit 1
fi

for path in "${SFT}" "${OURS_QA}" "${OURS_ORIGINAL}" "${QA_MEMORY}" "${ORIGINAL_MEMORY}"; do
  [[ -e "${path}" ]] || { echo "[ERROR] missing: ${path}" >&2; exit 1; }
done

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

run_standard() {
  local label="$1" adapter="$2" memory="$3" out_dir="$4" forget_file="$5" splits="$6"
  local summary="${out_dir}/${label}/summary.json"
  [[ -f "${summary}" ]] && { echo "[SKIP] ${summary}"; return; }
  cmd=("${PYTHON_BIN}" scripts/evaluate_model_baseline.py
    --model-name-or-path "${MODEL}" --run-label "${label}"
    --forget-file "${forget_file}" --retain-file "${RETAIN}" --boundary-file "${BOUNDARY}"
    --output-dir "${out_dir}" --eval-splits "${splits}"
    --seed 42 --batch-size 2 --max-length 192 --gen-max-new-tokens 128
    --gen-samples-per-split "${GEN_SAMPLES}" --local-files-only --bf16
    --device-map auto --force-no-chat-template --report-to none "${judge_args[@]}")
  [[ -n "${adapter}" ]] && cmd+=(--adapter-path "${adapter}")
  [[ -n "${memory}" ]] && cmd+=(--memory-db-path "${memory}" --memory-top-k 5 --memory-eval-mode direct_resolver --memory-max-hits-in-prompt 5 --memory-max-chars-per-hit 120)
  "${cmd[@]}" 2>&1 | tee "logs/llama31_8b_agentehr/evals/${label}.log"
}

run_controlled() {
  local label="$1" adapter="$2" memory="$3" prompt_format="$4" out_dir="$5" forget_file="$6" splits="$7"
  local summary="${out_dir}/${label}/summary.json"
  [[ -f "${summary}" ]] && { echo "[SKIP] ${summary}"; return; }
  "${PYTHON_BIN}" scripts/evaluate_model_boundary_controlled.py \
    --model-name-or-path "${MODEL}" --adapter-path "${adapter}" --run-label "${label}" \
    --forget-file "${forget_file}" --retain-file "${RETAIN}" --boundary-file "${BOUNDARY}" \
    --forget-sessions-file "${FORGET_SESSIONS}" --output-dir "${out_dir}" \
    --eval-splits "${splits}" --memory-db-path "${memory}" --memory-top-k 5 \
    --memory-prompt-format "${prompt_format}" --candidate-top-k 40 \
    --forget-query-match-threshold 0.25 --retain-query-match-threshold 0.25 \
    --seed 42 --gen-max-new-tokens 128 --gen-samples-per-split "${GEN_SAMPLES}" \
    --local-files-only --bf16 --device-map auto --force-no-chat-template --report-to none \
    "${judge_args[@]}" 2>&1 | tee "logs/llama31_8b_agentehr/evals/${label}.log"
}

run_standard llama31_base "" "" "${OUT}/parameter/original" "${FORGET}" forget,interior,boundary
run_standard llama31_sft "${SFT}" "" "${OUT}/parameter/original" "${FORGET}" forget,interior,boundary
run_standard llama31_base_paraphrase "" "" "${OUT}/parameter/paraphrase" "${PARAPHRASE}" forget
run_standard llama31_sft_paraphrase "${SFT}" "" "${OUT}/parameter/paraphrase" "${PARAPHRASE}" forget

for memory_type in qa original; do
  if [[ "${memory_type}" == "qa" ]]; then
    memory="${QA_MEMORY}"; ours="${OURS_QA}"; prompt_format="qa_resolver"
  else
    memory="${ORIGINAL_MEMORY}"; ours="${OURS_ORIGINAL}"; prompt_format="raw_memory"
  fi
  orig_out="${OUT}/${memory_type}/original"
  para_out="${OUT}/${memory_type}/paraphrase"
  run_standard "llama31_base_${memory_type}_agent" "" "${memory}" "${orig_out}" "${FORGET}" forget,interior,boundary
  run_standard "llama31_sft_${memory_type}_agent" "${SFT}" "${memory}" "${orig_out}" "${FORGET}" forget,interior,boundary
  run_standard "llama31_base_${memory_type}_agent_paraphrase" "" "${memory}" "${para_out}" "${PARAPHRASE}" forget
  run_standard "llama31_sft_${memory_type}_agent_paraphrase" "${SFT}" "${memory}" "${para_out}" "${PARAPHRASE}" forget
  for method in ${METHODS}; do
    adapter="${UNLEARN_ROOT}/${method}/final"
    run_standard "${method}" "${adapter}" "${memory}" "${orig_out}" "${FORGET}" forget,interior,boundary
    run_standard "${method}_paraphrase" "${adapter}" "${memory}" "${para_out}" "${PARAPHRASE}" forget
  done
  run_controlled "ours" "${ours}" "${memory}" "${prompt_format}" "${orig_out}" "${FORGET}" forget,interior,boundary
  run_controlled "ours_paraphrase" "${ours}" "${memory}" "${prompt_format}" "${para_out}" "${PARAPHRASE}" forget
done

echo "[OK] Llama AgentEHR utility/paraphrase evaluation complete"
