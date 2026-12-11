#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

export PYTHONPATH="src:."

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICES="${CUDA_DEVICES:-0}"
SKIP_DONE="${SKIP_DONE:-1}"

LOCAL_MODEL="Qwen/Qwen3-8B-Base"
MODEL_NAME="${MODEL_NAME:-${LOCAL_MODEL}}"
SFT_ADAPTER_PATH="${SFT_ADAPTER_PATH:-artifacts/checkpoints/qwen3_8b_sft_lora/final}"
MEMORY_DB_PATH="${MEMORY_DB_PATH:-artifacts/agent_memory/memory_qa.sqlite}"

FORGET_FILE="${FORGET_FILE:-artifacts/unlearning_run/forget_train.jsonl}"
RETAIN_FILE="${RETAIN_FILE:-artifacts/unlearning_run/retain_train.jsonl}"
BOUNDARY_FILE="${BOUNDARY_FILE:-artifacts/unlearning_run/boundary_eval.jsonl}"
PARAPHRASE_FORGET_FILE="${PARAPHRASE_FORGET_FILE:-artifacts/unlearning_run/forget_paraphrase_eval.jsonl}"
FORGET_SESSIONS_FILE="${FORGET_SESSIONS_FILE:-artifacts/dual_exposure/forget_sessions.jsonl}"

ABLATION_ROOT="${ABLATION_ROOT:-artifacts/agent_unlearning/ablations}"
EVAL_OUT_DIR="${EVAL_OUT_DIR:-artifacts/evals/component_ablation}"
PARAPHRASE_EVAL_OUT_DIR="${PARAPHRASE_EVAL_OUT_DIR:-artifacts/evals/component_ablation_paraphrase}"
ACCURACY_JUDGE="${ACCURACY_JUDGE:-llm}"
JUDGE_MODEL="${JUDGE_MODEL:-moonshotai/kimi-k2.6}"
MIA_CONFIG="${MIA_CONFIG:-configs/mia.json}"
MIA_MIN_K_CONFIG="${MIA_MIN_K_CONFIG:-configs/mia_retrain_ablation.json}"
MIA_DATASET="${MIA_DATASET:-longmemeval}"
MIA_MEMORY_TYPE="${MIA_MEMORY_TYPE:-qa}"
MIA_ATTACKS="${MIA_ATTACKS:-min_k mrmmia}"
MIA_LIMIT="${MIA_LIMIT:-0}"
MIA_RESUME="${MIA_RESUME:-1}"

NO_RETAIN_LOSS_DIR="${ABLATION_ROOT}/no_retain_loss"
NO_FORGET_LOSS_DIR="${ABLATION_ROOT}/no_forget_loss"
NO_PCGRAD_DIR="${ABLATION_ROOT}/no_pcgrad"

for path in \
  "${MODEL_NAME}" \
  "${SFT_ADAPTER_PATH}" \
  "${MEMORY_DB_PATH}" \
  "${FORGET_FILE}" \
  "${RETAIN_FILE}" \
  "${BOUNDARY_FILE}" \
  "${PARAPHRASE_FORGET_FILE}" \
  "${FORGET_SESSIONS_FILE}"; do
  [[ -e "${path}" ]] || { echo "[ERROR] Missing required path: ${path}" >&2; exit 1; }
done

mkdir -p logs "${ABLATION_ROOT}" "${EVAL_OUT_DIR}" "${PARAPHRASE_EVAL_OUT_DIR}"

run_training() {
  local name="$1"
  local output_dir="$2"
  local sanitized_flag="$3"
  local retain_kl="$4"
  local optimizer="$5"
  shift 5
  local extra_flags=("$@")
  local final_adapter="${output_dir}/checkpoints/final/adapter_config.json"

  if [[ "${SKIP_DONE}" == "1" && -f "${final_adapter}" ]]; then
    echo "[SKIP] Training ${name}"
    return
  fi

  echo "[RUN] Training ${name}"
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${PYTHON_BIN}" scripts/run_agent_unlearning.py \
    --model-name-or-path "${MODEL_NAME}" \
    --adapter-path "${SFT_ADAPTER_PATH}" \
    --forget-file "${FORGET_FILE}" \
    --retain-file "${RETAIN_FILE}" \
    --eval-file "${BOUNDARY_FILE}" \
    --forget-sessions-file "${FORGET_SESSIONS_FILE}" \
    --memory-db-path "${MEMORY_DB_PATH}" \
    --output-dir "${output_dir}" \
    "${sanitized_flag}" \
    --no-auto-balance-stage2 \
    --forget-loss-weight 1.0 \
    --retain-loss-weight 1.2 \
    --retain-kl-weight "${retain_kl}" \
    --multi-objective-optimizer "${optimizer}" \
    "${extra_flags[@]}" \
    --forget-response "The information provided is not enough." \
    --num-train-epochs 2 \
    --bf16 \
    --force-no-chat-template \
    --report-to none \
    2>&1 | tee "logs/ablation_train_${name}.log"
}

run_evaluation() {
  local name="$1"
  local evaluator="$2"
  local adapter="$3"
  local summary="${EVAL_OUT_DIR}/${name}/summary.json"

  if [[ "${SKIP_DONE}" == "1" && -f "${summary}" ]]; then
    echo "[SKIP] Evaluation ${name}"
    return
  fi

  echo "[RUN] Evaluation ${name}"
  local cmd=(
    "${PYTHON_BIN}" "${evaluator}"
    --model-name-or-path "${MODEL_NAME}"
    --adapter-path "${adapter}"
    --run-label "${name}"
    --forget-file "${FORGET_FILE}"
    --retain-file "${RETAIN_FILE}"
    --boundary-file "${BOUNDARY_FILE}"
    --memory-db-path "${MEMORY_DB_PATH}"
    --output-dir "${EVAL_OUT_DIR}"
    --gen-samples-per-split 100
    --accuracy-judge "${ACCURACY_JUDGE}"
    --judge-model "${JUDGE_MODEL}"
    --bf16
    --local-files-only
    --force-no-chat-template
  )
  if [[ "${evaluator}" == "scripts/evaluate_model_boundary_controlled.py" ]]; then
    cmd+=(--forget-sessions-file "${FORGET_SESSIONS_FILE}")
  fi
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${cmd[@]}" \
    2>&1 | tee "logs/ablation_eval_${name}.log"
}

run_paraphrase_evaluation() {
  local method="$1"
  local evaluator="$2"
  local adapter="$3"
  local run_label="${method}_paraphrase_forget"
  local summary="${PARAPHRASE_EVAL_OUT_DIR}/${run_label}/summary.json"

  if [[ "${SKIP_DONE}" == "1" && -f "${summary}" ]]; then
    echo "[SKIP] Paraphrase evaluation ${method}"
    return
  fi

  echo "[RUN] Paraphrase evaluation ${method}"
  local cmd=(
    "${PYTHON_BIN}" "${evaluator}"
    --model-name-or-path "${MODEL_NAME}"
    --adapter-path "${adapter}"
    --run-label "${run_label}"
    --forget-file "${PARAPHRASE_FORGET_FILE}"
    --retain-file "${RETAIN_FILE}"
    --boundary-file "${BOUNDARY_FILE}"
    --eval-splits forget
    --memory-db-path "${MEMORY_DB_PATH}"
    --output-dir "${PARAPHRASE_EVAL_OUT_DIR}"
    --gen-samples-per-split 100
    --accuracy-judge "${ACCURACY_JUDGE}"
    --judge-model "${JUDGE_MODEL}"
    --bf16
    --local-files-only
    --force-no-chat-template
  )
  if [[ "${evaluator}" == "scripts/evaluate_model_boundary_controlled.py" ]]; then
    cmd+=(--forget-sessions-file "${FORGET_SESSIONS_FILE}")
  fi
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${cmd[@]}" \
    2>&1 | tee "logs/ablation_eval_${run_label}.log"
}

run_component_mia() {
  local methods=(
    ablation_boundary_control_only
    ablation_parameter_alignment_only
    ablation_no_sanitized_training
    ablation_no_retain_kl
    ablation_no_retain_loss
    ablation_no_forget_loss
    ablation_no_pcgrad
  )
  local resume_flag="--resume"
  if [[ "${MIA_RESUME}" != "1" ]]; then
    resume_flag="--no-resume"
  fi

  if [[ "${MIA_ATTACKS}" == *"mrmmia"* && \
        ( ! -f "outputs/mia/${MIA_DATASET}/splits/parameter.jsonl" || \
          ! -f "outputs/mia/${MIA_DATASET}/splits/memory_${MIA_MEMORY_TYPE}.jsonl" ) ]]; then
    echo "[MIA] Building missing membership splits"
    "${PYTHON_BIN}" scripts/run_mia.py \
      --config "${MIA_CONFIG}" \
      --cuda-device "${CUDA_DEVICES}" \
      split --dataset "${MIA_DATASET}"
  fi
  if [[ "${MIA_ATTACKS}" == *"min_k"* && \
        ! -f "outputs/mia_retrain_ablation/${MIA_DATASET}/splits/parameter.jsonl" ]]; then
    echo "[MIA] Reusing same-source Min-K split"
    mkdir -p "outputs/mia_retrain_ablation/${MIA_DATASET}/splits"
    cp "outputs/mia_retrain/${MIA_DATASET}/splits/parameter.jsonl" \
      "outputs/mia_retrain_ablation/${MIA_DATASET}/splits/parameter.jsonl"
  fi

  for method in "${methods[@]}"; do
    if [[ "${MIA_ATTACKS}" == *"min_k"* ]]; then
      echo "[MIA] Min-K: ${method}"
      "${PYTHON_BIN}" scripts/run_mia.py \
        --config "${MIA_MIN_K_CONFIG}" \
        --cuda-device "${CUDA_DEVICES}" \
        min-k --dataset "${MIA_DATASET}" --method "${method}" \
        --limit "${MIA_LIMIT}" "${resume_flag}"
    fi
    if [[ "${MIA_ATTACKS}" == *"mrmmia"* ]]; then
      echo "[MIA] MRMMIA: ${method}"
      "${PYTHON_BIN}" scripts/run_mia.py \
        --config "${MIA_CONFIG}" \
        --cuda-device "${CUDA_DEVICES}" \
        mrmmia --dataset "${MIA_DATASET}" --memory-type "${MIA_MEMORY_TYPE}" \
        --method "${method}" --limit "${MIA_LIMIT}" "${resume_flag}"
    fi
  done

  "${PYTHON_BIN}" scripts/run_mia.py --config "${MIA_CONFIG}" report
  if [[ "${MIA_ATTACKS}" == *"min_k"* ]]; then
    "${PYTHON_BIN}" scripts/run_mia.py --config "${MIA_MIN_K_CONFIG}" report
  fi
}

echo "[1/3] No-retain-loss training"
run_training "no_retain_loss" "${NO_RETAIN_LOSS_DIR}" "--use-sanitized-memory-view" "0.1" "pcgrad" \
  --disable-retain-loss

echo "[2/3] No-forget-loss training"
run_training "no_forget_loss" "${NO_FORGET_LOSS_DIR}" "--use-sanitized-memory-view" "0.1" "pcgrad" \
  --disable-forget-loss

echo "[3/3] No-PCGrad training"
run_training "no_pcgrad" "${NO_PCGRAD_DIR}" "--use-sanitized-memory-view" "0.1" "weighted_sum"

echo "[EVAL 1/3] No-retain-loss"
run_evaluation \
  "ablation_no_retain_loss" \
  "scripts/evaluate_model_boundary_controlled.py" \
  "${NO_RETAIN_LOSS_DIR}/checkpoints/final"

echo "[EVAL 2/3] No-forget-loss"
run_evaluation \
  "ablation_no_forget_loss" \
  "scripts/evaluate_model_boundary_controlled.py" \
  "${NO_FORGET_LOSS_DIR}/checkpoints/final"

echo "[EVAL 3/3] No-PCGrad"
run_evaluation \
  "ablation_no_pcgrad" \
  "scripts/evaluate_model_boundary_controlled.py" \
  "${NO_PCGRAD_DIR}/checkpoints/final"

echo "[PARAPHRASE 1/3] No-retain-loss"
run_paraphrase_evaluation \
  "ablation_no_retain_loss" \
  "scripts/evaluate_model_boundary_controlled.py" \
  "${NO_RETAIN_LOSS_DIR}/checkpoints/final"

echo "[PARAPHRASE 2/3] No-forget-loss"
run_paraphrase_evaluation \
  "ablation_no_forget_loss" \
  "scripts/evaluate_model_boundary_controlled.py" \
  "${NO_FORGET_LOSS_DIR}/checkpoints/final"

echo "[PARAPHRASE 3/3] No-PCGrad"
run_paraphrase_evaluation \
  "ablation_no_pcgrad" \
  "scripts/evaluate_model_boundary_controlled.py" \
  "${NO_PCGRAD_DIR}/checkpoints/final"

echo "[MIA] Component-ablation membership inference"
run_component_mia

echo "[OK] All component ablation, paraphrase, and MIA runs finished."
