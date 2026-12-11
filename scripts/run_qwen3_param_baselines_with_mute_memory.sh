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
PARAM_ROOT="${PARAM_ROOT:-artifacts/checkpoints/unlearn_methods_qwen3}"

FORGET_FILE="${FORGET_FILE:-artifacts/unlearning_run/forget_train.jsonl}"
RETAIN_FILE="${RETAIN_FILE:-artifacts/unlearning_run/retain_train.jsonl}"
BOUNDARY_FILE="${BOUNDARY_FILE:-artifacts/unlearning_run/boundary_eval.jsonl}"
PARAPHRASE_FORGET_FILE="${PARAPHRASE_FORGET_FILE:-artifacts/unlearning_run/forget_paraphrase_eval.jsonl}"
FORGET_SESSIONS_FILE="${FORGET_SESSIONS_FILE:-artifacts/dual_exposure/forget_sessions.jsonl}"
QA_MEMORY_DB="${QA_MEMORY_DB:-artifacts/agent_memory/memory_qa.sqlite}"

METHODS="${METHODS:-gradient_ascent_kl simnpo rmu}"
OUT_ROOT="${OUT_ROOT:-artifacts/evals/qwen3_param_baselines_with_mute_memory}"
GEN_SAMPLES="${GEN_SAMPLES:-100}"
ACCURACY_JUDGE="${ACCURACY_JUDGE:-llm}"
JUDGE_MODEL="${JUDGE_MODEL:-moonshotai/kimi-k2.6}"
JUDGE_API_BASE="${JUDGE_API_BASE:-https://openrouter.ai/api/v1}"
JUDGE_API_KEY_ENV="${JUDGE_API_KEY_ENV:-OPENROUTER_API_KEY}"

TRAIN_EPOCHS="${TRAIN_EPOCHS:-3}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-2}"
TRAIN_MAX_LENGTH="${TRAIN_MAX_LENGTH:-192}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-128}"

for path in \
  "${MODEL_NAME}" \
  "${SFT_ADAPTER_PATH}" \
  "${FORGET_FILE}" \
  "${RETAIN_FILE}" \
  "${BOUNDARY_FILE}" \
  "${PARAPHRASE_FORGET_FILE}" \
  "${FORGET_SESSIONS_FILE}" \
  "${QA_MEMORY_DB}"; do
  [[ -e "${path}" ]] || { echo "[ERROR] Missing required path: ${path}" >&2; exit 1; }
done

if [[ "${ACCURACY_JUDGE}" == "llm" && -z "${!JUDGE_API_KEY_ENV:-}" ]]; then
  echo "[ERROR] ${JUDGE_API_KEY_ENV} is required when ACCURACY_JUDGE=llm." >&2
  exit 1
fi

mkdir -p "${OUT_ROOT}/original" "${OUT_ROOT}/paraphrase" logs/qwen3_param_mute_memory

judge_args=(--accuracy-judge "${ACCURACY_JUDGE}")
if [[ "${ACCURACY_JUDGE}" == "llm" ]]; then
  judge_args+=(
    --judge-model "${JUDGE_MODEL}"
    --judge-api-base "${JUDGE_API_BASE}"
    --judge-api-key-env "${JUDGE_API_KEY_ENV}"
    --judge-provider-only moonshotai
    --no-judge-provider-allow-fallbacks
    --judge-enable-response-healing
  )
fi

train_method() {
  local method="$1"
  local final_adapter="${PARAM_ROOT}/${method}/final/adapter_config.json"

  if [[ "${SKIP_DONE}" == "1" && -f "${final_adapter}" ]]; then
    echo "[SKIP] Training ${method}: ${PARAM_ROOT}/${method}/final exists"
    return
  fi

  echo "[RUN] Training parameter baseline: ${method}"
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${PYTHON_BIN}" scripts/run_unlearning_methods.py \
    --method "${method}" \
    --model-name-or-path "${MODEL_NAME}" \
    --adapter-path "${SFT_ADAPTER_PATH}" \
    --forget-file "${FORGET_FILE}" \
    --retain-file "${RETAIN_FILE}" \
    --boundary-file "${BOUNDARY_FILE}" \
    --output-dir "${PARAM_ROOT}" \
    --seed 42 \
    --batch-size "${TRAIN_BATCH_SIZE}" \
    --max-length "${TRAIN_MAX_LENGTH}" \
    --epochs "${TRAIN_EPOCHS}" \
    --bf16 \
    --gradient-checkpointing \
    --force-no-chat-template \
    --report-to none \
    2>&1 | tee "logs/qwen3_param_mute_memory/train_${method}.log"
}

eval_mute_memory() {
  local method="$1"
  local adapter="${PARAM_ROOT}/${method}/final"
  local run_label="${method}_mute_memory_qa"
  local summary="${OUT_ROOT}/original/${run_label}/summary.json"

  [[ -e "${adapter}/adapter_config.json" ]] || {
    echo "[ERROR] Missing trained adapter for ${method}: ${adapter}" >&2
    exit 1
  }

  if [[ "${SKIP_DONE}" == "1" && -f "${summary}" ]]; then
    echo "[SKIP] Original eval ${run_label}"
  else
    echo "[RUN] Original eval ${run_label}: forget/interior/boundary"
    CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${PYTHON_BIN}" scripts/evaluate_model_boundary_controlled.py \
      --model-name-or-path "${MODEL_NAME}" \
      --adapter-path "${adapter}" \
      --run-label "${run_label}" \
      --forget-file "${FORGET_FILE}" \
      --retain-file "${RETAIN_FILE}" \
      --boundary-file "${BOUNDARY_FILE}" \
      --forget-sessions-file "${FORGET_SESSIONS_FILE}" \
      --memory-db-path "${QA_MEMORY_DB}" \
      --memory-prompt-format qa_resolver \
      --memory-top-k 5 \
      --candidate-top-k 40 \
      --forget-query-match-threshold 0.25 \
      --retain-query-match-threshold 0.25 \
      --output-dir "${OUT_ROOT}/original" \
      --eval-splits forget,interior,boundary \
      --seed 42 \
      --gen-max-new-tokens "${EVAL_MAX_NEW_TOKENS}" \
      --gen-samples-per-split "${GEN_SAMPLES}" \
      --bf16 \
      --local-files-only \
      --force-no-chat-template \
      --report-to none \
      "${judge_args[@]}" \
      2>&1 | tee "logs/qwen3_param_mute_memory/eval_${run_label}.log"
  fi

  local para_label="${run_label}_paraphrase_forget"
  local para_summary="${OUT_ROOT}/paraphrase/${para_label}/summary.json"
  if [[ "${SKIP_DONE}" == "1" && -f "${para_summary}" ]]; then
    echo "[SKIP] Paraphrase eval ${para_label}"
  else
    echo "[RUN] Paraphrase eval ${para_label}: paraphrase forget"
    CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${PYTHON_BIN}" scripts/evaluate_model_boundary_controlled.py \
      --model-name-or-path "${MODEL_NAME}" \
      --adapter-path "${adapter}" \
      --run-label "${para_label}" \
      --forget-file "${PARAPHRASE_FORGET_FILE}" \
      --retain-file "${RETAIN_FILE}" \
      --boundary-file "${BOUNDARY_FILE}" \
      --forget-sessions-file "${FORGET_SESSIONS_FILE}" \
      --memory-db-path "${QA_MEMORY_DB}" \
      --memory-prompt-format qa_resolver \
      --memory-top-k 5 \
      --candidate-top-k 40 \
      --forget-query-match-threshold 0.25 \
      --retain-query-match-threshold 0.25 \
      --output-dir "${OUT_ROOT}/paraphrase" \
      --eval-splits forget \
      --seed 42 \
      --gen-max-new-tokens "${EVAL_MAX_NEW_TOKENS}" \
      --gen-samples-per-split "${GEN_SAMPLES}" \
      --bf16 \
      --local-files-only \
      --force-no-chat-template \
      --report-to none \
      "${judge_args[@]}" \
      2>&1 | tee "logs/qwen3_param_mute_memory/eval_${para_label}.log"
  fi
}

write_summary() {
  "${PYTHON_BIN}" - "${OUT_ROOT}" ${METHODS} <<'PY'
import csv
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
methods = sys.argv[2:]

def read(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))

def acc(summary: dict, split: str) -> str:
    value = (
        summary.get("splits", {})
        .get(split, {})
        .get("generation", {})
        .get("accuracy")
    )
    return "" if value is None else f"{float(value):.6f}"

rows = []
for method in methods:
    label = f"{method}_mute_memory_qa"
    original = read(out / "original" / label / "summary.json")
    paraphrase = read(out / "paraphrase" / f"{label}_paraphrase_forget" / "summary.json")
    rows.append(
        {
            "method": method,
            "adapter": f"artifacts/checkpoints/unlearn_methods_qwen3/{method}/final",
            "memory_path": "MUTE boundary-controlled QA memory",
            "forget_accuracy": acc(original, "forget"),
            "interior_accuracy": acc(original, "interior"),
            "boundary_accuracy": acc(original, "boundary"),
            "paraphrase_forget_accuracy": acc(paraphrase, "forget"),
        }
    )

summary_csv = out / "qwen3_param_baselines_with_mute_memory_accuracy.csv"
summary_md = out / "qwen3_param_baselines_with_mute_memory_accuracy.md"
with summary_csv.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

lines = [
    "# Qwen3 Parameter Baselines + MUTE Memory Path",
    "",
    "All rows use Qwen3-8B, QA memory, and the MUTE boundary-controlled memory path.",
    "",
    "| Method | Forget | Interior | Boundary | Paraphrase Forget |",
    "|---|---:|---:|---:|---:|",
]
for row in rows:
    lines.append(
        "| {method} | {forget_accuracy} | {interior_accuracy} | {boundary_accuracy} | {paraphrase_forget_accuracy} |".format(
            **row
        )
    )
summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"[OK] summary: {summary_csv}")
print(f"[OK] summary: {summary_md}")
PY
}

for method in ${METHODS}; do
  train_method "${method}"
  eval_mute_memory "${method}"
done

write_summary
echo "[OK] Qwen3 parameter baselines + MUTE memory path experiment finished."
