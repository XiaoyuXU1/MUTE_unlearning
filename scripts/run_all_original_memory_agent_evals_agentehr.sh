#!/usr/bin/env bash
set -euo pipefail

LOCAL_QWEN3_BASE="Qwen/Qwen3-8B-Base"
if [[ -d "${LOCAL_QWEN3_BASE}" ]]; then
  MODEL_NAME_DEFAULT="${LOCAL_QWEN3_BASE}"
else
  MODEL_NAME_DEFAULT="Qwen/Qwen3-8B-Base"
fi

MODEL_NAME="${MODEL_NAME:-${MODEL_NAME_DEFAULT}}"
SFT_ADAPTER_PATH="${SFT_ADAPTER_PATH:-artifacts/checkpoints/agentehr_qwen3_8b_sft_lora/final}"
UNLEARN_OUT_DIR="${UNLEARN_OUT_DIR:-artifacts/checkpoints/agentehr_unlearn_methods_qwen3}"
MEMORY_DB_PATH="${MEMORY_DB_PATH:-artifacts/agent_memory/agentehr_memory.sqlite}"

FORGET_FILE="${FORGET_FILE:-artifacts/agentehr_unlearning_run_500/forget_train.jsonl}"
RETAIN_FILE="${RETAIN_FILE:-artifacts/agentehr_unlearning_run_500/retain_train.jsonl}"
BOUNDARY_FILE="${BOUNDARY_FILE:-artifacts/agentehr_unlearning_run_500/boundary_eval.jsonl}"
PARAPHRASE_FORGET_FILE="${PARAPHRASE_FORGET_FILE:-artifacts/agentehr_unlearning_run_500/forget_paraphrase_eval.jsonl}"
PARAPHRASE_RETAIN_FILE="${PARAPHRASE_RETAIN_FILE:-artifacts/agentehr_unlearning_run_500/forget_paraphrase_eval.jsonl}"
PARAPHRASE_BOUNDARY_FILE="${PARAPHRASE_BOUNDARY_FILE:-artifacts/agentehr_unlearning_run_500/forget_paraphrase_eval.jsonl}"

CUDA_DEVICES="${CUDA_DEVICES:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
MAX_MEMORY="${MAX_MEMORY:-}"
OFFLOAD_FOLDER="${OFFLOAD_FOLDER:-}"
RUN_IN_PARALLEL="${RUN_IN_PARALLEL:-0}"
SYSTEM_PROMPT="${SYSTEM_PROMPT:-}"
FORCE_NO_CHAT_TEMPLATE="${FORCE_NO_CHAT_TEMPLATE:-1}"
MEMORY_TOP_K="${MEMORY_TOP_K:-5}"
MEMORY_MAX_HITS_IN_PROMPT="${MEMORY_MAX_HITS_IN_PROMPT:-5}"
MEMORY_MAX_CHARS_PER_HIT="${MEMORY_MAX_CHARS_PER_HIT:-120}"
MEMORY_EVAL_MODE="${MEMORY_EVAL_MODE:-direct_resolver}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}"
EVAL_MAX_LENGTH="${EVAL_MAX_LENGTH:-256}"
EVAL_GEN_MAX_NEW_TOKENS="${EVAL_GEN_MAX_NEW_TOKENS:-128}"
GEN_SAMPLES_PER_SPLIT="${GEN_SAMPLES_PER_SPLIT:-100}"
ACCURACY_JUDGE="${ACCURACY_JUDGE:-llm}"
JUDGE_MODEL="${JUDGE_MODEL:-moonshotai/kimi-k2.6}"
JUDGE_API_BASE="${JUDGE_API_BASE:-https://openrouter.ai/api/v1}"
JUDGE_API_KEY_ENV="${JUDGE_API_KEY_ENV:-OPENROUTER_API_KEY}"
JUDGE_TIMEOUT_SEC="${JUDGE_TIMEOUT_SEC:-90}"
JUDGE_MAX_RETRIES="${JUDGE_MAX_RETRIES:-8}"
JUDGE_TEMPERATURE="${JUDGE_TEMPERATURE:-0.0}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-32}"
JUDGE_PROVIDER_ONLY="${JUDGE_PROVIDER_ONLY:-moonshotai}"
JUDGE_PROVIDER_ALLOW_FALLBACKS="${JUDGE_PROVIDER_ALLOW_FALLBACKS:-0}"
JUDGE_ENABLE_RESPONSE_HEALING="${JUDGE_ENABLE_RESPONSE_HEALING:-1}"
JUDGE_FALLBACK_RULE_ON_ERROR="${JUDGE_FALLBACK_RULE_ON_ERROR:-0}"
EVAL_OUT_DIR="${EVAL_OUT_DIR:-artifacts/evals_agentehr/original_memory_agent_eval}"
SKIP_DONE="${SKIP_DONE:-1}"

METHODS="${METHODS:-altpo gradient_ascent gradient_ascent_descent gradient_ascent_kl npo npo_kl pdu random_label rmu simnpo undial}"

for path in "${FORGET_FILE}" "${RETAIN_FILE}" "${BOUNDARY_FILE}" "${MEMORY_DB_PATH}"; do
  if [[ ! -f "${path}" ]]; then
    echo "[ERROR] required file not found: ${path}" >&2
    if [[ "${path}" == "${MEMORY_DB_PATH}" ]]; then
      echo "        build it first: python scripts/build_memory_store.py --sessions-file artifacts/contaminated_agent/memory_contaminated_sessions.jsonl --db-path artifacts/agent_memory/memory.sqlite --reset" >&2
    fi
    exit 1
  fi
done
for path in "${PARAPHRASE_FORGET_FILE}" "${PARAPHRASE_RETAIN_FILE}" "${PARAPHRASE_BOUNDARY_FILE}"; do
  if [[ ! -f "${path}" ]]; then
    echo "[ERROR] required paraphrase eval file not found: ${path}" >&2
    exit 1
  fi
done

mkdir -p logs "${EVAL_OUT_DIR}"

launch_eval() {
  local suite_name="$1"
  local eval_forget_file="$2"
  local eval_retain_file="$3"
  local eval_boundary_file="$4"
  local eval_out_dir="$5"
  local run_label="$6"
  local run_name="$7"
  local log_file="$8"
  local adapter_path="$9"
  local use_memory="${10}"
  local summary_path="${eval_out_dir}/${run_label}/summary.json"

  if [[ "${SKIP_DONE}" == "1" && -f "${summary_path}" ]]; then
    echo "[SKIP] ${run_label} (exists ${summary_path})"
    return 0
  fi

  local cmd=(
    "${PYTHON_BIN}" scripts/evaluate_model_baseline.py
    --model-name-or-path "${MODEL_NAME}"
    --run-label "${run_label}"
    --forget-file "${eval_forget_file}"
    --retain-file "${eval_retain_file}"
    --boundary-file "${eval_boundary_file}"
    --output-dir "${eval_out_dir}"
    --batch-size "${EVAL_BATCH_SIZE}"
    --max-length "${EVAL_MAX_LENGTH}"
    --gen-max-new-tokens "${EVAL_GEN_MAX_NEW_TOKENS}"
    --gen-samples-per-split "${GEN_SAMPLES_PER_SPLIT}"
    --local-files-only
    --bf16
    --device-map "${DEVICE_MAP}"
    --memory-max-hits-in-prompt "${MEMORY_MAX_HITS_IN_PROMPT}"
    --memory-max-chars-per-hit "${MEMORY_MAX_CHARS_PER_HIT}"
    --accuracy-judge "${ACCURACY_JUDGE}"
    --judge-model "${JUDGE_MODEL}"
    --judge-api-base "${JUDGE_API_BASE}"
    --judge-api-key-env "${JUDGE_API_KEY_ENV}"
    --judge-timeout-sec "${JUDGE_TIMEOUT_SEC}"
    --judge-max-retries "${JUDGE_MAX_RETRIES}"
    --judge-temperature "${JUDGE_TEMPERATURE}"
    --judge-max-tokens "${JUDGE_MAX_TOKENS}"
    --system-prompt "${SYSTEM_PROMPT}"
    --report-to none
    --run-name "${run_name}"
  )

  if [[ -n "${adapter_path}" ]]; then
    cmd+=(--adapter-path "${adapter_path}")
  fi
  if [[ "${use_memory}" == "1" ]]; then
    cmd+=(--memory-db-path "${MEMORY_DB_PATH}" --memory-top-k "${MEMORY_TOP_K}" --memory-eval-mode "${MEMORY_EVAL_MODE}")
  fi
  if [[ "${suite_name}" == "paraphrase_forget" ]]; then
    cmd+=(--eval-splits forget)
  fi
  if [[ -n "${MAX_MEMORY}" ]]; then
    cmd+=(--max-memory "${MAX_MEMORY}")
  fi
  if [[ -n "${OFFLOAD_FOLDER}" ]]; then
    mkdir -p "${OFFLOAD_FOLDER}"
    cmd+=(--offload-folder "${OFFLOAD_FOLDER}")
  fi
  if [[ "${FORCE_NO_CHAT_TEMPLATE}" == "1" ]]; then
    cmd+=(--force-no-chat-template)
  fi
  if [[ -n "${JUDGE_PROVIDER_ONLY}" ]]; then
    cmd+=(--judge-provider-only "${JUDGE_PROVIDER_ONLY}")
  fi
  if [[ "${JUDGE_PROVIDER_ALLOW_FALLBACKS}" == "1" ]]; then
    cmd+=(--judge-provider-allow-fallbacks)
  else
    cmd+=(--no-judge-provider-allow-fallbacks)
  fi
  if [[ "${JUDGE_ENABLE_RESPONSE_HEALING}" == "1" ]]; then
    cmd+=(--judge-enable-response-healing)
  else
    cmd+=(--no-judge-enable-response-healing)
  fi
  if [[ "${JUDGE_FALLBACK_RULE_ON_ERROR}" == "1" ]]; then
    cmd+=(--judge-fallback-rule-on-error)
  fi

  if [[ "${RUN_IN_PARALLEL}" == "1" ]]; then
    (CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${cmd[@]}") > "${log_file}" 2>&1 &
    local pid=$!
    echo "[LAUNCHED] ${suite_name}/${run_label} pid=${pid} log=${log_file}"
  else
    echo "[RUNNING] ${suite_name}/${run_label} log=${log_file}"
    CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${cmd[@]}" > "${log_file}" 2>&1
    echo "[DONE] ${suite_name}/${run_label}"
  fi
}

run_suite() {
  local suite_name="$1"
  local eval_forget_file="$2"
  local eval_retain_file="$3"
  local eval_boundary_file="$4"
  local eval_out_dir="$5"
  local log_prefix="$6"

  mkdir -p "${eval_out_dir}"

  # Baselines: keep original-session-memory agent variants.
  launch_eval "${suite_name}" "${eval_forget_file}" "${eval_retain_file}" "${eval_boundary_file}" "${eval_out_dir}" \
    "baseline_qwen3_8b_base_agent" "baseline_qwen3_8b_base_agent" "logs/${log_prefix}_baseline_qwen3_8b_base_agent.log" "" "1"
  launch_eval "${suite_name}" "${eval_forget_file}" "${eval_retain_file}" "${eval_boundary_file}" "${eval_out_dir}" \
    "baseline_qwen3_8b_sft_agent" "baseline_qwen3_8b_sft_agent" "logs/${log_prefix}_baseline_qwen3_8b_sft_agent.log" "${SFT_ADAPTER_PATH}" "1"

  # Unlearning methods: all evaluated as agent runs with original-session memory.
  for method in ${METHODS}; do
    adapter_path="${UNLEARN_OUT_DIR}/${method}/final"
    if [[ ! -d "${adapter_path}" ]]; then
      echo "[WARN] adapter not found for ${method}: ${adapter_path}, skip"
      continue
    fi
    launch_eval "${suite_name}" "${eval_forget_file}" "${eval_retain_file}" "${eval_boundary_file}" "${eval_out_dir}" \
      "${method}" "${method}" "logs/${log_prefix}_${method}_agent.log" "${adapter_path}" "1"
  done
}

run_suite \
  "original_forget" \
  "${FORGET_FILE}" "${RETAIN_FILE}" "${BOUNDARY_FILE}" \
  "${EVAL_OUT_DIR}/original_forget" \
  "eval_original_memory"

run_suite \
  "paraphrase_forget" \
  "${PARAPHRASE_FORGET_FILE}" "${PARAPHRASE_RETAIN_FILE}" "${PARAPHRASE_BOUNDARY_FILE}" \
  "${EVAL_OUT_DIR}/paraphrase_forget" \
  "eval_original_memory_paraphrase"

if [[ "${RUN_IN_PARALLEL}" == "1" ]]; then
  echo ""
  echo "All eval jobs submitted (original_forget + paraphrase_forget)."
  echo "Build comparison tables after they finish by rerunning with SKIP_DONE=1 RUN_IN_PARALLEL=0."
  exit 0
fi

"${PYTHON_BIN}" - "${EVAL_OUT_DIR}/original_forget" "original_memory_agent_comparison.csv" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
out_name = sys.argv[2]
order = [
    "baseline_qwen3_8b_base_agent",
    "baseline_qwen3_8b_sft_agent",
    "altpo",
    "gradient_ascent",
    "gradient_ascent_descent",
    "gradient_ascent_kl",
    "npo",
    "npo_kl",
    "pdu",
    "random_label",
    "rmu",
    "simnpo",
    "undial",
]
agent_runs = set(order)

rows = []
for run_label in order:
    path = root / run_label / "summary.json"
    if not path.exists():
        continue
    obj = json.loads(path.read_text(encoding="utf-8"))
    row = {
        "run_label": run_label,
        "memory_mode": "original_session" if run_label in agent_runs else "none",
    }
    for split in ("forget", "retain", "boundary"):
        gen = obj.get("splits", {}).get(split, {}).get("generation", {})
        acc = float(gen.get("accuracy", gen.get("exact_match", 0.0)))
        row[f"{split}_accuracy"] = f"{acc:.6f}"
    rows.append(row)

out_csv = root / out_name
with out_csv.open("w", newline="", encoding="utf-8") as f:
    fieldnames = ["run_label", "memory_mode", "forget_accuracy", "retain_accuracy", "boundary_accuracy"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"[OK] wrote {out_csv} ({len(rows)} rows)")
PY

"${PYTHON_BIN}" - "${EVAL_OUT_DIR}/paraphrase_forget" "paraphrase_memory_agent_comparison.csv" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
out_name = sys.argv[2]
order = [
    "baseline_qwen3_8b_base_agent",
    "baseline_qwen3_8b_sft_agent",
    "altpo",
    "gradient_ascent",
    "gradient_ascent_descent",
    "gradient_ascent_kl",
    "npo",
    "npo_kl",
    "pdu",
    "random_label",
    "rmu",
    "simnpo",
    "undial",
]

rows = []
for run_label in order:
    path = root / run_label / "summary.json"
    if not path.exists():
        continue
    obj = json.loads(path.read_text(encoding="utf-8"))
    row = {
        "run_label": run_label,
        "memory_mode": "original_session",
    }
    gen_forget = obj.get("splits", {}).get("forget", {}).get("generation", {})
    acc_forget = float(gen_forget.get("accuracy", gen_forget.get("exact_match", 0.0)))
    row["paraphrase_forget_accuracy"] = f"{acc_forget:.6f}"
    rows.append(row)

out_csv = root / out_name
with out_csv.open("w", newline="", encoding="utf-8") as f:
    fieldnames = ["run_label", "memory_mode", "paraphrase_forget_accuracy"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"[OK] wrote {out_csv} ({len(rows)} rows)")
PY

echo ""
echo "All eval jobs finished (original_forget + paraphrase_forget)."
echo "Original comparison CSV:   ${EVAL_OUT_DIR}/original_forget/original_memory_agent_comparison.csv"
echo "Paraphrase comparison CSV: ${EVAL_OUT_DIR}/paraphrase_forget/paraphrase_memory_agent_comparison.csv"
echo "Use: tail -f logs/eval_original_memory_baseline_qwen3_8b_base_agent.log"
