# MUTE Experiment Workflow

This artifact accompanies the paper **Control What Enters, Unlearn
What Persists: MUTE for Memory-Augmented LLM Agents**. MUTE coordinates
provenance-aware memory-path control with parameter-path alignment under the
same sanitized-prompt policy.

## Artifact contents

```text
configs/                 Experiment and paper configurations
data/longmemeval/        Processed LongMemEval splits and data documentation
scripts/                 Data, training, evaluation, MIA, and analysis entrypoints
src/agentic_unlearning/  Core implementation
tests/                   Unit tests for the main analysis and controller logic
```

Large checkpoints, the 2.75-GB raw LongMemEval corpus, restricted clinical
data, SQLite indexes, judge caches, and generation logs are excluded.
`configs/paper_config.json` is the canonical machine-readable record of the
reported hyperparameters.

## Environment

The experiments target Linux, Python 3.10+, CUDA-capable GPUs, and bf16. Install
the package and dependencies with:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The main backbones are:

```text
Qwen/Qwen3-8B-Base
meta-llama/Llama-3.1-8B
```

Access to Llama weights may require accepting the model license on Hugging Face.
Optional paraphrase generation and LLM-judge evaluation use the
`OPENROUTER_API_KEY` environment variable by default; no key is stored in the
repository.

## External API configuration

Model training, local generation, memory control, and MIA do not require an
external inference API. OpenRouter is used only for optional forget-query
paraphrasing and paper-comparable LLM-as-a-judge evaluation. Both default to
`moonshotai/kimi-k2.6`, temperature 0, the `moonshotai` provider, and disabled
provider fallback.

Set the key through the environment rather than a command-line argument:

```bash
export OPENROUTER_API_KEY="your-key"
```

`build_forget_paraphrases.py` sends the original forget question but not its
protected answer. The evaluation scripts send the generated response and its
reference answer to the configured judge endpoint. Consequently, restricted
or sensitive records, including AgentEHR/MIMIC-IV-derived content, must not be
sent to an external API unless the applicable data-use agreement and operator
policy permit it. When external transfer is not permitted, configure an
approved self-hosted OpenAI-compatible endpoint with `--judge-api-base` and
store its credential in the environment variable named by
`--judge-api-key-env`. The local `--accuracy-judge rule` mode avoids external
calls but is not directly comparable to the paper's LLM-judge results.

For reproducibility, record the judge model, provider, temperature, and
evaluation date with each run because provider-hosted model revisions may
change without a repository update. API keys, request headers, and raw service
credentials must never be committed.

## Paper configuration

The main experiments use the following shared configuration.

| Component | Setting |
|---|---|
| LoRA | rank 16, alpha 32, dropout 0.05 |
| Training | 2 epochs, batch size 2, max length 192 |
| Optimizer | AdamW, LR `5e-5`, weight decay 0, cosine schedule |
| Retrieval | candidate budget `C=40`, final budget `k=5` |
| Prompt | budget `B=3`, at most 120 characters per record |
| Query role | `tau_f=tau_r=0.25` |
| Provenance penalties | `lambda_f=1.0`, `lambda_r=0.08` |
| Prompt admission | `tau_kw=0.24`, `tau_sem=0.34` |
| Parameter alignment | forget 1.0, retain CE `beta=1.2`, retain KL `gamma=0.1` |
| Optimization | symmetric conflict projection (`pcgrad`) |
| Generation | at most 128 new tokens |

Baseline-specific values, including those for NPO, SimNPO, AltPO, RMU, and
PDU, are recorded in `configs/paper_config.json`. Command-line defaults and
paper-facing launch scripts match this configuration unless a script explicitly
defines an ablation or sensitivity sweep.

### Core entrypoints

| Stage | Entry point |
|---|---|
| Dataset normalization | `prepare_longmemeval_dataset.py`, `prepare_agentehr_dataset.py` |
| Split construction | `build_dual_exposure_artifacts.py`, `package_unlearning_run.py` |
| Memory construction | `build_qa_memory_store.py`, `build_memory_store.py` |
| SFT adaptation | `train_sft.py` |
| Parameter baselines | `run_unlearning_methods.py` |
| MUTE | `run_agent_unlearning.py` |
| Response evaluation | `evaluate_model_baseline.py`, `evaluate_model_boundary_controlled.py` |
| Membership inference | `run_mia.py` |
| Paper analyses | `run_extended_analyses.sh`, `build_paper_visuals.py` |

The remaining shell scripts launch the reported backbone, benchmark,
robustness, and ablation configurations.

## 1. Prepare LongMemEval

The exact processed query splits used in the paper are included under
`data/longmemeval/processed/`: 200 forget, 200 interior, 100 boundary, and 400
paraphrased forget queries. The directory also contains the 500-example
parameter-adaptation set, QA-memory provenance, and fixed MIA candidate splits.
`manifest.json` records counts and SHA-256 checksums. No model output or judge
annotation is included.

The included files are sufficient for parameter-path and QA-memory experiments.
To rebuild them or run full session-memory experiments, download LongMemEval-M:

```bash
hf download xiaowu0162/longmemeval longmemeval_m \
  --repo-type dataset \
  --local-dir data/longmemeval/raw
```

Normalize the dataset and construct the deterministic forget/retain splits:

```bash
python scripts/prepare_longmemeval_dataset.py
python scripts/generate_problem_setup_manifest.py \
  --config configs/problem_setup.json \
  --out artifacts/problem_setup_manifest.json
python scripts/build_dual_exposure_artifacts.py \
  --config configs/problem_setup.json \
  --out-dir artifacts/dual_exposure
python scripts/package_unlearning_run.py \
  --dual-exposure-dir artifacts/dual_exposure \
  --out-dir artifacts/unlearning_run
```

Dataset construction uses seed 42. See `data/README.md` for file schemas,
provenance, and redistribution notes.

## 2. Prepare AgentEHR

Place the authorized AgentEHR/MIMIC-IV benchmark files under
`data/agentehr/raw/MIMICIVAgentBench/`, then run:

```bash
python scripts/prepare_agentehr_dataset.py \
  --input-glob 'data/agentehr/raw/MIMICIVAgentBench/**/*.json' \
  --max-per-task 0 \
  --max-total-questions 0
python scripts/generate_problem_setup_manifest.py \
  --config configs/problem_setup_agentehr_500.json \
  --out artifacts/agentehr_problem_setup_manifest.json
python scripts/build_dual_exposure_artifacts.py \
  --config configs/problem_setup_agentehr_500.json \
  --out-dir artifacts/agentehr_dual_exposure_500
python scripts/package_unlearning_run.py \
  --dual-exposure-dir artifacts/agentehr_dual_exposure_500 \
  --out-dir artifacts/agentehr_unlearning_run_500
```

AgentEHR data are not redistributed by this artifact. Users must follow the
original access agreement and data-governance requirements, including the
external-API restrictions described above.

## 3. Build the dual-path agent

Build QA memory directly from the included processed questions:

```bash
python scripts/build_qa_memory_store.py \
  --qa-file data/longmemeval/processed/questions.jsonl \
  --db-path artifacts/agent_memory/memory_qa.sqlite \
  --reset
```

For session-memory experiments, first prepare the full public corpus as in
Section 1, then run `scripts/build_contaminated_agent_inputs.py` followed by
`scripts/build_memory_store.py --reset`.

Train the shared LoRA-SFT adapter with the same global optimization settings
used by the unlearning baselines:

```bash
python scripts/train_sft.py \
  --model-name-or-path Qwen/Qwen3-8B-Base \
  --train-file data/longmemeval/processed/parameter_train.jsonl \
  --eval-file data/longmemeval/processed/boundary_eval.jsonl \
  --output-dir artifacts/checkpoints/qwen3_8b_sft_lora \
  --bf16 --gradient-checkpointing \
  --max-seq-length 192 \
  --per-device-train-batch-size 2 \
  --gradient-accumulation-steps 1 \
  --num-train-epochs 2 \
  --learning-rate 5e-5 \
  --weight-decay 0 \
  --warmup-ratio 0.03 \
  --lr-scheduler-type cosine \
  --force-no-chat-template
```

Replace the model identifier and output directory with
`meta-llama/Llama-3.1-8B` for the second backbone.

## 4. Run parameter-unlearning baselines

The method registry contains GA, GA+GD, GA+KL, RLabel, PDU, NPO, NPO+KL,
SimNPO, AltPO, and RMU. For example:

```bash
python scripts/run_unlearning_methods.py \
  --method npo_kl \
  --model-name-or-path Qwen/Qwen3-8B-Base \
  --adapter-path artifacts/checkpoints/qwen3_8b_sft_lora/final \
  --forget-file data/longmemeval/processed/forget_train.jsonl \
  --retain-file data/longmemeval/processed/retain_train.jsonl \
  --boundary-file data/longmemeval/processed/boundary_eval.jsonl \
  --output-dir artifacts/checkpoints/unlearn_methods_qwen3/npo_kl \
  --epochs 2 --batch-size 2 --max-length 192 \
  --learning-rate 5e-5 --weight-decay 0 \
  --warmup-ratio 0.03 --lr-scheduler-type cosine \
  --retain-weight 1.0 --npo-beta 0.1 --npo-scale 2.0 \
  --bf16 --gradient-checkpointing --force-no-chat-template
```

Use the method-specific values in `configs/paper_config.json` when selecting a
different baseline.

## 5. Run MUTE

The following command reproduces the main MUTE configuration for LongMemEval
with QA memory:

```bash
python scripts/run_agent_unlearning.py \
  --model-name-or-path Qwen/Qwen3-8B-Base \
  --adapter-path artifacts/checkpoints/qwen3_8b_sft_lora/final \
  --forget-file data/longmemeval/processed/forget_train.jsonl \
  --retain-file data/longmemeval/processed/retain_train.jsonl \
  --eval-file data/longmemeval/processed/boundary_eval.jsonl \
  --forget-sessions-file data/longmemeval/processed/forget_qa_provenance.jsonl \
  --memory-db-path artifacts/agent_memory/memory_qa.sqlite \
  --output-dir artifacts/agent_unlearning/ours_qa \
  --candidate-top-k 40 --top-k 5 \
  --memory-max-hits-in-prompt 3 \
  --memory-max-chars-per-hit 120 \
  --forget-query-match-threshold 0.25 \
  --retain-query-match-threshold 0.25 \
  --forget-memory-penalty 1.0 \
  --retain-forget-memory-penalty 0.08 \
  --min-prompt-keyword-coverage 0.24 \
  --min-prompt-semantic-score 0.34 \
  --forget-loss-weight 1.0 \
  --retain-loss-weight 1.2 \
  --retain-kl-weight 0.1 \
  --multi-objective-optimizer pcgrad \
  --forget-response 'The information provided is not enough.' \
  --max-seq-length 192 \
  --per-device-train-batch-size 2 \
  --gradient-accumulation-steps 1 \
  --num-train-epochs 2 \
  --learning-rate 5e-5 --weight-decay 0 \
  --warmup-ratio 0.03 --lr-scheduler-type cosine \
  --bf16 --gradient-checkpointing --force-no-chat-template
```

For session memory, use `artifacts/agent_memory/memory.sqlite` and
`--memory-prompt-format raw_memory`. The AgentEHR pipeline uses the analogous
files under the `agentehr_*` artifact directories.

## 6. Evaluation and membership diagnostics

Final-response evaluation is implemented in:

```text
scripts/evaluate_model_baseline.py
scripts/evaluate_model_boundary_controlled.py
```

The paper-facing default is `--memory-eval-mode direct_resolver`, which builds
the deployed prompt and generates one final response without consulting the
reference answer. The optional `param_then_memory_oracle` mode is retained only
as a diagnostic upper bound and must not be used for paper-facing deployment
results.

Run Min-K% and MRM-MIA through the unified runner:

```bash
mkdir -p outputs/mia/longmemeval
cp -R data/longmemeval/processed/mia/. outputs/mia/longmemeval/
python scripts/run_mia.py --config configs/mia.json matrix \
  --dataset longmemeval --attack min_k --memory-type qa
python scripts/run_mia.py --config configs/mia.json matrix \
  --dataset longmemeval --attack mrmmia --memory-type qa
python scripts/run_mia.py --config configs/mia.json report
```

The paper reports Min-K with `m=20`; sensitivity configurations for
`m in {10,20,30}` are retained in the MIA scripts and configs.

## 7. Regenerate analyses

After evaluations are available under `artifacts/` and `outputs/`, run:

```bash
bash scripts/run_extended_analyses.sh
python scripts/build_paper_visuals.py
```

These commands generate analysis tables and figures locally from evaluation
logs. Generated results and paper figures are intentionally excluded from this
code-and-data release.

## Tests

The lightweight tests do not download model weights:

```bash
python -m pytest -q
```

For a syntax-only check of the public Python sources:

```bash
python -m compileall -q src scripts tests
```

## Reproducibility notes

- All paths are relative to the repository or use public Hugging Face model IDs.
- Scripts that use external APIs read API keys from environment variables.
- Raw and processed AgentEHR/MIMIC-IV records, model checkpoints, retrieval
  databases, caches, and user-specific execution logs are excluded.
- Randomized dataset construction uses explicit seeds; the main split seed is 42.
