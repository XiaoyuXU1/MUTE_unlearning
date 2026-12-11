# Data

## Included LongMemEval data

`longmemeval/processed/` contains the processed benchmark inputs used by the
paper. The split uses seed 42. The files contain no model generations, judge
decisions, checkpoints, credentials, or machine-specific paths.

- The [LongMemEval-M benchmark](https://huggingface.co/datasets/xiaowu0162/longmemeval)
  is distributed under the [upstream MIT notice](longmemeval/LICENSE).
- The parameter and QA-memory MIA splits also contain adapted nonmember
  examples from LoCoMo (Maharana et al., ACL 2024).
  [Paper](https://aclanthology.org/2024.acl-long.747/) ·
  [Dataset repository](https://github.com/snap-research/locomo).
  Those examples are subject to the upstream
  [CC BY-NC 4.0 license](https://github.com/snap-research/locomo/blob/main/LICENSE.txt).
  They were formatted and paired with LongMemEval examples to construct the
  evaluation inputs.

| File | Rows | Purpose |
|---|---:|---|
| `questions.jsonl` | 500 | All labeled forget/interior/boundary queries |
| `parameter_train.jsonl` | 500 | Shuffled SFT adaptation set |
| `forget_train.jsonl` | 200 | Parameter-unlearning forget set |
| `retain_train.jsonl` | 300 | Interior and boundary retain set |
| `forget_eval.jsonl` | 200 | Original-query disclosure evaluation |
| `forget_paraphrases.jsonl` | 400 | Two fixed paraphrases per forget query |
| `interior_eval.jsonl` | 200 | Interior retained-utility evaluation |
| `boundary_eval.jsonl` | 100 | Boundary retained-utility evaluation |
| `forget_qa_provenance.jsonl` | 200 | Target-linked QA-memory identifiers |
| `mia/splits/*.jsonl` | varies | Fixed parameter, QA-memory, and session-memory MIA candidates |

`manifest.json` records row counts, source information, and SHA-256 checksums.
The MIA files contain candidate inputs and membership labels required to run the
reported attacks; they do not contain attack scores or results.

## Full memory corpora

The full 2.75-GB LongMemEval-M source is not duplicated. Download it on Hugging Face and run
`scripts/prepare_longmemeval_dataset.py` to create the session-memory files:

```text
data/longmemeval/
├── raw/longmemeval_m
├── historical_sessions.jsonl
└── questions.jsonl
```

The processed 500-query release can build the QA-memory store directly; the
full source is required only to reconstruct session memory or regenerate the
split from scratch.

## AgentEHR

AgentEHR is derived from credentialed clinical data. Neither its raw nor
processed patient records are redistributed. Authorized users should place the
source under `data/agentehr/raw/MIMICIVAgentBench/` and run
`scripts/prepare_agentehr_dataset.py` under the original access agreement.
