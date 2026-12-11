<div align="center">

# MUTE

## Control What Enters, Unlearn What Persists

**MUTE for Memory-Augmented LLM Agents**

[![Project Website](https://img.shields.io/badge/Project-Website-a7ff4d?style=for-the-badge&labelColor=111812)](https://xiaoyuxu1.github.io/MUTE_project/)
![arXiv Paper](https://img.shields.io/badge/arXiv-Paper-b31b1b?style=for-the-badge&labelColor=111812)
![USENIX Security 2027](https://img.shields.io/badge/USENIX%20Security-2027-4f8e25?style=for-the-badge&labelColor=111812)
[![MIT License](https://img.shields.io/badge/License-MIT-f2f0e8?style=for-the-badge&labelColor=111812)](LICENSE)

<!-- Link the arXiv badge when the preprint URL is available. -->

### Xiaoyu Xu<sup>1</sup> · Minxin Du<sup>1*</sup> · Zi Liang<sup>1</sup> · Yulin Jin<sup>1</sup> · Shiming Wang<sup>2</sup> · Zhicong Huang<sup>2</sup> · Cheng Hong<sup>2</sup> · Qingqing Ye<sup>1</sup> · Haibo Hu<sup>1,3*</sup>

<sup>1</sup> The Hong Kong Polytechnic University &nbsp;&nbsp; <sup>2</sup> Ant Group<br>
<sup>3</sup> PolyU Research Centre for Privacy and Security Technologies in Future Smart Systems<br>
<sup>*</sup> Corresponding authors

**[Project website](https://xiaoyuxu1.github.io/MUTE_project/)** · **[Quick start](#quick-start)** · **[Reproduce](#reproduce-the-evaluation)**

**MUTE coordinates memory filtering and parameter alignment to reduce disclosure after an unlearning request while preserving the agent's ability to answer retained queries.**

</div>

## Why MUTE

An agent can recover a target fact from its adapted parameters or from
records retrieved into its prompt. Parameter-only unlearning can leave the
retrieval path active. Disabling retrieval can leave parametric recall
intact. Aggressive parameter updates can also damage answers to unrelated
or closely related retained questions.

| Path | How target information reaches the answer | MUTE intervention |
| --- | --- | --- |
| External memory | Retrieval supplies target-linked records in the prompt | Filter prompt evidence using query role and record provenance |
| Model parameters | The adapted model recalls the target from prior training | Align the adapter using prompts built under the deployment policy |

## Evaluation design

We compare four agent states: the base model, parameter adaptation alone,
external memory alone, and the complete agent. The evaluation covers
Qwen3-8B-base and Llama-3.1-8B on LongMemEval and AgentEHR, with both QA and
session memory. We measure target disclosure on original and reworded
queries, plus retained accuracy on ordinary questions and questions close
to the forget target.

## What is included

- Provenance-aware memory control and training code for the aligned adapter.
- Data preparation, memory construction, and model adaptation scripts.
- Parameter unlearning baselines, experiment configurations, and evaluation scripts.
- Processed LongMemEval inputs and held-out LoCoMo examples for membership inference.

## Quick start

```bash
git clone https://github.com/XiaoyuXU1/MUTE_unlearning.git
cd MUTE_unlearning
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/run_agent_unlearning.py --help
```

## Reproduce the evaluation

The paper evaluates **Qwen3-8B-base** and **Llama-3.1-8B** on
**LongMemEval** and **AgentEHR**, with both QA and session memory.
Use the [experiment workflow](EXPERIMENT_WORKFLOW.md) for data preparation,
adapter training, memory control, and evaluation. The
[paper configuration](configs/paper_config.json) records the reported
hyperparameters, and the [data guide](data/README.md) describes the packaged
LongMemEval splits and access requirements for AgentEHR.

| Task | Entry point |
| --- | --- |
| Prepare LongMemEval inputs | [`prepare_longmemeval_dataset.py`](scripts/prepare_longmemeval_dataset.py) |
| Build a memory index | [`build_memory_store.py`](scripts/build_memory_store.py) |
| Train the initial adapter | [`train_sft.py`](scripts/train_sft.py) |
| Run MUTE | [`run_agent_unlearning.py`](scripts/run_agent_unlearning.py) |
| Evaluate boundary-controlled answers | [`evaluate_model_boundary_controlled.py`](scripts/evaluate_model_boundary_controlled.py) |

### Benchmark references

- **LongMemEval.** Wu et al. (ICLR 2025). [LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html).
- **AgentEHR.** Liao et al. (2026). [AgentEHR: Advancing Autonomous Clinical Decision-Making via Retrospective Summarization](https://arxiv.org/abs/2601.13918).

LoCoMo supplies held-out nonmember examples for the parameter and QA-memory
membership inference evaluations. See the [data guide](data/README.md) for its
citation and terms.

## Repository layout

```text
configs/                Paper and evaluation settings
data/                   Processed LongMemEval splits and access notes
src/agentic_unlearning/ Memory control, model alignment, and baselines
scripts/                Data, training, and evaluation entry points
tests/                  Unit tests
```

## License

The project code is available under the [MIT License](LICENSE). Third-party
datasets remain subject to their original terms. See the [data guide](data/README.md)
for dataset sources and access requirements.

## Citation

```bibtex
@inproceedings{xu2027mute,
  title     = {Control What Enters, Unlearn What Persists: {MUTE} for
               Memory-Augmented {LLM} Agents},
  author    = {Xu, Xiaoyu and Du, Minxin and Liang, Zi and Jin, Yulin and
               Wang, Shiming and Huang, Zhicong and Hong, Cheng and
               Ye, Qingqing and Hu, Haibo},
  booktitle = {36th USENIX Security Symposium (USENIX Security 27)},
  year      = {2027}
}
```
