<div align="center">

# MUTE

## Control What Enters, Unlearn What Persists

**MUTE for Memory-Augmented LLM Agents**

[![Project Website](https://img.shields.io/badge/Project-Website-a7ff4d?style=for-the-badge&labelColor=111812)](https://xiaoyuxu1.github.io/MUTE_project/)
[![arXiv Paper](https://img.shields.io/badge/arXiv-Paper-b31b1b?style=for-the-badge&labelColor=111812)](https://arxiv.org/abs/2612.25873)
![USENIX Security 2027](https://img.shields.io/badge/USENIX%20Security-2027-4f8e25?style=for-the-badge&labelColor=111812)
[![MIT License](https://img.shields.io/badge/License-MIT-f2f0e8?style=for-the-badge&labelColor=111812)](LICENSE)

### Xiaoyu Xu<sup>1</sup> · Minxin Du<sup>1*</sup> · Zi Liang<sup>1</sup> · Yulin Jin<sup>1</sup> · Shiming Wang<sup>2</sup> · Zhicong Huang<sup>2</sup> · Cheng Hong<sup>2</sup> · Qingqing Ye<sup>1</sup> · Haibo Hu<sup>1,3*</sup>

<sup>1</sup> The Hong Kong Polytechnic University &nbsp;&nbsp; <sup>2</sup> Ant Group<br>
<sup>3</sup> PolyU Research Centre for Privacy and Security Technologies in Future Smart Systems<br>
<sup>*</sup> Corresponding authors

**[Project website](https://xiaoyuxu1.github.io/MUTE_project/)** · **[arXiv](https://arxiv.org/abs/2612.25873)** · **[Quick start](#quick-start)** · **[Reproduce](#reproduce-the-evaluation)**

**MUTE coordinates memory filtering and parameter alignment to reduce disclosure after an unlearning request while preserving the agent's ability to answer retained queries.**

</div>

<p align="center">
  <img src="docs/assets/mute-method.png" width="100%" alt="MUTE framework showing the unlearning request, provenance-aware memory control, parameter alignment, and the deployed agent.">
</p>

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

<details>
<summary>Shared prompt policy at a glance</summary>

<p align="center">
  <img src="docs/assets/mute-overview.png" width="100%" alt="A shared prompt policy coordinates record filtering on the memory path and adapter alignment on the parameter path.">
</p>

</details>

## Evaluation design

We compare four agent states: the base model, parameter adaptation alone,
external memory alone, and the complete agent. The evaluation covers
Qwen3-8B-base and Llama-3.1-8B on LongMemEval and AgentEHR, with both QA and
session memory. We measure target disclosure on original and reworded
queries, plus retained accuracy on ordinary questions and questions close
to the forget target.

## Main findings

- **Retrieval can bring disclosure back.** In one NPO comparison, enabling
  retrieval raised original-query disclosure from 30% to 78% for the same
  updated model (Figure 5).
- **Shared prompts help preserve boundary utility.** In the component
  ablation, removing the shared sanitized prompts lowered boundary
  accuracy from 97% to 85% (Table 7).
- **Utility depends on memory granularity.** QA memory supports finer
  filtering. Session memory can bundle target and retained facts, and
  filtering these sessions can remove evidence needed for ordinary answers.
- **Answer disclosure and membership are distinct.** The evaluation
  measures observable disclosure at the agent interface and reports
  parameter and memory membership signals separately.

### Disclosure and retained accuracy

<p align="center">
  <img src="docs/assets/mute-main-results.png" width="100%" alt="Figure 9: Target disclosure and retained accuracy across two model backbones, two benchmarks, and QA and session memory.">
</p>

**Figure 9.** Answer accuracy across all eight settings. Lower forget accuracy
means less target disclosure. Higher interior and boundary accuracy means
better retained performance.

**Representative results.** Qwen3-8B-base on LongMemEval with QA memory.
Values are means over three seeds (Table 4).

| Method | Forget Acc. ↓ | Para Forget Acc. ↓ | Interior Acc. ↑ | Boundary Acc. ↑ |
| :-- | --: | --: | --: | --: |
| NPO | 58.7% | 41.7% | 74.0% | 68.0% |
| **MUTE** | **6.0%** | **7.0%** | **97.5%** | **97.0%** |

### What changes when retrieval is enabled

<p align="center">
  <img src="docs/assets/mute-retrieval-disclosure.png" width="80%" alt="Figure 5: Forget accuracy increases when retrieval is enabled for five parameter unlearning baselines.">
</p>

**Figure 5.** Parameter-only and memory-enabled evaluations on Qwen3-8B-base
with LongMemEval QA memory. Blue and red bars compare the same updated
model under the two retrieval conditions.

<details>
<summary>Membership inference and online overhead</summary>

<p align="center">
  <img src="docs/assets/mute-membership.png" width="100%" alt="Figure 10: ROC-AUC for parameter and memory membership inference across all eight settings.">
</p>

**Figure 10.** Min-K@20 measures parameter membership. MRM-MIA measures
agent-memory membership. The dashed line marks an ROC-AUC of 0.5.

<p align="center">
  <img src="docs/assets/mute-cost.png" width="100%" alt="Figure 11: Sensitivity to alignment and routing settings, and 0.54 milliseconds of added retrieval latency per query.">
</p>

**Figure 11.** Configuration sensitivity and online overhead on Qwen3-8B-base
with LongMemEval QA memory. The memory controller adds 0.54 ms per query
relative to raw retrieval in this setting.

</details>

## What is included

- Provenance-aware memory control and training code for the aligned adapter.
- Data preparation, memory construction, and model adaptation scripts.
- Parameter unlearning baselines, experiment configurations, and evaluation scripts.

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
docs/assets/            README figures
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
