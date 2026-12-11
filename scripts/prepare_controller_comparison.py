#!/usr/bin/env python3
"""Materialize eight controller-only/full-MUTE configurations from saved runs."""
from __future__ import annotations
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    base=json.loads((ROOT/"configs/rebuttal_main.json").read_text())
    directory=ROOT/"artifacts/rebuttal/controller_matrix/configs";directory.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for backbone in ("qwen3","llama31"):
        for dataset in ("longmemeval","agentehr"):
            data="artifacts/unlearning_run" if dataset=="longmemeval" else "artifacts/agentehr_unlearning_run_500"
            prefix="" if dataset=="longmemeval" else "agentehr_"
            for memory in ("qa","original"):
                cfg=json.loads(json.dumps(base));label=f"{backbone}_{dataset}_{memory}"
                if backbone=="qwen3":
                    cfg["sft_adapter"]=f"artifacts/checkpoints/{prefix}qwen3_8b_sft_lora/final"
                    ours=f"artifacts/agent_unlearning/{prefix}ours_{memory}_v1"
                else:
                    root="artifacts/llama31_8b" if dataset=="longmemeval" else "artifacts/llama31_8b_agentehr"
                    cfg["base_model"]="meta-llama/Llama-3.1-8B"
                    cfg["sft_adapter"]=f"{root}/checkpoints/sft/final"
                    ours=f"{root}/agent_unlearning/ours_{memory}"
                cfg["mute_adapter"]=f"{ours}/checkpoints/final"
                cfg.update(forget_bank=f"{data}/forget_train.jsonl",retain_bank=f"{data}/retain_train.jsonl",boundary_file=f"{data}/boundary_eval.jsonl",paraphrase_file=f"{data}/forget_paraphrase_eval.jsonl")
                exposure="artifacts/dual_exposure" if dataset=="longmemeval" else "artifacts/agentehr_dual_exposure_500"
                cfg["forget_sessions_file"]=f"{exposure}/forget_sessions.jsonl"
                cfg["memory_db"]=f"artifacts/agent_memory/{prefix}memory{'_qa' if memory=='qa' else ''}.sqlite"
                cfg["generation"]["max_new_tokens"]=64 if backbone=="qwen3" and dataset=="longmemeval" else 128
                cfg["generation"]["batch_size"]=1
                cfg["judge"]="kimi";cfg["memory_eval_mode"]="param_then_memory_oracle"
                saved=json.loads((ROOT/ours/"stage1_sanitized_data/retrieval_boundary_summary.json").read_text())
                rc=saved["config"].copy();cfg["memory_prompt_format"]=rc.pop("memory_prompt_format")
                cfg["retrieval"]=rc;cfg["output_dir"]=f"artifacts/rebuttal/controller_matrix/{label}"
                for key in ("base_model","sft_adapter","mute_adapter","forget_bank","retain_bank","boundary_file","paraphrase_file","forget_sessions_file","memory_db"):
                    if not (ROOT/cfg[key]).exists():raise FileNotFoundError(cfg[key])
                path=directory/f"{label}.json";path.write_text(json.dumps(cfg,indent=2)+"\n")
                manifest.append({"setting":label,"config":str(path.relative_to(ROOT)),"new_samples_per_split":100,"methods":["controller_only","mute"],"protocol":"param_then_memory_oracle, original Kimi K2.6 judge, frozen original banks, fixed sampled queries shared by both methods"})
    (directory.parent/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":main()
