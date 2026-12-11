#!/usr/bin/env python3
"""Add two matched MUTE session-memory seeds using existing seeded SFT models."""
from __future__ import annotations
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def replace_option(command, option, value):
    command[command.index(option)+1]=str(value)


def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=[123,2026],required=True)
    args=p.parse_args();seed=args.seed
    out=ROOT/f"artifacts/rebuttal/multiseed/qwen3_longmemeval_original/seed_{seed}";out.mkdir(parents=True,exist_ok=True)
    # Same sanitized rows, objective, optimizer, hyperparameters, and update budget
    # as the seed-42 original-memory checkpoint. Only starting SFT seed and RNG vary.
    source=ROOT/"artifacts/agent_unlearning/ours_original_v1/stage2_train_command.sh"
    command=shlex.split(source.read_text().splitlines()[1]);command[0]=sys.executable
    checkpoint=out/"checkpoints"
    adapter=ROOT/f"artifacts/robustness/longmemeval_main/seed_{seed}/checkpoints/sft/final"
    replace_option(command,"--seed",seed);replace_option(command,"--output-dir",checkpoint);replace_option(command,"--adapter-path",adapter)
    (out/"train_command.json").write_text(json.dumps(command,indent=2)+"\n")
    cfg=json.loads((ROOT/"artifacts/rebuttal/controller_matrix/configs/qwen3_longmemeval_original.json").read_text())
    cfg["sft_adapter"]=str(adapter);cfg["mute_adapter"]=str(checkpoint/"final");cfg["output_dir"]=str(out.relative_to(ROOT));cfg["training_seed"]=seed
    # seed=42 remains the shared evaluation sampler, so all three seeds see the
    # identical 100 queries per split, independent of their training RNG.
    cfg_path=out/"evaluation_config.json";cfg_path.write_text(json.dumps(cfg,indent=2)+"\n")
    if not (checkpoint/"final/adapter_config.json").exists():
        with (out/"train.log").open("a") as f:subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    for script,extra,log in [("run_supplementary_evaluation.py",["--samples-per-suite","100"],"evaluation.log"),("score_supplementary_outputs.py",["--judge","kimi"],"score.log")]:
        with (out/log).open("a") as f:subprocess.run([sys.executable,"-u","-B",str(ROOT/"scripts"/script),"--config",str(cfg_path),"--method","mute",*extra],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(f"[DONE] original-memory seed {seed}",flush=True)


if __name__=="__main__":main()
