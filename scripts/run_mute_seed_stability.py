#!/usr/bin/env python3
"""Execute fixed-start MUTE seed repetitions on one explicitly assigned GPU."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_mute_seed_stability import fingerprint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error("worker must be in [0, workers)")
    plan = json.loads((ROOT / "artifacts/rebuttal/stability_8x3/plan.json").read_text())
    if fingerprint(ROOT / "scripts/train_agent_unlearning.py") != plan["training_code_sha256"]:
        raise ValueError("Training code changed after protocol freeze")
    tasks = [(setting, run) for setting in plan["settings"] for run in setting["runs"] if not run["reuse_training"]]
    for index, (setting, run) in enumerate(tasks):
        if index % args.workers != args.worker:
            continue
        directory = ROOT / run["directory"]
        with (directory / ".training.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            status_path = directory / "training_status.json"
            final = ROOT / run["adapter"] / "adapter_model.safetensors"
            if status_path.exists() and json.loads(status_path.read_text())["state"] == "complete" and final.exists():
                print(f"[SKIP] {setting['setting']} seed={run['seed']}", flush=True)
                continue
            if final.exists():
                raise ValueError(f"Unverified existing checkpoint: {final}")
            for item in setting["inputs"].values():
                if fingerprint(ROOT / item["path"]) != item["sha256"]:
                    raise ValueError(f"Frozen input changed: {item['path']}")
            command = [sys.executable, *run["command"][1:]]
            environment = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4"}
            status = {"state": "running", "setting": setting["setting"], "seed": run["seed"], "sft_sha256": setting["inputs"]["sft_weights"]["sha256"], "gpu": os.getenv("CUDA_VISIBLE_DEVICES"), "start_time": time.time()}
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            print(f"[TRAIN] {setting['setting']} seed={run['seed']}", flush=True)
            with (directory / "train.log").open("a") as log:
                result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            status.update({"state": "complete" if result.returncode == 0 and final.exists() else "failed", "returncode": result.returncode, "end_time": time.time()})
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            if status["state"] != "complete":
                raise RuntimeError(f"Training failed; see {directory / 'train.log'}")
            print(f"[DONE] {setting['setting']} seed={run['seed']}", flush=True)


if __name__ == "__main__":
    main()
