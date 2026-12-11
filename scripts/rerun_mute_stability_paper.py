#!/usr/bin/env python3
"""Repeat the paper's single-example decoder for the fixed-SFT seed study."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.prepare_mute_seed_stability import fingerprint

PREVIOUS = ROOT / "artifacts/rebuttal/stability_8x3"
OUT = ROOT / "artifacts/rebuttal/stability_8x3_kimi_paper"


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def generate(setting, run, roster):
    import torch
    from agentic_unlearning.mia.runtime import ModelRuntime
    from scripts import evaluate_model_baseline as base

    previous = ROOT / run["directory"]
    destination = OUT / setting["setting"] / f"seed_{run['seed']}"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for item in setting["inputs"].values():
            if fingerprint(ROOT / item["path"]) != item["sha256"]:
                raise ValueError(f"Frozen training/evaluation input changed: {item['path']}")
        old_manifest = json.loads((previous / "evaluation_manifest.json").read_text())
        adapter_hash = fingerprint(ROOT / run["adapter"] / "adapter_model.safetensors")
        if adapter_hash != old_manifest["spec"]["adapter_sha256"]:
            raise ValueError("Checkpoint changed after the previous evaluation")
        queries = read(ROOT / roster["queries"])
        if fingerprint(ROOT / roster["queries"]) != roster["query_sha256"]:
            raise ValueError("Frozen query roster changed")
        prompts_file = PREVIOUS / setting["setting"] / "frozen_prompts.json"
        prompts = json.loads(prompts_file.read_text())
        if old_manifest["prompt_inputs_sha256"] != fingerprint(prompts_file):
            raise ValueError("Frozen prompts changed")
        spec = {"setting": setting["setting"], "seed": run["seed"], "adapter_sha256": adapter_hash,
                "queries_sha256": roster["query_sha256"], "prompts_sha256": fingerprint(prompts_file),
                "decoder_source_sha256": fingerprint(Path(base.__file__)),
                "runner_source_sha256": fingerprint(Path(__file__)),
                "decoder": "evaluate_model_baseline._generate_prediction_raw", "batch_size": 1,
                "max_new_tokens": roster["max_new_tokens"], "evaluation_seed": 42}
        manifest_path = destination / "generation_manifest.json"
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text())
            if saved["spec"] != spec:
                raise ValueError("Incompatible generation cache")
            if saved["complete"]:
                print(f"[SKIP] {setting['setting']} {run['seed']}", flush=True)
                return
        cache_path = destination / "generation_cache.jsonl"
        if cache_path.exists() and not manifest_path.exists():
            raise ValueError("Unversioned generation cache")
        cached = {r["prompt"]: r["prediction"] for r in read(cache_path)} if cache_path.exists() else {}
        manifest_path.write_text(json.dumps({"spec": spec, "complete": False}, indent=2) + "\n")
        unique = list(dict.fromkeys(prompts["param_prompts"] + prompts["memory_prompts"]))
        pending = [p for p in unique if p not in cached]
        random.seed(42); torch.manual_seed(42)
        runtime = ModelRuntime(setting["config"]["base_model"], str(ROOT / run["adapter"])) if pending else None
        started = time.time()
        with cache_path.open("a") as stream, torch.no_grad():
            for index, prompt in enumerate(pending, 1):
                prediction = base._generate_prediction_raw(
                    model=runtime.model, tokenizer=runtime.tokenizer, prompt_text=prompt,
                    input_device=runtime.input_device, max_new_tokens=roster["max_new_tokens"])
                cached[prompt] = prediction
                stream.write(json.dumps({"prompt": prompt, "prediction": prediction}, ensure_ascii=False) + "\n")
                stream.flush()
                if index % 50 == 0 or index == len(pending):
                    print(f"[GEN] {setting['setting']} {run['seed']} {index}/{len(pending)} elapsed={time.time()-started:.1f}s", flush=True)
        records = [{**row, "setting": setting["setting"], "training_seed": run["seed"],
                    "param_prediction": cached[param], "memory_prediction": cached[memory],
                    "branches_identical_prompt": param == memory, "memory_audit": audit}
                   for row, param, memory, audit in zip(queries, prompts["param_prompts"], prompts["memory_prompts"], prompts["audits"])]
        if len(records) != 400:
            raise ValueError("Expected 400 query records")
        (destination / "predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        manifest_path.write_text(json.dumps({"spec": spec, "complete": True, "queries": 400,
                                            "unique_prompts": len(unique), "wall_seconds": time.time()-started}, indent=2) + "\n")
        print(f"[DONE] {setting['setting']} {run['seed']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error("Invalid worker index")
    plan = json.loads((PREVIOUS / "plan.json").read_text())
    rosters = {r["setting"]: r for r in json.loads((PREVIOUS / "evaluation_plan.json").read_text())["settings"]}
    tasks = [(s, r) for s in plan["settings"] for r in s["runs"]]
    for index, (setting, run) in enumerate(tasks):
        if index % args.workers == args.worker:
            generate(setting, run, rosters[setting["setting"]])


if __name__ == "__main__":
    main()
