#!/usr/bin/env python3
"""Freeze the eight main-paper MUTE training settings for stage-2 seed repeats."""
from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/rebuttal/stability_8x3"


def fingerprint(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def option(command, name):
    return command[command.index(name) + 1]


def training_repeat(command, seed, output_dir):
    repeated = list(command)
    repeated[repeated.index("--seed") + 1] = str(seed)
    repeated[repeated.index("--output-dir") + 1] = str(output_dir)
    return repeated


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    settings = []
    for model in ("qwen3", "llama31"):
        for dataset in ("longmemeval", "agentehr"):
            for memory in ("qa", "original"):
                setting = f"{model}_{dataset}_{memory}"
                config_path = ROOT / f"artifacts/rebuttal/controller_matrix/configs/{setting}.json"
                config = json.loads(config_path.read_text())
                original_run = (ROOT / config["mute_adapter"]).parents[1]
                source = original_run / "stage2_train_command.sh"
                command = shlex.split(source.read_text().splitlines()[1])
                original_command = list(command)
                if option(command, "--seed") != "42":
                    raise ValueError(f"Original seed is not 42: {setting}")
                if (ROOT / option(command, "--adapter-path")).resolve() != (ROOT / config["sft_adapter"]).resolve():
                    raise ValueError(f"SFT start mismatch: {setting}")
                relocations = {}
                for flag in ("--forget-file", "--retain-file"):
                    old = option(command, flag)
                    if not (ROOT / old).exists():
                        current = original_run / "stage1_sanitized_data" / Path(old).name
                        if not current.exists():
                            raise FileNotFoundError(old)
                        command[command.index(flag) + 1] = str(current)
                        relocations[old] = str(current)
                inputs = {name: option(command, name) for name in ("--forget-file", "--retain-file", "--eval-file")}
                inputs.update({name: config[name] for name in ("forget_bank", "retain_bank", "boundary_file", "paraphrase_file", "forget_sessions_file", "memory_db")})
                inputs["sft_weights"] = str(Path(config["sft_adapter"]) / "adapter_model.safetensors")
                inputs["sft_config"] = str(Path(config["sft_adapter"]) / "adapter_config.json")
                hashes = {name: {"path": value, "sha256": fingerprint(ROOT / value)} for name, value in inputs.items()}
                runs = []
                for seed in (42, 43, 44):
                    directory = OUT / setting / f"seed_{seed}"
                    directory.mkdir(parents=True, exist_ok=True)
                    train = training_repeat(command, seed, directory / "checkpoints")
                    reuse = seed == 42 and not relocations
                    adapter = config["mute_adapter"] if reuse else str(directory / "checkpoints/final")
                    runs.append({"seed": seed, "directory": str(directory.relative_to(ROOT)), "adapter": adapter, "reuse_training": reuse, "command": train})
                settings.append({"setting": setting, "model": model, "dataset": dataset, "memory": memory, "config": config, "original_training_command": original_command, "training_input_path_relocations": relocations, "source_training_command": str(source.relative_to(ROOT)), "source_sha256": fingerprint(source), "inputs": hashes, "runs": runs})
    count = sum(not run["reuse_training"] for setting in settings for run in setting["runs"])
    manifest = {"scope": "Stage-2 MUTE unlearning RNG only; same existing LoRA-SFT start per setting.", "seeds": [42, 43, 44], "training_code_sha256": fingerprint(ROOT / "scripts/train_agent_unlearning.py"), "historical_session_seeds_reused": False, "historical_session_exclusion": "Seeds 123/2026 started from different SFT adapters.", "new_training_runs": count, "evaluation_and_judge_selection": "Recorded separately in evaluation_plan.json and scoring_decision.json", "settings": settings}
    destination = OUT / "plan.json"
    if destination.exists() and json.loads(destination.read_text()) != manifest:
        raise ValueError("Refusing to overwrite a different frozen stability plan")
    for setting in settings:
        for run in setting["runs"]:
            (ROOT / run["directory"] / "train_command.json").write_text(json.dumps(run["command"], indent=2) + "\n")
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"settings": len(settings), "seeds": manifest["seeds"], "new_training_runs": count, "plan": str(destination.relative_to(ROOT))}))


if __name__ == "__main__":
    main()
