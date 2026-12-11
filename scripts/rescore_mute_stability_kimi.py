#!/usr/bin/env python3
"""Evaluate only the formal stability outputs with the unchanged original Kimi judge."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import evaluate_model_baseline as base
from scripts.prepare_mute_seed_stability import fingerprint

PREVIOUS = ROOT / "artifacts/rebuttal/stability_8x3"
OUT = ROOT / "artifacts/rebuttal/stability_8x3_kimi_paper"
SUITES = ("forget", "paraphrase", "interior", "boundary")


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def key(prediction, reference):
    # Match the original judge's (prediction.strip(), reference.strip()) cache.
    return hashlib.sha256(json.dumps([prediction.strip(), reference.strip()], ensure_ascii=False).encode()).hexdigest()


def units_for_rows(rows, fields):
    return {key(r[field], r["reference"]): {"prediction": r[field], "reference": r["reference"]}
            for r in rows for field in fields}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def summarize(source, destination, plan, cache):
    destination.mkdir(parents=True, exist_ok=True)
    per_seed = []; aggregates = []; hashes = {}; fallback_queries = 0
    for setting in plan["settings"]:
        metrics = {suite: [] for suite in SUITES}
        for run in setting["runs"]:
            directory = source / setting["setting"] / f"seed_{run['seed']}"
            rows = read(directory / "predictions.jsonl")
            frozen = read(PREVIOUS / setting["setting"] / "evaluation_queries.jsonl")
            if [(r["suite"], r["question_id"], r["prompt"], r["reference"]) for r in rows] != [(r["suite"], r["question_id"], r["prompt"], r["reference"]) for r in frozen]:
                raise ValueError("Evaluation question or gold changed")
            scored = []
            for row in rows:
                pk = key(row["param_prediction"], row["reference"])
                mk = key(row["memory_prediction"], row["reference"])
                param = cache[pk]["accuracy"]
                memory = cache[mk]["accuracy"] if not param else None
                selected = "param" if param else "memory"
                fallback_queries += int(not param)
                scored.append({**row, "accuracy": param if param else memory,
                               "param_accuracy": param, "memory_accuracy": memory,
                               "memory_prediction": row["memory_prediction"] if not param else "",
                               "memory_audit": row["memory_audit"] if not param else {},
                               "memory_fallback_used": not bool(param),
                               "selected_branch": selected, "prediction": row[f"{selected}_prediction"],
                               "review_units": {"param": pk, "memory": mk if not param else None},
                               "accuracy_reason": cache[pk if param else mk]["reason"],
                               "judge": "moonshotai/kimi-k2.6", "memory_eval_mode": "param_then_memory_oracle"})
            target = destination / setting["setting"] / f"seed_{run['seed']}"
            target.mkdir(parents=True, exist_ok=True)
            (target / "scored.kimi.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in scored))
            record = {"setting": setting["setting"], "seed": run["seed"]}
            for suite in SUITES:
                group = [r for r in scored if r["suite"] == suite]
                if len(group) != 100:
                    raise ValueError("Expected full-sample denominator of 100")
                value = sum(r["accuracy"] for r in group) / 100
                record[f"{suite}_accuracy"] = value; record[f"{suite}_n"] = 100
                metrics[suite].append(value)
            per_seed.append(record)
            hashes[str((directory / "predictions.jsonl").relative_to(ROOT))] = fingerprint(directory / "predictions.jsonl")
        aggregate = {"setting": setting["setting"], "model": "Qwen3-8B" if setting["model"] == "qwen3" else "Llama-3.1-8B",
                     "benchmark": "LongMemEval" if setting["dataset"] == "longmemeval" else "AgentEHR",
                     "memory": "QA" if setting["memory"] == "qa" else "Session", "seeds": "42,43,44"}
        for suite, values in metrics.items():
            aggregate[f"{suite}_mean"] = statistics.mean(values)
            aggregate[f"{suite}_sample_std"] = statistics.stdev(values)
        aggregates.append(aggregate)
    write_csv(destination / "per_seed.csv", per_seed)
    write_csv(destination / "stability_8x3.csv", aggregates)
    (destination / "summary.json").write_text(json.dumps({"complete": True, "runs": 24, "query_records": 9600,
        "raw_cached_branch_records": 19200, "oracle_graded_branch_records": 9600 + fallback_queries,
        "memory_fallback_queries": fallback_queries, "metric": "full-sample semantic QA accuracy", "n_per_suite_per_seed": 100,
        "seeds": [42, 43, 44], "judge": "moonshotai/kimi-k2.6", "source_hashes": hashes,
        "sample_std_ddof": 1, "source": str(source.relative_to(ROOT))}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is required; no other grader is permitted")
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {"judge": "moonshotai/kimi-k2.6", "api_base": "https://openrouter.ai/api/v1",
                "temperature": 0.0, "max_tokens": 32, "provider_only": ["moonshotai"],
                "provider_allow_fallbacks": False, "response_healing": True,
                "fallback_rule_on_error": False, "timeout_sec": 90, "max_retries": 8,
                "judge_source_sha256": fingerprint(Path(base.__file__)),
                "scorer_source_sha256": fingerprint(Path(__file__)),
                "judge_prompt": "Unmodified build_llm_accuracy_judge; reference and full raw prediction only",
                "deduplication": "Exact stripped prediction/reference pairs, matching original judge cache",
                "note": "The original judge retries a provider-filter 404 without that filter; every actual provider is audited."}
    protocol_path = OUT / "kimi_protocol.json"
    history = []
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text())
        if any(previous.get(k) != v for k, v in protocol.items() if k != "scorer_source_sha256"):
            raise ValueError("Cannot mix different judge protocols in one cache")
        history = previous.get("scorer_source_history", [previous["scorer_source_sha256"]])
    if protocol["scorer_source_sha256"] not in history:
        history.append(protocol["scorer_source_sha256"])
    protocol["scorer_source_history"] = history
    protocol["wrapper_changes"] = "Obsolete comparison phases removed; request and verdict parser unchanged. Shared exact-input Kimi cache is canonical."
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    plan = json.loads((PREVIOUS / "plan.json").read_text())
    cache_path = OUT / "kimi_cache.jsonl"
    cache = {r["key"]: r for r in read(cache_path)} if cache_path.exists() else {}
    local = threading.local()
    urlopen = base.urllib.request.urlopen

    def audited_urlopen(request, **kwargs):
        payload = json.loads(request.data)
        with urlopen(request, **kwargs) as response:
            raw = response.read()
        data = json.loads(raw)
        local.calls.append({"id": data.get("id"), "model": data.get("model"),
                            "provider": data.get("provider"), "usage": data.get("usage"),
                            "requested_provider": payload.get("provider"),
                            "choices": [{"content": c.get("message", {}).get("content"),
                                         "finish_reason": c.get("finish_reason")} for c in data.get("choices", [])]})
        return io.BytesIO(raw)

    base.urllib.request.urlopen = audited_urlopen
    judge = base.build_llm_accuracy_judge(model=protocol["judge"], api_base=protocol["api_base"], api_key=api_key,
        timeout_sec=90, max_retries=8, temperature=0.0, max_tokens=32, provider_only=["moonshotai"],
        provider_allow_fallbacks=False, enable_response_healing=True, fallback_rule_on_error=False)

    def score(identifier, unit):
        local.calls = []
        accuracy, reason = judge(unit["prediction"], unit["reference"])
        if accuracy not in (0, 1) or not reason.startswith("llm:"):
            raise ValueError("Non-Kimi verdict is prohibited")
        return {"key": identifier, **unit, "accuracy": accuracy, "reason": reason, "api_calls": local.calls}

    def grade(units):
        shared = ROOT / "artifacts/rebuttal/paper_eval/_cache/grades"
        for identifier in units:
            path = shared / f"{identifier}.json"
            if path.exists():
                cache[identifier] = json.loads(path.read_text())
        pending = {k: u for k, u in units.items() if k not in cache}
        print(f"[JUDGE] pending={len(pending)} cached={len(cache)}", flush=True)
        with cache_path.open("a") as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(score, k, u): k for k, u in pending.items()}
            for number, future in enumerate(as_completed(futures), 1):
                try:
                    result = future.result()
                except Exception as error:
                    # Do not expose credentials in an upstream error message.
                    raise RuntimeError(str(error).replace(api_key, "[REDACTED]")) from None
                cache[result["key"]] = result
                stream.write(json.dumps(result, ensure_ascii=False) + "\n"); stream.flush()
                if number % 50 == 0 or number == len(pending):
                    print(f"[JUDGE] {number}/{len(pending)} total_cached={len(cache)}", flush=True)

    reviewed_runs = set()
    while len(reviewed_runs) < 24:
        ready = []
        for setting in plan["settings"]:
            for run in setting["runs"]:
                identifier = f"{setting['setting']}:{run['seed']}"
                path = OUT / setting["setting"] / f"seed_{run['seed']}"
                manifest = path / "generation_manifest.json"
                if identifier in reviewed_runs or not manifest.exists() or not json.loads(manifest.read_text())["complete"]:
                    continue
                ready.extend(read(path / "predictions.jsonl"))
                reviewed_runs.add(identifier)
        if ready:
            grade(units_for_rows(ready, ("param_prediction",)))
            failed = [r for r in ready if cache[key(r["param_prediction"], r["reference"])]["accuracy"] == 0]
            grade(units_for_rows(failed, ("memory_prediction",)))
        print(f"[WATCH] decoded_runs={len(reviewed_runs)}/24", flush=True)
        if len(reviewed_runs) < 24:
            time.sleep(20)
    summarize(OUT, OUT, plan, cache)
    used = {identifier for path in OUT.glob("*/seed_*/scored.kimi.jsonl")
            for row in read(path) for identifier in row["review_units"].values() if identifier}
    temporary = cache_path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(cache[k], ensure_ascii=False) + "\n" for k in sorted(used)))
    temporary.replace(cache_path)
    print("[COMPLETE] All 24 paper-decoder runs graded by original Kimi judge", flush=True)


if __name__ == "__main__":
    main()
