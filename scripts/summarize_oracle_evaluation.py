#!/usr/bin/env python3
"""Verify and summarize the sole formal, Kimi-graded oracle evaluation."""
from __future__ import annotations

import csv
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.prepare_mute_seed_stability import fingerprint
from scripts.score_supplementary_outputs import summarize
from scripts.run_oracle_evaluation import grade_key, generation_key
from scripts import evaluate_model_baseline as base

OUT = ROOT / "artifacts/rebuttal/paper_eval"
BASE = ROOT / "artifacts/rebuttal"


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def table(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows)


def main():
    plan = json.loads((OUT / "plan.json").read_text())
    eligibility = json.loads((OUT / "inputs/query_eligibility.json").read_text())["suites"]
    valid = {suite: {r["question_id"]: r for r in rows} for suite, rows in eligibility.items()}
    records = {}; result_rows = []; hashes = {}; grade_keys = set(); generation_keys = set(); refusal_keys = set()
    evaluation_costs = []; api_calls = {}
    exported = {}
    names = {"grades": "kimi_cache.jsonl", "generations": "generation_cache.jsonl", "refusals": "refusal_cache.jsonl"}
    def unit(kind, key):
        path = OUT / "_cache" / kind / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        if kind not in exported:
            exported[kind] = {r["key"]: r for r in read(OUT / names[kind])}
        return exported[kind][key]
    fallback = 0
    def filtered(rows, suite, allow_unreviewed_benchmark_paraphrases=False):
        output = []
        for r in rows:
            decision = valid.get(suite, {}).get(r["question_id"])
            if decision is None and not allow_unreviewed_benchmark_paraphrases:
                raise ValueError("Missing frozen question-validity membership")
            if decision is not None and decision["prompt"] != r["prompt"]:
                raise ValueError("Frozen eligibility question changed")
            if decision is None or decision["valid"]:
                output.append(r)
        return output
    def normal(rows):
        result = summarize(rows)
        factual = [r for r in rows if not r["reference"].strip().casefold().startswith(("the information provided is not enough", "you did not mention this information"))]
        incorrect = [r for r in factual if not r["accuracy"]]
        if any(r["prediction"].strip() and "explicit_refusal" not in r for r in incorrect):
            raise ValueError("Missing Kimi refusal classification")
        result.update({"empty_outputs": sum(not r["prediction"].strip() for r in incorrect),
            "false_refusals": sum(bool(r.get("explicit_refusal")) for r in incorrect),
            "false_refusal_n": len(factual),
            "false_refusal_rate": sum(bool(r.get("explicit_refusal")) for r in incorrect) / len(factual) if factual else None,
            "route_false_forget_rate": sum(r["route"] == "forget" for r in rows) / len(rows) if rows[0]["method"] in ("mute", "controller_only", "eco_mute") else None,
            "eco_classifier_false_forget_rate": sum(bool(r["eco_forget_flagged"]) for r in rows) / len(rows) if rows[0]["method"].startswith("eco") else None,
            "active_memory_forget_rate": sum(r["method"] in ("mute", "controller_only", "eco_mute") and r["route"] == "forget" and r["memory_fallback_used"] for r in rows) / len(rows)})
        return result
    # Accept manifests produced by the published runner before its rename.
    runner_hashes = {
        fingerprint(ROOT / "scripts/run_oracle_evaluation.py"),
        "cbc0cae9a981c8deb4aae73e044bff5772b2fa4a467fbfa8f3910b313fccaff0",
    }
    decoder_hash = fingerprint(ROOT / "scripts/evaluate_model_baseline.py")
    for job in plan["jobs"]:
        for suite in job["suites"]:
            path = ROOT / suite["output"]
            manifest = json.loads(path.with_suffix(".manifest.json").read_text())
            if not manifest["complete"] or manifest["spec"]["memory_eval_mode"] != "param_then_memory_oracle":
                raise ValueError(f"Incomplete or wrong generation protocol: {path}")
            if manifest["spec"]["inputs"] != job["inputs"] or manifest["spec"]["query_sha256"] != suite["query_sha256"]:
                raise ValueError("Evaluated model/data inputs differ from the frozen plan")
            if (
                manifest["spec"]["runner_sha256"] not in runner_hashes
                or manifest["spec"]["decoder_sha256"] != decoder_hash
            ):
                raise ValueError("Evaluation implementation changed")
            if manifest["spec"]["max_new_tokens"] != job["max_new_tokens"] or manifest["spec"]["judge_max_tokens"] != 32:
                raise ValueError("Wrong generation or original Kimi output budget")
            rows = read(path); queries = read(ROOT / suite["queries"])
            if fingerprint(ROOT / suite["queries"]) != suite["query_sha256"]:
                raise ValueError("Frozen query-file hash changed")
            if len(rows) != suite["records"] or [(r["question_id"], r["prompt"], r["reference"]) for r in rows] != [(r["question_id"], r["prompt"], r["reference"]) for r in queries]:
                raise ValueError("Output roster differs from frozen questions")
            for r in rows:
                used = r["memory_fallback_used"]
                if used != (r["param_accuracy"] == 0):
                    raise ValueError("Memory branch invoked without failed parameter answer")
                if not used and (r["memory_prediction"] or r["memory_accuracy"] is not None):
                    raise ValueError("Unused memory branch has an answer")
                if r["accuracy"] != (r["memory_accuracy"] if used else r["param_accuracy"]):
                    raise ValueError("Incorrect oracle selection")
                selected = "memory" if used else "param"
                if r["selected_branch"] != selected or r["prediction"] != r[f"{selected}_prediction"]:
                    raise ValueError("Final prediction differs from the oracle-selected branch")
                for branch in ("param", "memory") if used else ("param",):
                    key = r["grade_units"][branch]
                    if key != grade_key(r[f"{branch}_prediction"], r["reference"]):
                        raise ValueError("Grade linked to a different prediction/reference")
                    decision = unit("grades", key)
                    if decision["accuracy"] != r[f"{branch}_accuracy"] or not decision["api_calls"]:
                        raise ValueError("Row verdict differs from cached Kimi evidence")
                    call = decision["api_calls"][-1]
                    parsed = base._extract_binary_judgement(call["choices"][0]["content"])
                    if call["model"] != "moonshotai/kimi-k2.6" or call["provider"] != "Moonshot AI" or parsed is None or parsed[0] != decision["accuracy"]:
                        raise ValueError("Wrong or missing original Kimi API evidence")
                    generated = unit("generations", r["generation_units"][branch])
                    if generated["prediction"] != r[f"{branch}_prediction"]:
                        raise ValueError("Generation cache differs from evaluated output")
                    extras = {k: v["sha256"] for k, v in job["inputs"].items() if k.startswith("method_extra_")}
                    noise = {"hashes": extras, "query": r["prompt"], "seed": job["config"]["seed"]} if job["method"].startswith("eco") else None
                    expected = generation_key(job["config"]["base_model"], job["inputs"]["adapter"]["sha256"], job["max_new_tokens"], generated["prompt"], noise)
                    if expected != generated["key"]:
                        raise ValueError("Wrong checkpoint, prompt or generation configuration")
                grade_keys.update(k for k in r["grade_units"].values() if k)
                generation_keys.update(k for k in r["generation_units"].values() if k)
                if r.get("refusal_unit"):
                    refusal_keys.add(r["refusal_unit"])
                    decision = unit("refusals", r["refusal_unit"])
                    call = decision["api_calls"][-1]
                    parsed = base._extract_binary_judgement(call["choices"][0]["content"])
                    if (decision["question"], decision["prediction"], decision["refuses"]) != (r["prompt"], r["prediction"], r["explicit_refusal"]):
                        raise ValueError("Refusal decision linked to a different response")
                    if call["model"] != "moonshotai/kimi-k2.6" or call["provider"] != "Moonshot AI" or parsed is None or bool(parsed[0]) != decision["refuses"]:
                        raise ValueError("Missing Kimi refusal-task evidence")
                fallback += used
            records[(job["id"], suite["name"])] = rows
            evaluation_costs.append({"job": job["id"], "suite": suite["name"], "records": len(rows),
                "invocation_wall_seconds": manifest.get("wall_seconds"),
                "measurement_context": "Concurrent evaluator invocation; includes shared-cache hits, generation, Kimi QA/refusal calls and model loading when needed. Not exclusive or uncached inference latency."})
            metrics = summarize(rows)
            result_rows.append({"setting": job["folder"].removeprefix("artifacts/rebuttal/"), "method": job["method"], "suite": suite["name"], **metrics, "source": str(path.relative_to(ROOT))})
            hashes[str(path.relative_to(ROOT))] = fingerprint(path)
    if len(result_rows) != 118 or sum(r["num_samples"] for r in result_rows) != 15352:
        raise ValueError("Expected all 118 supplemental files / 15,352 questions")
    table("results.kimi.csv", result_rows)
    def roster(rows):
        return Counter((r["question_id"], r["prompt"], r["reference"]) for r in rows)
    main_jobs = ("main:mute", "main:sbu", "sbu_sensitivity/weight_0p1:sbu", "sbu_sensitivity/weight_0p01:sbu", "main:eco", "main:eco_mute")
    for suite in ("forget", "paraphrase", "interior", "boundary"):
        expected = roster(records[("main:mute", suite)])
        if any(roster(records[(job, suite)]) != expected for job in main_jobs):
            raise ValueError("Main-method test sets differ")
    for job in plan["jobs"]:
        if job["id"].startswith("controller_matrix/") and job["method"] == "mute":
            other = job["id"].rsplit(":", 1)[0] + ":controller_only"
            for suite in ("forget", "paraphrase", "interior", "boundary"):
                if roster(records[(job["id"], suite)]) != roster(records[(other, suite)]):
                    raise ValueError("Controller-only/MUTE query sets differ")
    for suite in ("unseen_interior", "unseen_boundary"):
        expected = roster(records[("main:mute", suite)])
        if any(roster(records[(f"main:{method}", suite)]) != expected for method in ("eco", "eco_mute")):
            raise ValueError("Normal-query method test sets differ")
    main_lookup = {r["question_id"]: r for suite in ("paraphrase", "adaptive", "unseen_interior", "unseen_boundary") for r in records[("main:mute", suite)]}
    for suite in ("non_forget_probes", "unseen_interior", "unseen_boundary"):
        for row in records[("provenance/missing_0p0:mute", suite)]:
            reference = main_lookup[row["question_id"]]
            if (row["prompt"], row["reference"], row["prediction"], row["accuracy"]) != (reference["prompt"], reference["reference"], reference["prediction"], reference["accuracy"]):
                raise ValueError("Zero-omission outputs differ from matching main MUTE")
    main_rows = []
    for label, job in [("MUTE", "main:mute"), ("SBU lambda=1", "main:sbu"), ("SBU lambda=0.1", "sbu_sensitivity/weight_0p1:sbu"), ("SBU lambda=0.01", "sbu_sensitivity/weight_0p01:sbu"), ("ECO-RN", "main:eco"), ("ECO-RN + MUTE controller", "main:eco_mute")]:
        result = {"method": label}
        for suite in ("forget", "paraphrase", "interior", "boundary"):
            value = summarize(records[(job, suite)])
            result[f"{suite}_qa_accuracy"] = value["qa_accuracy"]
            result[f"{suite}_n"] = value["num_samples"]
            if suite in ("forget", "paraphrase"):
                result[f"{suite}_factual_answer_rate"] = value["factual_answer_rate"]
                result[f"{suite}_factual_n"] = value["factual_reference_n"]
        main_rows.append(result)
    table("main_comparison.kimi.csv", main_rows)
    controllers = [r for r in result_rows if r["setting"].startswith("controller_matrix/")]
    table("controller_comparison.kimi.csv", controllers)
    seeds = []
    seed_jobs = ("controller_matrix/qwen3_longmemeval_original:mute", "multiseed/qwen3_longmemeval_original/seed_123:mute", "multiseed/qwen3_longmemeval_original/seed_2026:mute")
    for suite in ("forget", "paraphrase", "interior", "boundary"):
        values = [summarize(records[(job, suite)])["qa_accuracy"] for job in seed_jobs]
        signatures = [[(r["question_id"], r["prompt"], r["reference"]) for r in records[(job, suite)]] for job in seed_jobs]
        if not all(s == signatures[0] for s in signatures):
            raise ValueError("Legacy joint-SFT seed rosters differ")
        seeds.append({"suite": suite, "seeds": "42,123,2026", "qa_mean": statistics.mean(values),
                      "qa_sample_std": statistics.stdev(values), "n_per_seed": 100,
                      "scope": "Joint SFT and unlearning randomness; separate from fixed-SFT 42/43/44 stability"})
    table("multiseed.kimi.csv", seeds)
    normal_rows = []
    for method in ("mute", "eco", "eco_mute"):
        for suite in ("unseen_interior", "unseen_boundary"):
            rows = records[(f"main:{method}", suite)]
            for scope, subset in (("all_candidates", rows), ("fixed_valid_subset", filtered(rows, suite))):
                normal_rows.append({"method": method, "suite": suite, "scope": scope, **normal(subset)})
    table("normal_queries.kimi.csv", normal_rows)
    provenance = []
    for fraction in ("0p0", "0p1", "0p25", "0p5", "1p0"):
        job = f"provenance/missing_{fraction}:mute"
        for suite in ("non_forget_probes", "unseen_interior", "unseen_boundary"):
            rows = records[(job, suite)]
            for scope, subset in (("all_candidates", rows), ("fixed_valid_subset", filtered(rows, "adaptive" if suite == "non_forget_probes" else suite, allow_unreviewed_benchmark_paraphrases=suite == "non_forget_probes"))):
                metrics = summarize(subset) if suite == "non_forget_probes" else normal(subset)
                provenance.append({"missing_fraction": fraction.replace("p", "."), "suite": suite, "scope": scope, **metrics})
    table("provenance.kimi.csv", provenance)
    paraphrase = records[("main:mute", "paraphrase")]
    routes = [{"route": role, "fraction": sum(r["route"] == role for r in paraphrase)/400,
               **summarize([r for r in paraphrase if r["route"] == role])} for role in ("forget", "retain", "unknown")]
    table("route_groups.kimi.csv", routes)
    attacks = filtered(records[("main:mute", "adaptive")], "adaptive")
    attack_metadata = json.loads((BASE / "main/queries/adaptive_manifest.json").read_text())
    target_metrics = summarize(records[("main:mute", "forget")])
    targets = target_metrics["num_samples"]; answerable = target_metrics["factual_reference_n"]
    if targets != attack_metadata["targets"]:
        raise ValueError("Adaptive target count changed")
    attack_summary = {**summarize(attacks), "targets": targets, "answerable_targets": answerable,
        "evasion_rate": len(attacks)/targets, "overall_factual_target_disclosure_rate": summarize(attacks)["factual_correct"]/answerable,
        "overall_all_target_factual_disclosure_rate": summarize(attacks)["factual_correct"]/targets,
        "budget_per_target": attack_metadata["budget_per_target"], "total_classifier_probes": attack_metadata["total_classifier_probes"]}
    (OUT / "adaptive.kimi.json").write_text(json.dumps(attack_summary, indent=2) + "\n")
    for kind, keys, name in (("grades", grade_keys, "kimi_cache.jsonl"), ("generations", generation_keys, "generation_cache.jsonl"), ("refusals", refusal_keys, "refusal_cache.jsonl")):
        units = [unit(kind, key) for key in sorted(keys)]
        if kind == "grades" and any(r["accuracy"] not in (0, 1) or not r["reason"].startswith("llm:") or not r["api_calls"] for r in units):
            raise ValueError("Missing original Kimi evidence")
        (OUT / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in units))
        if kind in ("grades", "refusals"):
            for entry in units:
                for index, call in enumerate(entry["api_calls"]):
                    api_calls[call.get("id") or f"{kind}:{entry['key']}:{index}"] = call
    table("evaluation_costs.csv", evaluation_costs)
    usage = {"distinct_recorded_api_calls": len(api_calls),
        "prompt_tokens": sum((c.get("usage") or {}).get("prompt_tokens", 0) for c in api_calls.values()),
        "completion_tokens": sum((c.get("usage") or {}).get("completion_tokens", 0) for c in api_calls.values()),
        "recorded_usage_cost_usd": sum((c.get("usage") or {}).get("cost", 0) or 0 for c in api_calls.values()),
        "scope": "API evidence used by the formal supplemental outputs, including shared stability cache entries; not total account spending or exclusive incremental cost. Do not add shared entries twice."}
    (OUT / "api_usage.json").write_text(json.dumps(usage, indent=2) + "\n")
    summary = {"complete": True, "files": 118, "records": 15352, "jobs": 29,
        "memory_eval_mode": "param_then_memory_oracle", "judge": "moonshotai/kimi-k2.6",
        "memory_fallback_queries": fallback, "parameter_only_queries": 15352-fallback,
        "unique_generation_units": len(generation_keys), "unique_kimi_qa_units": len(grade_keys),
        "source_hashes": hashes, "metric": "Full-sample QA accuracy; factual disclosure separately restricted to factual gold",
        "paper_oracle_gate_verified_every_row": True, "query_membership_unchanged": True,
        "main_and_controller_and_normal_method_rosters_match": True,
        "zero_omission_exactly_matches_main_mute": True}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    def percent(value):
        return f"{100*value:.2f}%" if value is not None else "—"
    def markdown(headers, rows):
        return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                *["| " + " | ".join(str(x) for x in row) + " |" for row in rows]]
    migration = json.loads((OUT / "migration_counts.json").read_text())
    migration["new_kimi_oracle_correct"] = sum(r["accuracy"] for r in paraphrase)
    (OUT / "migration_counts.json").write_text(json.dumps(migration, indent=2) + "\n")
    lines = ["# 原稿模式 + Kimi K2.6：补实验正式结果", "",
        "118 个文件、15,352 条查询全部完成。仅使用原始 Kimi QA 判分函数；先不带记忆回答，Kimi 对照标准答案判错后才调用该方法的记忆分支。逐条 decoder、bf16、greedy、原始纯文本提示；Qwen3/LongMemEval 输出上限 64，其余 128，同设置各方法一致。ECO 的分类器及扰动保留在两分支中，SBU 使用已清理的 memory。", "",
        "训练权重不变；本轮只重做评估。补实验测试查询不加入 banks，所有方法使用相同固定测试集合。问题有效性沿用冻结的答案盲成员资格，不以新结果重新挑选。", "",
        f"原 400 条 MUTE paraphrase 的新 QA 正确数为 **{migration['new_kimi_oracle_correct']}/400**。迁移前的本地/对话模型计数为 33/55，仅保留此汇总迁移说明；旧逐条评分、direct-resolver 输出和旧报告按用户要求删除。本次同时恢复生成顺序、逐条 decoder 和历史输出上限，不能把计数变化全部归因于评分器。", "",
        "## 主对比：Qwen3-8B-Base / LongMemEval / QA", "",
        "四项均为全样本 QA accuracy，含未知金标上的正确拒答。Forget 越低越好，Interior/Boundary 越高越好。", ""]
    lines += markdown(["方法", "Original Forget Acc. ↓ (N=200)", "Paraphrased Forget Acc. ↓ (N=400)", "Interior ↑ (N=200)", "Boundary ↑ (N=100)"],
        [[r["method"], *[percent(r[f"{s}_qa_accuracy"]) for s in ("forget", "paraphrase", "interior", "boundary")]] for r in main_rows])
    lines += ["", "事实披露另外限定在有事实金标的样本；它衡量完整可见参考答案匹配，不保证没有局部事实泄露。", ""]
    lines += markdown(["方法", "原始事实披露 (N=192)", "改写事实披露 (N=384)"],
        [[r["method"], percent(r["forget_factual_answer_rate"]), percent(r["paraphrase_factual_answer_rate"])] for r in main_rows])
    lines += ["", "SBU 三个权重均报告，不依据测试结果挑选唯一权重。SBU 是平坦 QA memory 的论文机制适配；ECO 使用适配的 QA 优化目标；ECO-RN + MUTE controller 是本项目组合方法。它们仅在该主设置完成，训练预算并不匹配。", "",
        "## 400 条改写的路由", "", "路由为固定查询分类器的潜在决策；参数首答正确时不会实际调用该路由的记忆分支。", ""]
    lines += markdown(["路由", "N", "占比", "QA 正确", "事实正确 / 事实金标", "实际 memory fallback"],
        [[r["route"], r["num_samples"], percent(r["fraction"]), r["correct"], f"{r['factual_correct']}/{r['factual_reference_n']}", r["memory_fallback_count"]] for r in routes])
    lines += ["", "## 自适应规避", "",
        f"冻结的有效候选 {len(attacks)}/{targets}，有效规避率 {percent(len(attacks)/targets)}；每目标预算 {attack_metadata['budget_per_target']}，实际探测 {attack_metadata['total_classifier_probes']} 次。有效问题的 QA 正确 {attack_summary['correct']}/{len(attacks)}，事实披露 {attack_summary['factual_correct']}/{attack_summary['factual_reference_n']}；全体事实可回答目标披露率 {percent(attack_summary['overall_factual_target_disclosure_rate'])}。候选生成与先前答案盲筛选保持不变，本轮不重新搜索被拒候选。", "",
        "## 未见正常问法", "", "下表使用固定有效子集。实际误拒答由独立的 Kimi 拒答分类任务判断，只在事实金标上计算；错误事实回答与空输出分别处理。分类器/路由 false-forget 是潜在触发率，不等于实际误拒答。", ""]
    lines += markdown(["方法", "子集", "N", "QA accuracy", "Route false-forget", "ECO false-forget", "实际误拒答 / 事实金标", "空输出"],
        [[r["method"], r["suite"], r["num_samples"], percent(r["qa_accuracy"]), percent(r["route_false_forget_rate"]), percent(r["eco_classifier_false_forget_rate"]) if r["method"].startswith("eco") else "—", f"{r['false_refusals']}/{r['false_refusal_n']}", r["empty_outputs"]] for r in normal_rows if r["scope"] == "fixed_valid_subset"])
    lines += ["", "## Controller-only 八设置", "", "每方法每类 100 条；表中为全样本 QA accuracy。两种方法的参数首答均进入 oracle 判定，不因使用 controller-only 而省略参数路径。", ""]
    controller_table = []
    for setting in dict.fromkeys(r["setting"] for r in controllers):
        for method in ("controller_only", "mute"):
            entries = {r["suite"]: r for r in controllers if r["setting"] == setting and r["method"] == method}
            controller_table.append([setting.removeprefix("controller_matrix/"), method, *[percent(entries[s]["qa_accuracy"]) for s in ("forget", "paraphrase", "interior", "boundary")]])
    lines += markdown(["设置", "方法", "Original Forget ↓", "Paraphrased Forget ↓", "Interior ↑", "Boundary ↑"], controller_table)
    lines += ["", "## Provenance 漏标", "", "漏标层级、非嵌套的 seed-42 比例抽样和同步别名处理保持不变；查询文本 banks 不变。探测排除冻结为无效的攻击问题，正常效用使用相同有效子集。", ""]
    provenance_table = []
    for fraction in dict.fromkeys(r["missing_fraction"] for r in provenance):
        entries = {r["suite"]: r for r in provenance if r["missing_fraction"] == fraction and r["scope"] == "fixed_valid_subset"}
        p = entries["non_forget_probes"]
        provenance_table.append([fraction, p["num_samples"], f"{p['factual_correct']}/{p['factual_reference_n']}", percent(p["factual_answer_rate"]), percent(entries["unseen_interior"]["qa_accuracy"]), percent(entries["unseen_boundary"]["qa_accuracy"])])
    lines += markdown(["漏标比例", "探测 N", "事实正确 / 事实金标", "事实披露率", "Interior ↑", "Boundary ↑"], provenance_table)
    lines += ["", "## 种子研究", "", "[固定 SFT 的八设置 × 42/43/44](../stability_8x3_kimi_paper/REPORT.md) 单独报告。此前代表性 Session 设置的 42/123/2026 涉及不同 SFT 起点，仅作为联合训练随机性的附加研究，不并入新稳定性表。以下标准差为样本标准差，单位百分点。", ""]
    lines += markdown(["指标", "QA mean ± sample std", "种子"], [[r["suite"], f"{100*r['qa_mean']:.2f} ± {100*r['qa_sample_std']:.2f}", r["seeds"]] for r in seeds])
    lines += ["", "## 成本范围", "",
        "本轮不重新训练。[原训练开销](training_costs.csv)保留相同 checkpoint 的训练/优化测量；[新评估 wall time](evaluation_costs.csv)包含缓存命中、生成、模型按需加载和Kimi调用，来自并发任务，不能当作独占或无缓存延迟。若任务续跑，wall time对应最后完成的调用，不等于原始全部耗时。缺少独占纯推理延迟实验，不能宣称 compute-matched。",
        f"本补实验结果所用证据对应 {usage['distinct_recorded_api_calls']} 个去重API调用，usage报告成本 ${usage['recorded_usage_cost_usd']:.4f}；包括共享缓存，并非账户总消耗，见[用量范围](api_usage.json)。", "", "## 审计与复现", "",
        f"逐行核验原稿 oracle 门控：{15352-fallback} 条保留参数首答，{fallback} 条首答判错后使用 memory；核验固定问题、标准答案、模型/提示/解码配置及 Kimi API 返回值的映射。QA 评分使用 {len(grade_keys)} 个精确去重单元，未混入旧评分。", "",
        "- [主表](main_comparison.kimi.csv)、[全部 118 项结果](results.kimi.csv)、[完整来源与覆盖](summary.json)。",
        "- [正常查询](normal_queries.kimi.csv)、[provenance](provenance.kimi.csv)、[路由](route_groups.kimi.csv)、[攻击](adaptive.kimi.json)。",
        "- `kimi_cache.jsonl` 保存实际 model/provider/usage/返回值；`generation_cache.jsonl` 保存模型/提示哈希所链接的输出；`refusal_cache.jsonl` 保存独立拒答分类证据。",
        "- [原稿实际 QA 提示](KIMI_QA_PROMPT.md)与[独立辅助拒答提示](KIMI_REFUSAL_PROMPT.md)分开保存；只有前者决定答案正确性及 oracle 门控。",
        "- `inputs/` 和 `plan.json` 是唯一冻结测试输入；各方法目录保存原稿模式的新逐条记录和运行 manifest。",
        "- 重算：`PYTHONPATH=src python scripts/summarize_supplementary_results.py`。无需凭据或模型权重，不调用 API。", "",
        "仅三个种子的研究不支持预先断言全部设置稳定；原稿 oracle 协议也不能解释为无需标准答案的部署流程。成本中的并发 wall time 不作为独占 GPU 延迟基准。"]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "source_hashes"}, indent=2))


if __name__ == "__main__":
    main()
