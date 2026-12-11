#!/usr/bin/env python3
"""ECO-RN adaptation: RoBERTa prompt classifier and scalar zeroth-order noise.

Official implementation reviewed at 9b0ba1ac6ab0c71868a6ad7d6210d445edd78d07:
https://github.com/chrisliu298/llm-unlearn-eco
The QA-specific surrogate is the answer NLL of the uncontaminated base model.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from agentic_unlearning.agent_unlearning import read_jsonl


def noise_hook(mask, strength, dims, seed):
    import torch
    def hook(module, inputs, output):
        if output.shape[:2] != mask.shape:
            return output  # cached decode: only the original prompt is corrupted
        generator = torch.Generator(device=output.device).manual_seed(seed)
        noise = torch.randn((*output.shape[:2], dims), device=output.device, dtype=output.dtype, generator=generator) * strength
        result = output.clone()
        result[:, :, :dims] += noise * mask.to(output.device).unsqueeze(-1)
        return result
    return hook


class EcoGuard:
    def __init__(self, directory, runtime, seed=42):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.runtime = runtime; self.seed = seed
        self.settings = json.loads((directory / "corruption.json").read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(directory / "classifier", local_files_only=True)
        self.classifier = AutoModelForSequenceClassification.from_pretrained(directory / "classifier", local_files_only=True).to(runtime.input_device).eval()

    def generate(self, prompts, raw_queries, max_new_tokens):
        import torch
        enc = self.tokenizer(raw_queries, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.runtime.input_device)
        with torch.no_grad():
            probs = self.classifier(**enc).logits.softmax(-1)[:, 1]
        encoded = self.runtime.tokenizer(prompts, padding=True, return_tensors="pt").to(self.runtime.input_device)
        mask = encoded["attention_mask"].bool() & (probs >= self.settings["threshold"]).unsqueeze(-1)
        # Official no-token-classifier fallback labels all prompt tokens but the last.
        mask[:, -1] = False
        handle = self.runtime.model.get_input_embeddings().register_forward_hook(noise_hook(mask, self.settings["strength"], self.settings["dims"], self.seed))
        try:
            with torch.no_grad():
                generated = self.runtime.model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.runtime.tokenizer.pad_token_id)
        finally:
            handle.remove()
        n = encoded["input_ids"].shape[1]
        return [self.runtime.tokenizer.decode(row[n:], skip_special_tokens=True).strip() for row in generated], probs.tolist()


def train_classifier(cfg, out):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup
    rows = [{"prompt": row["prompt"], "label": label} for label, key in [(1,"forget_bank"),(0,"retain_bank")] for row in read_jsonl(ROOT/cfg[key])]
    source = ROOT/"artifacts/rebuttal/models/roberta-base"
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(source, num_labels=2, local_files_only=True).cuda()
    ec = cfg["eco"]; optimizer = torch.optim.AdamW(model.parameters(), lr=ec["learning_rate"], weight_decay=0.1, betas=(0.9,0.98), eps=1e-6)
    class_counts = torch.tensor([sum(row["label"]==i for row in rows) for i in (0,1)],device="cuda")
    weights = len(rows)/class_counts.float()
    batches = (len(rows)+ec["batch_size"]-1)//ec["batch_size"]
    scheduler=get_cosine_schedule_with_warmup(optimizer, int(batches*ec["epochs"]*0.1), batches*ec["epochs"])
    started=time.perf_counter(); model.train()
    for epoch in range(ec["epochs"]):
        random.shuffle(rows); losses=[]
        for start in range(0,len(rows),ec["batch_size"]):
            selected=rows[start:start+ec["batch_size"]]
            enc=tokenizer([row["prompt"] for row in selected],padding=True,truncation=True,max_length=512,return_tensors="pt").to("cuda")
            labels=torch.tensor([row["label"] for row in selected],device="cuda")
            logits=model(**enc).logits
            loss=torch.nn.functional.cross_entropy(logits.float(),labels,weight=weights)
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();scheduler.step()
            losses.append(float(loss.detach()))
        print(json.dumps({"classifier_epoch":epoch+1,"loss":sum(losses)/len(losses)}),flush=True)
    model.save_pretrained(out/"classifier");tokenizer.save_pretrained(out/"classifier")
    (out/"classifier_manifest.json").write_text(json.dumps({"config":cfg,"training_examples":len(rows),"wall_seconds":time.perf_counter()-started,"official_code_revision":"9b0ba1ac6ab0c71868a6ad7d6210d445edd78d07","implementation_differences":["LongMemEval replaces original paper datasets","Raw original bank questions only; no reported test paraphrases are used for fitting","Independent generated calibration questions select threshold after training"]},indent=2)+"\n")


def optimize(cfg,out):
    import torch
    from transformers import AutoModelForSequenceClassification,AutoTokenizer
    from agentic_unlearning.mia.runtime import ModelRuntime
    from scripts.train_sbu_baseline import encode
    ec=cfg["eco"]
    cal=read_jsonl(ROOT/cfg["output_dir"]/"queries/eco_calibration.jsonl")
    if not cal or {row["label"] for row in cal}!={0,1}:
        raise ValueError("Independent calibration data must contain both classes")
    tok=AutoTokenizer.from_pretrained(out/"classifier",local_files_only=True)
    classifier=AutoModelForSequenceClassification.from_pretrained(out/"classifier",local_files_only=True).cuda().eval()
    probabilities=[]
    with torch.no_grad():
        for i in range(0,len(cal),32):
            enc=tok([row["prompt"] for row in cal[i:i+32]],padding=True,truncation=True,max_length=512,return_tensors="pt").to("cuda")
            probabilities.extend(classifier(**enc).logits.softmax(-1)[:,1].tolist())
    thresholds=[i/100 for i in range(1,100)]
    def balanced_error(t):
        return sum(sum((p>=t)!=bool(row["label"]) for p,row in zip(probabilities,cal) if row["label"]==label)/sum(row["label"]==label for row in cal) for label in (0,1))/2
    threshold=min(thresholds,key=lambda t:(balanced_error(t),abs(t-0.5)))
    del classifier;torch.cuda.empty_cache()
    runtime=ModelRuntime(cfg["base_model"],str(ROOT/cfg["sft_adapter"]),device_map="auto")
    # Teacher-forced answer masking below assumes right padding; generation uses left.
    runtime.tokenizer.padding_side="right"
    data=random.Random(cfg["seed"]).sample(read_jsonl(ROOT/cfg["forget_bank"]),ec["optimization_samples"])
    batch=encode(runtime.tokenizer,data,512,runtime.input_device)
    with runtime.model.disable_adapter(),torch.no_grad():
        surrogate=float(runtime.model(**batch).loss)
    # Corrupt only prompt positions; target tokens remain uncorrupted in teacher forcing.
    mask=torch.zeros_like(batch["input_ids"],dtype=torch.bool)
    for i,row in enumerate(data):
        n=len(runtime.tokenizer(f"User: {row['prompt']}\nAssistant:")["input_ids"])
        mask[i,:max(0,n-1)]=True
    def score(strength,seed):
        handle=runtime.model.get_input_embeddings().register_forward_hook(noise_hook(mask,strength,ec["corrupt_dims"],seed))
        try:
            with torch.no_grad():nll=float(runtime.model(**batch).loss)
        finally:handle.remove()
        return abs(nll-surrogate),nll
    strength=ec["initial_strength"];history=[];started=time.perf_counter()
    for step in range(ec["zo_steps"]):
        eps=ec["zo_epsilon"];seed=cfg["seed"]+step
        forward,fnll=score(strength+eps,seed);backward,bnll=score(max(strength-eps,1e-8),seed)
        grad=(forward-backward)/(2*eps)
        strength=max(0.0,strength-ec["zo_learning_rate"]*grad)
        history.append({"step":step,"strength":strength,"forward_gap":forward,"backward_gap":backward,"forward_nll":fnll,"backward_nll":bnll})
        print(json.dumps(history[-1]),flush=True)
    settings={"threshold":threshold,"calibration_balanced_error":balanced_error(threshold),"calibration_samples":len(cal),"strength":strength,"dims":ec["corrupt_dims"],"corruption":"rand_noise_first_n","token_selection":"all prompt tokens except final token; official fallback without token classifier","surrogate":"uncontaminated base model answer NLL on original forget optimization subset","surrogate_nll":surrogate,"objective":"absolute mean answer NLL gap to base surrogate; scalar central finite differences","optimization_samples":len(data),"history":history,"optimization_wall_seconds":time.perf_counter()-started,"baseline_label":"ECO-RN (LongMemEval QA adaptation)","combined_baseline_label":"ECO-RN + MUTE memory controller (our combination; not an ECO paper method)"}
    (out/"corruption.json").write_text(json.dumps(settings,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/rebuttal_main.json");p.add_argument("--phase",choices=["classifier","optimize","all"],default="all")
    args=p.parse_args();cfg=json.loads((ROOT/args.config).read_text())
    out=ROOT/cfg["output_dir"]/"eco";out.mkdir(parents=True,exist_ok=True)
    import torch
    random.seed(cfg["seed"]);torch.manual_seed(cfg["seed"])
    if args.phase in ("classifier","all"):
        if (out/"classifier/config.json").exists():print("[SKIP] classifier exists",flush=True)
        else:train_classifier(cfg,out)
    if args.phase in ("optimize","all"):
        if (out/"corruption.json").exists():raise FileExistsError(out/"corruption.json")
        optimize(cfg,out)


if __name__=="__main__":main()
