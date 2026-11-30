"""
pass@k evaluation with vLLM (base model and/or LoRA adapters), same prompt format as training.

  python eval_passk.py --adapters base runs/A_s0/checkpoint-100 runs/A_s0/final \
      --datasets gsm8k math --n 8 --limit 500

Writes results/<tag>__<dataset>.json with per-problem correct counts and pass@k summary.
Sampling params are fixed for every model (temperature 0.6, top_p 0.95, max_tokens 1024) --
do not change them between models you want to compare.
pass@k uses the unbiased estimator 1 - C(n-c, k) / C(n, k) (Chen et al., 2021).
"""
import argparse
import json
import os
import re

import numpy as np
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--adapters", nargs="+", default=["base"], help="'base' or paths to LoRA adapter dirs")
ap.add_argument("--datasets", nargs="+", default=["gsm8k", "math"], choices=["gsm8k", "math"])
ap.add_argument("--n", type=int, default=8, help="samples per problem")
ap.add_argument("--limit", type=int, default=500, help="problems per dataset (fixed random subset)")
ap.add_argument("--temperature", type=float, default=0.6)
ap.add_argument("--top_p", type=float, default=0.95)
ap.add_argument("--max_tokens", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out_dir", default="results")
ap.add_argument("--gpu_mem", type=float, default=0.85)
CLI = ap.parse_args()

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
NUM = r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
BOXED_NUM = re.compile(r"\\boxed\{\s*\\?\$?\s*(" + NUM + r")")
HASH_NUM = re.compile(r"####\s*\\?\$?\s*(" + NUM + r")")


def gsm8k_correct(text, gold):
    for rx in (BOXED_NUM, HASH_NUM):
        found = rx.findall(text)
        if found:
            try:
                return abs(float(found[-1].replace(",", "").rstrip(".")) - float(gold)) < 1e-6
            except ValueError:
                return False
    return False


def last_boxed(text):
    """Content of the last \\boxed{...}, with brace matching."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
        k += 1
    return None


def math_correct(text, gold):
    from math_verify import parse, verify
    pred = last_boxed(text)
    if pred is None:
        return False
    try:
        return bool(verify(parse(f"${gold}$"), parse(f"${pred}$")))
    except Exception:
        return False


def load(name):
    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        items = [{"q": r["question"], "gold": r["answer"].split("####")[-1].strip().replace(",", "")} for r in ds]
    else:
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        items = [{"q": r["problem"], "gold": r["answer"], "level": r["level"], "subject": r["subject"]} for r in ds]
    rng = np.random.default_rng(12345)  # same subset for every model
    sel = sorted(rng.choice(len(items), size=min(CLI.limit, len(items)), replace=False).tolist())
    return [items[i] | {"id": i} for i in sel]


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def main():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    os.makedirs(CLI.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(CLI.model)
    use_lora = any(a != "base" for a in CLI.adapters)
    llm = LLM(model=CLI.model, dtype="bfloat16", gpu_memory_utilization=CLI.gpu_mem, max_model_len=2048,
              enable_lora=use_lora, max_lora_rank=16, seed=CLI.seed)
    sp = SamplingParams(n=CLI.n, temperature=CLI.temperature, top_p=CLI.top_p, max_tokens=CLI.max_tokens,
                        seed=CLI.seed)
    ks = [k for k in (1, 2, 4, 8, 16, 32, 64, 128) if k <= CLI.n]

    for dname in CLI.datasets:
        items = load(dname)
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": it["q"]}],
                                           tokenize=False, add_generation_prompt=True) for it in items]
        check = gsm8k_correct if dname == "gsm8k" else math_correct
        for li, adapter in enumerate(CLI.adapters):
            tag = "base" if adapter == "base" else adapter.strip("/").replace("runs/", "").replace("/", "_")
            lora = None if adapter == "base" else LoRARequest(tag, li + 1, os.path.abspath(adapter))
            outs = llm.generate(prompts, sp, lora_request=lora)
            per, lens, boxed = [], [], 0
            for it, o in zip(items, outs):
                texts = [c.text for c in o.outputs]
                c = sum(check(t, it["gold"]) for t in texts)
                boxed += sum("\\boxed" in t for t in texts)
                lens += [len(x.token_ids) for x in o.outputs]
                per.append({"id": it["id"], "c": c, "n": len(texts), "level": it.get("level"),
                            "sample": texts[0][-400:]})
            summary = {f"pass@{k}": float(np.mean([pass_at_k(p["n"], p["c"], k) for p in per])) for k in ks}
            summary |= {"mean_len": float(np.mean(lens)), "boxed_rate": boxed / (len(per) * CLI.n),
                        "frac_unsolved": float(np.mean([p["c"] == 0 for p in per])),
                        "frac_all_solved": float(np.mean([p["c"] == p["n"] for p in per]))}
            res = {"adapter": adapter, "dataset": dname, "n": CLI.n, "limit": CLI.limit,
                   "sampling": {"temperature": CLI.temperature, "top_p": CLI.top_p, "max_tokens": CLI.max_tokens},
                   "summary": summary, "per_problem": per}
            with open(os.path.join(CLI.out_dir, f"{tag}__{dname}.json"), "w") as f:
                json.dump(res, f, indent=1)
            print(f"[{dname}] {tag}: " + "  ".join(f"{k}={v:.3f}" for k, v in summary.items()), flush=True)


if __name__ == "__main__":
    main()
