"""
Day 1 smoke test: run GRPO end to end on a tiny model for a handful of steps.
Goal: prove the whole pipeline works (data -> rollout -> reward -> update).
Do NOT expect accuracy to improve in 20 steps.

Reviewed version (2026-11-25). Checked against TRL v1.19.0 source.

Environment (do this BEFORE paying for long runs):
    nvidia-smi                      # driver must be >= 580 (PyPI torch 2.13/2.14 wheels are CUDA 13.0 builds)
    python3 --version               # must be >= 3.11 (TRL >= 1.15 and vLLM >= 0.32 dropped 3.10)
    # If the system python is 3.10 (Ubuntu 22.04) or 3.9 (AL2023), get 3.12 via uv:
    #   curl -LsSf https://astral.sh/uv/install.sh | sh && uv venv -p 3.12 .venv && source .venv/bin/activate
    pip install "vllm==0.34.0" "trl[peft]==1.19.0" datasets rich
    #   (or pin trl==1.18.2 if you'd rather not use a release cut the same day)

Run:  python day1_smoke_test_reviewed.py
Outputs:
    runs/day1_smoke/completions/completions_000NN.parquet   <- every step's prompts/completions/rewards
    runs/day1_smoke/log_history.json                         <- every logged metric
    runs/day1_smoke/final/                                   <- LoRA adapter only
"""
import json
import os
import re

import torch
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # debug with 0.5B; switch to 1.5B on Day 2
OUT = "runs/day1_smoke"
MAX_COMPLETION_LENGTH = 512  # 256 truncates a noticeable share of instruct-model CoT on GSM8K

SYSTEM = (
    "Solve the math problem step by step. "
    "End your response with the final numeric answer on its own line, "
    "formatted exactly as: #### <number>"
)


def to_prompt(example):
    # GSM8K gold answers end with '#### <number>' (verified: exactly one '####' per row, all integers,
    # 79 train rows use thousands separators, 3 are negative).
    gold = example["answer"].split("####")[-1].strip().replace(",", "")
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": example["question"]},
        ],
        "gold": gold,  # extra columns are forwarded to the reward function as kwargs (remove_unused_columns=False)
    }


# A number: optional minus, digits with optional thousands commas and decimals, or a bare ".5".
NUM = r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
HASH_RE = re.compile(r"####\s*\\?\$?\s*(" + NUM + r")")
BOXED_RE = re.compile(r"\\boxed\{\s*\\?\$?\s*(" + NUM + r")")
# Fallback: last number not glued to a preceding word/digit/dot (so "10-20" -> "20", not "-20").
ANY_NUM_RE = re.compile(r"(?<![\w.])" + NUM)


def _clean(s):
    return s.replace(",", "").rstrip(".")


def extract_answer(text, allow_fallback=True):
    """Return (answer_str_or_None, source). Uses the LAST '####' answer, then \\boxed{}, then the last number."""
    for rx, name in ((HASH_RE, "hash"), (BOXED_RE, "boxed")):
        found = rx.findall(text)
        if found:
            return _clean(found[-1]), name
    if allow_fallback:
        nums = ANY_NUM_RE.findall(text)
        if nums:
            return _clean(nums[-1]), "last_number"
    return None, "none"


def to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def correctness_reward(completions, gold, completion_ids, log_extra=None, log_metric=None, **kwargs):
    """1.0 if the extracted answer equals the gold answer, else 0.0.

    TRL calls this as reward_func(prompts=..., completions=..., completion_ids=..., gold=..., trainer_state=...,
    log_extra=..., log_metric=...). With conversational prompts each completion is [{"role": "assistant", "content": str}].
    """
    rewards, preds, sources = [], [], []
    for completion, ids, g in zip(completions, completion_ids, gold, strict=True):
        text = completion[0]["content"] if isinstance(completion, list) else completion
        truncated = len(ids) >= MAX_COMPLETION_LENGTH
        # Don't let a truncated completion score via the "last number" fallback (it is usually an intermediate value).
        pred_str, src = extract_answer(text, allow_fallback=not truncated)
        pred, target = to_float(pred_str), to_float(g)
        ok = pred is not None and target is not None and abs(pred - target) < 1e-6
        rewards.append(1.0 if ok else 0.0)
        preds.append(pred_str)
        sources.append(src)
    if log_extra is not None:  # shows up as extra columns in the completions table / parquet
        log_extra("pred", preds)
        log_extra("gold", list(gold))
        log_extra("answer_source", sources)
    if log_metric is not None:  # averaged and logged next to reward, kl, etc.
        log_metric("format/hash_rate", sum(s == "hash" for s in sources) / len(sources))
        log_metric("format/fallback_rate", sum(s == "last_number" for s in sources) / len(sources))
    return rewards


def main():
    assert torch.cuda.is_available(), "No CUDA device visible"
    assert torch.cuda.is_bf16_supported(), "bf16 not supported on this GPU"

    train = load_dataset("openai/gsm8k", "main", split="train").map(to_prompt)
    train = train.remove_columns(["question", "answer"])

    args = GRPOConfig(
        output_dir=OUT,
        # --- model loading ---
        # TRL loads string model ids in float32 unless told otherwise; bf16 halves memory and matches vLLM's dtype.
        model_init_kwargs={"dtype": "bfloat16"},
        # --- rollout engine ---
        use_vllm=True,
        vllm_mode="colocate",              # default; vLLM runs in-process and shares the single GPU
        vllm_gpu_memory_utilization=0.3,   # default; ~7 GB of the A10G for vLLM weights + KV cache
        vllm_max_model_length=1024,        # longest GSM8K prompt is ~300 tokens with template; + 512 completion
        # --- GRPO batch shape ---
        # Rule enforced by TRL: generation_batch_size (= per_device_train_batch_size * num_processes *
        # steps_per_generation, and steps_per_generation defaults to gradient_accumulation_steps)
        # must be divisible by num_generations. 8 * 1 * 4 = 32 completions = 4 prompts x 8 per optimizer step.
        num_generations=8,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        max_completion_length=MAX_COMPLETION_LENGTH,
        # --- optimisation ---
        learning_rate=1e-5,                # TRL's LoRA docs use 1e-5 for LoRA GRPO (10x full-FT 1e-6)
        max_steps=20,                      # smoke test only: 20 optimizer steps = 80 prompts, 640 completions
        bf16=True,
        seed=42,
        # --- logging ---
        logging_steps=1,
        log_completions=True,              # prints a table only if `rich` is installed; parquet is always written
        num_completions_to_print=8,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=MODEL,
        reward_funcs=correctness_reward,
        args=args,
        train_dataset=train,
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    trainer.train()

    # report_to="none" and no checkpoint within 20 steps -> nothing persists the metrics unless we do it.
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    trainer.save_model(os.path.join(OUT, "final"))  # saves the LoRA adapter, not merged weights


if __name__ == "__main__":
    main()
