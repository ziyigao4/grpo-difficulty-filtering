"""
Day 2 pilot: GRPO baseline (config A, no filtering) on Qwen2.5-1.5B-Instruct.
Goal: measure per-step generation time G, update time U, valid-group fraction p,
and tokens/step, so the main runs can be sized. Also sanity-check reward/format.

Changes vs day1:
  - 1.5B model, 16 prompts/step (8 x grad_accum 16 = 128 completions)
  - \boxed{} answer format (Qwen's native habit); NO "last number" fallback
  - checkpoints every --save_steps (adapter only)
  - per-step timing + token log -> <out>/step_stats.jsonl

Run (inside tmux):
  python day2_pilot.py --max_steps 60 2>&1 | tee pilot.log
"""
import argparse
import json
import os
import re
import time

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--out", default="runs/day2_pilot_A_s0")
p.add_argument("--max_steps", type=int, default=60)
p.add_argument("--save_steps", type=int, default=20)
p.add_argument("--prompts_per_step", type=int, default=16)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--max_completion_length", type=int, default=512)
args_cli = p.parse_args()

NUM_GEN = 8
MICRO_BS = 8  # completions per forward/backward micro-batch
MAX_LEN = args_cli.max_completion_length

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."

NUM = r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
BOXED_RE = re.compile(r"\\boxed\{\s*\\?\$?\s*(" + NUM + r")")
HASH_RE = re.compile(r"####\s*\\?\$?\s*(" + NUM + r")")


def to_prompt(ex):
    gold = ex["answer"].split("####")[-1].strip().replace(",", "")
    return {
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ex["question"]}],
        "gold": gold,
    }


def extract_answer(text):
    """Last \\boxed{number}, else last '#### number'. No last-number fallback."""
    for rx, name in ((BOXED_RE, "boxed"), (HASH_RE, "hash")):
        found = rx.findall(text)
        if found:
            return found[-1].replace(",", "").rstrip("."), name
    return None, "none"


def to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


# Filled by the reward fn (called once per generation batch), drained by the callback.
_TOK = {"completion_tokens": 0, "completions": 0}


def correctness_reward(completions, gold, completion_ids, log_extra=None, log_metric=None, **kw):
    rewards, preds, srcs = [], [], []
    for c, ids, g in zip(completions, completion_ids, gold, strict=True):
        text = c[0]["content"] if isinstance(c, list) else c
        pred_s, src = extract_answer(text)
        pred, tgt = to_float(pred_s), to_float(g)
        rewards.append(1.0 if pred is not None and tgt is not None and abs(pred - tgt) < 1e-6 else 0.0)
        preds.append(pred_s)
        srcs.append(src)
        _TOK["completion_tokens"] += len(ids)
        _TOK["completions"] += 1
    if log_extra is not None:
        log_extra("pred", preds)
        log_extra("gold", list(gold))
        log_extra("answer_source", srcs)
    if log_metric is not None:
        n = len(srcs)
        log_metric("format/boxed_rate", sum(s == "boxed" for s in srcs) / n)
        log_metric("format/none_rate", sum(s == "none" for s in srcs) / n)
    return rewards


class TimedGRPOTrainer(GRPOTrainer):
    """Times generation+scoring (G). Update time U = step wall time - G."""

    gen_time = 0.0

    def _generate_and_score_completions(self, *a, **kw):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = super()._generate_and_score_completions(*a, **kw)
        torch.cuda.synchronize()
        TimedGRPOTrainer.gen_time += time.perf_counter() - t0
        return out


class StepStats(TrainerCallback):
    def __init__(self, path):
        self.path, self.t0, self.cum = path, None, 0.0

    def on_step_begin(self, args, state, control, **kw):
        torch.cuda.synchronize()
        self.t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):
        torch.cuda.synchronize()
        dt = time.perf_counter() - self.t0
        self.cum += dt
        G = TimedGRPOTrainer.gen_time
        rec = {
            "step": state.global_step,
            "step_time": dt,
            "gen_time": G,
            "update_time": dt - G,
            "cum_time": self.cum,
            "completions": _TOK["completions"],
            "completion_tokens": _TOK["completion_tokens"],
            "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        TimedGRPOTrainer.gen_time = 0.0
        _TOK["completions"] = _TOK["completion_tokens"] = 0
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def main():
    assert torch.cuda.is_available()
    os.makedirs(args_cli.out, exist_ok=True)
    train = load_dataset("openai/gsm8k", "main", split="train").map(to_prompt)
    train = train.remove_columns(["question", "answer"])

    grad_accum = args_cli.prompts_per_step * NUM_GEN // MICRO_BS  # 16 prompts -> 16
    cfg = GRPOConfig(
        output_dir=args_cli.out,
        model_init_kwargs={"dtype": "bfloat16"},
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.3,
        vllm_max_model_length=1024,
        num_generations=NUM_GEN,
        per_device_train_batch_size=MICRO_BS,
        gradient_accumulation_steps=grad_accum,
        max_completion_length=MAX_LEN,
        learning_rate=args_cli.lr,
        max_steps=args_cli.max_steps,
        bf16=True,
        seed=args_cli.seed,
        save_strategy="steps",
        save_steps=args_cli.save_steps,
        save_only_model=True,  # adapter only; pilot doesn't need resumable optimizer state
        logging_steps=1,
        log_completions=True,
        num_completions_to_print=2,
        report_to="none",
    )
    stats_path = os.path.join(args_cli.out, "step_stats.jsonl")
    if os.path.exists(stats_path):
        os.remove(stats_path)
    trainer = TimedGRPOTrainer(
        model=args_cli.model,
        reward_funcs=correctness_reward,
        args=cfg,
        train_dataset=train,
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
        callbacks=[StepStats(stats_path)],
    )
    trainer.train()
    with open(os.path.join(args_cli.out, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    trainer.save_model(os.path.join(args_cli.out, "final"))


if __name__ == "__main__":
    main()
