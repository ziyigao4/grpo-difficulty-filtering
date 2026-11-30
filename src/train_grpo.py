"""
GRPO on GSM8K with difficulty filtering ablations (TRL 1.19.0, vLLM colocate, 1 GPU).

Configs (--config):
  A  baseline: vanilla TRL. Zero-advantage groups stay in the batch and dilute the
     token-level ("dapo") loss normalizer.
  B  drop, no refill: zero-advantage groups are removed from the update (their micro-batches
     are skipped, so no forward/backward compute is spent on them) and the normalizer counts
     only valid tokens. Same generation cost as A; effective batch size varies per step.
  C  drop + refill (DAPO dynamic sampling): keep generating extra batches of prompts until
     `prompts_per_step` valid groups are collected (max --max_rounds rounds). Surplus is discarded.
  D  history skip: before generating, any prompt whose LAST group was all-correct is deferred once
     (swapped for another prompt). Update rule is the same as A. ~No extra generation.
  E  skip-only (ablation): exactly A's gradient (normalizer still counts ALL tokens), but the
     zero-advantage micro-batches are skipped -> isolates the pure compute saving of B.
  F  renorm-only (ablation): exactly B's gradient (normalizer counts valid tokens only), but every
     micro-batch is still run -> same compute as A; isolates B's normalizer / effective-LR effect.

Why "zero-advantage => no gradient": with beta=0 (TRL default) the per-token loss is
-min(r*A, clip(r)*A) = 0 when A = 0, so those rows only change the normalizer, never the direction.

Stops when the training-step wall time reaches --time_budget_h (equal-compute comparison).
Writes <out>/step_stats.jsonl (G, U, tokens, p per step), checkpoints every --save_steps.

Example:
  python train_grpo.py --config C --seed 0 --time_budget_h 6 2>&1 | tee logs/C_s0.log
"""
import argparse
import json
import os
import random
import re
import time

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

ap = argparse.ArgumentParser()
ap.add_argument("--config", choices=list("ABCDEF"), required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--out", default=None)
ap.add_argument("--time_budget_h", type=float, default=6.0)
ap.add_argument("--max_steps", type=int, default=100000)
ap.add_argument("--save_steps", type=int, default=50)
ap.add_argument("--prompts_per_step", type=int, default=16)
ap.add_argument("--max_rounds", type=int, default=4, help="C only: max generation rounds per step")
ap.add_argument("--train_subset", type=int, default=0, help="0 = full GSM8K train; else fixed random subset size")
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--max_completion_length", type=int, default=512)
CLI = ap.parse_args()
OUT = CLI.out or f"runs/{CLI.config}_s{CLI.seed}"

NUM_GEN = 8
MICRO_BS = 8  # one micro-batch == one group (8 completions of one prompt)

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
NUM = r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
BOXED_RE = re.compile(r"\\boxed\{\s*\\?\$?\s*(" + NUM + r")")
HASH_RE = re.compile(r"####\s*\\?\$?\s*(" + NUM + r")")


def extract_answer(text):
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


# ---------------------------------------------------------------- shared state
STAT = {"completion_tokens": 0, "completions": 0, "gen_time": 0.0, "rounds": 0,
        "p_round1": None, "valid_used": 0, "deferred": 0}
HISTORY = {}  # D: idx -> mean reward of the last group generated for that prompt


def correctness_reward(completions, gold, idx, completion_ids, log_extra=None, log_metric=None, **kw):
    rewards, srcs = [], []
    for c, ids, g in zip(completions, completion_ids, gold, strict=True):
        text = c[0]["content"] if isinstance(c, list) else c
        pred_s, src = extract_answer(text)
        pred, tgt = to_float(pred_s), to_float(g)
        rewards.append(1.0 if pred is not None and tgt is not None and abs(pred - tgt) < 1e-6 else 0.0)
        srcs.append(src)
        STAT["completion_tokens"] += len(ids)
        STAT["completions"] += 1
    by_idx = {}
    for i, r in zip(idx, rewards):
        by_idx.setdefault(i, []).append(r)
    for i, rs in by_idx.items():
        HISTORY[i] = sum(rs) / len(rs)
    if log_metric is not None:
        log_metric("format/boxed_rate", sum(s == "boxed" for s in srcs) / len(srcs))
        log_metric("format/none_rate", sum(s == "none" for s in srcs) / len(srcs))
    return rewards


# ---------------------------------------------------------------- helpers
def _pad_cat(tensors, left, value):
    width = max(t.shape[1] for t in tensors)
    out = []
    for t in tensors:
        pad = width - t.shape[1]
        if pad:
            fill = torch.full((t.shape[0], pad), value, dtype=t.dtype, device=t.device)
            t = torch.cat([fill, t] if left else [t, fill], dim=1)
        out.append(t)
    return torch.cat(out, dim=0)


def merge_outputs(outs, pad_id):
    """Concatenate several _generate_and_score_completions outputs along the batch dim."""
    merged = {}
    for k in outs[0]:
        vals = [o[k] for o in outs]
        v0 = vals[0]
        if v0 is None:
            merged[k] = None
        elif not isinstance(v0, torch.Tensor):
            raise ValueError(f"don't know how to merge key {k}")
        elif v0.ndim == 0:
            merged[k] = sum(vals)
        elif v0.ndim == 1:
            merged[k] = torch.cat(vals)
        elif v0.ndim == 2:
            left = k.startswith("prompt")
            value = pad_id if k.endswith("_ids") else (-1 if k == "sampling_mask" else 0)
            merged[k] = _pad_cat(vals, left, value)
        else:
            raise ValueError(f"unexpected ndim for {k}")
    return merged


def select_rows(out, rows):
    rows_t = torch.as_tensor(rows, device=out["advantages"].device, dtype=torch.long)
    return {k: (v if v is None or not isinstance(v, torch.Tensor) or v.ndim == 0 else v[rows_t])
            for k, v in out.items()}


def valid_groups(out):
    adv = out["advantages"].view(-1, NUM_GEN)
    return (adv.abs().sum(dim=1) > 0).tolist()


class FilterGRPOTrainer(GRPOTrainer):
    def __init__(self, *a, config="A", prompt_pool=None, **kw):
        super().__init__(*a, **kw)
        self.cfg = config
        self.pool = prompt_pool  # list of dataset rows for refill (C) / replacement (D)
        self.rng = random.Random(CLI.seed + 1234)

    def _draw_prompts(self, n, exclude=()):
        rows = []
        while len(rows) < n:
            r = self.pool[self.rng.randrange(len(self.pool))]
            if r["idx"] not in exclude:
                rows.append(r)
        return rows

    def _gen(self, inputs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = super()._generate_and_score_completions(inputs)
        torch.cuda.synchronize()
        STAT["gen_time"] += time.perf_counter() - t0
        STAT["rounds"] += 1
        return out

    def _generate_and_score_completions(self, inputs):
        if not self.model.training:
            return super()._generate_and_score_completions(inputs)
        n_groups = len(inputs) // NUM_GEN

        if self.cfg == "D":  # defer prompts whose last group was all-correct
            in_batch = {x["idx"] for x in inputs}
            new_inputs = []
            for g in range(n_groups):
                grp = inputs[g * NUM_GEN:(g + 1) * NUM_GEN]
                i = grp[0]["idx"]
                if HISTORY.get(i) == 1.0:
                    HISTORY.pop(i)  # deferred once; eligible again next time it is sampled
                    STAT["deferred"] += 1
                    while True:
                        r = self._draw_prompts(1, exclude=in_batch)[0]
                        if HISTORY.get(r["idx"]) != 1.0:
                            break
                    in_batch.add(r["idx"])
                    grp = [dict(r) for _ in range(NUM_GEN)]
                new_inputs.extend(grp)
            inputs = new_inputs

        out = self._gen(inputs)
        v = valid_groups(out)
        STAT["p_round1"] = sum(v) / len(v)

        if self.cfg in ("A", "D", "E"):
            STAT["valid_used"] = sum(v)
            return out

        pad_id = self.processing_class.pad_token_id
        if self.cfg in ("B", "F"):
            keep = [g for g, ok in enumerate(v) if ok]
            chosen = [out]
            picks = [(0, g) for g in keep]
        else:  # C: refill until n_groups valid groups
            chosen = [out]
            picks = [(0, g) for g, ok in enumerate(v) if ok]
            seen = {x["idx"] for x in inputs}
            # Running estimate of p sizes each refill round to roughly what is missing (not a full batch).
            self.p_ema = 0.9 * getattr(self, "p_ema", STAT["p_round1"]) + 0.1 * STAT["p_round1"]
            while len(picks) < n_groups and STAT["rounds"] < CLI.max_rounds:
                missing = n_groups - len(picks)
                k = min(n_groups, max(2, int(missing / max(self.p_ema, 0.25) * 1.3 + 0.999)))
                rows = self._draw_prompts(k, exclude=seen)
                seen |= {r["idx"] for r in rows}
                extra_inputs = [dict(r) for r in rows for _ in range(NUM_GEN)]
                o = self._gen(extra_inputs)
                chosen.append(o)
                picks += [(len(chosen) - 1, g) for g, ok in enumerate(valid_groups(o)) if ok]
            picks = picks[:n_groups]

        STAT["valid_used"] = len(picks)
        # Pad with zero-advantage groups so the batch keeps n_groups * NUM_GEN rows
        # (TRL splits it into steps_per_generation equal micro-batches). Those micro-batches are skipped.
        invalid = [(0, g) for g, ok in enumerate(v) if not ok]
        while len(picks) < n_groups:
            picks.append(invalid.pop() if invalid else (0, 0))
        merged = merge_outputs(chosen, pad_id) if len(chosen) > 1 else chosen[0]
        offsets = [0]
        for o in chosen[:-1]:
            offsets.append(offsets[-1] + o["advantages"].shape[0] // NUM_GEN)
        rows = [r for (ci, g) in picks for r in range((offsets[ci] + g) * NUM_GEN, (offsets[ci] + g + 1) * NUM_GEN)]
        sel = select_rows(merged, rows)
        n_valid = STAT["valid_used"]
        if n_valid > 0:
            # Normalizer = tokens of the valid groups only (the dropped groups are gone from the update).
            # Valid groups come first in `picks`.
            mask = sel["completion_mask"][: n_valid * NUM_GEN]
            sel["num_items_in_batch"] = mask.sum().to(sel["num_items_in_batch"].dtype)
            sel["advantages"][n_valid * NUM_GEN:] = 0.0
        return sel

    def _prepare_inputs(self, generation_batch):
        # Same as TRL's, except the shuffle is at group level so that each micro-batch (= MICRO_BS = NUM_GEN rows)
        # is exactly one group. That lets B/C skip whole zero-advantage micro-batches.
        if isinstance(generation_batch, dict):  # already prepared (see training_step)
            return generation_batch
        if not self.model.training:
            return super()._prepare_inputs(generation_batch)
        spg = self.args.steps_per_generation
        if self._step % (spg * self.num_iterations) == 0 or self._buffered_inputs is None:
            out = self._generate_and_score_completions(generation_batch)
            n_groups = out["advantages"].shape[0] // NUM_GEN
            perm = torch.randperm(n_groups).tolist()
            rows = [r for g in perm for r in range(g * NUM_GEN, (g + 1) * NUM_GEN)]
            out = select_rows(out, rows)
            chunk = out["advantages"].shape[0] // spg
            self._buffered_inputs = [
                {k: (v if v is None or not isinstance(v, torch.Tensor) or v.ndim == 0 else v[i * chunk:(i + 1) * chunk])
                 for k, v in out.items()}
                for i in range(spg)
            ]
        return self._buffered_inputs[self._step % spg]

    def training_step(self, model, inputs, num_items_in_batch):
        inputs = self._prepare_inputs(inputs)  # generation happens here; returns this micro-batch (a dict)
        if self.cfg in ("B", "C", "E") and inputs["advantages"].abs().sum().item() == 0:
            # Zero-advantage micro-batch: contributes exactly zero gradient, so skip the compute.
            self._step += 1
            return torch.zeros((), device=self.accelerator.device)
        return super().training_step(model, inputs, num_items_in_batch)


class StepStats(TrainerCallback):
    def __init__(self, path, budget_s):
        self.path, self.budget_s, self.cum, self.t0 = path, budget_s, 0.0, None

    def on_step_begin(self, args, state, control, **kw):
        torch.cuda.synchronize()
        self.t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):
        torch.cuda.synchronize()
        dt = time.perf_counter() - self.t0
        self.cum += dt
        rec = {"step": state.global_step, "step_time": dt, "gen_time": STAT["gen_time"],
               "update_time": dt - STAT["gen_time"], "cum_time": self.cum,
               "rounds": STAT["rounds"], "completions": STAT["completions"],
               "completion_tokens": STAT["completion_tokens"], "p_round1": STAT["p_round1"],
               "valid_groups_used": STAT["valid_used"], "deferred": STAT["deferred"],
               "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        for k in ("completion_tokens", "completions", "rounds", "deferred", "valid_used"):
            STAT[k] = 0
        STAT["gen_time"] = 0.0
        if self.cum >= self.budget_s:
            control.should_training_stop = True
            control.should_save = True


def main():
    os.makedirs(OUT, exist_ok=True)
    ds = load_dataset("openai/gsm8k", "main", split="train")
    ds = ds.map(lambda ex, i: {
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ex["question"]}],
        "gold": ex["answer"].split("####")[-1].strip().replace(",", ""),
        "idx": i,
    }, with_indices=True).remove_columns(["question", "answer"])
    if CLI.train_subset:
        ds = ds.shuffle(seed=12345).select(range(CLI.train_subset))  # same subset for every config/seed
    pool = [ds[i] for i in range(len(ds))]

    cfg = GRPOConfig(
        output_dir=OUT,
        model_init_kwargs={"dtype": "bfloat16"},
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.3, vllm_max_model_length=1024,
        num_generations=NUM_GEN, per_device_train_batch_size=MICRO_BS,
        gradient_accumulation_steps=CLI.prompts_per_step * NUM_GEN // MICRO_BS,
        max_completion_length=CLI.max_completion_length,
        learning_rate=CLI.lr, max_steps=CLI.max_steps, bf16=True, seed=CLI.seed,
        save_strategy="steps", save_steps=CLI.save_steps, save_only_model=True,
        logging_steps=1, log_completions=False, report_to="none",
    )
    stats = os.path.join(OUT, "step_stats.jsonl")
    if os.path.exists(stats):
        os.remove(stats)
    with open(os.path.join(OUT, "run_args.json"), "w") as f:
        json.dump(vars(CLI), f, indent=2)
    trainer = FilterGRPOTrainer(
        model=CLI.model, reward_funcs=correctness_reward, args=cfg, train_dataset=ds,
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
        callbacks=[StepStats(stats, CLI.time_budget_h * 3600)],
        config=CLI.config, prompt_pool=pool,
    )
    trainer.train()
    with open(os.path.join(OUT, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    trainer.save_model(os.path.join(OUT, "final"))


if __name__ == "__main__":
    main()
