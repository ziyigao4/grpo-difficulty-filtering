# Implementation notes

How configurations A–F are implemented on top of TRL 1.19.0's `GRPOTrainer`, and the pitfalls hit along the way.
All logic lives in [`src/train_grpo.py`](../src/train_grpo.py) (`FilterGRPOTrainer`).

## 1. Relevant TRL internals (v1.19.0)

- The sampler (`RepeatSampler`) yields each prompt **`num_generations` times consecutively**, so a generation batch
  of 128 rows is 16 contiguous groups of 8.
- `steps_per_generation` defaults to `gradient_accumulation_steps` (16). Generation happens once per optimizer step:
  `_prepare_inputs` calls `_generate_and_score_completions` on the whole generation batch, shuffles rows, splits into
  16 micro-batches of 8 rows and buffers them.
- `_generate_and_score_completions` returns a dict of tensors: `prompt_ids/prompt_mask` (left-padded),
  `completion_ids/completion_mask` (right-padded), `advantages` (1-D), `old_per_token_logps`,
  `sampling_per_token_logps`, `importance_sampling_ratio` (shape `(B,1)` in the default `sequence_mask` mode), and a
  scalar `num_items_in_batch` = number of completion tokens in the **whole generation batch**.
- With `loss_type="dapo"` each micro-batch loss is `sum(per_token_loss · mask) / normalizer`, where the normalizer is
  `num_items_in_batch · grad_accum / steps_per_generation` = all completion tokens of the step. This is the
  "dilution" channel.
- TRL already logs `frac_reward_zero_std` (= 1 − p) per generation call.

## 2. Group-aligned micro-batches

To skip compute for uninformative groups, a micro-batch must contain **only** such rows. `FilterGRPOTrainer`
overrides `_prepare_inputs` to shuffle at **group** level instead of row level, and sets micro-batch size 8 =
`num_generations`, so every micro-batch is exactly one group. This is applied to all configs (including A) so the
data order mechanism is identical everywhere; since the update is a sum over micro-batches, row vs. group shuffling
does not change the gradient.

## 3. Per-config logic

`_generate_and_score_completions` (override):

| config | before generation | after generation |
|---|---|---|
| A, E | — | return TRL's output unchanged |
| D | for each group whose prompt had mean reward 1.0 the last time it was generated: drop that history entry (defer once) and replace the group with a random prompt from the pool that is not in the batch and not flagged | return unchanged |
| B, F | — | reorder so valid groups come first, pad with invalid groups to keep 16 groups, set `num_items_in_batch` = tokens of valid groups, zero advantages of padding groups |
| C | — | keep valid groups; while < 16 and rounds < 4: generate `k = ceil(missing / p_ema × 1.3)` new prompts (≥ 2, ≤ 16) excluding prompts already used this step; merge outputs (re-pad tensors to a common width); take the first 16 valid groups; then as B |

`training_step` (override): it first calls `_prepare_inputs` itself (this is where generation happens and the
micro-batch is selected); for **B, C, E**, a micro-batch whose advantages are all zero returns a zero loss
**without** forward/backward. `_prepare_inputs` is made idempotent (returns a dict unchanged) because HF
`Trainer.training_step` calls it again.

Why E has exactly A's gradient: A's zero-advantage micro-batches contribute exactly 0 to the summed loss (β = 0),
and E keeps A's normalizer; skipping them removes only zero terms.

Why F has exactly B's gradient: B's padding groups contribute 0 and B's normalizer is copied; F just computes them.

The reward function also records, per prompt index, the group's mean reward (`HISTORY`), used by D.

## 4. Timing

A `TrainerCallback` measures wall time from `on_step_begin` to `on_step_end` (with `cuda.synchronize`), and the
trainer accumulates time spent inside `_generate_and_score_completions` (all rounds) as `G`; `U = step − G`.
Note that `G` includes TRL's forward pass computing `old_per_token_logps` (needed for the vLLM importance-sampling
correction). The callback stops training when cumulative step time reaches the budget and writes
`step_stats.jsonl` (per step: times, rounds, completions, tokens, `p_round1`, valid groups used, deferrals, memory).

## 5. Evaluation

[`src/eval_passk.py`](../src/eval_passk.py) loads the base model once in vLLM (`enable_lora=True`, rank 16) and
evaluates each adapter via `LoRARequest`. Same system prompt and chat template as training. GSM8K: numeric match of
the last `\boxed{}` / `####`. MATH-500: content of the last brace-matched `\boxed{...}` compared with
`math_verify.verify(parse(gold), parse(pred))`. Fixed problem subsets (`np.random.default_rng(12345)`), so every model
is scored on the same problems — required for the paired bootstrap in `analyze.py`.

## 6. Pitfalls encountered

| problem | symptom | fix |
|---|---|---|
| reward fallback exploited by truncation | truncated answers scored via "last number in text" | removed fallback; `\boxed{}` prompt |
| `####` format ignored by Qwen | only 9% of answers used it | switched to `\boxed{}` (model's native habit): 69% → 94% within 60 steps |
| `training_step` receives the raw batch | `TypeError: list indices must be integers` when checking advantages | call `_prepare_inputs` inside `training_step`, make it idempotent |
| C refill regenerated a full batch | 2× generation even when 1–3 groups were missing | size refill by a running estimate of p |
| TRL loads string model ids in float32 | 2× memory | `model_init_kwargs={"dtype": "bfloat16"}` |
| Python 3.10 on older AMIs | pip resolves to old TRL/vLLM combos | use Python ≥ 3.11 (here: DLAMI's 3.13) |
| `log_completions` prints nothing | `rich` not installed | install `rich` (parquet is written regardless) |
| refill tensors have different widths | concat fails | `merge_outputs` re-pads left (prompt) / right (completion) per key |
