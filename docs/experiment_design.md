# Experiment design

This document records *why* the experiments look the way they do: the hypotheses, the cost model, and every
design decision that affects how the numbers should be read.

## 1. Why zero-advantage groups matter

GRPO advantage for answer *i* of a prompt with group rewards `r_1..r_G`:

```
A_i = (r_i - mean(r)) / (std(r) + 1e-4)          # TRL scale_rewards="group"
```

With a 0/1 reward, a group is **uninformative** iff all G answers have the same reward (all correct or all wrong).
Then `A_i = 0` for all i, and with `β = 0` the clipped surrogate `-min(ρ·A, clip(ρ, 1±ε)·A)` is identically 0.

Consequences in a standard implementation:

| effect | why | does dropping the group change it? |
|---|---|---|
| no gradient direction | `A = 0` | no — the group never contributed direction |
| wasted generation | we only know after scoring | only if we avoid sampling it (D) |
| wasted forward/backward | rows are still in micro-batches | yes, if micro-batches containing only such rows are skipped (B, E) |
| diluted step size | `loss_type="dapo"` divides by **all** completion tokens in the generation batch | yes, if the normalizer counts only valid tokens (B, F) |
| noisier gradient | fewer effective samples per step | only by adding samples (C) |

Expected risk: deferring/dropping all-wrong groups means the hardest prompts are never learned from — but they
carried no gradient anyway under GRPO, so dropping them loses nothing *at that step*.

## 2. Cost model

Per optimizer step, with `G` = generation + scoring time, `U` = update time, `p` = informative fraction:

| variant | time / step | generated groups / step |
|---|---|---|
| A | `G + U` | 16 |
| B, E | `G + p·U` (skipped micro-batches) | 16 |
| C | `≈ G/p + U` | `≈ 16/p` |
| D | `G + U` | 16 |
| F | `G + U` | 16 |

Measured in the pilot (60 steps, 1.5B): `G ≈ 14.5 s`, `U ≈ 29.0 s`. Because **U > G** in this setup (LoRA backward
over 128 sequences of up to ~800 tokens with gradient checkpointing, vs. fast vLLM generation), skipping update
compute is potentially worth more than avoiding generation, and refilling is cheaper than one might expect
(`p = 0.55` ⇒ ~56 s vs 43 s per step) — the pilot therefore predicted C to be *viable*. In the full runs p fell to
~0.3 and C needed ~3 rounds/step (69 s/step), which is what sank it.

A variant is worth it iff `(progress per step) / (time per step)` beats A's. The numerators are what the
experiment measures.

## 3. Primary metric and comparisons

- **Primary**: test pass@1 as a function of **cumulative training-step wall time** (GPU-hours). Secondary x-axis:
  cumulative generated tokens.
- **Equal budget**: every run stops at 6 h of training-step time (`--time_budget_h 6`). Model loading,
  checkpointing I/O between steps and evaluation are excluded (measured by a callback around each optimizer step).
- **Summary statistics**: final pass@1 (mean ± std over seeds), paired difference to A with a bootstrap CI over
  problems, and "GPU-h to reach A's final pass@1".

## 4. Decisions and their rationale

| decision | alternatives considered | reason |
|---|---|---|
| Qwen2.5-1.5B-Instruct | 0.5B (debug only), 3B+ | fits single A10G with colocated vLLM; non-trivial GSM8K accuracy (≈ 0.63) so groups are mixed |
| LoRA r=16 | full fine-tuning | memory on 24 GB with vLLM colocated; cheap checkpoints (tens of MB) |
| vLLM colocate | vLLM server mode, `AsyncGRPOTrainer` | only one GPU; server mode needs ≥ 2; `AsyncGRPOTrainer` has no colocate mode and always drops zero-std groups (no on/off switch) |
| 16 prompts/step | 1 (smoke test), 4 | with 1–4 prompts most steps would have 0–1 informative groups; 16 keeps steps comparable and p measurable |
| `\boxed{}` prompt, no last-number fallback | `#### n` format + fallback | day-1 smoke test: only 9% of 0.5B answers used `####`, 45% were scored via the fallback, and the fallback rewarded truncated answers whose last intermediate value happened to equal the answer |
| 2,000-question train subset | full 7,473 | full set ≈ 1 epoch in 6 h ⇒ D (history-based) would almost never see a prompt twice. Fixed subset (seed 12345) shared by all configs; gives ≈ 4 epochs for A |
| 6 h budget per run | 3 h, 12 h | pilot: most gain happens in the first hour; 6 h allows ~500 A steps (≈ 1 full GSM8K pass) within the $200 total budget |
| eval: 500 problems, n=4 | n=1, full test sets | SE ≈ 1 pt per model at ~5 min per checkpoint; same fixed subset for every model |
| stage-2: MATH 300 problems, n=64 | GSM8K | GSM8K saturates at large k; MATH separates the curves |
| T=0.6, top-p 0.95 for eval | greedy | pass@k needs sampling; fixed for every model so comparisons are fair |
| decomposition E/F | none | B changes two things at once (skipping compute and normalizer); E and F isolate each |

## 5. What would falsify the conclusions

- If F (renorm-only) had matched B, the gain would be an effective-learning-rate effect (then simply raising A's
  learning rate should reproduce it).
- If E (skip-only) had *not* matched B, skipping compute would be insufficient and the normalizer would matter.
- Observed: E ≈ B and F ≈ A on both training reward (B 0.905, E 0.906, A 0.870, F 0.867, last-50-step means)
  and test pass@1. Conclusion: compute saving explains the gain.

## 6. Hypotheses that were *not* supported

- **DAPO refill helps a small model at equal compute** (C) — not supported in this setting.
- **Deferring known-easy prompts improves accuracy** (D) — it raises p but not accuracy at this budget.
- **Filtering changes the pass@k crossover** — no; all variants behave like A at large k.
