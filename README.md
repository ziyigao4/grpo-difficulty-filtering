# Difficulty Filtering for GRPO under a Fixed Compute Budget

**Does removing "uninformative" prompt groups make GRPO more compute-efficient for a small model — and if so, why?**

A controlled study of difficulty filtering (in the spirit of DAPO's *dynamic sampling*) for RL with verifiable
rewards (RLVR), run on a single 24 GB GPU with Qwen2.5-1.5B-Instruct + LoRA on GSM8K.
Every configuration gets **the same 6 GPU-hours**, and accuracy is compared **per unit of compute**, not per step.

> **TL;DR**
> - As training progresses, the share of prompt groups whose 8 answers are *all correct or all wrong*
>   (zero advantage ⇒ zero gradient) grows from ~10% to ~70%.
> - **DAPO-style "drop and refill"** needs ~3 generation rounds per step late in training, gets ~40% fewer
>   updates in the same time, and ends **slightly worse** than the baseline.
> - **"Drop, don't refill"** reaches the baseline's final accuracy **~2× faster** and ends
>   **+1.5 pts higher on GSM8K** (95% CI [+0.2, +2.8]).
> - **Ablation:** a variant with *exactly the baseline's gradient* that merely **skips the forward/backward pass
>   on zero-advantage groups** reproduces the gain (+1.4 pts); a variant with the filtered loss normalizer but
>   full compute matches the baseline. ⇒ **The benefit is entirely compute saving** (~1.8× more optimizer steps
>   per GPU-hour), not a change in the learning signal.
> - None of the variants changes the RLVR pass@k picture: RL improves pass@1, while the base model catches up at
>   large k (consistent with Yue et al., 2025).

![main result](results/figures/fig_ablation_real.png)

---

## Contents

1. [Background and research question](#1-background-and-research-question)
2. [Setup](#2-setup)
3. [Configurations](#3-configurations)
4. [Results](#4-results)
5. [Discussion](#5-discussion)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Repository layout](#8-repository-layout)
9. [References](#9-references)

More detail: [`docs/experiment_design.md`](docs/experiment_design.md) ·
[`docs/implementation_notes.md`](docs/implementation_notes.md) ·
[`docs/research_log.md`](docs/research_log.md) · [`docs/reproduce.md`](docs/reproduce.md) ·
[`results/final_results.md`](results/final_results.md)

---

## 1. Background and research question

**GRPO** samples a *group* of G answers per prompt and uses the group-normalized reward as the advantage:
`A_i = (r_i − mean(r)) / (std(r) + ε)`. With a binary correctness reward, a group in which **all G answers are
correct (or all wrong)** has `std = 0` ⇒ `A_i = 0` for every answer ⇒ with `β = 0` (no KL term, the TRL default)
its per-token loss `−min(ρA, clip(ρ)A)` is exactly zero. Such groups contribute **no gradient direction**, but
in a standard implementation they still

1. cost generation time (we only learn they are useless after scoring),
2. cost a full forward/backward pass, and
3. enter the loss normalizer (token-level `"dapo"` loss divides by all completion tokens), shrinking the effective
   step size — by a different amount each step.

DAPO (Yu et al., 2025) proposes *dynamic sampling*: discard such groups and keep sampling until the batch is full of
informative groups. That improves the quality of each step but costs extra generation (≈ `1/p` times, where `p` is
the fraction of informative groups).

**Question.** For a *small* model on a *fixed compute budget*, does difficulty filtering improve accuracy per
GPU-hour? Which variant, and what is the mechanism?

A simple cost model frames the trade-off. With generation time `G`, update time `U` and informative fraction `p`:

| variant | time per step |
|---|---|
| baseline | `G + U` |
| drop + refill | `G/p + U` |
| drop, skip compute on dropped groups | `G + p·U` |

Filtering helps only if (progress per step) / (time per step) improves. The numerators can only be measured.

## 2. Setup

| | |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct`, bf16, LoRA r=16, α=32, all linear layers |
| Algorithm | GRPO via TRL 1.19.0 `GRPOTrainer` (`loss_type="dapo"`, `β=0`, `ε=0.2`, `num_iterations=1`, group-level reward scaling — all TRL defaults) |
| Rollouts | vLLM 0.34.0 **colocate** mode (shares the GPU with training, `gpu_memory_utilization=0.3`); vLLM importance-sampling correction on (default) |
| Batch | 16 prompts × 8 generations = 128 completions per optimizer step; micro-batch 8 (= one group); 16 accumulation steps |
| Lengths | max completion 512 tokens, vLLM max model length 1024 |
| Optimizer | AdamW, lr 1e-5, linear schedule over 100k nominal steps (≈ constant within a 6 h run), no warmup |
| Sampling (train) | temperature 1.0, top-p 1.0 (TRL defaults) |
| Train data | Fixed random **2,000-question subset** of GSM8K train (≈ 4 epochs in 6 h for the baseline; needed so that the history-based variant D has a history) |
| Prompt | system: `Please reason step by step, and put your final answer within \boxed{}.` |
| Reward | 1 if the last `\boxed{number}` (or `#### number`) equals the gold answer, else 0. **No "last number in the text" fallback** (it was found to reward truncated answers) |
| Budget | **6 h of training-step wall time per run** (model loading and evaluation excluded); checkpoints every 50 steps |
| Hardware | 1× NVIDIA A10G 24 GB (AWS `g5.xlarge`), two instances in parallel for rounds 2–3 |
| Evaluation | GSM8K test and MATH-500, fixed random 500-problem subsets, n = 4 samples, T = 0.6, top-p 0.95, max 1024 tokens; pass@k with the unbiased estimator `1 − C(n−c,k)/C(n,k)`; MATH answers checked with `math-verify` |
| Stage-2 eval | MATH-500 subset of 300 problems, n = 64, k = 1…64 |
| Seeds | 3 for A–D, 2 for E–F |
| Statistics | final pass@1: mean ± std over seeds; difference to A: paired bootstrap over problems (seed-averaged), 95% CI |

## 3. Configurations

All configurations share the setup above and differ only in how zero-advantage groups are treated.

| | name | what changes | gradient vs. A | compute vs. A |
|---|---|---|---|---|
| **A** | baseline | vanilla TRL | — | — |
| **B** | drop | zero-adv groups removed from the update: their micro-batches are skipped **and** the loss normalizer counts valid tokens only | same direction, larger effective step | less update compute |
| **C** | drop + refill (DAPO dynamic sampling) | after dropping, generate additional prompt groups until 16 informative groups are collected (≤ 4 rounds; refill size adapts to a running estimate of `p`) | same as B | more generation |
| **D** | history skip (my design) | before generation, a prompt whose **last** group was all-correct is deferred once (swapped for another prompt); update identical to A | same as A | ≈ same |
| **E** | skip-only (ablation) | **identical gradient to A** (normalizer still counts all tokens); just skips the forward/backward of zero-adv micro-batches | identical | less update compute |
| **F** | renorm-only (ablation) | **identical gradient to B** (valid-token normalizer) but every micro-batch is still computed | same as B | same as A |

E and F decompose B into its two ingredients: *compute saving* (E) and *loss renormalization* (F).
Implementation details (how micro-batches are made group-aligned so they can be skipped, how refill batches are
merged, etc.) are in [`docs/implementation_notes.md`](docs/implementation_notes.md).

## 4. Results

### 4.1 Main table (6 GPU-h per run)

| config | seeds | steps | U s/step | G s/step | gen rounds/step | p (last 50 steps) | **GSM8K pass@1** | vs A (95% CI) | GPU-h to reach A's final GSM8K | MATH pass@1 | vs A (95% CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | – | – | – | – | – | – | 0.626 | – | – | 0.512 | – |
| A baseline | 3 | 508 | 28.5 | 14.1 | 1.00 | 0.31 | 0.758 ± 0.009 | – | 4.26 | 0.557 ± 0.002 | – |
| B drop | 3 | 926 | 9.4 | 13.9 | 1.00 | 0.23 | **0.773 ± 0.006** | **+0.015 [+0.002, +0.028]** | **1.97** | 0.560 ± 0.005 | +0.003 [−0.008, +0.014] |
| C drop+refill | 3 | 312 | 30.0 | 39.4 | 3.06 | 0.30 | 0.753 ± 0.002 | −0.005 [−0.015, +0.006] | not reached | 0.552 ± 0.006 | −0.005 [−0.015, +0.004] |
| D history skip | 3 | 496 | 29.2 | 14.5 | 1.00 | 0.44 | 0.762 ± 0.002 | +0.003 [−0.007, +0.013] | 3.93 | 0.562 ± 0.008 | +0.005 [−0.005, +0.015] |
| E skip-only | 2 | 910 | 9.8 | 14.0 | 1.00 | 0.24 | **0.772 ± 0.010** | **+0.014 [+0.002, +0.026]** | 3.15 | 0.561 ± 0.005 | +0.005 [−0.008, +0.017] |
| F renorm-only | 2 | 507 | 28.5 | 14.2 | 1.00 | 0.33 | 0.752 ± 0.008 | −0.006 [−0.017, +0.006] | 3.92 | 0.554 ± 0.008 | −0.003 [−0.014, +0.008] |

`G` = generation + scoring (includes TRL's extra forward pass for old log-probs); `U` = forward/backward/optimizer.
"GPU-h to reach A's final" uses linear interpolation on the seed-averaged checkpoint curve and is sensitive to
single-checkpoint noise (e.g. B's early checkpoint at 0.8 h); compare final accuracies when in doubt.

### 4.2 Accuracy vs. compute

![accuracy vs compute](results/figures/fig_main_real.png)

### 4.3 Training dynamics

![dynamics](results/figures/fig_dynamics_real.png)

- **p collapses**: the informative fraction drops from ~0.9 to ~0.3 for A (0.2 for B/E, which train further).
- **D** visibly lifts p from epoch 2 on (the first time history exists), and its training reward is lower because
  it skips easy prompts — expected, and not a sign of worse learning.
- **Time per step**: A 43 s, B/E ≈ 23 s, C 69 s.

### 4.4 pass@k (stage 2)

![pass@k](results/figures/fig_passk_real.png)

| model (MATH, n = 64) | k=1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| base | .506 | .615 | .701 | .772 | **.830** | **.878** | **.913** |
| A_s0 | .557 | .641 | .711 | .773 | .827 | .872 | .910 |
| B_s0 | **.564** | **.648** | **.716** | **.776** | **.831** | .877 | .907 |
| C_s0 | .552 | .635 | .707 | .769 | .823 | .867 | .900 |
| D_s0 | .561 | .645 | .715 | .775 | .828 | .869 | .897 |

RL gains ~5 pts at pass@1; the curves cross around k ≈ 8–16 and the base model is on par or ahead at k = 64.

## 5. Discussion

1. **The informative fraction p is the key state variable.** It collapses as the model learns the training set,
   which is exactly when filtering could matter most — and when refilling is most expensive.
2. **Refilling (C) loses under a compute budget.** Each C step is ~1.6× as expensive as an A step (69 s vs 43 s),
   so a C step would need ≥ 1.6× the progress of an A step to break even. It does not get there: C ends 0.5 pts
   below A and never reaches A's final accuracy within the budget. On this hardware/implementation, *better steps*
   do not compensate for *fewer steps*.
3. **Dropping without refilling (B) wins, and the ablation says why.** E has *exactly* A's gradient yet matches B;
   F has *exactly* B's gradient yet matches A. So the gain is not a better learning signal (the renormalization is
   irrelevant here) — it is that zero-advantage micro-batches carry no gradient and skipping them cuts the update
   time from 28.5 s to ~9.5 s, giving ~1.8× more optimizer steps per GPU-hour. In practice this is a **free
   optimization for any GRPO implementation**: it leaves the update mathematically unchanged.
4. **History-based skipping (D)** keeps p substantially higher (0.44 vs 0.31) at no generation cost, but more
   informative groups per step did not translate into accuracy at this budget. A natural extension is D + E
   (defer known-easy prompts *and* skip residual zero-adv compute).
5. **Transfer to MATH** is small for every variant (+4–5 pts over base) and differences between variants are
   within noise; the training signal is GSM8K-only.
6. **Capability ceiling.** None of the filtering schemes changes the pass@k crossover: improvements concentrate
   on pass@1 (sharpening), not on expanding what the model can solve at large k.

## 6. Limitations

- **One setting**: one model size (1.5B), one training distribution (GSM8K, 2k-question subset, multi-epoch), LoRA
  only. Conclusions are claimed for this small-model / limited-compute / single-GPU regime only.
- **Seeds**: 3 for A–D, 2 for E–F. The bootstrap CIs cover problem sampling only, not seed variance (shown as ±std).
- **Evaluation noise**: 500 problems × 4 samples gives a per-model SE of ~1 pt; differences of ~1 pt between
  variants are near the noise floor (B and E are the only configurations whose CI vs A excludes 0).
- **C's implementation is synchronous**: each refill round is a separate vLLM call plus a log-prob forward pass on
  a colocated GPU. Larger generation batches or asynchronous generation (as in DAPO's setup) would make refilling
  cheaper. The conclusion is "refilling does not pay off *in this setting*", not "dynamic sampling does not work".
- **Format learning**: base model uses `\boxed{}` in ~85% of answers vs ~100% after RL, so part of the pass@1
  gain is format compliance (controlled for by using the same prompt and extractor for every model).
- **D's design space** (threshold, number of deferrals, also deferring all-wrong prompts) was not explored.

## 7. Reproducing

Short version (details, AWS setup and cost in [`docs/reproduce.md`](docs/reproduce.md)):

```bash
# 1 GPU with ≥ 24 GB, NVIDIA driver ≥ 580 (CUDA 13 wheels), Python ≥ 3.11
bash scripts/setup_env.sh                 # venv + pinned packages
source ~/venv/bin/activate

# one training run (6 GPU-hours, writes runs/<CFG>_s<SEED>/)
python src/train_grpo.py --config B --seed 0 --train_subset 2000 --time_budget_h 6 --save_steps 50

# evaluate checkpoints / finals (writes results/<tag>__<dataset>.json)
python src/eval_passk.py --adapters base runs/B_s0/checkpoint-100 runs/B_s0/final \
    --datasets gsm8k math --n 4 --limit 500 --out_dir results

# tables + figures (writes analysis/)
python src/analyze.py --runs runs --results results --passk results_passk --out analysis
```

`scripts/run_experiment.sh CFG SEED` wraps a single run; `scripts/round{1,2,3}/` contain the exact queue scripts
used for the reported runs (including automatic evaluation and auto-shutdown).

Cost of the full study: ≈ 120 GPU-hours on `g5.xlarge` (~$1.01/h on-demand) ≈ **$120**.

## 8. Repository layout

```
src/
  train_grpo.py        GRPO training with configs A–F (TRL 1.19 GRPOTrainer subclass)
  eval_passk.py        vLLM pass@k evaluation (base + LoRA adapters), GSM8K / MATH-500
  analyze.py           summary table, paired bootstrap CIs, all figures
scripts/
  setup_env.sh         environment setup (pinned versions)
  run_experiment.sh    one run
  auto_shutdown.sh     stop the machine when a job finishes (cost guard)
  round1/ round2/ round3/   exact queues used for the reported experiments
dev/
  day1_smoke_test.py   0.5B end-to-end smoke test (pipeline check)
  day2_pilot.py        1.5B 60-step pilot used to size the main runs
results/
  final_results.md     all final numbers
  figures/             figures shown above
  plot_from_transcribed.py   re-creates the figures from the numbers in final_results.md
docs/
  experiment_design.md     hypotheses, cost model, design decisions
  implementation_notes.md  how A–F are implemented inside TRL; pitfalls
  research_log.md          chronological log: what was tried, what broke, what was learned
  reproduce.md             step-by-step reproduction on AWS, cost control
requirements.txt
```

Raw artifacts (LoRA checkpoints, per-problem eval JSONs, step logs; ~10 GB) are not in git; see
[`docs/reproduce.md`](docs/reproduce.md#raw-artifacts) for what each run directory contains.

## 9. References

- Shao et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (GRPO).
- Yu et al. (2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (dynamic sampling, token-level loss).
- Liu et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO; loss normalization biases).
- Yue et al. (2025). *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?* (pass@k crossover).
- Chen et al. (2021). *Evaluating Large Language Models Trained on Code* (unbiased pass@k estimator).
- Cobbe et al. (2021). *Training Verifiers to Solve Math Word Problems* (GSM8K). Hendrycks et al. (2021) / Lightman et al. (2023) (MATH, MATH-500).
- TRL (`huggingface/trl`, v1.19.0), vLLM (v0.34.0), PEFT (v0.22.0).
