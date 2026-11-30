# Research log

Chronological record of the project (Nov 23 – Nov 30, 2026): what was planned, what was observed at each step,
and how each observation changed the plan. Times in UTC.

## 0. Planning (Nov 23–24)

- Goal: a small, rigorous RLVR project. Question: does filtering uninformative GRPO groups improve learning
  efficiency for a small model at equal compute?
- Positioned as a **reproduction and efficiency analysis of DAPO's dynamic sampling** under a small budget, plus one
  original variant (D, history-based skipping).
- Constraints: ~7 days, ~$200 AWS budget, one A10G (g5.xlarge, us-west-2, on-demand quota 8 vCPU).
- Planned configs: A baseline, B drop, C drop+refill, D history skip. Metrics: pass@1 vs cumulative GPU time;
  pass@k with the unbiased estimator; ≥ 2 seeds.

## 1. Environment and smoke test (Nov 25)

- AWS Budget alerts at $100 / $150. `g5.xlarge` with the Deep Learning OSS Nvidia Driver AMI (PyTorch 2.14,
  Ubuntu 26.04; driver 595, CUDA 13). `us-west-2a` and `2b` had **insufficient g5 capacity**; launched in `2c`.
- Code review of the smoke test against TRL 1.19.0 source found: 1 prompt/step (useless for filtering), reward
  fallback that rewards truncated answers, model loaded in fp32, Python ≥ 3.11 requirement.
- Environment: Python 3.13 venv, vLLM 0.34.0, TRL 1.19.0, PEFT 0.22.0, torch 2.14 (cu130).
- **Smoke test** (0.5B, 20 steps, 4 prompts/step): pipeline works (6 s/step). Mean reward ≈ 0.45, but only **9%**
  of answers used the requested `#### n` format and **45%** were scored by the last-number fallback ⇒ switched to
  `\boxed{}` and removed the fallback.

## 2. Pilot (Nov 25, `dev/day2_pilot.py`)

1.5B, baseline, 60 steps, 16 prompts/step:

| steps | reward | p | not-boxed | mean length |
|---|---|---|---|---|
| 1–10 | 0.52 | 0.90 | 31% | 260 |
| 31–40 | 0.78 | 0.54 | 7% | 311 |
| 51–60 | 0.78 | 0.53 | 6% | 309 |

- 43.4 s/step: **G = 14.5 s, U = 29.0 s** (U > G). Peak training memory 10.6 GB.
- p falls fast (0.90 → 0.53) ⇒ filtering is relevant. Cost model predicted C at ~56 s/step at p ≈ 0.55 — viable.
- Much of the early reward gain is **format** (not-boxed 31% → 6%).
- Quick eval (100 problems, n=4): base GSM8K pass@1 0.632 / pass@4 0.850 → pilot 0.752 / 0.840. pass@1 up 12 pts
  while pass@4 does not move: first hint of the Yue et al. pattern.
- Decisions: 6 GPU-h per run (~500 baseline steps), lr kept at 1e-5.

## 3. Implementing B/C/D + evaluation (Nov 25)

- Read TRL internals (see `implementation_notes.md`). Implemented group-aligned micro-batches, skip logic, refill
  with output merging, history-based deferral; evaluation with vLLM LoRA and `math-verify`.
- 3-step tests of each config: bug in `training_step` (it receives the raw batch, not the prepared micro-batch) —
  fixed. C test showed refill regenerating a full 16-prompt batch even when 1–3 groups were missing — changed to
  sizing by a running estimate of p.
- **Design change**: 6 h ≈ one pass over GSM8K train, so D would rarely see a prompt twice. Switched **all**
  configs to a fixed 2,000-question subset (≈ 4 epochs).

## 4. Round 1: A, C, D × 2 seeds (Nov 25 23:03 – Nov 27 15:39)

Sequential queue on one instance, followed by automatic evaluation and auto-shutdown.

| | steps | s/step | GSM8K | MATH |
|---|---|---|---|---|
| A | 508 | 43 | 0.764 | 0.556 |
| C | 312 | 69 (3.07 rounds) | 0.753 | 0.548 |
| D | 496 | 44 | 0.762 | 0.557 |

- C: refill gets expensive as p → 0.3; fewer steps ⇒ no gain. D: p stays at 0.43–0.62 from epoch 2, accuracy = A.
- Stage 2 (n=64): base overtakes all RL models at k = 64 (0.913 vs 0.897–0.910).
- **Open question**: is C losing because *refill is too expensive* or because *filtering itself is useless*? ⇒ run B.

## 5. Round 2: B × 2, third seed for A/C/D (Nov 27 19:50 – Nov 28 17:11)

- Two instances in parallel. The AMI snapshot for cloning was slow (stuck at 33%), so the second instance was
  launched fresh from the same DLAMI and the environment re-installed (same pinned versions); runs were copied to
  instance 1 over the VPC with a temporary SSH key before evaluation.
- **B: 926 steps (23 s/step, U drops 28.5 → 9.4 s), GSM8K +1.5–1.8 pts vs A (CI excludes 0), reaches A's final
  accuracy ~2× faster.** ⇒ filtering helps; refilling is what hurts.
- **New confound**: B changes two things — it skips compute *and* renormalizes the loss (larger effective step).

## 6. Round 3: ablations E, F × 2 + B seed 3 (Nov 29 09:04 – Nov 30 06:30)

- E: A's gradient, skip zero-adv compute. F: B's gradient, full compute.
- Training-log preview already decisive: E 900–920 steps / reward 0.906 ≈ B; F 506–507 steps / reward 0.867 ≈ A.
- Test: E +1.4 pts (CI [+0.2, +2.6]) ≈ B; F −0.6 pts ≈ A.
- **Conclusion: B's gain is entirely compute saving.**

## 7. Cost

| item | GPU-h | ≈ $ |
|---|---|---|
| smoke test, pilot, tests | ~3 | 3 |
| round 1 (6 runs + eval) | ~41 | 41 |
| round 2 (5 runs + eval, 2 instances) | ~34 | 34 |
| round 3 (5 runs + eval, 2 instances) | ~34 | 34 |
| idle / setup / storage | — | ~8 |
| **total** | **~112** | **~120** |

## 8. Lessons

- Measure the cost model's terms (G, U, p) in a pilot before committing; the dominant term (U > G here) decides
  which optimization matters.
- When a variant changes two things, ablate them separately — the "obvious" mechanism (better gradient signal) was
  not the real one.
- Always compare at equal compute; per-step comparisons would have favoured C.
- Inspect completions early: the first reward function was being gamed by truncation.
- Automate evaluation and shutdown for long queues; it kept idle cost near zero.
