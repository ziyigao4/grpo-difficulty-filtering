# Final results (all runs: 6 GPU-h each, Qwen2.5-1.5B-Instruct + LoRA, GSM8K 2000-question train subset)

Eval: GSM8K test & MATH-500, 500 problems each, n=4 samples, T=0.6, top_p=0.95, max 1024 tokens.
`vs A` = paired difference over the same problems (seed-averaged), 95% bootstrap CI over problems
(does not include seed-to-seed variance; see ± std over seeds).

| config | seeds | steps | U s/step | G s/step | gen rounds | p last50 | GSM8K pass@1 | GSM8K vs A | h to A-final (GSM8K) | MATH pass@1 | MATH vs A |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | – | – | – | – | – | – | 0.626 | – | – | 0.512 | – |
| A baseline | 3 | 508 | 28.5 | 14.1 | 1.00 | 0.31 | 0.758 ± 0.009 | – | 4.26 | 0.557 ± 0.002 | – |
| B drop (skip + renorm) | 3 | 926 | 9.4 | 13.9 | 1.00 | 0.23 | 0.773 ± 0.006 | +0.015 [+0.002, +0.028] | 1.97 | 0.560 ± 0.005 | +0.003 [-0.008, +0.014] |
| C drop+refill (DAPO) | 3 | 312 | 30.0 | 39.4 | 3.06 | 0.30 | 0.753 ± 0.002 | -0.005 [-0.015, +0.006] | not reached | 0.552 ± 0.006 | -0.005 [-0.015, +0.004] |
| D history skip | 3 | 496 | 29.2 | 14.5 | 1.00 | 0.44 | 0.762 ± 0.002 | +0.003 [-0.007, +0.013] | 3.93 | 0.562 ± 0.008 | +0.005 [-0.005, +0.015] |
| E skip-only (A's gradient) | 2 | 910 | 9.8 | 14.0 | 1.00 | 0.24 | 0.772 ± 0.010 | +0.014 [+0.002, +0.026] | 3.15 | 0.561 ± 0.005 | +0.005 [-0.008, +0.017] |
| F renorm-only (B's gradient, full compute) | 2 | 507 | 28.5 | 14.2 | 1.00 | 0.33 | 0.752 ± 0.008 | -0.006 [-0.017, +0.006] | 3.92 | 0.554 ± 0.008 | -0.003 [-0.014, +0.008] |

Stage 2 (MATH-500 subset, 300 problems, n=64), pass@k for k = 1, 2, 4, 8, 16, 32, 64:

| model | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| base | .506 | .615 | .701 | .772 | .830 | .878 | .913 |
| A_s0 | .557 | .641 | .711 | .773 | .827 | .872 | .910 |
| B_s0 | .564 | .648 | .716 | .776 | .831 | .877 | .907 |
| C_s0 | .552 | .635 | .707 | .769 | .823 | .867 | .900 |
| D_s0 | .561 | .645 | .715 | .775 | .828 | .869 | .897 |

Key takeaways
1. Zero-advantage groups grow from ~10% to ~70% of groups during training (p: 0.9 -> 0.3).
2. DAPO-style refill (C) costs ~3 generation rounds/step late in training -> 40% fewer updates at equal compute -> no gain.
3. Dropping them (B) gives +1.5 pts GSM8K and reaches A's final accuracy ~2x faster.
4. Ablation: E (identical gradient to A, just skips the zero-gradient compute) reproduces B; F (B's normalizer, full compute) matches A.
   => B's benefit is entirely the compute saving (≈1.8x more optimizer steps per GPU-hour), not the loss normalization.
5. History skip (D) keeps p higher (0.44 vs 0.31) but does not translate into accuracy at this budget.
6. All RL variants gain at pass@1 but are matched/overtaken by the base model at large k (Yue et al. 2025); filtering does not change this.
7. MATH (out-of-distribution) differences are all within noise.
