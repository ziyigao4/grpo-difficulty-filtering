# Reproducing the study

## 1. Hardware and software

- 1 NVIDIA GPU with ≥ 24 GB (used: A10G on AWS `g5.xlarge`, 4 vCPU, 16 GB RAM). Peak training memory ≈ 10.6 GB
  plus vLLM's 30% share.
- NVIDIA driver ≥ 580 (the PyPI torch wheels pulled by vLLM 0.34 are CUDA 13 builds). Used: 595.
- Python ≥ 3.11 (TRL ≥ 1.15 and vLLM ≥ 0.32 dropped 3.10). Used: 3.13 (DLAMI's `/opt/pytorch/bin/python`).
- Pinned packages: see [`../requirements.txt`](../requirements.txt).

## 2. AWS setup used (us-west-2)

1. Request "Running On-Demand G and VT instances" quota ≥ 4 vCPU (8 for two instances in parallel).
2. AWS Budgets: monthly cost budget with email alerts at 50% / 75%.
3. Launch `g5.xlarge` from *Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.14 (Ubuntu 26.04)*, 100 GB gp3 root
   volume. If you get *Insufficient capacity*, pick another availability zone explicitly (2a/2b failed, 2c worked).
4. Connect with EC2 Instance Connect (browser) or SSH. Run everything inside `tmux`.
5. Instance shutdown behaviour must be **stop** (default), not terminate, so `sudo shutdown -h now` at the end of a
   queue stops billing but keeps the disk.

## 3. Environment

```bash
git clone <this repo> ~/grpo && cd ~/grpo
bash scripts/setup_env.sh        # creates ~/venv with the pinned versions and checks CUDA
source ~/venv/bin/activate
```

## 4. Pipeline checks (optional, ~5 min each)

```bash
python dev/day1_smoke_test.py               # 0.5B, 20 steps: data -> rollout -> reward -> update
python dev/day2_pilot.py --max_steps 60     # 1.5B baseline, measures G / U / p
python src/train_grpo.py --config C --max_steps 3 --save_steps 1000 --out runs/test_C   # any config
```

## 5. Main runs

Each run = 6 h of training-step time, ≈ $6.

```bash
bash scripts/run_experiment.sh A 0      # -> runs/A_s0/, logs/A_s0.log
# configs: A B C D E F ; seeds used: A–D: 0 1 2, E–F: 0 1
```

Exact queues used for the reported numbers (sequential runs → evaluation → auto-shutdown) are in
`scripts/round1/`, `scripts/round2/`, `scripts/round3/`. They assume the files of `src/` were copied flat into
`~/grpo` (as on the machines used); see [`../scripts/README.md`](../scripts/README.md).

## 6. Evaluation

```bash
# stage 1: every 100-step checkpoint + final, both datasets, 500 problems, n=4  (~5 min per model)
python src/eval_passk.py --adapters base runs/A_s0/checkpoint-100 ... runs/A_s0/final \
    --datasets gsm8k math --n 4 --limit 500 --out_dir results
# stage 2: final models, MATH only, 300 problems, n=64  (~40 min per model)
python src/eval_passk.py --adapters base runs/A_s0/final runs/B_s0/final runs/C_s0/final runs/D_s0/final \
    --datasets math --n 64 --limit 300 --out_dir results_passk
```

Keep `--temperature 0.6 --top_p 0.95 --max_tokens 1024` (defaults) identical for every model you compare.

## 7. Analysis

```bash
python src/analyze.py --runs runs --results results --passk results_passk --out analysis
# -> analysis/summary.md, summary.csv, fig_main.png, fig_dynamics.png, fig_passk.png
```

`results/plot_from_transcribed.py` re-creates the figures in `results/figures/` from the numbers in
`results/final_results.md` without needing the raw artifacts.

## 8. Cost control

- Run queues with an auto-shutdown at the end (`scripts/auto_shutdown.sh` waits for a process to exit, with a hard
  deadline).
- A stopped instance only costs EBS storage (~$0.08/GB-month).
- After the project: terminate extra instances, delete unused AMIs/snapshots, remove temporary SSH keys.

## Raw artifacts

Not in git (≈ 10 GB). On the original machine under `~/grpo/`:

```
runs/<CFG>_s<SEED>/
  run_args.json          CLI arguments of the run
  step_stats.jsonl       one line per optimizer step: step_time, gen_time, update_time, cum_time, rounds,
                         completions, completion_tokens, p_round1, valid_groups_used, deferred, max_mem_gb
  log_history.json       TRL metrics per step (reward, reward_std, frac_reward_zero_std, clipped_ratio,
                         format/boxed_rate, format/none_rate, loss, grad_norm, ...)
  checkpoint-<N>/        LoRA adapter every 50 steps (adapter only, no optimizer state)
  final/                 final LoRA adapter
results/<tag>__<gsm8k|math>.json        stage-1 eval: summary + per-problem correct counts + one sample
results_passk/<tag>__math.json          stage-2 eval (n=64)
logs/                                   queue logs, per-run stdout, eval logs
analysis/                               output of analyze.py
```
