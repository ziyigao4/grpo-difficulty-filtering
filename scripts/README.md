# Scripts

| file | purpose |
|---|---|
| `setup_env.sh` | create `~/venv` with pinned versions, verify CUDA |
| `run_experiment.sh CFG SEED` | one 6-GPU-hour run using `src/train_grpo.py` |
| `auto_shutdown.sh PATTERN [DEADLINE]` | stop the instance when a job finishes (cost guard) |
| `round1/run_all.sh`, `round1/eval_all.sh` | round 1: A, C, D × seeds 0–1, then stage-1 + stage-2 eval and `analyze.py` |
| `round2/run_inst1.sh`, `round2/run_inst2.sh` | round 2 on two instances: B × 2, A/C/D seed 2; instance 2 copies its runs to instance 1 over the VPC, instance 1 evaluates and shuts down |
| `round3/run_inst1_r3.sh`, `round3/run_inst2_r3.sh` | round 3: E × 2, F × 2, B seed 2 (same pattern) |

The `round*/` scripts are kept **exactly as run**. They assume the contents of `src/` were copied flat into
`~/grpo/` (i.e. they call `python train_grpo.py`, `eval_passk.py`, `analyze.py` from the working directory) and,
for the two-instance rounds, a key at `~/.ssh/xfer` on instance 2 authorized on instance 1 (private IP
`172.31.13.86`). To re-use them from this repo layout, either copy `src/*` to the repo root or replace
`python X.py` by `python src/X.py`.
