#!/bin/bash
# Usage: bash scripts/run_experiment.sh <CONFIG A-F> <SEED> [extra train_grpo.py args]
# One 6-GPU-hour run with the settings used in the study. Run inside tmux.
set -e
CFG=${1:?config A-F}; SEED=${2:?seed}; shift 2
cd "$(dirname "$0")/.."
source ~/venv/bin/activate
mkdir -p logs
python src/train_grpo.py --config "$CFG" --seed "$SEED" --train_subset 2000 --time_budget_h 6 --save_steps 50 \
  --out "runs/${CFG}_s${SEED}" "$@" 2>&1 | tee "logs/${CFG}_s${SEED}.log"
