#!/bin/bash
# Waits for the training queue (run_all.sh) to finish, then evaluates.
#   Stage 1 (main figure): base + every 100-step checkpoint + final of every run,
#                          GSM8K & MATH-500, 500 problems each, n=4  -> results/
#   Stage 2 (pass@k):      base + final of each config (seed 0), MATH only,
#                          300 problems, n=64                         -> results_passk/
# Usage (in tmux):  ./eval_all.sh 2>&1 | tee logs/eval_all.log
cd ~/grpo && source ~/venv/bin/activate

N_RUNS=6
while [ "$(grep -c ' end ' logs/queue.log 2>/dev/null)" -lt "$N_RUNS" ]; do
  echo "$(date) waiting for training queue ($(grep -c ' end ' logs/queue.log 2>/dev/null)/$N_RUNS done)"
  sleep 600
done

STRIDE=100
ADAPTERS=(base)
for r in runs/[ABCD]_s*; do
  for ck in "$r"/checkpoint-*; do
    step=${ck##*-}
    if [ $((step % STRIDE)) -eq 0 ]; then ADAPTERS+=("$ck"); fi
  done
  [ -d "$r/final" ] && ADAPTERS+=("$r/final")
done
echo "$(date) stage 1: ${#ADAPTERS[@]} models"
python eval_passk.py --adapters "${ADAPTERS[@]}" --datasets gsm8k math --n 4 --limit 500 --out_dir results

FINALS=(base)
for c in A B C D; do [ -d "runs/${c}_s0/final" ] && FINALS+=("runs/${c}_s0/final"); done
echo "$(date) stage 2: ${FINALS[*]}"
python eval_passk.py --adapters "${FINALS[@]}" --datasets math --n 64 --limit 300 --out_dir results_passk

python analyze.py && echo "$(date) all done -> analysis/"
