#!/bin/bash
# Round 1 queue (as run): A, C, D x seeds 0,1 sequentially on one g5.xlarge. Followed by eval_all.sh.
cd ~/grpo; source ~/venv/bin/activate; mkdir -p logs
for s in 0 1; do for c in A C D; do
  echo "$(date) start $c s$s" >> logs/queue.log
  python train_grpo.py --config $c --seed $s --train_subset 2000 --time_budget_h 6 --save_steps 50 > logs/${c}_s${s}.log 2>&1
  echo "$(date) end $c s$s exit=$?" >> logs/queue.log
done; done
