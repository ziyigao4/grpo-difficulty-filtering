#!/bin/bash
# Instance 1 (round 3): E_s0, F_s0, B_s2 -> then wait for instance 2's runs -> eval new models -> analyze -> stop.
cd ~/grpo; source ~/venv/bin/activate; mkdir -p logs
for job in "E 0" "F 0" "B 2"; do set -- $job
  echo "$(date) start $1 s$2" >> logs/queue3.log
  python train_grpo.py --config $1 --seed $2 --train_subset 2000 --time_budget_h 6 --save_steps 50 > logs/${1}_s${2}.log 2>&1
  echo "$(date) end $1 s$2 exit=$?" >> logs/queue3.log
done
deadline=$(( $(date +%s) + 8*3600 ))   # wait at most 8 h for instance 2
while [ ! -f runs/.inst2_done_r3 ] && [ $(date +%s) -lt $deadline ]; do echo "$(date) waiting for instance 2"; sleep 300; done
NEW=(); for r in runs/E_s0 runs/E_s1 runs/F_s0 runs/F_s1 runs/B_s2; do
  [ -d $r ] || continue
  for ck in $r/checkpoint-*; do s=${ck##*-}; [ $((s % 100)) -eq 0 ] && NEW+=($ck); done
  [ -d $r/final ] && NEW+=($r/final)
done
echo "$(date) eval stage 1: ${#NEW[@]} models" >> logs/queue3.log
python eval_passk.py --adapters "${NEW[@]}" --datasets gsm8k math --n 4 --limit 500 --out_dir results > logs/eval3.log 2>&1
python analyze.py > logs/analyze3.log 2>&1
echo "$(date) round 3 done, auto-shutdown" >> logs/queue3.log
sudo shutdown -h now
