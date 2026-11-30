#!/bin/bash
# Instance 2 (clone): B_s1, D_s2 -> copy runs to instance 1 -> stop.
cd ~/grpo; source ~/venv/bin/activate; mkdir -p logs
INST1=172.31.13.86
for job in "B 1" "D 2"; do set -- $job
  echo "$(date) start $1 s$2" >> logs/queue_inst2.log
  python train_grpo.py --config $1 --seed $2 --train_subset 2000 --time_budget_h 6 --save_steps 50 > logs/${1}_s${2}.log 2>&1
  echo "$(date) end $1 s$2 exit=$?" >> logs/queue_inst2.log
done
SSH="ssh -i ~/.ssh/xfer -o StrictHostKeyChecking=no"
for i in 1 2 3 4 5; do
  $SSH ubuntu@$INST1 "mkdir -p grpo/runs_inst2_tmp" && scp -i ~/.ssh/xfer -o StrictHostKeyChecking=no -r runs/B_s1 runs/D_s2 logs/B_s1.log logs/D_s2.log logs/queue_inst2.log ubuntu@$INST1:grpo/runs_inst2_tmp/ \
   && $SSH ubuntu@$INST1 'cd grpo && mv runs_inst2_tmp/B_s1 runs_inst2_tmp/D_s2 runs/ && mv runs_inst2_tmp/*.log logs/ && touch runs/.inst2_done' \
   && echo "$(date) copied to instance 1" >> logs/queue_inst2.log && break
  echo "$(date) copy failed, retry $i" >> logs/queue_inst2.log; sleep 120
done
sudo shutdown -h now
