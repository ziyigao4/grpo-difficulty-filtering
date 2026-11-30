#!/bin/bash
# Instance 2 (round 3): E_s1, F_s1 -> copy runs to instance 1 -> stop.
cd ~/grpo; source ~/venv/bin/activate; mkdir -p logs
INST1=172.31.13.86
for job in "E 1" "F 1"; do set -- $job
  echo "$(date) start $1 s$2" >> logs/queue_inst2_r3.log
  python train_grpo.py --config $1 --seed $2 --train_subset 2000 --time_budget_h 6 --save_steps 50 > logs/${1}_s${2}.log 2>&1
  echo "$(date) end $1 s$2 exit=$?" >> logs/queue_inst2_r3.log
done
SSH="ssh -i ~/.ssh/xfer -o StrictHostKeyChecking=no"
for i in 1 2 3 4 5; do
  $SSH ubuntu@$INST1 "mkdir -p grpo/runs_inst2_tmp" && scp -i ~/.ssh/xfer -o StrictHostKeyChecking=no -r runs/E_s1 runs/F_s1 logs/E_s1.log logs/F_s1.log logs/queue_inst2_r3.log ubuntu@$INST1:grpo/runs_inst2_tmp/ \
   && $SSH ubuntu@$INST1 'cd grpo && mv runs_inst2_tmp/E_s1 runs_inst2_tmp/F_s1 runs/ && mv runs_inst2_tmp/*.log logs/ && touch runs/.inst2_done_r3' \
   && echo "$(date) copied to instance 1" >> logs/queue_inst2_r3.log && break
  echo "$(date) copy failed, retry $i" >> logs/queue_inst2_r3.log; sleep 120
done
sudo shutdown -h now
