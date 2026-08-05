#!/usr/bin/env bash
# Waits for fine_tune_and_push.py (v2 targeted run) to finish, then kicks off
# a real MuJoCo eval of the new checkpoint via the local tester API.
set -u
LOG=/root/OpenRobot/logs/auto_eval_after_train.log
echo "[$(date -u +%FT%TZ)] waiting for fine_tune_and_push.py (pid watch) ..." >> "$LOG"

while pgrep -f 'fine_tune_and_push.py --base-dir /root/OpenRobot/tmp/pi05-challenger-build' >/dev/null 2>&1; do
  sleep 15
done

echo "[$(date -u +%FT%TZ)] training finished, waiting for GPU to clear ..." >> "$LOG"
sleep 5
for i in $(seq 1 20); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if [ "${used:-99999}" -lt 2000 ]; then break; fi
  sleep 5
done

if [ ! -f /root/OpenRobot/tmp/pi05-challenger-v2/model.safetensors ]; then
  echo "[$(date -u +%FT%TZ)] ERROR: v2 checkpoint missing, aborting auto-eval" >> "$LOG"
  exit 1
fi

echo "[$(date -u +%FT%TZ)] starting real eval of pi05-challenger-v2 directly via real_eval_runner.py ..." >> "$LOG"
cd /root/OpenRobot/openrobot-local-tester
/root/OpenRobot/local-venv/bin/python3 real_eval_runner.py \
  --model /root/OpenRobot/tmp/pi05-challenger-v2 \
  --benchmark libero_pro_custom_1 \
  --num-trials 10 \
  --gpus 0 \
  --workers-per-gpu 10 \
  --server-impl batched \
  --max-batch 1 \
  --save-videos 0 \
  --results-json /root/OpenRobot/tmp/pi05-challenger-v2/real_eval_results.json \
  >> "$LOG" 2>&1
echo "[$(date -u +%FT%TZ)] eval finished, exit=$?" >> "$LOG"
