#!/usr/bin/env bash
# run_fine_tune_v11.sh — specialized continuation from Fine_Tune_v10 (76.0%).
#
# NOT a v6 clone. v6 optimized a ~70% model; v10 is already above king.
# Official score = equal mean of 6 envs (spatial, object, goal, libero_10,
# object_swap, spatial_swap). v10 profile:
#   libero_10 51.8%  ← biggest lever (swap 14% / task 35% / object 63%)
#   goal      72.0%  ← goal_swap 25%
#   spatial_swap 71% / object 83% / object_swap 90% / spatial 88%
#
# Need +0.86pp to clear 76.86% bar; +3pp for ~79%.
# Strategy: lift 10+goal WITHOUT starving object (object_task already 56% —
# v7/v8 object=0.3–0.55 share destroyed strong suites). Shorter hop + lower LR
# than v6 to limit forgetting on an already-strong checkpoint.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/local-venv/bin/python3"

exec "${PYTHON}" -u "${ROOT}/fine_tune_and_push.py" \
  --epochs 8000 \
  --lr 2.0e-6 \
  --batch-size 24 \
  --noise 0.02 \
  --stretch 0.045 \
  --rotate 0.055 \
  --smoothness-beta 0.03 \
  --base-dir "${ROOT}/tmp/pi05-challenger-v10" \
  --checkpoint-dir "${ROOT}/tmp/robot_train_vla_miner_v11" \
  --checkpoint-epochs 1000 \
  --save-dir "${ROOT}/tmp/pi05-challenger-v11" \
  --hotkey-ss58 "5CZdoxSrx5i9RcHw86fikDFzo48hv5QruHBAB4d6epHaaqxb" \
  --hf-user "akashdutta1030" \
  --skip-upload \
  --suite-weights "libero_10=4.0,libero_goal=3.0,libero_spatial=1.5,libero_object=1.0"
