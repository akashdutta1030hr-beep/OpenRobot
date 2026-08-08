#!/usr/bin/env bash
# run_fine_tune_v7.sh — continue Fine_Tune_v6 with heavier weak-suite focus.
# Weak from v6 eval: libero_10 (43.75%), spatial_swap (65% via spatial),
# libero_goal (69%). Keep object low (already 88.5%).

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/local-venv/bin/python3"

exec "${PYTHON}" -u "${ROOT}/fine_tune_and_push.py" \
  --epochs 14000 \
  --lr 2.0e-6 \
  --batch-size 24 \
  --noise 0.025 \
  --stretch 0.05 \
  --rotate 0.06 \
  --smoothness-beta 0.03 \
  --base-dir "${ROOT}/tmp/pi05-challenger-v6" \
  --checkpoint-dir "${ROOT}/tmp/robot_train_vla_miner_v7" \
  --checkpoint-epochs 2000 \
  --save-dir "${ROOT}/tmp/pi05-challenger-v7" \
  --hotkey-ss58 "5CZdoxSrx5i9RcHw86fikDFzo48hv5QruHBAB4d6epHaaqxb" \
  --hf-user "akashdutta1030" \
  --skip-upload \
  --suite-weights "libero_10=6.5,libero_goal=4.5,libero_spatial=3.0,libero_object=0.3"
