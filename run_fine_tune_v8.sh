#!/usr/bin/env bash
# run_fine_tune_v8.sh — gentle v6 continuation targeting ~76%.
#
# v7 lesson: starving libero_object (0.3 weight) collapsed object_swap (−8pp).
# v8 keeps object representation while nudging weak suites (libero_10, goal, spatial).
# Lower LR + fewer epochs than v7 to avoid catastrophic forgetting.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/local-venv/bin/python3"

exec "${PYTHON}" -u "${ROOT}/fine_tune_and_push.py" \
  --epochs 10000 \
  --lr 1.5e-6 \
  --batch-size 24 \
  --noise 0.022 \
  --stretch 0.045 \
  --rotate 0.055 \
  --smoothness-beta 0.03 \
  --base-dir "${ROOT}/tmp/pi05-challenger-v6" \
  --checkpoint-dir "${ROOT}/tmp/robot_train_vla_miner_v8" \
  --checkpoint-epochs 2000 \
  --save-dir "${ROOT}/tmp/pi05-challenger-v8" \
  --hotkey-ss58 "5CZdoxSrx5i9RcHw86fikDFzo48hv5QruHBAB4d6epHaaqxb" \
  --hf-user "akashdutta1030" \
  --skip-upload \
  --suite-weights "libero_10=5.5,libero_goal=4.2,libero_spatial=2.8,libero_object=0.55"
