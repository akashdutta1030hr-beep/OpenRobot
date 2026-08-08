#!/usr/bin/env bash
# run_fine_tune_v6.sh — old-method continuation from Fine_Tune_v4, weak-suite focus.
# Same trainer as v2→v4 (fine_tune_and_push.py), heavier oversampling on
# libero_10 / libero_goal / libero_spatial (helps spatial_swap), more epochs.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/local-venv/bin/python3"

exec "${PYTHON}" -u "${ROOT}/fine_tune_and_push.py" \
  --epochs 12000 \
  --lr 2.5e-6 \
  --batch-size 24 \
  --noise 0.025 \
  --stretch 0.05 \
  --rotate 0.06 \
  --smoothness-beta 0.03 \
  --base-dir "${ROOT}/tmp/pi05-challenger-v4" \
  --checkpoint-dir "${ROOT}/tmp/robot_train_vla_miner_v6" \
  --checkpoint-epochs 1500 \
  --save-dir "${ROOT}/tmp/pi05-challenger-v6" \
  --hotkey-ss58 "5E9dGEA9i2382kocUdCfxReCXAajzdzHKdW7aAxJBYQz5qqu" \
  --hf-user "joseneto023dev" \
  --skip-upload \
  --suite-weights "libero_10=5.0,libero_goal=4.0,libero_spatial=2.5,libero_object=0.4"
