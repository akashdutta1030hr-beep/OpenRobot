#!/usr/bin/env bash
# run_fine_tune_v12.sh — balanced continuation from Fine_Tune_v10 (76.0%),
# NOT from v11 (74.7% — net regression, see analysis below).
#
# v10 -> v11 comparison (10 trials/task; std shown for reference):
#   libero_spatial      88.25% -> 86.00%  -2.25pp (std ~1.6pp)   real drop
#   libero_object       83.00% -> 83.75%  +0.75pp (std ~1.9pp)   noise
#   libero_goal         72.00% -> 72.25%  +0.25pp (std ~2.2pp)   pure noise
#   libero_10           51.75% -> 53.25%  +1.50pp (std ~2.5pp)   noise
#   object_swap (n=100) 90.00% -> 88.00%  -2.00pp (std ~3.0pp)   noise-ish
#   spatial_swap(n=100) 71.00% -> 65.00%  -6.00pp (std ~4.5pp)   real drop
#   total_score         76.00% -> 74.71%  -1.29pp  NET REGRESSION
#
# Lesson: pushing libero_10/goal share to 41-46% bought ~0pp of confirmed
# gain there, while spatial + both swap suites (fragile, low-sample,
# effectively double-weighted in total_score since swap trials count both
# inside their family aggregate AND as a standalone env) took a real hit.
#
# v12 strategy: protect/raise libero_spatial (biggest share ever, to defend
# spatial_swap) and keep object share healthy (defend object_swap), while
# still raising libero_10/goal — just less aggressively than v11.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/local-venv/bin/python3"

exec "${PYTHON}" -u "${ROOT}/fine_tune_and_push.py" \
  --epochs 6000 \
  --lr 1.5e-6 \
  --batch-size 24 \
  --noise 0.02 \
  --stretch 0.055 \
  --rotate 0.065 \
  --smoothness-beta 0.03 \
  --base-dir "${ROOT}/tmp/pi05-challenger-v10" \
  --checkpoint-dir "${ROOT}/tmp/robot_train_vla_miner_v12" \
  --checkpoint-epochs 1000 \
  --save-dir "${ROOT}/tmp/pi05-challenger-v12" \
  --hotkey-ss58 "5CZdoxSrx5i9RcHw86fikDFzo48hv5QruHBAB4d6epHaaqxb" \
  --hf-user "akashdutta1030" \
  --skip-upload \
  --suite-weights "libero_10=3.0,libero_goal=2.5,libero_spatial=2.2,libero_object=1.2"
