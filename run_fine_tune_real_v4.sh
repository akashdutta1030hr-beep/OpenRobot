#!/usr/bin/env bash
# run_fine_tune_real_v4.sh — REAL-pipeline specialized hop from Fine_Tune_v10 (76.0%).
#
# Goal: raise P(clear 76.86% bar / stretch ~79%). Not a guarantee.
#
# Why this differs from old-method / generic real_v3:
#   - Real PI0 loss + language + 273k LIBERO frames can move libero_10 / swap
#     indirectly (toy trainer could not). So we spend more share on libero_10+goal.
#   - Still protect object (~10%+) and spatial (~20%+) — v11/v12 showed starving
#     them tanks object_swap / spatial_swap and the official 6-env mean.
#   - Short 2500-step budget → slightly higher peak LR (8e-6) so the hop actually
#     adapts; warmup 200 to avoid wiping v10 early.
#
# VRAM: batch 16 → ~17GB (leave eval sequential at ~12GB after train exits).
# Ckpts: every 1250 → step_1250, step_2500; auto_eval scores all + final after exit.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/openroboto-evaluation/third_party/openpi/.venv/bin/python"

exec "${PYTHON}" -u "${ROOT}/fine_tune_real_v1.py" \
  --steps 2500 \
  --warmup-steps 200 \
  --lr 8e-6 \
  --batch-size 16 \
  --num-workers 4 \
  --checkpoint-steps 1250 \
  --base-dir "${ROOT}/tmp/pi05-challenger-v10" \
  --checkpoint-dir "${ROOT}/tmp/robot_train_real_v4" \
  --save-dir "${ROOT}/tmp/pi05-challenger-real-v4" \
  --suite-weights "libero_10=4.0,libero_goal=3.0,libero_spatial=2.0,libero_object=1.0" \
  --log-interval 25
