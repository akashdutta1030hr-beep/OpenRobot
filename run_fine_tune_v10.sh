#!/usr/bin/env bash
# run_fine_tune_v10.sh — old-method from NEW king (74.86%).
#
# Proven base→v2 recipe (deep_fine_tune_v2.log) — NOT 72k epochs.
# That long schedule was from abandoned deep_fine_tune (150k) and overfits
# the 50-ep toy trainer; successful jumps used 4k–12k only.
#
#   v2 (best first hop): 4000 ep, lr 6e-6, 10=3/goal=2/spatial=1/object=0.8
#   v4 continuation:     8000 ep, lr 3e-6, heavier weak-suite weights
#   v6 (best local ~73%):12000 ep, lr 2.5e-6
#
# From an already-strong king we keep the short v2 hop, slightly gentler LR.
# King is weak on libero_10 (~53.5%) / goal (~70%), so v2 suite weights apply.
#
# King: tensor-tailor/pi05-Sp1twzSYiYbu @ ed86eac (JAX→PyTorch)
# Bar: ~76.86% (+0.02); stretch target ~79%.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/local-venv/bin/python3"

exec "${PYTHON}" -u "${ROOT}/fine_tune_and_push.py" \
  --epochs 4000 \
  --lr 5e-6 \
  --batch-size 24 \
  --noise 0.015 \
  --stretch 0.03 \
  --rotate 0.04 \
  --smoothness-beta 0.05 \
  --base-dir "${ROOT}/cache/pi05_king_tensor_tailor_pytorch" \
  --checkpoint-dir "${ROOT}/tmp/robot_train_vla_miner_v10" \
  --checkpoint-epochs 500 \
  --save-dir "${ROOT}/tmp/pi05-challenger-v10" \
  --hotkey-ss58 "5CZdoxSrx5i9RcHw86fikDFzo48hv5QruHBAB4d6epHaaqxb" \
  --hf-user "akashdutta1030" \
  --skip-upload \
  --suite-weights "libero_10=3.0,libero_goal=2.0,libero_spatial=1.0,libero_object=0.8"
