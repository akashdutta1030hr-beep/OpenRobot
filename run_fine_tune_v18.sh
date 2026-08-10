#!/usr/bin/env bash
# run_fine_tune_v18.sh — REAL OpenPI/LeRobot ultra-gentle hop from current king.
#
# Base: dsaddsaf/pi05-kppXFPDgR7Tj converted → cache/pi05_king_current_pytorch
# King local custom_1: 80.9583% → bar 82.9583% (+0.02)
#
# Why real pipeline (not fine_tune_and_push.py):
#   Toy Multimodal V3 (v15–v17) regresses strong kings (fake vision/loss, 50 eps).
# Why ultra-gentle vs real_v4:
#   real_v4 (lr 8e-6, 2500 steps, heavy 10/goal weights) regressed v10.
#   Mild suite weights protect double-counted spatial/object swap.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/openroboto-evaluation/third_party/openpi/.venv/bin/python"
BASE="${ROOT}/cache/pi05_king_current_pytorch"
SAVE="${ROOT}/tmp/pi05-challenger-v18"
CKPT="${ROOT}/tmp/robot_train_vla_miner_v18"

if [ ! -f "${BASE}/model.safetensors" ]; then
  echo "ERROR: converted king missing at ${BASE}" >&2
  exit 1
fi

echo "[v18] base=${BASE} (current king local ~80.96%)"
echo "[v18] pipeline: fine_tune_real_v1.py (real PI0Pytorch + LeRobot LIBERO)"
echo "[v18] settings: 1500 steps lr 2.5e-6 warmup 150 bs 16"
echo "[v18] suite-weights: 10=1.5/goal=1.3/sp=1.0/obj=1.0 (mild; protect swaps)"
echo "[v18] bar=+0.02 → 82.9583%"

exec "${PYTHON}" -u "${ROOT}/fine_tune_real_v1.py" \
  --steps 1500 \
  --warmup-steps 150 \
  --lr 2.5e-6 \
  --batch-size 16 \
  --num-workers 4 \
  --checkpoint-steps 500 \
  --base-dir "${BASE}" \
  --checkpoint-dir "${CKPT}" \
  --save-dir "${SAVE}" \
  --suite-weights "libero_10=1.5,libero_goal=1.3,libero_spatial=1.0,libero_object=1.0" \
  --log-interval 25
