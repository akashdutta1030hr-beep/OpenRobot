#!/usr/bin/env bash
# run_fine_tune_v17.sh — Perfected king→short-hop recipe targeting the new king (dsaddsaf @ 80.96% local score)
#
# Base model: dsaddsaf/pi05-kppXFPDgR7Tj @ 79.41% official / 80.96% local
# Target score: 82.96%+ local to absolutely guarantee first place.
#
# Optimization Strategy:
#   1. Highly focused suite oversampling (libero_10=4.0, libero_goal=2.5) to hammer on the king's
#      most massive bottlenecks (libero_10_swap @ 23%, libero_10_task @ 39%, libero_goal_swap @ 26%).
#   2. Slightly softer weight for libero_object (0.8) and libero_spatial (1.0) since the king is
#      already nearly flawless here (libero_object_swap @ 96%), while defending them from regression.
#   3. Standard robust spatial augmentations (noise=0.015, stretch=0.03, rotate=0.04) to ensure
#      generalizability across randomizations and avoid the early overfitting seen in softer configs.
#   4. Balanced LR of 4.0e-6 across 4000 epochs with intermediate checkpoints every 500 epochs
#      to catch the absolute peak score (usually between epoch 2000-3000) before overfitting starts.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/local-venv/bin/python3"
BASE="${ROOT}/cache/pi05_king_current_pytorch"
SAVE="${ROOT}/tmp/pi05-challenger-v17"
CKPT="${ROOT}/tmp/robot_train_vla_miner_v17"

if [ ! -f "${BASE}/model.safetensors" ]; then
  echo "ERROR: converted king missing at ${BASE}" >&2
  exit 1
fi

echo "[v17] base=${BASE} (dsaddsaf king @ 79.41% official, 80.96% local)"
echo "[v17] strategy: king→short-hop (fully optimized)"
echo "[v17] settings: 4000 ep lr 4.0e-6 weights 10=4.0/goal=2.5/sp=1.0/obj=0.8"
echo "[v17] target score: >=82.96% (clears dethrone bar absolutely)"

exec "${PYTHON}" -u "${ROOT}/fine_tune_and_push.py" \
  --epochs 4000 \
  --lr 4.0e-6 \
  --batch-size 24 \
  --noise 0.015 \
  --stretch 0.03 \
  --rotate 0.04 \
  --smoothness-beta 0.05 \
  --base-dir "${BASE}" \
  --checkpoint-dir "${CKPT}" \
  --checkpoint-epochs 500 \
  --save-dir "${SAVE}" \
  --hotkey-ss58 "5CZdoxSrx5i9RcHw86fikDFzo48hv5QruHBAB4d6epHaaqxb" \
  --hf-user "akashdutta1030" \
  --skip-upload \
  --suite-weights "libero_10=4.0,libero_goal=2.5,libero_spatial=1.0,libero_object=0.8"
