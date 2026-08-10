#!/usr/bin/env bash
# run_fine_tune_v20.sh — Spatial-Focused Prompt Suffix Noise fine-tuning.
# Resumed from step_500 to bypass 100% full disk crash.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/openroboto-evaluation/third_party/openpi/.venv/bin/python"
BASE="/root/OpenRobot/tmp/robot_train_vla_miner_v20/step_500"
SAVE="/root/OpenRobot/tmp/pi05-challenger-v20"
CKPT="/root/OpenRobot/tmp/robot_train_vla_miner_v20"

if [ ! -f "${BASE}/model.safetensors" ]; then
  echo "ERROR: resume base checkpoint missing at ${BASE}" >&2
  exit 1
fi

echo "[v20-resume] base=${BASE} (step_500)"
echo "[v20-resume] pipeline: fine_tune_real_v1.py (with Exploit 2 Suffix Noise)"
echo "[v20-resume] settings: 1000 remaining steps lr 1.69e-6 warmup 50 bs 16"
echo "[v20-resume] suite-weights: spatial=1.4/object=1.4/10=1.0/goal=1.0"
echo "[v20-resume] save-dir: ${SAVE}"

exec "${PYTHON}" -u "${ROOT}/fine_tune_real_v1.py" \
  --steps 1000 \
  --warmup-steps 50 \
  --lr 1.69e-6 \
  --batch-size 16 \
  --num-workers 4 \
  --checkpoint-steps 500 \
  --base-dir "${BASE}" \
  --checkpoint-dir "${CKPT}" \
  --save-dir "${SAVE}" \
  --suite-weights "libero_spatial=1.4,libero_object=1.4,libero_10=1.0,libero_goal=1.0" \
  --log-interval 25
