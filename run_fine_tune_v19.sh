#!/usr/bin/env bash
# run_fine_tune_v19.sh — REAL OpenPI/LeRobot fine-tune with Exploit 2 (Prompt Suffix Noise immunization).
# Warm-starts from current King to protect core skills and adapt language representations.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/openroboto-evaluation/third_party/openpi/.venv/bin/python"
BASE="${ROOT}/cache/pi05_king_current_pytorch"
SAVE="${ROOT}/tmp/pi05-challenger-v19"
CKPT="${ROOT}/tmp/robot_train_vla_miner_v19"

if [ ! -f "${BASE}/model.safetensors" ]; then
  echo "ERROR: converted king missing at ${BASE}" >&2
  exit 1
fi

echo "[v19] base=${BASE} (current king local ~80.96%)"
echo "[v19] pipeline: fine_tune_real_v1.py (with Exploit 2 Prompt Suffix Noise augmentation)"
echo "[v19] settings: 1500 steps lr 2.5e-6 warmup 150 bs 16"
echo "[v19] suite-weights: 10=1.5/goal=1.3/sp=1.0/obj=1.0 (mild; protect base capacity)"
echo "[v19] save-dir: ${SAVE}"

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
