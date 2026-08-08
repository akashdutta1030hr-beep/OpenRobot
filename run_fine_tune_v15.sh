#!/usr/bin/env bash
# run_fine_tune_v15.sh — old-method base→v2 hop from NEW king (edward56 @ 76.69%).
#
# King: https://huggingface.co/edward56/pi05-sn80-CqAkpFWmxR1X/tree/4ae8522367582c81702e20aa03ead7062c7d1f02
# Bar: 76.69% + 0.02 = 78.69%; stretch target ~82%.
#
# Weak suites unknown for this king → use proven base→v2 weights
# (boost libero_10 + goal; keep object alive). Same short hop that produced v10
# from the prior king (4000 ep, lr 5e-6).
#
# NEVER overwrites tmp/pi05-challenger-v10.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/local-venv/bin/python3"
BASE="${ROOT}/cache/pi05_king_edward56_pytorch"
SAVE="${ROOT}/tmp/pi05-challenger-v15"
CKPT="${ROOT}/tmp/robot_train_vla_miner_v15"

if [ ! -f "${BASE}/model.safetensors" ]; then
  echo "ERROR: converted king missing at ${BASE}" >&2
  exit 1
fi

echo "[v15] base=${BASE} (edward56 king @ 76.69%)"
echo "[v15] recipe: base→v2 4000 ep lr 5e-6 weights 10=3/goal=2/sp=1/obj=0.8"
echo "[v15] bar=+0.02 → 78.69%  stretch≈82%"

exec "${PYTHON}" -u "${ROOT}/fine_tune_and_push.py" \
  --epochs 4000 \
  --lr 5e-6 \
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
  --suite-weights "libero_10=3.0,libero_goal=2.0,libero_spatial=1.0,libero_object=0.8"
