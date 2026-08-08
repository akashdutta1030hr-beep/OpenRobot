#!/usr/bin/env bash
# run_fine_tune_v13_hop.sh — one king→short-hop variant for Fine_Tune_v13 sweep.
#
# Usage: V13_HOP=a|b|c bash run_fine_tune_v13_hop.sh
#
# NEVER trains from v10. Base is always the converted king.
# NEVER writes to tmp/pi05-challenger-v10.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/local-venv/bin/python3"
HOP="${V13_HOP:?set V13_HOP=a|b|c}"
KING="${ROOT}/cache/pi05_king_tensor_tailor_pytorch"

case "$HOP" in
  a)
    # Closest clone of the proven v10 recipe (re-roll lottery ticket).
    EPOCHS=4000; LR=5e-6
    NOISE=0.015; STRETCH=0.03; ROTATE=0.04; SMOOTH=0.05
    WEIGHTS="libero_10=3.0,libero_goal=2.0,libero_spatial=1.0,libero_object=0.8"
    ;;
  b)
    # Slightly shorter + gentler LR/aug.
    EPOCHS=3500; LR=4e-6
    NOISE=0.012; STRETCH=0.025; ROTATE=0.035; SMOOTH=0.05
    WEIGHTS="libero_10=3.0,libero_goal=2.0,libero_spatial=1.0,libero_object=0.8"
    ;;
  c)
    # Slightly longer + hotter LR/aug.
    EPOCHS=5000; LR=6e-6
    NOISE=0.018; STRETCH=0.035; ROTATE=0.05; SMOOTH=0.04
    WEIGHTS="libero_10=3.0,libero_goal=2.0,libero_spatial=1.0,libero_object=0.8"
    ;;
  *)
    echo "Unknown V13_HOP=$HOP (want a|b|c)" >&2
    exit 2
    ;;
esac

CKPT_DIR="${ROOT}/tmp/robot_train_vla_miner_v13_${HOP}"
SAVE_DIR="${ROOT}/tmp/pi05-challenger-v13_${HOP}"

echo "[v13 hop ${HOP}] epochs=${EPOCHS} lr=${LR} noise=${NOISE} stretch=${STRETCH} rotate=${ROTATE}"
echo "[v13 hop ${HOP}] base=${KING}"
echo "[v13 hop ${HOP}] ckpt=${CKPT_DIR}  final=${SAVE_DIR}"

if [ ! -f "${KING}/model.safetensors" ]; then
  echo "ERROR: king base missing at ${KING}" >&2
  exit 1
fi
# Refuse to clobber the champion.
if [ "${SAVE_DIR}" = "${ROOT}/tmp/pi05-challenger-v10" ]; then
  echo "ERROR: refusing to write v10 champion path" >&2
  exit 1
fi

exec "${PYTHON}" -u "${ROOT}/fine_tune_and_push.py" \
  --epochs "${EPOCHS}" \
  --lr "${LR}" \
  --batch-size 24 \
  --noise "${NOISE}" \
  --stretch "${STRETCH}" \
  --rotate "${ROTATE}" \
  --smoothness-beta "${SMOOTH}" \
  --base-dir "${KING}" \
  --checkpoint-dir "${CKPT_DIR}" \
  --checkpoint-epochs 500 \
  --save-dir "${SAVE_DIR}" \
  --hotkey-ss58 "5CZdoxSrx5i9RcHw86fikDFzo48hv5QruHBAB4d6epHaaqxb" \
  --hf-user "akashdutta1030" \
  --skip-upload \
  --suite-weights "${WEIGHTS}"
