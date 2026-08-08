#!/usr/bin/env bash
# run_fine_tune_v16.sh — king→short-hop from edward56 (same STRATEGY as king→v10),
# with SETTINGS tuned for this stronger base (v15 exact-clone only tied at 76.71%).
#
# King: edward56/pi05-sn80-CqAkpFWmxR1X @ 76.69%  (converted pytorch cache)
# Bar: 78.69% (+0.02)
#
# vs v15 (exact v10 clone: 4000 ep, lr 5e-6, 10=3/goal=2/sp=1/obj=0.8 → ~0pp):
#   - gentler LR 3.5e-6 (stronger base needs smaller steps)
#   - mild 10/goal bump from v15 weak suites (10 swap 21%, goal swap 31%)
#   - slightly more spatial/object share to defend spatial_swap (68% on v15)
#   - slightly softer aug
#
# NEVER overwrites v10 / v15 challengers.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/local-venv/bin/python3"
BASE="${ROOT}/cache/pi05_king_edward56_pytorch"
SAVE="${ROOT}/tmp/pi05-challenger-v16"
CKPT="${ROOT}/tmp/robot_train_vla_miner_v16"

if [ ! -f "${BASE}/model.safetensors" ]; then
  echo "ERROR: converted king missing at ${BASE}" >&2
  exit 1
fi

echo "[v16] base=${BASE} (edward56 king @ 76.69%)"
echo "[v16] strategy: king→short-hop (same family as king→v10)"
echo "[v16] settings: 4000 ep lr 3.5e-6 weights 10=3.5/goal=2.2/sp=1.2/obj=1.0"
echo "[v16] bar=+0.02 → 78.69%"

exec "${PYTHON}" -u "${ROOT}/fine_tune_and_push.py" \
  --epochs 4000 \
  --lr 3.5e-6 \
  --batch-size 24 \
  --noise 0.012 \
  --stretch 0.028 \
  --rotate 0.035 \
  --smoothness-beta 0.05 \
  --base-dir "${BASE}" \
  --checkpoint-dir "${CKPT}" \
  --checkpoint-epochs 500 \
  --save-dir "${SAVE}" \
  --hotkey-ss58 "5CZdoxSrx5i9RcHw86fikDFzo48hv5QruHBAB4d6epHaaqxb" \
  --hf-user "akashdutta1030" \
  --skip-upload \
  --suite-weights "libero_10=3.5,libero_goal=2.2,libero_spatial=1.2,libero_object=1.0"
