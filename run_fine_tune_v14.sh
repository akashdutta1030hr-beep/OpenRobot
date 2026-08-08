#!/usr/bin/env bash
# run_fine_tune_v14.sh — old-method base→v2 hop FROM Fine_Tune_v10 (new local king).
#
# Reconfirm v10 = 76.17%. Treat as king → need 78.17% (+0.02); stretch ~80%.
#
# Weak suites (reconfirm suite table):
#   libero_10        53.75%  (swap 18% / task 34% / object 66% / lan 97%)  ← primary
#   libero_goal      73.25%  (swap 32% / task 69%)                        ← secondary
#   spatial_swap     71%     / object_swap 88%                            ← defend
#   spatial 87.5% / object 83.5%
#
# Same suite weights as proven base→v2 / v10 hop (boost 10+goal, keep object alive).
# Gentler LR than the king→v10 hop (5e-6): v10 is already adapted; v11/v12
# over-trained from v10 and regressed — keep this a SHORT 4k hop.
#
# NEVER writes tmp/pi05-challenger-v10.

set -u
ROOT="/root/OpenRobot"
PYTHON="${ROOT}/local-venv/bin/python3"
BASE="${ROOT}/tmp/pi05-challenger-v10"
SAVE="${ROOT}/tmp/pi05-challenger-v14"
CKPT="${ROOT}/tmp/robot_train_vla_miner_v14"

if [ ! -f "${BASE}/model.safetensors" ]; then
  echo "ERROR: v10 base missing at ${BASE}" >&2
  exit 1
fi
if [ "${SAVE}" = "${BASE}" ]; then
  echo "ERROR: refusing to overwrite v10 champion" >&2
  exit 1
fi

echo "[v14] base=${BASE} (v10 @ 76.17%)"
echo "[v14] recipe: base→v2 short hop, 4000 ep, lr 4e-6, weights 10=3/goal=2/sp=1/obj=0.8"
echo "[v14] bar=+0.02 → 78.17%  stretch≈80%"

exec "${PYTHON}" -u "${ROOT}/fine_tune_and_push.py" \
  --epochs 4000 \
  --lr 4e-6 \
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
