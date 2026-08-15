#!/usr/bin/env bash
# upload_a35.sh — Upload the alpha=0.35 selective soup model to Hugging Face
set -euo pipefail

ROOT="/root/OpenRobot"
PY_LOCAL="/usr/bin/python3"
UPLOAD="${ROOT}/upload_pipeline.py"

MODEL_DIR="${ROOT}/tmp/pi05-merge-edward56-CqAkpFWmxR1X-a35"
HF_USER="joseneto023dev"
HF_TOKEN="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"
HOTKEY="5CcHUwcfjxz7PTT4fNXb5qzCVZXLBNxNoiSucXwnsqhReYuP"
HOTKEY_NAME="robot"
COLDKEY="ai"
MINER_CONFIG="${ROOT}/miner_robot.yaml"

echo "============================================================"
echo "📤 UPLOADING ALPHA=0.35 MODEL TO HUGGING FACE"
echo "============================================================"
echo "Model Directory: ${MODEL_DIR}"
echo "HF User:         ${HF_USER}"
echo "Hotkey SS58:     ${HOTKEY}"
echo "Hotkey Name:     ${HOTKEY_NAME}"
echo "Coldkey:         ${COLDKEY}"
echo "============================================================"

export HF_TOKEN="${HF_TOKEN}"

"$PY_LOCAL" "$UPLOAD" \
  --model "$MODEL_DIR" \
  --hf-user "$HF_USER" \
  --hotkey-ss58 "$HOTKEY" \
  --hf-token "$HF_TOKEN" \
  --write-submit \
  --hotkey-name "$HOTKEY_NAME" \
  --coldkey "$COLDKEY" \
  --miner-config "$MINER_CONFIG"

echo "============================================================"
echo "🎉 UPLOAD COMPLETE!"
echo "============================================================"
echo "The model has been uploaded and submission scripts have been generated."
echo "To execute the stake burn and announce on-chain, run:"
echo "  bash submit_robot_upload.sh"
echo "============================================================"
