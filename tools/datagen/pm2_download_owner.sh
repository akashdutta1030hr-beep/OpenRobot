#!/usr/bin/env bash
# Download the owner-team dataset HuggingFaceVLA/libero (~35 GB) for mixing.
#   pm2 start pm2_download_owner.sh --name datagen-download
# Retries until complete (hf resumes partial downloads), then sleeps.
set -uo pipefail

ROOT=/root/OpenRobot
DEST=$ROOT/data/finetune_corpus/HuggingFaceVLA_libero
PY=$ROOT/third_party/lingbot-vla-v2/.venv/bin/python
MARKER=$DEST/.download_done

mkdir -p "$DEST"
if [ -f "$MARKER" ]; then
  echo "[download] already complete"; sleep infinity
fi

export PYTHONUNBUFFERED=1
while true; do
  "$PY" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "HuggingFaceVLA/libero",
    repo_type="dataset",
    local_dir="/root/OpenRobot/data/finetune_corpus/HuggingFaceVLA_libero",
    max_workers=4,
)
print("[download] snapshot complete")
PY
  if [ $? -eq 0 ] && [ -f "$DEST/meta/info.json" ]; then
    touch "$MARKER"
    echo "[download] DONE"
    break
  fi
  # anonymous HF rate limit (429) needs a cool-down; resume picks up where it left off
  echo "[download] failed; retrying in 5 min"
  sleep 300
done
sleep infinity
