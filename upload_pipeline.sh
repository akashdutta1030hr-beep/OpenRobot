#!/usr/bin/env bash
# upload_pipeline.sh — push any finished local model to any Hugging Face repo
#
# Usage:
#   export HF_TOKEN=hf_xxx
#
#   # Protocol naming: {hf_user}/pi05-{hotkey_last_12}
#   bash upload_pipeline.sh \
#     --model /root/OpenRobot/tmp/pi05-challenger-scm-hop-v1 \
#     --hf-user akashdutta1030 \
#     --hotkey-ss58 5HY59A1UQNePS6k2AyPFCezppRTYkxHcaJHjVp4ctFRKAf5G \
#     --write-submit --hotkey-name ttt
#
#   # Explicit any HF repo
#   bash upload_pipeline.sh \
#     --model /root/OpenRobot/tmp/pi05-challenger-scm-hop-v1 \
#     --repo-id someuser/some-repo \
#     --hotkey-ss58 5HY59A1UQNePS6k2AyPFCezppRTYkxHcaJHjVp4ctFRKAf5G
#
# Positional shorthand:
#   bash upload_pipeline.sh <model_dir> <hf_user> <hotkey_ss58> [hotkey_name]
#   bash upload_pipeline.sh tmp/pi05-challenger-scm-hop-v1 akashdutta1030 5HYxxx... ttt
set -euo pipefail
ROOT="/root/OpenRobot"
if [[ -x "${ROOT}/local-venv/bin/python3" ]]; then
  PY="${ROOT}/local-venv/bin/python3"
else
  PY="$(command -v python3)"
fi
SCRIPT="${ROOT}/upload_pipeline.py"

if [[ $# -ge 1 && "${1:-}" != --* ]]; then
  MODEL="$1"
  HF_USER="${2:-}"
  HOTKEY="${3:-}"
  HOTKEY_NAME="${4:-}"
  shift $(( $# >= 4 ? 4 : $# ))
  EXTRA=(--model "$MODEL")
  [[ -n "$HF_USER" ]] && EXTRA+=(--hf-user "$HF_USER")
  [[ -n "$HOTKEY" ]] && EXTRA+=(--hotkey-ss58 "$HOTKEY")
  if [[ -n "$HOTKEY_NAME" ]]; then
    EXTRA+=(--write-submit --hotkey-name "$HOTKEY_NAME")
  fi
  exec "$PY" "$SCRIPT" "${EXTRA[@]}" "$@"
fi

exec "$PY" "$SCRIPT" "$@"
