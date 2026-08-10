#!/usr/bin/env bash
# merge_pipeline.sh — thin wrapper around merge_pipeline.py
#
# Usage:
#   export HF_TOKEN=hf_xxx
#   bash merge_pipeline.sh \
#     --challenger https://huggingface.co/kyleab/pi05-scmGbsBoEmiQ/tree/09ecbfb... \
#     --hotkey-ss58 5HY59A1UQNePS6k2AyPFCezppRTYkxHcaJHjVp4ctFRKAf5G \
#     --hf-user akashdutta1030 \
#     --alpha 0.35
#
# Or with positional shorthand:
#   bash merge_pipeline.sh <challenger_url_or_repo> <hotkey_ss58> <hf_user> [alpha]
set -euo pipefail
ROOT="/root/OpenRobot"
PY="${ROOT}/local-venv/bin/python3"
SCRIPT="${ROOT}/merge_pipeline.py"

if [[ $# -ge 3 && "${1:-}" != --* ]]; then
  CHALLENGER="$1"
  HOTKEY="$2"
  HF_USER="$3"
  ALPHA="${4:-0.35}"
  shift 3 || true
  [[ $# -gt 0 && "${1:-}" != --* ]] && shift || true
  exec "$PY" "$SCRIPT" \
    --challenger "$CHALLENGER" \
    --hotkey-ss58 "$HOTKEY" \
    --hf-user "$HF_USER" \
    --alpha "$ALPHA" \
    "$@"
fi

exec "$PY" "$SCRIPT" "$@"
