#!/usr/bin/env bash
# fine_tune_and_push_pipeline.sh — Multimodal V3 trainer from current king
#
# Usage:
#   bash fine_tune_and_push_pipeline.sh --preset gentle --run-name v21m
#
#   export HF_TOKEN=hf_xxx
#   bash fine_tune_and_push_pipeline.sh \
#     --king https://huggingface.co/dsaddsaf/pi05-kppXFPDgR7Tj/tree/<rev> \
#     --preset king_hop \
#     --run-name v22m \
#     --upload \
#     --hf-user akashdutta1030 \
#     --hotkey-ss58 5HY59A1UQNePS6k2AyPFCezppRTYkxHcaJHjVp4ctFRKAf5G
#
# Positional: [king_ref|live] [preset] [run_name]
#   bash fine_tune_and_push_pipeline.sh live gentle v21m
set -euo pipefail
ROOT="/root/OpenRobot"
PY="${ROOT}/local-venv/bin/python3"
SCRIPT="${ROOT}/fine_tune_and_push_pipeline.py"

if [[ $# -ge 1 && "${1:-}" != --* ]]; then
  KING_REF="$1"
  PRESET="${2:-gentle}"
  RUN_NAME="${3:-}"
  shift $(( $# >= 3 ? 3 : $# ))
  EXTRA=(--preset "$PRESET")
  [[ "$KING_REF" != "live" ]] && EXTRA+=(--king "$KING_REF")
  [[ -n "$RUN_NAME" ]] && EXTRA+=(--run-name "$RUN_NAME")
  exec "$PY" "$SCRIPT" "${EXTRA[@]}" "$@"
fi

exec "$PY" "$SCRIPT" "$@"
