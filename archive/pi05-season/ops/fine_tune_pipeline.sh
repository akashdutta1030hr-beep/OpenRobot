#!/usr/bin/env bash
# fine_tune_pipeline.sh — wrapper around fine_tune_pipeline.py
#
# Usage:
#   # Live king, gentle hop (local only)
#   bash fine_tune_pipeline.sh --preset gentle --run-name v21
#
#   # Explicit king + upload
#   export HF_TOKEN=hf_xxx
#   bash fine_tune_pipeline.sh \
#     --king https://huggingface.co/dsaddsaf/pi05-kppXFPDgR7Tj/tree/<rev> \
#     --preset spatial \
#     --run-name v22 \
#     --upload \
#     --hf-user akashdutta1030 \
#     --hotkey-ss58 5HY59A1UQNePS6k2AyPFCezppRTYkxHcaJHjVp4ctFRKAf5G
#
#   # Positional shorthand: [king_ref] [preset] [run_name]
#   bash fine_tune_pipeline.sh live gentle v21
set -euo pipefail
ROOT="/root/OpenRobot"
PY="${ROOT}/local-venv/bin/python3"
# Prefer openpi venv for training deps resolution in dry-run path; pipeline
# itself shells out to openpi .venv for the trainer.
SCRIPT="${ROOT}/fine_tune_pipeline.py"

if [[ $# -ge 1 && "${1:-}" != --* ]]; then
  KING_REF="$1"
  PRESET="${2:-gentle}"
  RUN_NAME="${3:-}"
  shift $(( $# >= 3 ? 3 : $# ))
  EXTRA=()
  if [[ "$KING_REF" != "live" ]]; then
    EXTRA+=(--king "$KING_REF")
  fi
  EXTRA+=(--preset "$PRESET")
  [[ -n "$RUN_NAME" ]] && EXTRA+=(--run-name "$RUN_NAME")
  exec "$PY" "$SCRIPT" "${EXTRA[@]}" "$@"
fi

exec "$PY" "$SCRIPT" "$@"
