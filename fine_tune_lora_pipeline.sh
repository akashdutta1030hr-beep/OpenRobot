#!/usr/bin/env bash
# fine_tune_lora_pipeline.sh — convenience wrapper for LoRA-from-king pipeline
set -euo pipefail
ROOT="/root/OpenRobot"
cd "$ROOT"
exec "$ROOT/local-venv/bin/python3" -u "$ROOT/fine_tune_lora_pipeline.py" "$@"
