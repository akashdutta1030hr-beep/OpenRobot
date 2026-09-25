#!/usr/bin/env bash
# Launch an AXIS fine-tune with params-only checkpoints on the big disk.
#   bash tools/axis-train/run_ft.sh <exp_name> <lerobot_repo_id> [config] [extra train.py args...]
#   bash tools/axis-train/run_ft.sh ft74_v1 local/axis_c6_v1
# Checkpoints: $RUNS/<config>/<exp_name>/<step>/{params,assets}
set -euo pipefail
EXP="$1"; REPO_ID="$2"; CONFIG="${3:-pi05_axis_joint_ft74}"; shift $(( $# < 3 ? $# : 3 ))
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-/var/lib/k0s/axis/lerobot}"
RUNS="${RUNS:-/var/lib/k0s/axis/runs}"
export PYTHONUNBUFFERED=1  # PM2 logs otherwise hold the "Step N: loss=" lines until exit
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.95}"
cd /data/openpi-axis
exec .venv/bin/python "$REPO/tools/axis-train/train_axis.py" "$CONFIG" \
  --exp-name "$EXP" --overwrite --data.repo-id "$REPO_ID" --checkpoint-base-dir "$RUNS" "$@"
