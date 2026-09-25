#!/usr/bin/env bash
# Serve one checkpoint and collect success-filtered self-play episodes from it.
#   bash tools/axis-train/selfplay_ckpt.sh <ckpt_dir> <out_dir> <tag> <attempts> [port=8020] [gen_selfplay args...]
set -euo pipefail
CKPT="$1"; OUT="$2"; TAG="$3"; ATTEMPTS="$4"; PORT="${5:-8020}"; shift $(( $# < 5 ? $# : 5 ))
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CAM=$(python3 -c "import json; c=json.load(open('${CAM_FILE:-/data/axis/camera0_est_v1.json}')); print(json.dumps({k:c[k] for k in ('pos','xyaxes','fovy')}))")
LOG="$OUT.serve.log"
mkdir -p "$OUT"
cd /data/openpi-axis
XLA_PYTHON_CLIENT_MEM_FRACTION="${MEM_FRACTION:-0.2}" .venv/bin/python scripts/serve_policy.py --port "$PORT" \
  policy:checkpoint --policy.config=pi05_axis_joint --policy.dir="$CKPT" > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until grep -q "server listening" "$LOG"; do
  kill -0 $SERVER 2>/dev/null || { echo "server died:"; tail -n 20 "$LOG"; exit 1; }
  sleep 2
done
/data/axis-sim/.venv/bin/python "$REPO/tools/axis-sim/gen_selfplay.py" --port "$PORT" --attempts "$ATTEMPTS" \
  --camera "$CAM" --tag "$TAG" --workers "${WORKERS:-10}" --out "$OUT" "$@" 2>&1 | grep -E "^task|^TOTAL|Traceback|Error"
