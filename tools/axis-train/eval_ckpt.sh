#!/usr/bin/env bash
# Serve one checkpoint, run the closed-loop kitchen eval in the calibrated sim, stop the server.
#   bash tools/axis-train/eval_ckpt.sh <ckpt_dir> <out.json> [port=8010] [trials=10] [extra eval_policy args...]
# The camera is the calibrated camera0 estimate (/data/axis/camera0_est_v1.json).
set -euo pipefail
CKPT="$1"; OUT="$2"; PORT="${3:-8010}"; TRIALS="${4:-10}"; shift $(( $# < 4 ? $# : 4 ))
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CAM_FILE="${CAM_FILE:-/data/axis/camera0_est_v1.json}"
CAM=$(python3 -c "import json,sys; c=json.load(open(sys.argv[1])); print(json.dumps({k:c[k] for k in ('pos','xyaxes','fovy')}))" "$CAM_FILE")
LOG="${OUT%.json}.serve.log"
mkdir -p "$(dirname "$OUT")"

cd /data/openpi-axis
XLA_PYTHON_CLIENT_MEM_FRACTION="${MEM_FRACTION:-0.4}" .venv/bin/python scripts/serve_policy.py --port "$PORT" \
  policy:checkpoint --policy.config=pi05_axis_joint --policy.dir="$CKPT" > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until grep -q "server listening" "$LOG"; do
  kill -0 $SERVER 2>/dev/null || { echo "server died:"; tail -n 20 "$LOG"; exit 1; }
  sleep 2
done

/data/axis-sim/.venv/bin/python "$REPO/tools/axis-sim/eval_policy.py" --port "$PORT" --trials "$TRIALS" \
  --workers "${WORKERS:-10}" --camera "$CAM" --out "$OUT" "$@" 2>&1 | grep -E "^task|^MEAN|Traceback|Error"
