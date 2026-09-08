#!/usr/bin/env bash
# Start the king policy server + collect successful rollouts on weak suites.
#
#   bash start_collection.sh [suite] [target_per_task] [max_attempts_per_task]
#
# Defaults: libero_10, 40 successes/task, 120 attempts/task.
# Sequential tasks (single GPU). Logs: /root/OpenRobot/tmp/datagen/

set -euo pipefail

SUITE="${1:-libero_10}"
TARGET="${2:-40}"
MAX_ATT="${3:-120}"
PORT="${DATAGEN_PORT:-9100}"

ROOT=/root/OpenRobot
EVAL=$ROOT/openroboto-evaluation
OPENPI=$EVAL/third_party/openpi
CLIENT_PY=$OPENPI/examples/libero/.venv/bin/python
SERVER_PY=$ROOT/third_party/lingbot-vla-v2/.venv/bin/python
KING=$ROOT/cache/lingbot_king_current
LOGDIR=$ROOT/tmp/datagen
OUT=$ROOT/data/king_selfplay_v1/staging

mkdir -p "$LOGDIR" "$OUT"

export LINGBOT_FORCE_EAGER=1
export LINGBOT_VLA_ROOT=$ROOT/third_party/lingbot-vla-v2
export LINGBOT_EVAL_WS=$ROOT/cache/lingbot_eval_ws
export QWEN3VL_PATH="$HOME/.cache/huggingface/hub/qwen3vl-processor"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export LIBERO_CONFIG_PATH="$HOME/.libero"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# ── 1. policy server (king) ──────────────────────────────────────────
if ! curl -s "http://localhost:$PORT/healthz" >/dev/null 2>&1; then
  echo "[datagen] starting king policy server on :$PORT ..."
  nohup "$SERVER_PY" "$EVAL/libero_eval/serve_lingbot.py" \
    --port "$PORT" \
    --checkpoint "$KING" \
    --no-use-compile \
    > "$LOGDIR/server_$PORT.log" 2>&1 &
  echo $! > "$LOGDIR/server_$PORT.pid"
  # wait for model load (~2 min)
  for i in $(seq 1 60); do
    if curl -s "http://localhost:$PORT/healthz" >/dev/null 2>&1; then break; fi
    sleep 5
  done
  curl -s "http://localhost:$PORT/healthz" >/dev/null || {
    echo "[datagen] server failed to start; see $LOGDIR/server_$PORT.log"; exit 1; }
  echo "[datagen] server ready"
else
  echo "[datagen] server already running on :$PORT"
fi

# ── 2. collector env (LIBERO client, py3.8) ─────────────────────────
export PYTHONPATH="$OPENPI/third_party/libero"

# ── 3. sequential task loop ─────────────────────────────────────────
for TASK in 0 1 2 3 4 5 6 7 8 9; do
  echo "[datagen] === $SUITE task $TASK (target $TARGET) ==="
  "$CLIENT_PY" "$ROOT/tools/datagen/collect_rollouts.py" \
    --suite "$SUITE" \
    --task-id "$TASK" \
    --out "$OUT" \
    --port "$PORT" \
    --target-successes "$TARGET" \
    --max-attempts "$MAX_ATT" \
    2>&1 | tee -a "$LOGDIR/collect_${SUITE}_task${TASK}.log"
done

echo "[datagen] collection pass complete for $SUITE"
find "$OUT/$SUITE" -name meta.json | wc -l
