#!/usr/bin/env bash
# King policy server (foreground, for pm2): pm2 start pm2_server.sh --name datagen-server
set -euo pipefail

ROOT=/root/OpenRobot
export LINGBOT_FORCE_EAGER=1
export LINGBOT_VLA_ROOT=$ROOT/third_party/lingbot-vla-v2
export LINGBOT_EVAL_WS=$ROOT/cache/lingbot_eval_ws
export QWEN3VL_PATH="$HOME/.cache/huggingface/hub/qwen3vl-processor"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

exec "$ROOT/third_party/lingbot-vla-v2/.venv/bin/python" \
  "$ROOT/openroboto-evaluation/libero_eval/serve_lingbot.py" \
  --port "${DATAGEN_PORT:-9100}" \
  --checkpoint "$ROOT/cache/lingbot_king_current" \
  --no-use-compile
