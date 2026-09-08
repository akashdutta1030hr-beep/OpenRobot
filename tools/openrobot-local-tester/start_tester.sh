#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════
# Start Standalone Local Testing System (Port 5678)
# ═══════════════════════════════════════════════════════════

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="/root/OpenRobot"

log() { printf '[openrobot-tester] %s\n' "$*"; }

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    log "missing required command: $1"
    exit 1
  fi
}

need_cmd pm2
need_cmd python3

# Don't inherit an unrelated venv (e.g. lingbot) into this launcher.
unset VIRTUAL_ENV || true

# Use system python
log "Installing/verifying required fast web framework dependencies..."
/usr/bin/python3 -m pip install --break-system-packages --user -q fastapi uvicorn pydantic

log "Starting testing web server under PM2 on port 5678..."

# Real validator profile for competition-2 LingBot-VLA 2.0 (1×24GB GPU).
export USE_REAL_EVAL="${USE_REAL_EVAL:-auto}"
export REAL_EVAL_BENCHMARK="${REAL_EVAL_BENCHMARK:-libero}"
export REAL_EVAL_TRIALS="${REAL_EVAL_TRIALS:-1}"
# Live sim competition (LingBot-VLA 2.0). Override OPENROBOT_COMPETITION=3|4 for real tracks.
export OPENROBOT_COMPETITION="${OPENROBOT_COMPETITION:-2}"
export REAL_EVAL_GPUS="${REAL_EVAL_GPUS:-0}"
# LingBot policy server is single-batch / heavy; keep 1 worker on 3090-class GPUs.
export REAL_EVAL_WORKERS_PER_GPU="${REAL_EVAL_WORKERS_PER_GPU:-1}"
export REAL_EVAL_SERVER_IMPL="${REAL_EVAL_SERVER_IMPL:-upstream}"
export REAL_EVAL_MAX_BATCH="${REAL_EVAL_MAX_BATCH:-1}"
export REAL_EVAL_SAVE_VIDEOS="${REAL_EVAL_SAVE_VIDEOS:-0}"
export LINGBOT_FORCE_EAGER="${LINGBOT_FORCE_EAGER:-1}"
export LINGBOT_VLA_ROOT="${LINGBOT_VLA_ROOT:-/root/OpenRobot/third_party/lingbot-vla-v2}"
export LINGBOT_EVAL_WS="${LINGBOT_EVAL_WS:-/root/OpenRobot/cache/lingbot_eval_ws}"
export QWEN3VL_PATH="${QWEN3VL_PATH:-$HOME/.cache/huggingface/hub/qwen3vl-processor}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$HOME/.libero}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export PATH="${HOME}/.local/bin:${PATH}"
export LD_LIBRARY_PATH="${ROOT}/.nvidia-lib:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Clean up stale PM2 instances
pm2 stop openrobot-local-tester || true
pm2 delete openrobot-local-tester || true

pm2 start "${SCRIPT_DIR}/main.py" --name "openrobot-local-tester" --interpreter "/usr/bin/python3" \
  --update-env \
  --env USE_REAL_EVAL="${USE_REAL_EVAL}" \
  --env REAL_EVAL_BENCHMARK="${REAL_EVAL_BENCHMARK}" \
  --env REAL_EVAL_TRIALS="${REAL_EVAL_TRIALS}" \
  --env REAL_EVAL_GPUS="${REAL_EVAL_GPUS}" \
  --env REAL_EVAL_WORKERS_PER_GPU="${REAL_EVAL_WORKERS_PER_GPU}" \
  --env REAL_EVAL_SERVER_IMPL="${REAL_EVAL_SERVER_IMPL}" \
  --env REAL_EVAL_MAX_BATCH="${REAL_EVAL_MAX_BATCH}" \
  --env REAL_EVAL_SAVE_VIDEOS="${REAL_EVAL_SAVE_VIDEOS}" \
  --env OPENROBOT_COMPETITION="${OPENROBOT_COMPETITION}" \
  --env LINGBOT_FORCE_EAGER="${LINGBOT_FORCE_EAGER}" \
  --env LINGBOT_VLA_ROOT="${LINGBOT_VLA_ROOT}" \
  --env LINGBOT_EVAL_WS="${LINGBOT_EVAL_WS}" \
  --env QWEN3VL_PATH="${QWEN3VL_PATH}" \
  --env LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH}" \
  --env MUJOCO_GL="${MUJOCO_GL}" \
  --env PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM}"

log "============================================================"
log "Local Validator UI is running"
log "   http://127.0.0.1:5678"
log "   Real harness: LingBot libero screen (workers/gpu=${REAL_EVAL_WORKERS_PER_GPU})"
log "   Trials: ${REAL_EVAL_TRIALS}  (set REAL_EVAL_TRIALS=50 for production-match)"
log "============================================================"
log "View logs with: pm2 logs openrobot-local-tester"
