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

# Bind execution under our configured ML local environment
source "${ROOT}/local-venv/bin/activate"

log "Installing/verifying required fast web framework dependencies..."
pip install -q fastapi uvicorn pydantic

log "Starting testing web server under PM2 on port 5678..."

# Real validator profile (libero_pro_custom_1). Use 50 trials to match production worker.
export USE_REAL_EVAL="${USE_REAL_EVAL:-auto}"
export REAL_EVAL_BENCHMARK="${REAL_EVAL_BENCHMARK:-libero_pro_custom_1}"
export REAL_EVAL_TRIALS="${REAL_EVAL_TRIALS:-10}"
export REAL_EVAL_GPUS="${REAL_EVAL_GPUS:-0}"
export PATH="${HOME}/.local/bin:${PATH}"
# Headless MuJoCo / OpenGL for server machines (fixes OpenCV libGL issues)
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

# Clean up stale PM2 instances
pm2 stop openrobot-local-tester || true
pm2 delete openrobot-local-tester || true

pm2 start "${SCRIPT_DIR}/main.py" --name "openrobot-local-tester" --interpreter "${ROOT}/local-venv/bin/python3" \
  --update-env

log "============================================================"
log "🎉 SUCCESS: Local Validator UI is running"
log "   👉 http://127.0.0.1:5678"
log "   Real harness: auto (MuJoCo libero_pro_custom_1 when ready)"
log "   Trials: ${REAL_EVAL_TRIALS}  (set REAL_EVAL_TRIALS=50 for production-match)"
log "============================================================"
log "View logs with: pm2 logs openrobot-local-tester"
