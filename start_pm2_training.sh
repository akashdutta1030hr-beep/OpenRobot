#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════
# Start Stable V3 Training inside PM2 (Portably managed)
# ═══════════════════════════════════════════════════════════
#
# Always use THIS script for PM2. Do NOT run:
#   pm2 start run_deep_fine_tune.sh
# That used to background+exit and cause restart storms / OOM.

set -euo pipefail

ROOT="/root/OpenRobot"
LOG_DIR="${ROOT}/logs"
LOG_FILE="${LOG_DIR}/deep_fine_tune.log"
ECOSYSTEM="${ROOT}/ecosystem.fine_tune.config.cjs"

mkdir -p "${LOG_DIR}" "${ROOT}/tmp" "${ROOT}/cache"

log() {
  printf '[openrobot-pm2-tune] %s\n' "$*"
}

log "============================================================"
log "🚀 INITIALIZING DEEP VLA FINE-TUNING RUN UNDER PM2"
log "============================================================"

if ! command -v pm2 >/dev/null 2>&1; then
  log "Error: pm2 is not installed or not in PATH."
  exit 1
fi

if [[ ! -f "${ECOSYSTEM}" ]]; then
  log "Error: missing ${ECOSYSTEM}"
  exit 1
fi

# Clean up any stale background Python runs on the GPU
log "Purging any lingering background Python training processes..."
pkill -9 -f fine_tune_and_push.py || true
sleep 1

# Clean up stale PM2 instances under the same name
log "Stopping and deleting existing run_deep_fine_tune PM2 instance..."
pm2 stop run_deep_fine_tune || true
pm2 delete run_deep_fine_tune || true

# Clear the old log file to ensure a clean start
log "Pruning old log file: ${LOG_FILE}"
rm -f "${LOG_FILE}"
touch "${LOG_FILE}"
rm -f "${ROOT}/tmp/fine_tune_and_push.lock"

# Start via ecosystem: autorestart=false, single instance, python interpreter
log "Launching fine_tune_and_push.py via ecosystem config (autorestart=false)..."
pm2 start "${ECOSYSTEM}"

log "==============================================================="
log "🎉 SUCCESS: PM2 Process 'run_deep_fine_tune' has been started!"
log "   👉 View real-time trainer: pm2 logs run_deep_fine_tune"
log "   👉 View log file:          tail -f ${LOG_FILE}"
log "   👉 Status:                 pm2 show run_deep_fine_tune"
log "==============================================================="
pm2 show run_deep_fine_tune | sed -n '1,25p' || true
