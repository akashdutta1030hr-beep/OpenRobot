#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════
# Deep VLA Fine-Tuning Orchestrator (foreground / PM2-safe)
# ═══════════════════════════════════════════════════════════
#
# IMPORTANT: This script must stay in the FOREGROUND.
# Do NOT background with nohup/& under PM2 — that makes PM2
# think the job exited and triggers a restart storm + CUDA OOM.
#
# Preferred PM2 entrypoint:
#   bash /root/OpenRobot/start_pm2_training.sh

set -euo pipefail

ROOT="/root/OpenRobot"
LOG_DIR="${ROOT}/logs"
LOG_FILE="${LOG_DIR}/deep_fine_tune.log"
PYTHON="${ROOT}/local-venv/bin/python3"

mkdir -p "${LOG_DIR}"

log() {
  printf '[openrobot-deep-tune] %s\n' "$*" | tee -a "${LOG_FILE}"
}

if [[ ! -x "${PYTHON}" ]]; then
  log "Error: missing interpreter ${PYTHON}"
  exit 1
fi

log "============================================================"
log "🚀 INITIALIZING SHORT EVAL-GATED FINE-TUNING RUN (base=VALOR0316 king)"
log "   6000 epochs, checkpoint every 500 -> eval each one, keep only if it beats king"
log "============================================================"
log "Python: ${PYTHON}"
log "System Hardware Details:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee -a "${LOG_FILE}"

log "Running fine_tune_and_push.py in the FOREGROUND (PM2-safe)..."
log "Logs also append to: ${LOG_FILE}"

# exec replaces this shell so PM2 tracks the real python PID.
# stdout/stderr go to the log file; PM2 can also capture them.
exec "${PYTHON}" -u "${ROOT}/fine_tune_and_push.py" \
  --epochs 6000 \
  --lr 8e-6 \
  --batch-size 12 \
  --noise 0.02 \
  --stretch 0.05 \
  --rotate 0.06 \
  --smoothness-beta 0.05 \
  --save-dir "${ROOT}/tmp/pi05-challenger-build" \
  --checkpoint-epochs 500 \
  --base-dir "${ROOT}/cache/pi05_valor_pytorch" \
  --hotkey-ss58 "5GbMw1L3y1zPhHKNgd8bsmnVhCKbqDPp5nr86YM1X5xNCoQZ" \
  --hf-user "joseneto023dev" \
  >> "${LOG_FILE}" 2>&1
