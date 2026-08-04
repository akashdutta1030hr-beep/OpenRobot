#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════
# Submit epoch_70000 → protocol HF + burn 0.1 TAO + announce
# ═══════════════════════════════════════════════════════════
#
# Usage:
#   bash /root/OpenRobot/submit_epoch_70000.sh
#
# Optional:
#   WALLET_PASSWORD='...' bash /root/OpenRobot/submit_epoch_70000.sh
#   COLDKEY=my_cold HOTKEY_NAME=my_hot bash /root/OpenRobot/submit_epoch_70000.sh
#
# Does NOT stop training or eval processes.
#
# Note: local eval gate currently says below king. This script forces
# submit (FORCE_SUBMIT=1) so burn+announce proceeds. That burns ~0.1 TAO.
set -euo pipefail

ROOT="/root/OpenRobot"
ENV_FILE="${ROOT}/submit.env"
LOG_FILE="${ROOT}/logs/submit.log"

MODEL_DIR="${MODEL_DIR:-${ROOT}/tmp/robot_train_vla_miner/epoch_70000}"
HOTKEY_SS58="${HOTKEY_SS58:-5E9dGEA9i2382kocUdCfxReCXAajzdzHKdW7aAxJBYQz5qqu}"
HF_USER="${HF_USER:-akashdutta1030}"
MINER_CONFIG="${MINER_CONFIG:-${ROOT}/miner.yaml}"
ROUND="${ROUND:-1}"
FORCE_SUBMIT="${FORCE_SUBMIT:-1}"
SKIP_EVAL_GATE="${SKIP_EVAL_GATE:-0}"

log() { printf '[submit-epoch-70000] %s\n' "$*"; }

if [[ ! -f "${MODEL_DIR}/model.safetensors" ]]; then
  log "ERROR: missing ${MODEL_DIR}/model.safetensors"
  exit 1
fi
if [[ ! -f "${MODEL_DIR}/assets/physical-intelligence/libero/norm_stats.json" ]]; then
  log "ERROR: missing norm_stats under ${MODEL_DIR}/assets"
  exit 1
fi

mkdir -p "${ROOT}/logs" "${ROOT}/tmp"
chmod +x "${ROOT}/submit.sh"

# Persist env for submit.sh (and any PM2 worker that sources submit.env)
{
  echo "# Written by submit_epoch_70000.sh"
  echo "MODEL_DIR=${MODEL_DIR}"
  echo "ROUND=${ROUND}"
  echo "MINER_CONFIG=${MINER_CONFIG}"
  echo "HF_USER=${HF_USER}"
  echo "HOTKEY_SS58=${HOTKEY_SS58}"
  echo "FORCE_SUBMIT=${FORCE_SUBMIT}"
  echo "SKIP_EVAL_GATE=${SKIP_EVAL_GATE}"
  [[ -n "${HF_TOKEN:-}" ]] && printf "HF_TOKEN=%q\n" "${HF_TOKEN}"
  [[ -n "${WALLET_PASSWORD:-}" ]] && printf "WALLET_PASSWORD=%q\n" "${WALLET_PASSWORD}"
  echo "COLDKEY=${COLDKEY:-ai}"
  echo "HOTKEY_NAME=${HOTKEY_NAME:-aiu21}"
  [[ -n "${WALLET_PATH:-}" ]] && printf "WALLET_PATH=%q\n" "${WALLET_PATH}"
} > "${ENV_FILE}"
chmod 600 "${ENV_FILE}"

export MODEL_DIR ROUND MINER_CONFIG HF_USER HOTKEY_SS58 FORCE_SUBMIT SKIP_EVAL_GATE
export COLDKEY="${COLDKEY:-ai}"
export HOTKEY_NAME="${HOTKEY_NAME:-aiu21}"
[[ -n "${HF_TOKEN:-}" ]] && export HF_TOKEN
[[ -n "${WALLET_PASSWORD:-}" ]] && export WALLET_PASSWORD
[[ -n "${WALLET_PATH:-}" ]] && export WALLET_PATH

log "============================================================"
log "Submitting epoch_70000"
log "  MODEL_DIR     = ${MODEL_DIR}"
log "  HOTKEY_SS58   = ${HOTKEY_SS58}"
log "  hotkey_tail   = ${HOTKEY_SS58: -12}"
log "  hf_repo       = ${HF_USER}/pi05-${HOTKEY_SS58: -12}"
log "  wallet        = coldkey=${COLDKEY} hotkey=${HOTKEY_NAME}"
log "  FORCE_SUBMIT  = ${FORCE_SUBMIT}"
log "  log           = ${LOG_FILE}"
log "============================================================"
log "WARNING: FORCE_SUBMIT=${FORCE_SUBMIT} — will burn ~0.1 TAO even if below king."
log "Training / eval PM2 apps are left alone."

# Foreground submit — do NOT pipe through tee (breaks getpass / wallet password input)
bash "${ROOT}/submit.sh"
exit_code=$?
log "submit exit_code=${exit_code}"
exit "${exit_code}"
