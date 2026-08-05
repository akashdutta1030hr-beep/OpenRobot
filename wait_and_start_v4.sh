#!/usr/bin/env bash
# wait_and_start_v4.sh — GPU-gated launcher for the "old method" v4 continuation
# run of fine_tune_and_push.py.
#
# This single 32GB GPU cannot run fine_tune_real_v1.py (fine-tune-real, ~21.5GB)
# concurrently with fine_tune_and_push.py (needs ~11GB minimum for the 1.13B
# trainable param Adam optimizer state alone, regardless of batch size -
# verified empirically, OOMs even at batch-size 8 with ~10GB free).
#
# So this script polls until:
#   1) fine_tune_real_v1.py has fully exited, AND
#   2) no eval subprocess (serve_policy_batched.py / real_eval_runner.py) is
#      actively running (avoids racing auto_eval_real_v1.sh for the GPU), AND
#   3) there is enough free GPU memory (>15000 MiB)
# ...then `exec`s directly into fine_tune_and_push.py so PM2 tracks the real
# training PID (same pattern as run_deep_fine_tune.sh).
#
# Continues from pi05-challenger-v2 (current best, 71.79% real score) with:
#   - More epochs (8000 vs v2's 4000) = more training overall
#   - Heavier oversampling on the weakest suites (libero_10, libero_goal)
#     plus a bump to libero_spatial (helps spatial_swap generalize)
#   - Slightly more augmentation for better swap-suite generalization
#   - Lower LR (3e-6 vs v2's 6e-6) since we're continuing an already-converged
#     checkpoint, not training from scratch

set -u

ROOT="/root/OpenRobot"
LOG_DIR="${ROOT}/logs"
LOG_FILE="${LOG_DIR}/wait_and_start_v4.log"
PYTHON="${ROOT}/local-venv/bin/python3"

mkdir -p "${LOG_DIR}"

log() {
  printf '[wait-v4] %s\n' "$*"
}

log "Waiting for GPU to be free of fine_tune_real_v1.py + any active eval server..."

while true; do
  busy=0

  if pgrep -f 'fine_tune_real_v1.py' >/dev/null 2>&1; then
    busy=1
  fi
  if pgrep -f 'serve_policy_batched.py' >/dev/null 2>&1; then
    busy=1
  fi
  if pgrep -f 'real_eval_runner.py' >/dev/null 2>&1; then
    busy=1
  fi

  if [ "$busy" -eq 0 ]; then
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    if [ -n "${free_mib:-}" ] && [ "$free_mib" -gt 15000 ]; then
      log "GPU is free (free_mib=${free_mib}). Launching v4 old-method training now."
      break
    fi
  fi

  sleep 30
done

log "Starting fine_tune_and_push.py (v4: continue from pi05-challenger-v2, 8000 epochs, heavier weak-suite weighting)..."

# exec replaces this shell so PM2 tracks the real python PID.
exec "${PYTHON}" -u "${ROOT}/fine_tune_and_push.py" \
  --epochs 8000 \
  --lr 3e-6 \
  --batch-size 24 \
  --noise 0.02 \
  --stretch 0.04 \
  --rotate 0.05 \
  --smoothness-beta 0.03 \
  --base-dir "${ROOT}/tmp/pi05-challenger-v2" \
  --checkpoint-dir "${ROOT}/tmp/robot_train_vla_miner_v4" \
  --checkpoint-epochs 1000 \
  --save-dir "${ROOT}/tmp/pi05-challenger-v4" \
  --hotkey-ss58 "5Hb34nL1v4vG9a1ahgUJ5j7rgTXTQzKhLm34A4X878g2F2T2" \
  --hf-user "joseneto023dev" \
  --skip-upload \
  --suite-weights "libero_10=4.5,libero_goal=3.5,libero_spatial=1.3,libero_object=0.5"
