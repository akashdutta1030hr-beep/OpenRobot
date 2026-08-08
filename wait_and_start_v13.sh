#!/usr/bin/env bash
# wait_and_start_v13.sh — start Fine_Tune_v13 only when GPU is free of
# competing train/eval (real_v4 final may still be running).

set -u
ROOT="/root/OpenRobot"
LOG="${ROOT}/logs/wait_and_start_v13.log"
mkdir -p "${ROOT}/logs"

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

busy() {
  pgrep -f 'fine_tune_and_push\.py' >/dev/null 2>&1 \
    || pgrep -f 'fine_tune_real_v1\.py' >/dev/null 2>&1 \
    || pgrep -f 'real_eval_runner\.py' >/dev/null 2>&1 \
    || pgrep -f 'libero_eval/run_eval\.py' >/dev/null 2>&1 \
    || pgrep -f 'serve_policy' >/dev/null 2>&1 \
    || pgrep -f 'run_fine_tune_v13' >/dev/null 2>&1
}

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '
}

log "Waiting for GPU to free before Fine_Tune_v13 (need idle train/eval + >=20000 MiB free)..."
while true; do
  fm=$(free_mib)
  if busy; then
    log "still busy (free=${fm} MiB); sleep 60"
    sleep 60
    continue
  fi
  if [ -n "$fm" ] && [ "$fm" -ge 20000 ]; then
    log "GPU free (${fm} MiB). Starting ecosystem.v13.config.cjs"
    rm -f "${ROOT}/tmp/v13_sweep_done.flag"
    # fresh score log for this sweep
    : > "${ROOT}/tmp/v13_all_scores.jsonl" 2>/dev/null || true
    : > "${ROOT}/tmp/auto_eval_v13_evaluated.txt" 2>/dev/null || true
    cd "$ROOT"
    pm2 delete fine_tune_v13 auto_eval_v13 2>/dev/null || true
    pm2 start ecosystem.v13.config.cjs
    pm2 save 2>/dev/null || true
    log "Started fine_tune_v13 + auto_eval_v13"
    exit 0
  fi
  log "idle procs but free=${fm} MiB < 20000; sleep 30"
  sleep 30
done
