#!/usr/bin/env bash
# run_fine_tune_v13_sweep.sh — 3 independent king→short-hop rolls (a, b, c).
#
# Strategy: v10 was a lucky short hop off the king; continuing FROM v10
# (v11/v12/real_v4) regressed. Re-roll the v10-family lottery with LR/aug/
# length variants. Champion v10 is never overwritten.
#
# Pairs with auto_eval_v13.sh (dense mid-ckpt eval, hard suite rejects).

set -u
ROOT="/root/OpenRobot"
HOPS="${V13_HOPS:-a b c}"

log() { echo "[$(date -u +%FT%TZ)] [v13-sweep] $*"; }

log "Starting Fine_Tune_v13 king→short-hop sweep: hops=[${HOPS}]"
log "Champion v10 at ${ROOT}/tmp/pi05-challenger-v10 is READ-ONLY (never written)."

for hop in ${HOPS}; do
  log "===== hop ${hop} BEGIN ====="
  V13_HOP="${hop}" bash "${ROOT}/run_fine_tune_v13_hop.sh"
  rc=$?
  if [ $rc -ne 0 ]; then
    log "hop ${hop} FAILED rc=${rc} — continuing to next hop"
  else
    log "hop ${hop} DONE"
  fi
  # Brief pause so auto_eval can notice trainer exit and start scoring
  # this hop's checkpoints before the next hop grabs the GPU.
  sleep 15
done

log "Sweep finished (hops=${HOPS}). auto_eval_v13 will drain remaining evals."
touch "${ROOT}/tmp/v13_sweep_done.flag"
