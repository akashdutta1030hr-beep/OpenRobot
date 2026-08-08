#!/usr/bin/env bash
# auto_eval_v6.sh — waits for Fine_Tune_v6 training to finish, then real-evals
# ONLY the final finished model (pi05-challenger-v6). Intermediate epoch_*
# checkpoints are ignored.

set -u

FINAL_DIR="/root/OpenRobot/tmp/pi05-challenger-v6"
EVALUATED_FILE="/root/OpenRobot/tmp/auto_eval_v6_evaluated.txt"
BEST_FILE="/root/OpenRobot/tmp/best_checkpoint_v6.json"
LOG_DIR="/root/OpenRobot/logs"
PY="/root/OpenRobot/local-venv/bin/python3"

mkdir -p "$LOG_DIR"
touch "$EVALUATED_FILE"

log() { echo "[$(date -u +%FT%TZ)] $*"; }

already_evaluated() { grep -qxF "$1" "$EVALUATED_FILE" 2>/dev/null; }
mark_evaluated() { echo "$1" >> "$EVALUATED_FILE"; }

training_running() {
  # Match the real trainer PID only (not this watcher / unrelated shells).
  pgrep -f '/fine_tune_and_push\.py .*--save-dir .*pi05-challenger-v6' >/dev/null 2>&1 \
    || pgrep -f 'run_fine_tune_v6\.sh' >/dev/null 2>&1
}

eval_final() {
  local ckpt_dir="$FINAL_DIR"
  local eval_log="$LOG_DIR/auto_eval_v6_final.log"
  local results_json="$ckpt_dir/real_eval_results.json"
  log "Evaluating FINAL finished model: $ckpt_dir (log: $eval_log)"
  if [ ! -f "$ckpt_dir/model.safetensors" ]; then
    log "  -> model.safetensors not ready yet, will retry"
    return 1
  fi

  (
    cd /root/OpenRobot/openrobot-local-tester
    "$PY" real_eval_runner.py \
      --model "$ckpt_dir" \
      --benchmark libero_pro_custom_1 \
      --num-trials 10 \
      --gpus 0 \
      --workers-per-gpu 10 \
      --server-impl batched \
      --max-batch 1 \
      --save-videos 0 \
      --results-json "$results_json"
  ) > "$eval_log" 2>&1
  local rc=$?
  mark_evaluated "$ckpt_dir"

  if [ $rc -eq 0 ] && [ -f "$results_json" ]; then
    local score
    score=$("$PY" -c "import json;print(json.load(open('$results_json')).get('total_score',''))" 2>/dev/null)
    if [ -n "$score" ]; then
      log "  -> FINAL score=$score"
      printf '%s\n' "{\"checkpoint\": \"$ckpt_dir\", \"score\": $score}" > "$BEST_FILE"
      cat "$BEST_FILE"
    else
      log "  -> eval ok but no total_score in $results_json"
    fi
  else
    log "  -> FINAL eval FAILED (exit=$rc), see $eval_log"
  fi
  return $rc
}

log "Auto-eval watcher started — will eval ONLY final model: $FINAL_DIR"
log "Waiting for Fine_Tune_v6 training to exit first (single-GPU)."

while training_running; do
  sleep 30
done

log "Training finished. Starting final-model eval..."
# Small settle for GPU memory release
sleep 10

if already_evaluated "$FINAL_DIR"; then
  log "Final model already evaluated. Exiting."
else
  # Retry a few times if final package is still being written
  for i in 1 2 3 4 5 6; do
    if [ -f "$FINAL_DIR/model.safetensors" ]; then
      eval_final
      break
    fi
    log "Final model not on disk yet (attempt $i/6), waiting 30s..."
    sleep 30
  done
fi

log "=== Auto-eval summary (v6 final only) ==="
if [ -f "$BEST_FILE" ]; then cat "$BEST_FILE"; else log "No final score recorded."; fi
