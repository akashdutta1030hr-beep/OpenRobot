#!/usr/bin/env bash
# auto_eval_real_v3.sh — waits for real-pipeline Fine_Tune_real_v3 training to
# finish, then real-evals ONLY the final finished model (pi05-challenger-v9).
# Intermediate step_* checkpoints are ignored.

set -u

FINAL_DIR="/root/OpenRobot/tmp/pi05-challenger-v9"
EVALUATED_FILE="/root/OpenRobot/tmp/auto_eval_real_v3_evaluated.txt"
BEST_FILE="/root/OpenRobot/tmp/best_checkpoint_real_v3.json"
LOG_DIR="/root/OpenRobot/logs"
PY="/root/OpenRobot/local-venv/bin/python3"
WORKERS_PER_GPU="${REAL_EVAL_WORKERS_PER_GPU:-10}"
MAX_BATCH="${REAL_EVAL_MAX_BATCH:-1}"
TORCH_COMPILE="${REAL_EVAL_TORCH_COMPILE:-1}"

mkdir -p "$LOG_DIR"
touch "$EVALUATED_FILE"

log() { echo "[$(date -u +%FT%TZ)] $*"; }

already_evaluated() { grep -qxF "$1" "$EVALUATED_FILE" 2>/dev/null; }
mark_evaluated() { echo "$1" >> "$EVALUATED_FILE"; }

training_running() {
  pgrep -f '/fine_tune_real_v1\.py .*--save-dir .*pi05-challenger-v9' >/dev/null 2>&1 \
    || pgrep -f 'fine_tune_real_v1\.py' >/dev/null 2>&1
}

eval_final() {
  local ckpt_dir="$FINAL_DIR"
  local eval_log="$LOG_DIR/auto_eval_real_v3_final.log"
  local results_json="$ckpt_dir/real_eval_results.json"
  log "Evaluating FINAL finished model: $ckpt_dir (log: $eval_log)"
  if [ ! -f "$ckpt_dir/model.safetensors" ]; then
    log "  -> model.safetensors not ready yet, will retry"
    return 1
  fi

  (
    cd /root/OpenRobot/openrobot-local-tester
    REAL_EVAL_TORCH_COMPILE="$TORCH_COMPILE" \
    "$PY" real_eval_runner.py \
      --model "$ckpt_dir" \
      --benchmark libero_pro_custom_1 \
      --num-trials 10 \
      --gpus 0 \
      --workers-per-gpu "$WORKERS_PER_GPU" \
      --server-impl batched \
      --max-batch "$MAX_BATCH" \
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
log "Waiting for Fine_Tune_real_v3 training to exit first (single-GPU)."
log "Eval knobs: workers/gpu=$WORKERS_PER_GPU max_batch=$MAX_BATCH torch_compile=$TORCH_COMPILE"

while training_running; do
  sleep 30
done

log "Training finished. Starting final-model eval..."
sleep 10

if already_evaluated "$FINAL_DIR"; then
  log "Final model already evaluated. Exiting."
else
  for i in 1 2 3 4 5 6; do
    if [ -f "$FINAL_DIR/model.safetensors" ]; then
      eval_final
      break
    fi
    log "Final model not on disk yet (attempt $i/6), waiting 30s..."
    sleep 30
  done
fi

log "=== Auto-eval summary (real_v3 final only) ==="
if [ -f "$BEST_FILE" ]; then cat "$BEST_FILE"; else log "No final score recorded."; fi
