#!/usr/bin/env bash
# auto_eval_real_v4.sh — after Fine_Tune_real_v4 exits, real-eval EVERY checkpoint
# (step_1250, step_2500, …) PLUS the final save-dir. Tracks best score.
#
# Sequential only: never eval while fine_tune_real_v1.py holds the GPU.

set -u

CKPT_DIR="/root/OpenRobot/tmp/robot_train_real_v4"
FINAL_DIR="/root/OpenRobot/tmp/pi05-challenger-real-v4"
EVALUATED_FILE="/root/OpenRobot/tmp/auto_eval_real_v4_evaluated.txt"
BEST_FILE="/root/OpenRobot/tmp/best_checkpoint_real_v4.json"
LOG_DIR="/root/OpenRobot/logs"
PY="/root/OpenRobot/local-venv/bin/python3"
WORKERS_PER_GPU="${REAL_EVAL_WORKERS_PER_GPU:-10}"
MAX_BATCH="${REAL_EVAL_MAX_BATCH:-1}"
TORCH_COMPILE="${REAL_EVAL_TORCH_COMPILE:-1}"

mkdir -p "$LOG_DIR" "$CKPT_DIR"
touch "$EVALUATED_FILE"

log() { echo "[$(date -u +%FT%TZ)] $*"; }
already_evaluated() { grep -qxF "$1" "$EVALUATED_FILE" 2>/dev/null; }
mark_evaluated() { echo "$1" >> "$EVALUATED_FILE"; }

training_running() {
  pgrep -f '/fine_tune_real_v1\.py .*--save-dir .*pi05-challenger-real-v4' >/dev/null 2>&1 \
    || pgrep -f 'run_fine_tune_real_v4\.sh' >/dev/null 2>&1 \
    || pgrep -f '/fine_tune_real_v1\.py' >/dev/null 2>&1
}

update_best() {
  local ckpt="$1" score="$2"
  if [ ! -f "$BEST_FILE" ]; then
    printf '%s\n' "{\"checkpoint\": \"$ckpt\", \"score\": $score}" > "$BEST_FILE"
    return
  fi
  local best
  best=$("$PY" -c "import json;print(json.load(open('$BEST_FILE')).get('score', -1))" 2>/dev/null || echo -1)
  "$PY" - <<PY
import json
best=float("$best")
score=float("$score")
if score > best:
    json.dump({"checkpoint": "$ckpt", "score": score}, open("$BEST_FILE","w"))
    print(f"NEW BEST: {score} @ $ckpt")
else:
    print(f"keep best={best}; this={score}")
PY
}

eval_one() {
  local ckpt_dir="$1"
  local name
  name=$(basename "$ckpt_dir" | tr '/' '_')
  local eval_log="$LOG_DIR/auto_eval_real_v4_${name}.log"
  local results_json="$ckpt_dir/real_eval_results.json"

  log "Evaluating: $ckpt_dir (log: $eval_log)"
  if [ ! -f "$ckpt_dir/model.safetensors" ]; then
    log "  -> model.safetensors missing, skip (retry later)"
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
      log "  -> score=$score"
      update_best "$ckpt_dir" "$score"
    else
      log "  -> no total_score in $results_json"
    fi
  else
    log "  -> eval FAILED rc=$rc (see $eval_log)"
  fi
  return $rc
}

log "Auto-eval watcher started for real_v4"
log "Will eval ALL step_* under $CKPT_DIR plus final $FINAL_DIR AFTER training exits"
log "Eval knobs: workers/gpu=$WORKERS_PER_GPU max_batch=$MAX_BATCH torch_compile=$TORCH_COMPILE"
log "NOTE: sequential only — train (~16-18GB) + eval (~12GB) concurrent OOMs on this 32GB GPU."

log "Waiting for Fine_Tune_real_v4 training to exit..."
while training_running; do
  sleep 30
done
log "Training finished. Evaluating checkpoints (oldest first), then final..."
sleep 10

# Intermediate checkpoints first (step_1250, step_2500, …)
if [ -d "$CKPT_DIR" ]; then
  mapfile -t steps < <(ls -1d "$CKPT_DIR"/step_* 2>/dev/null | sort -V)
  for d in "${steps[@]:-}"; do
    [ -d "$d" ] || continue
    already_evaluated "$d" && { log "skip already evaluated: $d"; continue; }
    eval_one "$d" || true
  done
fi

# Final packaged model
if [ -f "$FINAL_DIR/model.safetensors" ]; then
  if already_evaluated "$FINAL_DIR"; then
    log "Final already evaluated: $FINAL_DIR"
  else
    eval_one "$FINAL_DIR" || true
  fi
else
  log "WARNING: final model missing at $FINAL_DIR"
fi

log "=== Auto-eval real_v4 summary ==="
if [ -f "$BEST_FILE" ]; then
  cat "$BEST_FILE"
else
  log "No scored checkpoint."
fi
