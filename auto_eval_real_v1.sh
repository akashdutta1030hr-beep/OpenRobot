#!/usr/bin/env bash
# auto_eval_real_v1.sh — checkpoint-gating watcher for fine_tune_real_v1.py.
#
# Polls the intermediate checkpoint directory produced by fine_tune_real_v1.py
# (tmp/robot_train_real_v1/step_N) plus the final save-dir (tmp/pi05-challenger-v3),
# real-evals each NEW checkpoint as it appears via real_eval_runner.py (same
# invocation auto_eval_after_train.sh already used), and tracks the
# best-scoring checkpoint so far — instead of blindly trusting the final/last
# step, since more real-dataset training steps can still overfit.
#
# State:
#   /root/OpenRobot/tmp/auto_eval_real_v1_evaluated.txt  (one evaluated dir per line)
#   /root/OpenRobot/tmp/best_checkpoint_real_v1.json      (best {checkpoint, score} so far)
#   /root/OpenRobot/logs/auto_eval_real_v1_<name>.log     (per-checkpoint eval log)

set -u

CKPT_DIR="${CKPT_DIR:-/root/OpenRobot/tmp/robot_train_real_v1}"
FINAL_DIR="${FINAL_DIR:-/root/OpenRobot/tmp/pi05-challenger-v3}"
EVALUATED_FILE="${EVALUATED_FILE:-/root/OpenRobot/tmp/auto_eval_real_v1_evaluated.txt}"
BEST_FILE="${BEST_FILE:-/root/OpenRobot/tmp/best_checkpoint_real_v1.json}"
LOG_DIR="/root/OpenRobot/logs"
WATCHER_LOG="$LOG_DIR/auto_eval_real_v1_watcher.log"
PY="/root/OpenRobot/local-venv/bin/python3"

# Eval knobs (overridable via PM2 env)
WORKERS_PER_GPU="${REAL_EVAL_WORKERS_PER_GPU:-10}"
MAX_BATCH="${REAL_EVAL_MAX_BATCH:-1}"
TORCH_COMPILE="${REAL_EVAL_TORCH_COMPILE:-1}"

mkdir -p "$LOG_DIR"
touch "$EVALUATED_FILE"

log() {
  # Plain stdout only: when run under pm2, out_file is already this same
  # WATCHER_LOG path, so tee-ing here would double every line in the file.
  echo "[$(date -u +%FT%TZ)] $*"
}

already_evaluated() {
  grep -qxF "$1" "$EVALUATED_FILE" 2>/dev/null
}

mark_evaluated() {
  echo "$1" >> "$EVALUATED_FILE"
}

update_best() {
  local ckpt="$1" score="$2"
  "$PY" - "$ckpt" "$score" "$BEST_FILE" <<'PY'
import json, os, sys
ckpt, score, path = sys.argv[1], float(sys.argv[2]), sys.argv[3]
best = {}
if os.path.exists(path):
    try:
        best = json.load(open(path))
    except Exception:
        best = {}
if not best or score > best.get("score", float("-inf")):
    best = {"checkpoint": ckpt, "score": score}
    json.dump(best, open(path, "w"), indent=2)
    print(f"NEW BEST checkpoint: {ckpt} -> {score}")
else:
    print(f"Not better than current best ({best.get('checkpoint')} = {best.get('score')}): {ckpt} -> {score}")
PY
}

eval_one() {
  local ckpt_dir="$1"
  local name
  name=$(basename "$ckpt_dir" | tr '/' '_')
  local eval_log="$LOG_DIR/auto_eval_real_v1_${name}.log"
  local results_json="$ckpt_dir/real_eval_results.json"

  log "Evaluating checkpoint: $ckpt_dir (log: $eval_log)"
  if [ ! -f "$ckpt_dir/model.safetensors" ]; then
    log "  -> model.safetensors not found yet, skipping for now (will retry next poll)"
    return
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
      log "  -> score=$score for $ckpt_dir"
      update_best "$ckpt_dir" "$score"
    else
      log "  -> eval succeeded but no total_score found in $results_json"
    fi
  else
    log "  -> eval FAILED (exit=$rc) for $ckpt_dir, see $eval_log"
  fi
}

log "Auto-eval-gating watcher started. Watching $CKPT_DIR and $FINAL_DIR ..."
log "Eval knobs: workers/gpu=$WORKERS_PER_GPU max_batch=$MAX_BATCH torch_compile=$TORCH_COMPILE"
log "NOTE: this machine has a single GPU, so ALL evals (intermediate + final) are"
log "gated behind the trainer process having exited — running an eval server"
log "alongside an active training step will OOM both (verified the hard way)."

while true; do
  if pgrep -f 'fine_tune_real_v1.py' >/dev/null 2>&1; then
    training_running=1
  else
    training_running=0
  fi

  if [ "$training_running" -eq 1 ]; then
    sleep 60
    continue
  fi

  # Training is not running: safe to eval any not-yet-evaluated checkpoints.
  if [ -d "$CKPT_DIR" ]; then
    for d in "$CKPT_DIR"/step_*; do
      [ -d "$d" ] || continue
      already_evaluated "$d" || eval_one "$d"
    done
  fi

  if [ -d "$FINAL_DIR" ] && [ -f "$FINAL_DIR/model.safetensors" ]; then
    already_evaluated "$FINAL_DIR" || eval_one "$FINAL_DIR"
  fi

  # Re-check: training may have been relaunched while we were evaluating.
  if pgrep -f 'fine_tune_real_v1.py' >/dev/null 2>&1; then
    sleep 60
    continue
  fi

  if already_evaluated "$FINAL_DIR" || [ ! -d "$FINAL_DIR" ]; then
    log "Training process finished and final checkpoint evaluated (or absent). Watcher exiting."
    break
  fi

  sleep 60
done

log "=== Auto-eval-gating summary ==="
if [ -f "$BEST_FILE" ]; then
  cat "$BEST_FILE"
else
  log "No checkpoint produced a parsable score."
fi
