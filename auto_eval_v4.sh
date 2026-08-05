#!/usr/bin/env bash
# auto_eval_v4.sh — checkpoint-gating watcher for the v4 old-method continuation
# run (wait_and_start_v4.sh -> fine_tune_and_push.py).
#
# By construction, v4 training only ever starts once fine_tune_real_v1.py and
# any eval server have fully exited (see wait_and_start_v4.sh), so by the time
# v4 has checkpoints to evaluate, the GPU is already fully free -> no low-mem
# mode needed here, evals run at full speed.
#
# State:
#   /root/OpenRobot/tmp/auto_eval_v4_evaluated.txt   (one evaluated dir per line)
#   /root/OpenRobot/tmp/best_checkpoint_v4.json       (best {checkpoint, score} so far)
#   /root/OpenRobot/logs/auto_eval_v4_<name>.log      (per-checkpoint eval log)

set -u

CKPT_DIR="/root/OpenRobot/tmp/robot_train_vla_miner_v4"
FINAL_DIR="/root/OpenRobot/tmp/pi05-challenger-v4"
EVALUATED_FILE="/root/OpenRobot/tmp/auto_eval_v4_evaluated.txt"
BEST_FILE="/root/OpenRobot/tmp/best_checkpoint_v4.json"
LOG_DIR="/root/OpenRobot/logs"
PY="/root/OpenRobot/local-venv/bin/python3"

mkdir -p "$LOG_DIR"
touch "$EVALUATED_FILE"

log() {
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

training_running() {
  pgrep -f 'wait_and_start_v4.sh' >/dev/null 2>&1 || pgrep -f 'fine_tune_and_push.py' >/dev/null 2>&1
}

eval_one() {
  local ckpt_dir="$1"
  local name
  name=$(basename "$ckpt_dir" | tr '/' '_')
  local eval_log="$LOG_DIR/auto_eval_v4_${name}.log"
  local results_json="$ckpt_dir/real_eval_results.json"

  log "Evaluating checkpoint: $ckpt_dir (log: $eval_log)"
  if [ ! -f "$ckpt_dir/model.safetensors" ]; then
    log "  -> model.safetensors not found yet, skipping for now (will retry next poll)"
    return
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
      log "  -> score=$score for $ckpt_dir"
      update_best "$ckpt_dir" "$score"
    else
      log "  -> eval succeeded but no total_score found in $results_json"
    fi
  else
    log "  -> eval FAILED (exit=$rc) for $ckpt_dir, see $eval_log"
  fi
}

log "Auto-eval-gating watcher started for v4 (old-method continuation). Watching $CKPT_DIR and $FINAL_DIR ..."
log "Gated on wait_and_start_v4.sh/fine_tune_and_push.py NOT running (single-GPU box)."

while true; do
  if training_running; then
    sleep 30
    continue
  fi

  if [ -d "$CKPT_DIR" ]; then
    for d in "$CKPT_DIR"/epoch_*; do
      [ -d "$d" ] || continue
      already_evaluated "$d" || eval_one "$d"
    done
  fi

  if [ -d "$FINAL_DIR" ] && [ -f "$FINAL_DIR/model.safetensors" ]; then
    already_evaluated "$FINAL_DIR" || eval_one "$FINAL_DIR"
  fi

  if training_running; then
    sleep 30
    continue
  fi

  if already_evaluated "$FINAL_DIR" || [ ! -d "$FINAL_DIR" ]; then
    log "v4 training finished and final checkpoint evaluated (or absent). Watcher exiting."
    break
  fi

  sleep 30
done

log "=== Auto-eval-gating summary (v4) ==="
if [ -f "$BEST_FILE" ]; then
  cat "$BEST_FILE"
else
  log "No checkpoint produced a parsable score."
fi
