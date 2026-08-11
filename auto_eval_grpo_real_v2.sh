#!/usr/bin/env bash
# auto_eval_grpo_real_v2.sh — Wait for REAL GRPO v2 pipeline to finish, then
# real-eval the final merged checkpoint. Does NOT touch the training process.
#
# Final artifact: tmp/pi05-challenger-grpo-real-v2/phase_b
#                 (also linked as .../final and written to latest_policy.txt)

set -u

ROOT="/root/OpenRobot"
SAVE_ROOT="${SAVE_ROOT:-$ROOT/tmp/pi05-challenger-grpo-real-v2}"
FINAL_DIR="${FINAL_DIR:-$SAVE_ROOT/phase_b}"
EVALUATED_FILE="$ROOT/tmp/auto_eval_grpo_real_v2_evaluated.txt"
BEST_FILE="$ROOT/tmp/best_checkpoint_grpo_real_v2.json"
LOG_DIR="$ROOT/logs"
WATCH_LOG="$LOG_DIR/auto_eval_grpo_real_v2.log"
PY="$ROOT/local-venv/bin/python3"
NUM_TRIALS="${REAL_EVAL_TRIALS:-10}"
WORKERS_PER_GPU="${REAL_EVAL_WORKERS_PER_GPU:-10}"
MAX_BATCH="${REAL_EVAL_MAX_BATCH:-1}"

mkdir -p "$LOG_DIR"
touch "$EVALUATED_FILE"

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$WATCH_LOG"; }

already_evaluated() { grep -qxF "$1" "$EVALUATED_FILE" 2>/dev/null; }
mark_evaluated() { echo "$1" >> "$EVALUATED_FILE"; }

training_running() {
  # Parent pipeline OR active Phase C LoRA / dataset build — never kill these.
  pgrep -f '/run_grpo_real_v2\.sh' >/dev/null 2>&1 \
    || pgrep -f '/fine_tune_lora_v1\.py .*grpo.real.v2' >/dev/null 2>&1 \
    || pgrep -f '/fine_tune_lora_v1\.py .*pi05-challenger-grpo-real-v2' >/dev/null 2>&1 \
    || pgrep -f '/grpo_build_dataset\.py .*libero_pro_grpo_real_v2' >/dev/null 2>&1 \
    || pgrep -f '/grpo_collect_groups\.py .*grpo_rollouts_real_v2' >/dev/null 2>&1
}

pick_free_gpu() {
  # Prefer least-used GPU by memory; fall back to 0.
  "$PY" - <<'PY'
import subprocess
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
except Exception:
    print("0")
    raise SystemExit(0)
rows = []
for line in out.strip().splitlines():
    parts = [p.strip() for p in line.split(",")]
    if len(parts) >= 2:
        rows.append((int(parts[0]), float(parts[1])))
if not rows:
    print("0")
else:
    rows.sort(key=lambda x: x[1])
    print(rows[0][0])
PY
}

resolve_final_dir() {
  local latest=""
  if [ -f "$SAVE_ROOT/latest_policy.txt" ]; then
    latest=$(tr -d '[:space:]' < "$SAVE_ROOT/latest_policy.txt" || true)
  fi
  if [ -n "$latest" ] && [ -f "$latest/model.safetensors" ]; then
    # Prefer phase_b / final over phase_a once Phase C has written latest_policy.
    case "$latest" in
      *phase_a*)
        if [ -f "$FINAL_DIR/model.safetensors" ]; then
          echo "$FINAL_DIR"
          return
        fi
        if [ -f "$SAVE_ROOT/final/model.safetensors" ]; then
          echo "$SAVE_ROOT/final"
          return
        fi
        ;;
    esac
    echo "$latest"
    return
  fi
  if [ -f "$FINAL_DIR/model.safetensors" ]; then
    echo "$FINAL_DIR"
    return
  fi
  if [ -f "$SAVE_ROOT/final/model.safetensors" ]; then
    echo "$SAVE_ROOT/final"
    return
  fi
  echo ""
}

eval_final() {
  local ckpt_dir="$1"
  local gpu="$2"
  local eval_log="$LOG_DIR/auto_eval_grpo_real_v2_final.log"
  local results_json="$ckpt_dir/real_eval_results.json"

  log "Evaluating GRPO final: $ckpt_dir (gpu=$gpu, trials=$NUM_TRIALS)"
  log "  eval log: $eval_log"

  (
    cd "$ROOT/openrobot-local-tester"
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
    export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
    export PATH="${HOME}/.local/bin:${PATH}"
    "$PY" real_eval_runner.py \
      --model "$ckpt_dir" \
      --benchmark libero_pro_custom_1 \
      --num-trials "$NUM_TRIALS" \
      --gpus "$gpu" \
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
      "$PY" - "$ckpt_dir" "$score" "$BEST_FILE" <<'PY'
import json, sys
from datetime import datetime, timezone
ckpt, score, path = sys.argv[1], float(sys.argv[2]), sys.argv[3]
rec = {
    "checkpoint": ckpt,
    "score": score,
    "scored_at": datetime.now(timezone.utc).isoformat(),
    "pipeline": "grpo_real_v2",
}
json.dump(rec, open(path, "w"), indent=2)
print(json.dumps(rec, indent=2))
PY
    else
      log "  -> eval ok but no total_score in $results_json"
    fi
  else
    log "  -> FINAL eval FAILED (exit=$rc), see $eval_log"
  fi
  return $rc
}

log "Auto-eval watcher started for GRPO real v2"
log "Will wait for run_grpo_real_v2.sh to exit, then eval: $FINAL_DIR"
log "(watcher does not stop or modify training)"

while training_running; do
  log "training still running — sleep 60s"
  sleep 60
done

log "Training pipeline exited. Settling 20s for GPU / final merge..."
sleep 20

ckpt=""
for i in $(seq 1 45); do
  ckpt=$(resolve_final_dir)
  if [ -n "$ckpt" ] && [ -f "$ckpt/model.safetensors" ]; then
    if [[ "$ckpt" == *phase_b* ]] || [[ "$ckpt" == */final ]]; then
      break
    fi
    # Prefer waiting for Phase C (phase_b) while pipeline may still be finishing merge.
    if training_running || [ ! -f "$FINAL_DIR/model.safetensors" ]; then
      log "waiting for phase_b merge (attempt $i/45); current candidate=$ckpt"
      sleep 20
      continue
    fi
    log "WARNING: using $ckpt (phase_b missing after training exit)"
    break
  fi
  log "final model not ready yet (attempt $i/45), waiting 20s..."
  sleep 20
  ckpt=""
done

if [ -z "$ckpt" ] || [ ! -f "$ckpt/model.safetensors" ]; then
  log "ERROR: no GRPO final checkpoint found under $SAVE_ROOT"
  exit 1
fi

if already_evaluated "$ckpt"; then
  log "Already evaluated $ckpt — exiting"
  exit 0
fi

# Avoid colliding with another real eval
for i in $(seq 1 60); do
  if pgrep -f 'real_eval_runner\.py|libero_eval/run_eval\.py' >/dev/null 2>&1; then
    log "another real eval running — wait 60s ($i/60)"
    sleep 60
  else
    break
  fi
done

gpu=$(pick_free_gpu)
log "Selected GPU $gpu for eval"
eval_final "$ckpt" "$gpu"

log "=== Auto-eval GRPO real v2 summary ==="
if [ -f "$BEST_FILE" ]; then cat "$BEST_FILE" | tee -a "$WATCH_LOG"; else log "No final score recorded."; fi
