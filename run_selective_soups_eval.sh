#!/usr/bin/env bash
# run_selective_soups_eval.sh — Sequential evaluation of selective soups on GPU 0.

set -u
ROOT="/root/OpenRobot"
PY="${ROOT}/local-venv/bin/python3"
LOG_DIR="${ROOT}/logs"
mkdir -p "$LOG_DIR"

log() { echo "[$(date -u +%FT%TZ)] $*"; }

eval_one() {
  local ckpt_dir="$1"
  local label="$2"
  local results_json="$ckpt_dir/real_eval_results.json"
  local eval_log="$LOG_DIR/auto_eval_${label}.log"

  log "Starting evaluation of ${label} at ${ckpt_dir}..."
  log "Logging output to ${eval_log}"

  (
    cd "${ROOT}/openrobot-local-tester"
    REAL_EVAL_TORCH_COMPILE=1 \
    "$PY" real_eval_runner.py \
      --model "$ckpt_dir" \
      --benchmark libero_pro_custom_1 \
      --num-trials 10 \
      --gpus 0 \
      --workers-per-gpu 20 \
      --server-impl batched \
      --max-batch 1 \
      --save-videos 0 \
      --results-json "$results_json"
  ) > "$eval_log" 2>&1
  local rc=$?

  if [ $rc -eq 0 ] && [ -f "$results_json" ]; then
    log "  -> SUCCESS: ${label} evaluation completed successfully!"
    # Print the scores
    "$PY" - "$results_json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"     Total Score: {d.get('total_score'):.6f}")
for env in d.get("env_scores", []):
    print(f"     - {env['env_name']}: {env['score']:.4f}")
PY
  else:
    log "  -> FAILED: ${label} evaluation exited with code $rc. See ${eval_log} for details."
  fi
  return $rc
}

log "============================================================"
log "🚀 SELECTIVE SOUP EVALUATION RUNNER STARTED"
log "============================================================"

# Evaluate selective-30
eval_one "/root/OpenRobot/tmp/pi05-king-kyleab-selective-30" "king_kyleab_selective_30"

log "------------------------------------------------------------"

# Evaluate selective-40
eval_one "/root/OpenRobot/tmp/pi05-king-kyleab-selective-40" "king_kyleab_selective_40"

log "============================================================"
log "🎉 ALL SELECTIVE SOUP EVALUATIONS COMPLETE!"
log "============================================================"
