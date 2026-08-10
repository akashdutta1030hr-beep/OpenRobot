#!/usr/bin/env bash
# After selective-soup eval finishes:
#   - if score >= required bar → stop (ready to upload/submit)
#   - else train scm-hop-v2 from scm-hop-v1 with swap-friendly suite weights, then auto-eval
set -euo pipefail
ROOT="/root/OpenRobot"
LOG="$ROOT/logs/continue_after_soup.log"
SOUP="$ROOT/tmp/pi05-merged-selective-hop-v1"
SOUP_RESULT="$SOUP/real_eval_results.json"
SOUP_EVAL_LOG="$ROOT/logs/eval_selective_hop_v1.log"
BASE="$ROOT/tmp/pi05-challenger-scm-hop-v1"
SAVE="$ROOT/tmp/pi05-challenger-scm-hop-v2"
CKPT="$ROOT/tmp/robot_train_scm-hop-v2"
PY="$ROOT/local-venv/bin/python3"
OPENPI_PY="$ROOT/openroboto-evaluation/third_party/openpi/.venv/bin/python"
PIPELINE="$ROOT/fine_tune_pipeline.py"
RUNNER="$ROOT/openrobot-local-tester/real_eval_runner.py"
TRAIN_LOG="$ROOT/logs/scm_hop_v2_train.log"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }

log "Watcher started — waiting for selective-soup eval to finish"
while pgrep -af 'real_eval_runner.py.*pi05-merged-selective-hop-v1|run_eval.py.*pi05-merged-selective-hop-v1' >/dev/null 2>&1; do
  if [[ -f "$SOUP_EVAL_LOG" ]]; then
    last=$(tail -n 1 "$SOUP_EVAL_LOG" | tr -d '\r' | cut -c1-180)
    log "soup eval… $last"
  else
    log "soup eval… (no log yet)"
  fi
  # live estimate if available
  curl -s --max-time 5 http://127.0.0.1:5678/api/live-score 2>/dev/null | "$PY" -c "
import sys,json
try:
  d=json.load(sys.stdin)
  if 'selective-hop' in (d.get('run_name') or ''):
    print(f\"  live est={d.get('estimate_score')} prog={d.get('progress_pct')}% finished={d.get('finished_tasks')}/160\")
except Exception:
  pass
" 2>/dev/null | tee -a "$LOG" || true
  sleep 90
done

log "Soup eval process gone."
if [[ ! -f "$SOUP_RESULT" ]]; then
  log "ERROR: missing $SOUP_RESULT"
  tail -n 40 "$SOUP_EVAL_LOG" | tee -a "$LOG" || true
  exit 1
fi

"$PY" - <<'PY' | tee -a "$LOG"
import json
from pathlib import Path
d=json.loads(Path("/root/OpenRobot/tmp/pi05-merged-selective-hop-v1/real_eval_results.json").read_text())
score=float(d["total_score"])
need=float(d.get("required_to_dethrone") or 0.8248)
print(f"SOUP total_score={score:.6f} required={need:.6f} delta={score-need:+.6f}")
for e in d.get("env_scores") or []:
    print(f"  {e['env_name']}: {e['score']:.4f}")
Path("/tmp/soup_above_bar").write_text("1" if score >= need else "0")
PY

if [[ "$(cat /tmp/soup_above_bar)" == "1" ]]; then
  log "SOUP ABOVE BAR — do NOT train more. Upload/submit this model:"
  log "  model=$SOUP"
  log "  bash upload_pipeline.sh --model $SOUP --hf-user <user> --hotkey-ss58 <ss58> --write-submit --hotkey-name xyz"
  exit 0
fi

log "Soup below bar. Starting scm-hop-v2 from scm-hop-v1 (spatial/object swap lift)…"
pkill -9 -f 'serve_policy_batched.py --port 9000' 2>/dev/null || true
pkill -9 -f 'libero_eval/eval_task.py --host localhost --port 9000' 2>/dev/null || true
sleep 2

# Spatial/object heavy — swap suites are double-weighted in custom_1 scoring.
# Keep mild 10/goal so we don't forget long-horizon tasks.
{
  echo "Starting scm-hop-v2 at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "base=$BASE"
  cd "$ROOT"
  "$OPENPI_PY" -u "$PIPELINE" \
    --king "$BASE" \
    --preset spatial \
    --run-name scm-hop-v2 \
    --steps 2000 \
    --warmup-steps 150 \
    --lr 2.0e-6 \
    --batch-size 16 \
    --checkpoint-steps 500 \
    --suite-weights "libero_spatial=1.8,libero_object=1.6,libero_10=1.5,libero_goal=1.3" \
    --save-dir "$SAVE" \
    --checkpoint-dir "$CKPT" \
    --force
} > "$TRAIN_LOG" 2>&1

log "scm-hop-v2 train finished. Starting local eval…"
pkill -9 -f 'serve_policy_batched.py --port 9000' 2>/dev/null || true
pkill -9 -f 'libero_eval/eval_task.py --host localhost --port 9000' 2>/dev/null || true
sleep 2

cd "$ROOT/openrobot-local-tester"
"$PY" "$RUNNER" \
  --model "$SAVE" \
  --benchmark libero_pro_custom_1 \
  --num-trials 10 \
  --gpus 0 \
  --workers-per-gpu 10 \
  --server-impl batched \
  --max-batch 1 \
  --save-videos 0 \
  --results-json "$SAVE/real_eval_results.json" \
  2>&1 | tee -a "$LOG"

log "scm-hop-v2 eval finished."
if [[ -f "$SAVE/real_eval_results.json" ]]; then
  "$PY" - <<'PY' | tee -a "$LOG"
import json
from pathlib import Path
d=json.loads(Path("/root/OpenRobot/tmp/pi05-challenger-scm-hop-v2/real_eval_results.json").read_text())
score=float(d["total_score"])
need=float(d.get("required_to_dethrone") or 0.8248)
print(f"HOP_V2 total_score={score:.6f} required={need:.6f} delta={score-need:+.6f}")
print("ABOVE_BAR" if score >= need else "BELOW_BAR")
for e in d.get("env_scores") or []:
    print(f"  {e['env_name']}: {e['score']:.4f}")
PY
fi
log "DONE"
