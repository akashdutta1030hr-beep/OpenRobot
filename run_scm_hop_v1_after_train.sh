#!/usr/bin/env bash
# After scm-hop-v1 training finishes, kick local MuJoCo eval on the final save dir.
set -euo pipefail
ROOT="/root/OpenRobot"
TRAIN_LOG="$ROOT/logs/scm_hop_v1_train.log"
WATCH_LOG="$ROOT/logs/scm_hop_v1_watch.log"
SAVE="$ROOT/tmp/pi05-challenger-scm-hop-v1"
RESULT="$ROOT/tmp/fine_tune_pipeline_result.json"
PY="$ROOT/local-venv/bin/python3"
RUNNER="$ROOT/openrobot-local-tester/real_eval_runner.py"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$WATCH_LOG"; }

log "Watcher started — waiting for scm-hop-v1 train to finish"
while pgrep -af 'fine_tune_real_v1.py.*scm-hop-v1|fine_tune_pipeline.py.*scm-hop-v1' >/dev/null 2>&1; do
  if [[ -f "$TRAIN_LOG" ]]; then
    last=$(tail -n 1 "$TRAIN_LOG" | tr -d '\r' | cut -c1-160)
    log "waiting… $last"
  else
    log "waiting… (no train log yet)"
  fi
  sleep 60
done

log "Train process gone. Checking artifacts…"
if [[ ! -f "$SAVE/model.safetensors" ]]; then
  log "ERROR: missing $SAVE/model.safetensors — train likely failed"
  tail -n 80 "$TRAIN_LOG" | tee -a "$WATCH_LOG" || true
  exit 1
fi

# Free any stray GPU holders
pkill -9 -f 'serve_policy_batched.py --port 9000' 2>/dev/null || true
pkill -9 -f 'libero_eval/eval_task.py --host localhost --port 9000' 2>/dev/null || true
sleep 2

log "Starting local eval: $SAVE"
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
  2>&1 | tee -a "$WATCH_LOG"

log "Eval finished. Summary:"
if [[ -f "$SAVE/real_eval_results.json" ]]; then
  "$PY" - <<'PY' | tee -a "$WATCH_LOG"
import json
from pathlib import Path
p=Path("/root/OpenRobot/tmp/pi05-challenger-scm-hop-v1/real_eval_results.json")
d=json.loads(p.read_text())
score=d.get("total_score") or d.get("score") or d.get("official_score")
print("total_score:", score)
print("keys:", sorted(d.keys())[:30])
king=0.7941
bar=king+0.02
print(f"vs king {king}: {None if score is None else round(score-king,4)}")
print(f"vs bar  {bar}: {None if score is None else round(score-bar,4)}")
print("ABOVE_BAR" if score is not None and score>=bar else "BELOW_BAR_OR_UNKNOWN")
PY
fi
log "DONE — decide upload/submit from local score"
