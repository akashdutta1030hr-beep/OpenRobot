#!/usr/bin/env bash
# Wait for king-strategy eval to free GPU, then local-eval BlueShark challenger.
set -euo pipefail
ROOT="/root/OpenRobot"
LOG="$ROOT/logs/eval_blueshark_challenger.log"
DL_LOG="$ROOT/logs/download_blueshark_challenger.log"
REPO="BlueShark1214/pi05-t4R9eeCihjzW"
REV="2881f27495bff6a00eebcb27662e7837b9a130d7"
CACHE="$ROOT/cache/peer_models/BlueShark1214__pi05-t4R9eeCihjzW@2881f27495bf"
LOCAL_PY="$ROOT/local-venv/bin/python3"
RUNNER="$ROOT/openrobot-local-tester/real_eval_runner.py"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }

mkdir -p "$(dirname "$LOG")" "$CACHE"
log "=== BlueShark challenger pipeline ==="
log "repo=$REPO rev=$REV cache=$CACHE"

############################################
# 1) Download (can overlap with current eval)
############################################
if [[ -f "$CACHE/.download_complete" && -d "$CACHE/params" ]]; then
  log "[1/3] Already cached: $CACHE"
else
  log "[1/3] Downloading → $CACHE (log=$DL_LOG)"
  rm -f "$CACHE/.download_complete"
  mkdir -p "$CACHE"
  touch "$CACHE/.download_in_progress"
  "$LOCAL_PY" -u - <<PY 2>&1 | tee -a "$DL_LOG" | tee -a "$LOG"
from huggingface_hub import snapshot_download
from pathlib import Path
dest = Path("$CACHE")
snapshot_download(
    repo_id="$REPO",
    revision="$REV",
    local_dir=str(dest),
    local_dir_use_symlinks=False,
)
print("DOWNLOAD_OK", dest)
PY
  rm -f "$CACHE/.download_in_progress"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$CACHE/.download_complete"
  log "[1/3] Download complete"
fi

if [[ ! -d "$CACHE/params" && ! -f "$CACHE/model.safetensors" ]]; then
  log "ERROR: incomplete checkpoint under $CACHE"
  exit 1
fi
if [[ ! -f "$CACHE/assets/physical-intelligence/libero/norm_stats.json" && ! -f "$CACHE/norm_stats.json" ]]; then
  log "ERROR: missing norm_stats.json"
  exit 1
fi

############################################
# 2) Wait for current king-strategy eval / GPU servers
############################################
log "[2/3] Waiting for king-strategy / real_eval / serve_policy to finish..."
while true; do
  if pgrep -af 'real_eval_runner.py|libero_eval/run_eval.py|run_king_strategy.sh|serve_policy_batched.py' \
      | grep -v "eval_blueshark_after_king\|grep\|pgrep" >/dev/null; then
    # Still busy — keep waiting unless only leftover zombies
    BUSY=$(pgrep -af 'real_eval_runner.py|libero_eval/run_eval.py|serve_policy_batched.py' | grep -v grep | wc -l | tr -d ' ')
    if [[ "$BUSY" -gt 0 ]]; then
      sleep 60
      continue
    fi
  fi
  # Extra: wait until king_strategy log shows DONE or process gone
  if pgrep -af 'run_king_strategy.sh' | grep -v grep >/dev/null; then
    if grep -q 'KING STRATEGY DONE' "$ROOT/logs/king_strategy.log" 2>/dev/null; then
      sleep 5
      break
    fi
    sleep 60
    continue
  fi
  break
done

# Ensure GPU policy servers are gone before we start
pkill -9 -f 'serve_policy_batched.py --port 9000' 2>/dev/null || true
pkill -9 -f 'libero_eval/eval_task.py' 2>/dev/null || true
sleep 3
log "[2/3] GPU free — starting BlueShark eval"

############################################
# 3) Local auto-eval
############################################
log "[3/3] Local eval libero_pro_custom_1 → $CACHE"
cd "$ROOT/openrobot-local-tester"
"$LOCAL_PY" "$RUNNER" \
  --model "$CACHE" \
  --benchmark libero_pro_custom_1 \
  --num-trials 10 \
  --gpus 0 \
  --workers-per-gpu 10 \
  --server-impl batched \
  --max-batch 1 \
  --save-videos 0 \
  --results-json "$CACHE/real_eval_results.json" \
  2>&1 | tee -a "$LOG"

log "=== BlueShark eval DONE ==="
if [[ -f "$CACHE/real_eval_results.json" ]]; then
  "$LOCAL_PY" - <<'PY' | tee -a "$LOG"
import json
from pathlib import Path
d=json.loads(Path("/root/OpenRobot/cache/peer_models/BlueShark1214__pi05-t4R9eeCihjzW@2881f27495bf/real_eval_results.json").read_text())
score=float(d.get("total_score") or 0)
need=float(d.get("required_to_dethrone") or 0.8248)
print(f"SCORE={score:.6f} REQUIRED={need:.6f} DELTA={score-need:+.6f}")
print("ABOVE_BAR" if score>=need else "BELOW_BAR")
for e in d.get("env_scores") or []:
    print(f"  {e['env_name']}: {e['score']:.4f}")
PY
fi
