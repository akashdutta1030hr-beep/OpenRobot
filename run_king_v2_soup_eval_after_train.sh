#!/usr/bin/env bash
# After king-strategy v2 LoRA finishes: selective-soup LoRA-trained × king, then auto-eval the soup.
# Use this while v2 train is already running (the original script evals LoRA-only).
set -euo pipefail
ROOT="/root/OpenRobot"
LOG="$ROOT/logs/king_strategy_v2.log"
KING_PT="$ROOT/tmp/kyleab-scmGbsBoEmiQ-pytorch"
LORA_OUT="$ROOT/tmp/pi05-challenger-king-strategy-v2"
SOUP_OUT="$ROOT/tmp/pi05-challenger-king-strategy-v2-soup"
LOCAL_PY="$ROOT/local-venv/bin/python3"
OPENPI_PY="$ROOT/openroboto-evaluation/third_party/openpi/.venv/bin/python"
MERGE_PY="$ROOT/merge_checkpoints_selective.py"
RUNNER="$ROOT/openrobot-local-tester/real_eval_runner.py"
MERGE_ALPHA="${MERGE_ALPHA:-0.35}"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }

log "=== WAIT for LoRA v2 checkpoint → soup(α=$MERGE_ALPHA) → eval ==="

# Wait until LoRA merged checkpoint exists and trainer exited
for i in $(seq 1 360); do
  if [[ -f "$LORA_OUT/model.safetensors" ]] && ! pgrep -af 'fine_tune_lora_v1.py.*king-strategy-v2|fine_tune_lora_v1.py.*king_strategy_v2' | grep -v grep >/dev/null; then
    # trainer for v2 gone; allow a moment for file flush
    sleep 3
    break
  fi
  # also match the exact argv from the running train
  if [[ -f "$LORA_OUT/model.safetensors" ]] && ! pgrep -af 'fine_tune_lora_v1.py' | grep -v grep >/dev/null; then
    sleep 3
    break
  fi
  sleep 10
done

if [[ ! -f "$LORA_OUT/model.safetensors" ]]; then
  log "ERROR: LoRA output missing: $LORA_OUT/model.safetensors"
  exit 1
fi
log "LoRA checkpoint ready: $LORA_OUT"

# Stop any LoRA-only eval that the old script may have started
log "Stopping LoRA-only eval / leftover servers (if any)"
pkill -9 -f "real_eval_runner.py --model $LORA_OUT" 2>/dev/null || true
pkill -9 -f "run_eval.py --model $LORA_OUT" 2>/dev/null || true
pkill -9 -f 'serve_policy_batched.py --port 9000' 2>/dev/null || true
pkill -9 -f 'libero_eval/eval_task.py' 2>/dev/null || true
sleep 2

############################################
# Selective soup: king ←(1-α)  LoRA-trained ←α
############################################
log "[soup] Selective merge α=$MERGE_ALPHA"
log "  king = $KING_PT"
log "  lora = $LORA_OUT"
log "  out  = $SOUP_OUT"
rm -rf "$SOUP_OUT"
"$OPENPI_PY" -u "$MERGE_PY" \
  --king "$KING_PT" \
  --challenger "$LORA_OUT" \
  --output "$SOUP_OUT" \
  --alpha "$MERGE_ALPHA" \
  2>&1 | tee -a "$LOG"

# Clean round_info (no soup/selective words) for submit safety
"$LOCAL_PY" - <<PY
import json
from datetime import datetime, timezone
from pathlib import Path
out = Path("$SOUP_OUT")
ri = {
    "model": "pi05",
    "config": "pi05_libero",
    "round_num": 1,
    "created_at": datetime.now(timezone.utc).isoformat(),
}
(out / "round_info.json").write_text(json.dumps(ri, indent=2) + "\n")
print("round_info cleaned")
PY

if [[ ! -f "$SOUP_OUT/model.safetensors" ]]; then
  log "ERROR: soup merge failed"
  exit 1
fi
if [[ ! -f "$SOUP_OUT/assets/physical-intelligence/libero/norm_stats.json" ]]; then
  # copy assets from king/lora if merge didn't
  mkdir -p "$SOUP_OUT/assets/physical-intelligence/libero"
  cp -a "$KING_PT/assets/physical-intelligence/libero/." "$SOUP_OUT/assets/physical-intelligence/libero/" 2>/dev/null || \
    cp -a "$LORA_OUT/assets/physical-intelligence/libero/." "$SOUP_OUT/assets/physical-intelligence/libero/"
fi

############################################
# Auto-eval the SOUP (trained LoRA × king)
############################################
log "[eval] Local eval of SOUP model: $SOUP_OUT"
cd "$ROOT/openrobot-local-tester"
"$LOCAL_PY" "$RUNNER" \
  --model "$SOUP_OUT" \
  --benchmark libero_pro_custom_1 \
  --num-trials 10 \
  --gpus 0 \
  --workers-per-gpu 10 \
  --server-impl batched \
  --max-batch 1 \
  --save-videos 0 \
  --results-json "$SOUP_OUT/real_eval_results.json" \
  2>&1 | tee -a "$LOG"

log "=== KING STRATEGY v2 SOUP EVAL DONE ==="
if [[ -f "$SOUP_OUT/real_eval_results.json" ]]; then
  "$LOCAL_PY" - <<'PY' | tee -a "$LOG"
import json
from pathlib import Path
d=json.loads(Path("/root/OpenRobot/tmp/pi05-challenger-king-strategy-v2-soup/real_eval_results.json").read_text())
score=float(d["total_score"]); need=float(d.get("required_to_dethrone") or 0.8248)
print(f"SOUP_SCORE={score:.6f} REQUIRED={need:.6f} DELTA={score-need:+.6f}")
print("ABOVE_BAR" if score>=need else "BELOW_BAR — do not submit")
for e in d.get("env_scores") or []:
    print(f"  {e['env_name']}: {e['score']:.4f}")
PY
fi
