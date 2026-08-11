#!/usr/bin/env bash
# run_king_strategy_v2.sh — Light LoRA from king → selective soup with king → local eval SOUP
#
# Defaults: EXTRA_WEIGHT=0.4 (~29% swap), STEPS=500, lr=1e-4, MERGE_ALPHA=0.35
set -euo pipefail
ROOT="/root/OpenRobot"
LOG="$ROOT/logs/king_strategy_v2.log"
KING_PT="$ROOT/tmp/kyleab-scmGbsBoEmiQ-pytorch"
REPO_ID="local/libero_pro_swap_success"
SAVE="$ROOT/tmp/pi05-challenger-king-strategy-v2"
SOUP="$ROOT/tmp/pi05-challenger-king-strategy-v2-soup"
CKPT="$ROOT/tmp/robot_train_king_strategy_v2"
OPENPI_PY="$ROOT/openroboto-evaluation/third_party/openpi/.venv/bin/python"
LOCAL_PY="$ROOT/local-venv/bin/python3"
MERGE_PY="$ROOT/merge_checkpoints_selective.py"
RUNNER="$ROOT/openrobot-local-tester/real_eval_runner.py"

STEPS="${STEPS:-500}"
EXTRA_WEIGHT="${EXTRA_WEIGHT:-0.4}"
LR="${LR:-1e-4}"
LORA_R="${LORA_R:-8}"
LORA_ALPHA="${LORA_ALPHA:-16}"
CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-250}"
MERGE_ALPHA="${MERGE_ALPHA:-0.35}"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }

mkdir -p "$(dirname "$LOG")" "$SAVE" "$CKPT"
# append mode if re-entered; don't wipe if soup-eval watcher is also writing
touch "$LOG"
log "=== KING STRATEGY v2 START (light LoRA → soup×king → eval) ==="
log "king=$KING_PT steps=$STEPS extra_weight=$EXTRA_WEIGHT lr=$LR r=$LORA_R merge_alpha=$MERGE_ALPHA"
log "lora_out=$SAVE  soup_out=$SOUP"

if [[ ! -f "$KING_PT/model.safetensors" ]]; then
  log "ERROR: missing king pytorch at $KING_PT"
  exit 1
fi
if [[ ! -d "$HOME/.cache/huggingface/lerobot/$REPO_ID" && ! -d "$HOME/.cache/huggingface/lerobot/local/libero_pro_swap_success" ]]; then
  log "ERROR: missing LeRobot swap dataset $REPO_ID"
  exit 1
fi

pkill -9 -f 'serve_policy_batched.py --port 9000' 2>/dev/null || true
pkill -9 -f 'libero_eval/eval_task.py' 2>/dev/null || true
pkill -9 -f 'real_eval_runner.py' 2>/dev/null || true
sleep 2

############################################
# 1) LoRA train
############################################
log "[1/3] LoRA train from king (light mix)"
"$OPENPI_PY" -u "$ROOT/fine_tune_lora_v1.py" \
  --base-dir "$KING_PT" \
  --save-dir "$SAVE" \
  --checkpoint-dir "$CKPT" \
  --adapter-dir "$CKPT/final_adapters" \
  --steps "$STEPS" \
  --warmup-steps 50 \
  --lr "$LR" \
  --batch-size 16 \
  --checkpoint-steps "$CHECKPOINT_STEPS" \
  --lora-r "$LORA_R" --lora-alpha "$LORA_ALPHA" --lora-dropout 0.05 \
  --suite-weights "libero_10=3.0,libero_goal=2.0,libero_spatial=1.5,libero_object=0.8" \
  --repo-id physical-intelligence/libero \
  --extra-repo-id "$REPO_ID" \
  --extra-weight "$EXTRA_WEIGHT" \
  2>&1 | tee -a "$LOG"

############################################
# 2) Selective soup: LoRA-trained × current king
############################################
log "[2/3] Selective soup α=$MERGE_ALPHA  (challenger=LoRA-out, base=king)"
rm -rf "$SOUP"
"$OPENPI_PY" -u "$MERGE_PY" \
  --king "$KING_PT" \
  --challenger "$SAVE" \
  --output "$SOUP" \
  --alpha "$MERGE_ALPHA" \
  2>&1 | tee -a "$LOG"

"$LOCAL_PY" - <<PY
import json
from datetime import datetime, timezone
from pathlib import Path
out = Path("$SOUP")
(out / "round_info.json").write_text(json.dumps({
    "model": "pi05",
    "config": "pi05_libero",
    "round_num": 1,
    "created_at": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
print("round_info cleaned for soup")
PY

if [[ ! -f "$SOUP/assets/physical-intelligence/libero/norm_stats.json" ]]; then
  mkdir -p "$SOUP/assets/physical-intelligence/libero"
  cp -a "$KING_PT/assets/physical-intelligence/libero/." "$SOUP/assets/physical-intelligence/libero/"
fi
if [[ ! -f "$SOUP/model.safetensors" ]]; then
  log "ERROR: soup missing model.safetensors"
  exit 1
fi

############################################
# 3) Local eval the SOUP (not LoRA-only)
############################################
log "[3/3] Local eval SOUP → $SOUP"
pkill -9 -f 'serve_policy_batched.py --port 9000' 2>/dev/null || true
sleep 2
cd "$ROOT/openrobot-local-tester"
"$LOCAL_PY" "$RUNNER" \
  --model "$SOUP" \
  --benchmark libero_pro_custom_1 \
  --num-trials 10 \
  --gpus 0 \
  --workers-per-gpu 10 \
  --server-impl batched \
  --max-batch 1 \
  --save-videos 0 \
  --results-json "$SOUP/real_eval_results.json" \
  2>&1 | tee -a "$LOG"

log "=== KING STRATEGY v2 DONE (evaluated SOUP) ==="
if [[ -f "$SOUP/real_eval_results.json" ]]; then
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
