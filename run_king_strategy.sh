#!/usr/bin/env bash
# run_king_strategy.sh — King strategy: farm swap successes → LoRA mix train → local eval
set -euo pipefail
ROOT="/root/OpenRobot"
LOG="$ROOT/logs/king_strategy.log"
KING_PT="$ROOT/tmp/kyleab-scmGbsBoEmiQ-pytorch"
RAW_DIR="$ROOT/tmp/swap_demos_raw"
REPO_ID="local/libero_pro_swap_success"
SAVE="$ROOT/tmp/pi05-challenger-king-strategy-v1"
CKPT="$ROOT/tmp/robot_train_king_strategy_v1"
OPENPI_PY="$ROOT/openroboto-evaluation/third_party/openpi/.venv/bin/python"
LIBERO_PY="$ROOT/openroboto-evaluation/third_party/openpi/examples/libero/.venv/bin/python"
SERVE="$ROOT/openroboto-evaluation/libero_eval/serve_policy_batched.py"
COLLECT="$ROOT/collect_king_swap_demos.py"
CONVERT="$ROOT/convert_swap_demos_to_lerobot.py"
LOCAL_PY="$ROOT/local-venv/bin/python3"
RUNNER="$ROOT/openrobot-local-tester/real_eval_runner.py"

TRIALS="${TRIALS:-15}"
TARGET_SUCCESSES="${TARGET_SUCCESSES:-60}"
SUITES="${SUITES:-libero_10_swap,libero_goal_swap,libero_spatial_swap}"
STEPS="${STEPS:-1500}"
EXTRA_WEIGHT="${EXTRA_WEIGHT:-3.0}"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }

mkdir -p "$(dirname "$LOG")" "$RAW_DIR" "$SAVE" "$CKPT"
log "=== KING STRATEGY START ==="
log "king=$KING_PT trials=$TRIALS target_successes=$TARGET_SUCCESSES"

if [[ ! -f "$KING_PT/model.safetensors" ]]; then
  log "ERROR: missing king pytorch at $KING_PT"
  exit 1
fi

# Free GPU leftovers
pkill -9 -f 'serve_policy_batched.py --port 9000' 2>/dev/null || true
pkill -9 -f 'libero_eval/eval_task.py' 2>/dev/null || true
pkill -9 -f 'real_eval_runner.py' 2>/dev/null || true
sleep 2

############################################
# 1) Serve king + collect swap successes
############################################
log "[1/4] Starting king policy server on :9000"
cd "$ROOT/openroboto-evaluation"
SERVER_LOG="$ROOT/logs/king_strategy_server.log"
MUJOCO_GL=egl "$OPENPI_PY" "$SERVE" \
  --port 9000 --config pi05_libero --dir "$KING_PT" --max-batch 1 \
  > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
log "server_pid=$SERVER_PID log=$SERVER_LOG"

# Wait for server ready
for i in $(seq 1 90); do
  if grep -q "Serving on" "$SERVER_LOG" 2>/dev/null || grep -q "server listening" "$SERVER_LOG" 2>/dev/null; then
    log "policy server ready"
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    log "ERROR: policy server died"
    tail -n 40 "$SERVER_LOG" | tee -a "$LOG"
    exit 1
  fi
  sleep 2
done

log "[1/4] Collecting successful swap demos → $RAW_DIR"
cd "$ROOT"
export PYTHONPATH="$ROOT/openroboto-evaluation/third_party/LIBERO-PRO${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$HOME/.cache/libero_pro/config}"
export MUJOCO_GL=egl
"$LIBERO_PY" -u "$COLLECT" \
  --host localhost --port 9000 \
  --suites "$SUITES" \
  --trials "$TRIALS" \
  --target-successes "$TARGET_SUCCESSES" \
  --out-dir "$RAW_DIR" \
  2>&1 | tee -a "$LOG"

log "Stopping policy server"
kill "$SERVER_PID" 2>/dev/null || true
pkill -9 -f 'serve_policy_batched.py --port 9000' 2>/dev/null || true
sleep 2

N_EP=$(ls -1 "$RAW_DIR"/ep_*.npz 2>/dev/null | wc -l | tr -d ' ')
log "Collected $N_EP successful episodes"
if [[ "$N_EP" -lt 10 ]]; then
  log "ERROR: too few successes ($N_EP) — aborting train"
  exit 1
fi

############################################
# 2) Convert to LeRobot
############################################
log "[2/4] Converting demos → LeRobot $REPO_ID"
"$OPENPI_PY" -u "$CONVERT" --raw-dir "$RAW_DIR" --repo-id "$REPO_ID" 2>&1 | tee -a "$LOG"

############################################
# 3) LoRA from king with official + swap mix
############################################
log "[3/4] LoRA train from king (mix official + swap demos)"
"$OPENPI_PY" -u "$ROOT/fine_tune_lora_v1.py" \
  --base-dir "$KING_PT" \
  --save-dir "$SAVE" \
  --checkpoint-dir "$CKPT" \
  --adapter-dir "$CKPT/final_adapters" \
  --steps "$STEPS" \
  --warmup-steps 100 \
  --lr 2e-4 \
  --batch-size 16 \
  --checkpoint-steps 500 \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --suite-weights "libero_10=3.0,libero_goal=2.0,libero_spatial=1.5,libero_object=0.8" \
  --repo-id physical-intelligence/libero \
  --extra-repo-id "$REPO_ID" \
  --extra-weight "$EXTRA_WEIGHT" \
  2>&1 | tee -a "$LOG"

############################################
# 4) Local eval gate
############################################
log "[4/4] Local eval libero_pro_custom_1"
pkill -9 -f 'serve_policy_batched.py --port 9000' 2>/dev/null || true
sleep 2
cd "$ROOT/openrobot-local-tester"
"$LOCAL_PY" "$RUNNER" \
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

log "=== KING STRATEGY DONE ==="
if [[ -f "$SAVE/real_eval_results.json" ]]; then
  "$LOCAL_PY" - <<'PY' | tee -a "$LOG"
import json
from pathlib import Path
d=json.loads(Path("/root/OpenRobot/tmp/pi05-challenger-king-strategy-v1/real_eval_results.json").read_text())
score=float(d["total_score"]); need=float(d.get("required_to_dethrone") or 0.8248)
print(f"SCORE={score:.6f} REQUIRED={need:.6f} DELTA={score-need:+.6f}")
print("ABOVE_BAR" if score>=need else "BELOW_BAR — do not submit")
for e in d.get("env_scores") or []:
    print(f"  {e['env_name']}: {e['score']:.4f}")
PY
fi
