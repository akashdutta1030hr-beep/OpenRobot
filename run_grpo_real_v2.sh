#!/usr/bin/env bash
# run_grpo_real_v2.sh — Real GRPO recipe (5 then 4)
#
# Phase A (recipe 5): SUCCESS-BC + mixed-group GRPO demos from existing r0
#                     → LoRA from king (KL anchor via king init + official LIBERO)
# Phase B (recipe 4): Collect with larger groups, skip all-fail, focus solvable tasks
# Phase C: Rebuild dataset from B + train again from king
set -euo pipefail

ROOT="/root/OpenRobot"
EVAL="$ROOT/openroboto-evaluation"
OPENPI="$EVAL/third_party/openpi"
OPENPI_PY="$OPENPI/.venv/bin/python"
LIBERO_PY="$OPENPI/examples/libero/.venv/bin/python"
SERVE="$EVAL/libero_eval/serve_policy_batched.py"

KING_PT="${KING_PT:-$ROOT/tmp/kyleab-scmGbsBoEmiQ-pytorch}"
SAVE_ROOT="${SAVE_ROOT:-$ROOT/tmp/pi05-challenger-grpo-real-v2}"
LOG="$ROOT/logs/grpo_real_v2.log"
R0_DIR="${R0_DIR:-$ROOT/tmp/grpo_rollouts_r0}"
R1_DIR="${R1_DIR:-$ROOT/tmp/grpo_rollouts_real_v2}"

SUITES="${SUITES:-libero_10_swap,libero_goal_swap}"
# Focus on tasks that already produced SUCCESS in r0 (+ neighbors); empty = all
TASK_IDS="${TASK_IDS:-0,1,5,7}"
GROUP_SIZE="${GROUP_SIZE:-8}"
TRIALS_PER_TASK="${TRIALS_PER_TASK:-3}"
MAX_GROUPS="${MAX_GROUPS:-24}"
MAX_MIXED="${MAX_MIXED:-12}"
STEPS_A="${STEPS_A:-1000}"
STEPS_B="${STEPS_B:-1200}"
LR="${LR:-1.5e-4}"
EXTRA_WEIGHT="${EXTRA_WEIGHT:-5.0}"
PORT="${PORT:-9000}"
SUITE_WEIGHTS="${SUITE_WEIGHTS:-libero_10=2.5,libero_goal=2.5,libero_spatial=1.0,libero_object=1.0}"
SKIP_PHASE_A="${SKIP_PHASE_A:-0}"
SKIP_PHASE_B="${SKIP_PHASE_B:-0}"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }

mkdir -p "$(dirname "$LOG")" "$SAVE_ROOT" "$R1_DIR"
log "=== REAL GRPO v2 START ==="
log "king=$KING_PT suites=$SUITES group_size=$GROUP_SIZE task_ids=$TASK_IDS"

if [[ ! -f "$KING_PT/model.safetensors" ]]; then
  log "ERROR: missing $KING_PT/model.safetensors"
  exit 1
fi

############################################
# Phase A — SUCCESS-BC (+ GRPO mixed) from r0
############################################
if [[ "$SKIP_PHASE_A" != "1" ]]; then
  if [[ ! -f "$R0_DIR/groups.jsonl" ]]; then
    log "ERROR: missing $R0_DIR/groups.jsonl — need prior rollouts for Phase A"
    exit 1
  fi
  REPO_A="local/libero_pro_grpo_real_v2_a"
  SAVE_A="$SAVE_ROOT/phase_a"
  CKPT_A="$ROOT/tmp/robot_train_grpo_real_v2_a"
  mkdir -p "$SAVE_A" "$CKPT_A"

  log "[A] Build SUCCESS-BC + GRPO-weighted dataset from $R0_DIR"
  "$OPENPI_PY" -u "$ROOT/grpo_build_dataset.py" \
    --rollout-dir "$R0_DIR" \
    --repo-id "$REPO_A" \
    --also-keep-successes \
    --success-copies "${SUCCESS_COPIES:-1}" \
    --grpo-bonus-copies "${GRPO_BONUS:-1}" \
    2>&1 | tee -a "$LOG"

  log "[A] LoRA train from king (SUCCESS-BC first hop)"
  "$OPENPI_PY" -u "$ROOT/fine_tune_lora_v1.py" \
    --base-dir "$KING_PT" \
    --save-dir "$SAVE_A" \
    --checkpoint-dir "$CKPT_A" \
    --adapter-dir "$CKPT_A/final_adapters" \
    --steps "$STEPS_A" \
    --warmup-steps 80 \
    --lr "$LR" \
    --batch-size 8 \
    --checkpoint-steps 500 \
    --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
    --suite-weights "$SUITE_WEIGHTS" \
    --repo-id physical-intelligence/libero \
    --extra-repo-id "$REPO_A" \
    --extra-weight "$EXTRA_WEIGHT" \
    2>&1 | tee -a "$LOG"

  if [[ ! -f "$SAVE_A/model.safetensors" ]]; then
    log "ERROR: Phase A missing $SAVE_A/model.safetensors"
    exit 1
  fi
  echo "$SAVE_A" > "$SAVE_ROOT/latest_policy.txt"
  POLICY_DIR="$SAVE_A"
  log "[A] done → $SAVE_A"
else
  POLICY_DIR="$(cat "$SAVE_ROOT/latest_policy.txt" 2>/dev/null || echo "$KING_PT")"
  log "[A] skipped; policy=$POLICY_DIR"
fi

############################################
# Phase B — stronger mixed-group collection
############################################
if [[ "$SKIP_PHASE_B" != "1" ]]; then
  log "[B] Serve policy for stronger GRPO collect ← $POLICY_DIR"
  pkill -9 -f "serve_policy_batched.py --port ${PORT}" 2>/dev/null || true
  sleep 2
  cd "$EVAL"
  SERVER_LOG="$ROOT/logs/grpo_real_v2_server.log"
  MUJOCO_GL=egl "$OPENPI_PY" "$SERVE" \
    --port "$PORT" --config pi05_libero --dir "$POLICY_DIR" --max-batch 1 \
    > "$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  ready=0
  for i in $(seq 1 120); do
    if grep -Eqi "Serving on|server listening|Uvicorn running|Application startup complete" "$SERVER_LOG" 2>/dev/null; then
      ready=1; break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      log "ERROR: server died"; tail -n 40 "$SERVER_LOG" | tee -a "$LOG"; exit 1
    fi
    sleep 2
  done
  [[ "$ready" -eq 1 ]] || { log "ERROR: server not ready"; exit 1; }
  log "[B] server ready pid=$SERVER_PID"

  log "[B] Collect G=$GROUP_SIZE skip-all-fail focus tasks=$TASK_IDS"
  cd "$ROOT"
  export PYTHONPATH="$EVAL/third_party/LIBERO-PRO${PYTHONPATH:+:$PYTHONPATH}"
  export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$HOME/.cache/libero_pro/config}"
  export MUJOCO_GL=egl
  rm -rf "$R1_DIR"
  mkdir -p "$R1_DIR"
  TASK_ARGS=()
  if [[ -n "$TASK_IDS" ]]; then
    TASK_ARGS=(--task-ids "$TASK_IDS")
  fi
  "$LIBERO_PY" -u "$ROOT/grpo_collect_groups.py" \
    --host localhost --port "$PORT" \
    --suites "$SUITES" \
    --group-size "$GROUP_SIZE" \
    --trials-per-task "$TRIALS_PER_TASK" \
    --max-groups "$MAX_GROUPS" \
    --max-mixed-groups "$MAX_MIXED" \
    --skip-all-fail \
    --out-dir "$R1_DIR" \
    "${TASK_ARGS[@]}" \
    2>&1 | tee -a "$LOG"

  kill "$SERVER_PID" 2>/dev/null || true
  pkill -9 -f "serve_policy_batched.py --port ${PORT}" 2>/dev/null || true
  sleep 2
  log "[B] collect summary: $(cat "$R1_DIR/summary.json" 2>/dev/null || echo missing)"

  ############################################
  # Phase C — train on B rollouts from king
  ############################################
  REPO_B="local/libero_pro_grpo_real_v2_b"
  SAVE_B="$SAVE_ROOT/phase_b"
  CKPT_B="$ROOT/tmp/robot_train_grpo_real_v2_b"
  mkdir -p "$SAVE_B" "$CKPT_B"

  log "[C] Build dataset from Phase B rollouts"
  "$OPENPI_PY" -u "$ROOT/grpo_build_dataset.py" \
    --rollout-dir "$R1_DIR" \
    --repo-id "$REPO_B" \
    --also-keep-successes \
    --success-copies "${SUCCESS_COPIES:-1}" \
    --grpo-bonus-copies "${GRPO_BONUS:-2}" \
    2>&1 | tee -a "$LOG"

  log "[C] LoRA train from king on stronger GRPO mix"
  "$OPENPI_PY" -u "$ROOT/fine_tune_lora_v1.py" \
    --base-dir "$KING_PT" \
    --save-dir "$SAVE_B" \
    --checkpoint-dir "$CKPT_B" \
    --adapter-dir "$CKPT_B/final_adapters" \
    --steps "$STEPS_B" \
    --warmup-steps 100 \
    --lr "$LR" \
    --batch-size 8 \
    --checkpoint-steps 400 \
    --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
    --suite-weights "$SUITE_WEIGHTS" \
    --repo-id physical-intelligence/libero \
    --extra-repo-id "$REPO_B" \
    --extra-weight "$EXTRA_WEIGHT" \
    2>&1 | tee -a "$LOG"

  if [[ ! -f "$SAVE_B/model.safetensors" ]]; then
    log "ERROR: Phase C missing model"
    exit 1
  fi
  echo "$SAVE_B" > "$SAVE_ROOT/latest_policy.txt"
  rm -rf "$SAVE_ROOT/final"
  ln -sfn "$SAVE_B" "$SAVE_ROOT/final"
  log "[C] done → $SAVE_B"
fi

log "=== REAL GRPO v2 DONE ==="
log "final=$(cat "$SAVE_ROOT/latest_policy.txt")"
