#!/usr/bin/env bash
# run_pipeline_8xh100.sh — Master Orchestration Script for 8x H100 (80GB) Pipeline.
#
# Executes SFT, Parallel GRPO Collection, GRPO Alignment, and Evaluation back-to-back.

set -Eeuo pipefail

ROOT="/root/OpenRobot"
LOG="$ROOT/logs/pipeline_8xh100.log"
mkdir -p "$ROOT/logs" "$ROOT/tmp"

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"
}

# ── Preflight Checks ─────────────────────────────────────────────────────────
log "=== 8x H100 PIPELINE MASTER ORCHESTRATION ==="

# Check for 8 GPUs
num_gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
log "Found $num_gpus GPUs."
if [[ "$num_gpus" -lt 8 ]]; then
  log "WARNING: This pipeline is highly optimized for 8x H100 GPUs. Found only $num_gpus GPUs."
  log "Proceeding anyway, but distributed parameters might need tuning."
fi

# Ensure virtual environments are present
EVAL_ROOT="$ROOT/openroboto-evaluation"
OPENPI_DIR="$EVAL_ROOT/third_party/openpi"
SERVER_PY="$OPENPI_DIR/.venv/bin/python"
LOCAL_PY="$ROOT/local-venv/bin/python3"

if [[ ! -x "$SERVER_PY" ]]; then
  log "ERROR: openpi virtual environment not found at $SERVER_PY"
  exit 1
fi

TORCHRUN="$OPENPI_DIR/.venv/bin/torchrun"
if [[ ! -x "$TORCHRUN" ]]; then
  log "ERROR: torchrun not found at $TORCHRUN"
  exit 1
fi
export PATH="$OPENPI_DIR/.venv/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

log "📦 Ensuring LeRobot LIBERO dataset is fully cached (avoids 8-rank download races)..."
"$SERVER_PY" - <<'PY'
import sys
sys.path.insert(0, "/root/OpenRobot")
from fine_tune_real_v1 import ensure_libero_dataset_cached
ensure_libero_dataset_cached()
PY

# ── STAGE 1: Full-Parameter SFT (Cosine Decay, Warmup) ───────────────────────
log "🚀 [STAGE 1/5] Starting Full-Parameter SFT on 8x H100..."
SFT_SAVE_DIR="$ROOT/tmp/pi05-sft-king-8xh100"

# Run SFT sharded across all 8 GPUs using the openpi venv torchrun
"$TORCHRUN" --nproc_per_node=8 "$ROOT/train_sft_8xh100.py" \
  --steps 10000 \
  --warmup-steps 1000 \
  --lr 1.6e-4 \
  --batch-size 64 \
  --num-workers 8 \
  --base-dir "$ROOT/cache/pi05_king_current" \
  --save-dir "$SFT_SAVE_DIR" \
  --checkpoint-dir "$ROOT/tmp/robot_train_sft_8xh100" \
  --checkpoint-steps 2000 2>&1 | tee -a "$ROOT/logs/sft_training.log"

log "✅ [STAGE 1/5] SFT complete. Checkpoint saved to $SFT_SAVE_DIR"

# ── STAGE 2: GRPO Planning ───────────────────────────────────────────────────
log "🚀 [STAGE 2/5] Planning GRPO leverage shards..."
PLAN_FILE="$ROOT/tmp/grpo_plan_8xh100.txt"
PLAN_JSON="$ROOT/tmp/grpo_plan_8xh100.json"
KING_SUMMARY="$ROOT/cache/pi05_king_current/real_eval_results.json"

# Fallback to current king summary if not found
if [[ ! -f "$KING_SUMMARY" ]]; then
  # Find any summary.json under tmp/real_eval_runs
  KING_SUMMARY=$(find "$ROOT/tmp/real_eval_runs" -name "summary.json" | head -n 1 || true)
fi

if [[ -z "$KING_SUMMARY" || ! -f "$KING_SUMMARY" ]]; then
  log "WARNING: No king evaluation summary found. Using uniform task distribution."
  # Create a dummy plan file with all weak tasks
  cat <<'EOF' > "$PLAN_FILE"
libero_spatial_swap|2|10
libero_spatial_swap|3|10
libero_spatial_swap|4|10
libero_spatial_swap|6|10
libero_goal_swap|2|10
libero_goal_swap|3|10
libero_goal_swap|4|10
libero_goal_swap|6|10
libero_10_swap|1|10
libero_10_swap|8|10
libero_10_swap|9|10
EOF
else
  log "Planning using king summary: $KING_SUMMARY"
  "$LOCAL_PY" "$ROOT/grpo_plan_shards.py" \
    --king-summary "$KING_SUMMARY" \
    --suites "libero_spatial_swap,libero_goal_swap,libero_10_swap" \
    --group-size 16 \
    --budget-rollouts 2400 \
    --top-k 10 \
    --max-trials 20 \
    --json-out "$PLAN_JSON" 2>&1 | tee -a "$LOG"

  "$LOCAL_PY" "$ROOT/grpo_plan_shards.py" \
    --king-summary "$KING_SUMMARY" \
    --suites "libero_spatial_swap,libero_goal_swap,libero_10_swap" \
    --group-size 16 \
    --budget-rollouts 2400 \
    --top-k 10 \
    --max-trials 20 \
    --format shards > "$PLAN_FILE" 2>/dev/null
fi

log "✅ [STAGE 2/5] GRPO plan generated at $PLAN_FILE"

# ── STAGE 3: Massively Parallelized GRPO Rollout Collection ──────────────────
log "🚀 [STAGE 3/5] Starting parallelized GRPO rollout collection..."
ROLLOUTS_DIR="$ROOT/tmp/grpo_rollouts_8xh100/r1"

bash "$ROOT/collect_grpo_8xh100.sh" \
  "$SFT_SAVE_DIR" \
  "$ROLLOUTS_DIR" \
  "$PLAN_FILE"

log "✅ [STAGE 3/5] GRPO rollouts collected under $ROLLOUTS_DIR"

# ── STAGE 4: Build the LeRobot Dataset ───────────────────────────────────────
log "🚀 [STAGE 4/5] Building advantage-filtered LeRobot dataset..."
REPO_ID="local/libero_pro_grpo_frontier_8xh100"

"$SERVER_PY" -u "$ROOT/grpo_build_dataset.py" \
  --rollout-dir "$ROOT/tmp/grpo_rollouts_8xh100" \
  --repo-id "$REPO_ID" \
  --max-episodes 0 \
  --max-copies 4 \
  --prune-converted 2>&1 | tee -a "$LOG"

log "✅ [STAGE 4/5] LeRobot dataset built successfully."

# ── STAGE 5: KL-Regularized GRPO Alignment ───────────────────────────────────
log "🚀 [STAGE 5/5] Starting KL-Regularized GRPO Alignment..."
GRPO_SAVE_DIR="$ROOT/tmp/pi05-grpo-king-8xh100"

"$TORCHRUN" --nproc_per_node=8 "$ROOT/train_grpo_8xh100.py" \
  --steps 1000 \
  --warmup-steps 100 \
  --lr 3e-5 \
  --batch-size 24 \
  --num-workers 8 \
  --base-dir "$SFT_SAVE_DIR" \
  --ref-dir "$SFT_SAVE_DIR" \
  --save-dir "$GRPO_SAVE_DIR" \
  --checkpoint-dir "$ROOT/tmp/robot_train_grpo_8xh100" \
  --checkpoint-steps 500 \
  --extra-repo-id "$REPO_ID" \
  --extra-weight 4.0 \
  --kl-coeff 0.04 2>&1 | tee -a "$ROOT/logs/grpo_training.log"

log "✅ [STAGE 5/5] GRPO Alignment complete. Checkpoint saved to $GRPO_SAVE_DIR"
log "🎉 === ALL PIPELINE STAGES COMPLETED SUCCESSFULLY === 🎉"
log "Your final high-performance aligned model is ready at: $GRPO_SAVE_DIR"
log "Run local evaluation against it to verify dethroning of the King!"
