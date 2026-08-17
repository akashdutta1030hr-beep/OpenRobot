#!/usr/bin/env bash
# run_pipeline_8xh100.sh — Master orchestration for SFT + GRPO.
#
# Auto-detects GPU count / VRAM:
#   8x H100 (80GB)  → full recipe (10k SFT + parallel collect + GRPO)
#   2x 3090 (24GB)  → smoke recipe (few steps, CPU offload, tiny collect)
#
# Override with:
#   PIPELINE_PROFILE=h100|consumer
#   PIPELINE_SMOKE=1|0

set -Eeuo pipefail

ROOT="/root/OpenRobot"
LOG="$ROOT/logs/pipeline_8xh100.log"
mkdir -p "$ROOT/logs" "$ROOT/tmp"

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"
}

export PATH="${HOME}/.local/bin:/usr/local/bin:${PATH}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export OPENPI_DISABLE_TORCH_COMPILE="${OPENPI_DISABLE_TORCH_COMPILE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
export OPENPI_FP8_BACKEND="${OPENPI_FP8_BACKEND:-torchao}"
export OPENPI_PREFETCH_FACTOR="${OPENPI_PREFETCH_FACTOR:-4}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/root/OpenRobot/tmp/torchinductor}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

if [[ -z "${HF_TOKEN:-}" && -f "$ROOT/miner_robot.yaml" ]]; then
  HF_TOKEN="$(awk '/^[[:space:]]*token:/{print $2; exit}' "$ROOT/miner_robot.yaml")"
  export HF_TOKEN
fi
if [[ -z "${HF_TOKEN:-}" ]]; then
  for cfg in "$ROOT"/miner_*.yaml; do
    [[ -f "$cfg" ]] || continue
    HF_TOKEN="$(awk '/^[[:space:]]*token:/{print $2; exit}' "$cfg")"
    if [[ -n "${HF_TOKEN:-}" && "$HF_TOKEN" != "hf_xxx" ]]; then
      export HF_TOKEN
      break
    fi
  done
fi
if [[ -n "${HF_TOKEN:-}" ]]; then
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi

log "=== PIPELINE MASTER ORCHESTRATION ==="

set +o pipefail
num_gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
num_gpus="${num_gpus// /}"
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | sed 's/^ *//')
gpu_mem_mb=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
set -o pipefail
log "Found $num_gpus GPU(s): $gpu_name (${gpu_mem_mb} MiB)."

if [[ -z "${PIPELINE_PROFILE:-}" ]]; then
  gpu_name_u=$(echo "$gpu_name" | tr '[:lower:]' '[:upper:]')
  if [[ "$gpu_mem_mb" -ge 70000 ]] \
      || [[ "$gpu_name_u" == *H100* ]] \
      || [[ "$gpu_name_u" == *H200* ]] \
      || [[ "$gpu_name_u" == *H800* ]] \
      || [[ "$gpu_name_u" == *B200* ]]; then
    PIPELINE_PROFILE=h100
  else
    PIPELINE_PROFILE=consumer
  fi
fi

if [[ -z "${PIPELINE_SMOKE:-}" ]]; then
  if [[ "$PIPELINE_PROFILE" == "h100" ]]; then
    PIPELINE_SMOKE=0
  else
    PIPELINE_SMOKE=1
  fi
fi

export NUM_GPUS="$num_gpus"
log "Profile=$PIPELINE_PROFILE  smoke=$PIPELINE_SMOKE  nproc=$NUM_GPUS"

EVAL_ROOT="$ROOT/openroboto-evaluation"
OPENPI_DIR="$EVAL_ROOT/third_party/openpi"
SERVER_PY="$OPENPI_DIR/.venv/bin/python"
LOCAL_PY="${LOCAL_PY:-$ROOT/local-venv/bin/python3}"
[[ -x "$LOCAL_PY" ]] || LOCAL_PY="$(command -v python3)"
TORCHRUN="$OPENPI_DIR/.venv/bin/torchrun"

if [[ ! -x "$SERVER_PY" ]]; then
  log "ERROR: openpi virtual environment not found at $SERVER_PY"
  log "Run: bash $EVAL_ROOT/setup.sh"
  exit 1
fi
if [[ ! -x "$TORCHRUN" ]]; then
  log "ERROR: torchrun not found at $TORCHRUN"
  exit 1
fi
export PATH="$OPENPI_DIR/.venv/bin:$PATH"

KING_DIR="${KING_DIR:-$ROOT/cache/pi05_king_current}"
if [[ ! -f "$KING_DIR/model.safetensors" ]]; then
  log "ERROR: base checkpoint missing at $KING_DIR/model.safetensors"
  log "Download the king first: $LOCAL_PY $ROOT/download_king_8xh100.py"
  exit 1
fi

SFT_OFFLOAD=()
GRPO_OFFLOAD=()
COLLECT_MAX_BATCH=6
GROUP_SIZE=16
SFT_WORKERS=4
GRPO_WORKERS=4

if [[ "$PIPELINE_PROFILE" == "h100" ]]; then
  # Hopper Stage 1 default: DDP LoRA (r=16/α=32) → merge to full model.safetensors.
  # Stages 3–5 stay full-weight. Rollback: PIPELINE_SFT_MODE=full (10k full SFT).
  # Do NOT use --fp8/--compile: eager FP8 slower; compile + AC crashes Dynamo.
  PIPELINE_SFT_MODE="${PIPELINE_SFT_MODE:-lora}"
  GRPO_OFFLOAD=(--ddp --no-grad-checkpointing)
  GRPO_STEPS=1000
  GRPO_WARMUP=100
  GRPO_LR=3e-5
  GRPO_BS="${GRPO_BS_OVERRIDE:-24}"
  GRPO_WORKERS=8
  GRPO_CKPT_STEPS=500
  COLLECT_MAX_BATCH=6
  GROUP_SIZE=16
  BUDGET_ROLLOUTS=2400
  if [[ "$PIPELINE_SFT_MODE" == "full" ]]; then
    SFT_OFFLOAD=(--ddp --no-grad-checkpointing)
    SFT_STEPS=10000
    SFT_WARMUP=1000
    SFT_LR=1.6e-4
    SFT_BS="${SFT_BS_OVERRIDE:-64}"
    SFT_WORKERS=8
    SFT_CKPT_STEPS=2000
  else
    SFT_OFFLOAD=(--ddp --lora --no-grad-checkpointing --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 --lora-scope lm_expert)
    SFT_STEPS=2000
    SFT_WARMUP=150
    SFT_LR=2e-4
    SFT_BS="${SFT_BS_OVERRIDE:-32}"
    SFT_WORKERS=8
    SFT_CKPT_STEPS=500
  fi
  if [[ "$num_gpus" -lt 8 ]]; then
    if [[ "$PIPELINE_SFT_MODE" == "full" ]]; then
      SFT_BS="${SFT_BS_OVERRIDE:-48}"
    else
      SFT_BS="${SFT_BS_OVERRIDE:-16}"
    fi
    GRPO_BS="${GRPO_BS_OVERRIDE:-16}"
    SFT_WORKERS=4
    GRPO_WORKERS=4
    log "Hopper single/few-GPU: SFT_MODE=$PIPELINE_SFT_MODE SFT_BS=$SFT_BS GRPO_BS=$GRPO_BS"
  fi
else
  # 24GB cards: FSDP2 leaf-shard + CPU offload so Adam states leave the GPU.
  # SDPA/FA2, fused/foreach Adam, pin_memory, torch.compile. Checkpointing stays
  # off (FSDP2 DTensor + torch.utils.checkpoint mix Tensor/DTensor on recompute).
  export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
  SFT_OFFLOAD=(--cpu-offload --no-grad-checkpointing --compile)
  GRPO_OFFLOAD=(--cpu-offload --no-grad-checkpointing --compile)
  SFT_STEPS=10000
  SFT_WARMUP=1000
  SFT_LR=1.6e-4
  SFT_BS=2
  SFT_WORKERS=4
  SFT_CKPT_STEPS=2000
  GRPO_STEPS=1000
  GRPO_WARMUP=100
  GRPO_LR=3e-5
  GRPO_BS=1
  GRPO_WORKERS=4
  GRPO_CKPT_STEPS=500
  COLLECT_MAX_BATCH=1
  GROUP_SIZE=8
  BUDGET_ROLLOUTS=64
fi

if [[ "$PIPELINE_SMOKE" == "1" ]]; then
  SFT_STEPS=4
  SFT_WARMUP=1
  SFT_CKPT_STEPS=2
  GRPO_STEPS=3
  GRPO_WARMUP=1
  GRPO_CKPT_STEPS=2
  GROUP_SIZE=2
  BUDGET_ROLLOUTS=4
  LOG_INTERVAL=1
  log "SMOKE MODE: short steps so the full wire-up can be verified on this box."
  log "On H100/H200 leave PIPELINE_SMOKE unset (or 0) for the full recipe."
else
  LOG_INTERVAL=20
fi

# Optional wall-clock overrides (e.g. fast <2h recipe after SFT is done).
[[ -n "${GROUP_SIZE_OVERRIDE:-}" ]] && GROUP_SIZE="$GROUP_SIZE_OVERRIDE"
[[ -n "${BUDGET_ROLLOUTS_OVERRIDE:-}" ]] && BUDGET_ROLLOUTS="$BUDGET_ROLLOUTS_OVERRIDE"
[[ -n "${GRPO_STEPS_OVERRIDE:-}" ]] && GRPO_STEPS="$GRPO_STEPS_OVERRIDE"
[[ -n "${GRPO_WARMUP_OVERRIDE:-}" ]] && GRPO_WARMUP="$GRPO_WARMUP_OVERRIDE"
[[ -n "${GRPO_CKPT_STEPS_OVERRIDE:-}" ]] && GRPO_CKPT_STEPS="$GRPO_CKPT_STEPS_OVERRIDE"
[[ -n "${COLLECT_MAX_BATCH_OVERRIDE:-}" ]] && COLLECT_MAX_BATCH="$COLLECT_MAX_BATCH_OVERRIDE"
PLAN_TOP_K="${PLAN_TOP_K:-10}"
PLAN_MAX_TRIALS="${PLAN_MAX_TRIALS:-20}"
log "Collect/plan knobs: GROUP_SIZE=$GROUP_SIZE BUDGET_ROLLOUTS=$BUDGET_ROLLOUTS TOP_K=$PLAN_TOP_K MAX_TRIALS=$PLAN_MAX_TRIALS"
log "GRPO knobs: STEPS=$GRPO_STEPS WARMUP=$GRPO_WARMUP CKPT_STEPS=$GRPO_CKPT_STEPS BS=$GRPO_BS"

run_torch() {
  local log_file="$1"
  shift
  log "CMD: $TORCHRUN --nproc_per_node=$NUM_GPUS --standalone $*"
  set +e
  "$TORCHRUN" --nproc_per_node="$NUM_GPUS" --standalone "$@" 2>&1 | tee -a "$log_file"
  local status=${PIPESTATUS[0]}
  set -e
  if [[ "$status" -ne 0 ]]; then
    log "ERROR: torchrun exited $status"
    exit "$status"
  fi
}

log "📦 Ensuring LeRobot LIBERO dataset is fully cached (avoids N-rank download races)..."
"$SERVER_PY" - <<'PY'
import sys
sys.path.insert(0, "/root/OpenRobot")
from fine_tune_real_v1 import ensure_libero_dataset_cached
ensure_libero_dataset_cached()
PY

# ── STAGE 1: SFT (LoRA default on Hopper; full FT via PIPELINE_SFT_MODE=full) ─
# Resume after a finished SFT: SKIP_SFT=1 (or PIPELINE_FROM=collect|plan|grpo|build|train).
SFT_SAVE_DIR="$ROOT/tmp/pi05-sft-king-8xh100"
PIPELINE_FROM="${PIPELINE_FROM:-}"
SKIP_SFT="${SKIP_SFT:-0}"
SKIP_COLLECT="${SKIP_COLLECT:-0}"
if [[ "$PIPELINE_FROM" == "collect" || "$PIPELINE_FROM" == "plan" || "$PIPELINE_FROM" == "grpo" || "$PIPELINE_FROM" == "build" || "$PIPELINE_FROM" == "train" ]]; then
  SKIP_SFT=1
fi
if [[ "$PIPELINE_FROM" == "build" || "$PIPELINE_FROM" == "train" || "$PIPELINE_FROM" == "grpo" ]]; then
  SKIP_COLLECT=1
fi

BUILD_MAX_EPISODES="${BUILD_MAX_EPISODES:-0}"
BUILD_MAX_COPIES="${BUILD_MAX_COPIES:-4}"
EXTRA_REPO_WEIGHT="${EXTRA_REPO_WEIGHT:-4.0}"
log "Build knobs: MAX_EPISODES=$BUILD_MAX_EPISODES MAX_COPIES=$BUILD_MAX_COPIES EXTRA_WEIGHT=$EXTRA_REPO_WEIGHT"

if [[ "$SKIP_SFT" == "1" ]]; then
  if [[ ! -f "$SFT_SAVE_DIR/model.safetensors" ]]; then
    log "ERROR: SKIP_SFT=1 but missing $SFT_SAVE_DIR/model.safetensors"
    exit 1
  fi
  log "⏭️  [STAGE 1/5] Skipping SFT (SKIP_SFT=1). Using checkpoint: $SFT_SAVE_DIR"
else
  if [[ "$PIPELINE_PROFILE" == "h100" ]]; then
    log "Hopper profile: SFT_MODE=${PIPELINE_SFT_MODE:-lora} DDP+bf16 SFT_BS=$SFT_BS GRPO_BS=$GRPO_BS (no FP8/compile)"
  elif [[ ${#SFT_OFFLOAD[@]} -gt 0 ]]; then
    log "Consumer profile: FSDP CPU offload enabled (Adam states on CPU)."
  fi
  if [[ "${PIPELINE_SFT_MODE:-}" == "full" ]] || [[ "$PIPELINE_PROFILE" != "h100" ]]; then
    log "🚀 [STAGE 1/5] Starting Full-Parameter SFT on ${NUM_GPUS} GPU(s)..."
  else
    log "🚀 [STAGE 1/5] Starting DDP LoRA SFT on ${NUM_GPUS} GPU(s)..."
  fi

  run_torch "$ROOT/logs/sft_training.log" \
    "$ROOT/train_sft_8xh100.py" \
    --steps "$SFT_STEPS" \
    --warmup-steps "$SFT_WARMUP" \
    --lr "$SFT_LR" \
    --batch-size "$SFT_BS" \
    --num-workers "$SFT_WORKERS" \
    --base-dir "$KING_DIR" \
    --save-dir "$SFT_SAVE_DIR" \
    --checkpoint-dir "$ROOT/tmp/robot_train_sft_8xh100" \
    --checkpoint-steps "$SFT_CKPT_STEPS" \
    --log-interval "$LOG_INTERVAL" \
    ${SFT_OFFLOAD[@]+"${SFT_OFFLOAD[@]}"}

  if [[ ! -f "$SFT_SAVE_DIR/model.safetensors" ]]; then
    log "ERROR: SFT did not write $SFT_SAVE_DIR/model.safetensors"
    exit 1
  fi
  log "✅ [STAGE 1/5] SFT complete. Checkpoint saved to $SFT_SAVE_DIR"
fi

# ── STAGE 2: GRPO Planning ───────────────────────────────────────────────────
PLAN_FILE="$ROOT/tmp/grpo_plan_8xh100.txt"
PLAN_JSON="$ROOT/tmp/grpo_plan_8xh100.json"
ROLLOUTS_DIR="$ROOT/tmp/grpo_rollouts_8xh100/r1"
REPO_ID="local/libero_pro_grpo_frontier_8xh100"
EXTRA_REPO_ARGS=(--extra-repo-id "$REPO_ID" --extra-weight "$EXTRA_REPO_WEIGHT")
collect_ok=0

if [[ "$SKIP_COLLECT" == "1" ]]; then
  if [[ ! -d "$ROOT/tmp/grpo_rollouts_8xh100" ]] || ! compgen -G "$ROOT/tmp/grpo_rollouts_8xh100"/r*/groups*.jsonl >/dev/null; then
    log "ERROR: SKIP_COLLECT=1 but no groups*.jsonl under $ROOT/tmp/grpo_rollouts_8xh100"
    exit 1
  fi
  collect_ok=1
  log "⏭️  [STAGE 2-3/5] Skipping plan+collect. Reusing rollouts under $ROOT/tmp/grpo_rollouts_8xh100"
else
log "🚀 [STAGE 2/5] Planning GRPO leverage shards..."
KING_SUMMARY="$KING_DIR/real_eval_results.json"

if [[ ! -f "$KING_SUMMARY" ]]; then
  KING_SUMMARY=""
  if [[ -d "$ROOT/tmp/real_eval_runs" ]]; then
    KING_SUMMARY="$(find "$ROOT/tmp/real_eval_runs" -name summary.json -print -quit 2>/dev/null || true)"
  fi
fi
if [[ -z "$KING_SUMMARY" || ! -f "$KING_SUMMARY" ]]; then
  KING_SUMMARY="$(ls -1t "$ROOT"/eval_archive/summary_pi05_king_current*.json 2>/dev/null | head -n 1 || true)"
fi

used_dummy_plan=0
if [[ -z "$KING_SUMMARY" || ! -f "$KING_SUMMARY" ]]; then
  used_dummy_plan=1
else
  log "Planning using king summary: $KING_SUMMARY"
  set +e
  "$LOCAL_PY" "$ROOT/grpo_plan_shards.py" \
    --king-summary "$KING_SUMMARY" \
    --suites "libero_spatial_swap,libero_goal_swap,libero_10_swap" \
    --group-size "$GROUP_SIZE" \
    --budget-rollouts "$BUDGET_ROLLOUTS" \
    --top-k "$PLAN_TOP_K" \
    --max-trials "$PLAN_MAX_TRIALS" \
    --json-out "$PLAN_JSON" 2>&1 | tee -a "$LOG"
  plan_status=${PIPESTATUS[0]}
  set -e
  if [[ "$plan_status" -eq 0 ]]; then
    "$LOCAL_PY" "$ROOT/grpo_plan_shards.py" \
      --king-summary "$KING_SUMMARY" \
      --suites "libero_spatial_swap,libero_goal_swap,libero_10_swap" \
      --group-size "$GROUP_SIZE" \
      --budget-rollouts "$BUDGET_ROLLOUTS" \
      --top-k "$PLAN_TOP_K" \
      --max-trials "$PLAN_MAX_TRIALS" \
      --format shards > "$PLAN_FILE"
  else
    log "WARNING: planner failed (exit $plan_status). Falling back to a dummy plan."
    used_dummy_plan=1
  fi
fi

if [[ "$used_dummy_plan" -eq 1 ]]; then
  log "WARNING: No usable king evaluation summary. Using a small uniform task plan."
  if [[ "$PIPELINE_SMOKE" == "1" ]]; then
    cat <<'EOF' > "$PLAN_FILE"
libero_spatial_swap|2|1
EOF
  else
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
  fi
fi

if [[ "$PIPELINE_SMOKE" == "1" ]]; then
  # Keep collect cheap on the 2x3090 box even if a full plan was produced.
  head -n 1 "$PLAN_FILE" > "$PLAN_FILE.smoke"
  mv "$PLAN_FILE.smoke" "$PLAN_FILE"
fi

log "✅ [STAGE 2/5] GRPO plan generated at $PLAN_FILE"
cat "$PLAN_FILE" | tee -a "$LOG"

# ── STAGE 3: Parallel GRPO Rollout Collection ────────────────────────────────
log "🚀 [STAGE 3/5] Starting parallelized GRPO rollout collection..."

export GROUP_SIZE COLLECT_MAX_BATCH NUM_GPUS
set +e
bash "$ROOT/collect_grpo_8xh100.sh" \
  "$SFT_SAVE_DIR" \
  "$ROLLOUTS_DIR" \
  "$PLAN_FILE"
collect_status=$?
set -e

if [[ "$collect_status" -eq 0 ]]; then
  collect_ok=1
  log "✅ [STAGE 3/5] GRPO rollouts collected under $ROLLOUTS_DIR"
else
  log "WARNING: GRPO collection failed (exit $collect_status)."
  if [[ "$PIPELINE_SMOKE" == "1" || "$num_gpus" -lt 8 ]]; then
    log "Continuing GRPO on the official LIBERO anchor only (no frontier extra-repo)."
    EXTRA_REPO_ARGS=()
  else
    log "ERROR: collection is required for a full multi-GPU H100 run."
    exit 1
  fi
fi
fi  # SKIP_COLLECT

# ── STAGE 4: Build the LeRobot Dataset ───────────────────────────────────────
if [[ "$collect_ok" -eq 1 ]]; then
  log "🚀 [STAGE 4/5] Building advantage-filtered LeRobot dataset..."
  log "  max-episodes=$BUILD_MAX_EPISODES max-copies=$BUILD_MAX_COPIES"
  set +e
  "$SERVER_PY" -u "$ROOT/grpo_build_dataset.py" \
    --rollout-dir "$ROOT/tmp/grpo_rollouts_8xh100" \
    --repo-id "$REPO_ID" \
    --max-episodes "$BUILD_MAX_EPISODES" \
    --max-copies "$BUILD_MAX_COPIES" \
    --prune-converted 2>&1 | tee -a "$LOG"
  build_status=${PIPESTATUS[0]}
  set -e
  if [[ "$build_status" -ne 0 ]]; then
    log "WARNING: dataset build failed (exit $build_status)."
    if [[ "$PIPELINE_SMOKE" == "1" || "$num_gpus" -lt 8 ]]; then
      EXTRA_REPO_ARGS=()
    else
      exit 1
    fi
  else
    log "✅ [STAGE 4/5] LeRobot dataset built successfully."
  fi
else
  log "⏭️  [STAGE 4/5] Skipping dataset build (no rollouts)."
fi

# ── STAGE 5: KL-Regularized GRPO Alignment ───────────────────────────────────
log "🚀 [STAGE 5/5] Starting KL-Regularized GRPO Alignment..."
GRPO_SAVE_DIR="$ROOT/tmp/pi05-grpo-king-8xh100"

run_torch "$ROOT/logs/grpo_training.log" \
  "$ROOT/train_grpo_8xh100.py" \
  --steps "$GRPO_STEPS" \
  --warmup-steps "$GRPO_WARMUP" \
  --lr "$GRPO_LR" \
  --batch-size "$GRPO_BS" \
  --num-workers "$GRPO_WORKERS" \
  --base-dir "$SFT_SAVE_DIR" \
  --ref-dir "$SFT_SAVE_DIR" \
  --save-dir "$GRPO_SAVE_DIR" \
  --checkpoint-dir "$ROOT/tmp/robot_train_grpo_8xh100" \
  --checkpoint-steps "$GRPO_CKPT_STEPS" \
  --kl-coeff 0.04 \
  --log-interval "$LOG_INTERVAL" \
  ${EXTRA_REPO_ARGS[@]+"${EXTRA_REPO_ARGS[@]}"} \
  ${GRPO_OFFLOAD[@]+"${GRPO_OFFLOAD[@]}"}

if [[ ! -f "$GRPO_SAVE_DIR/model.safetensors" ]]; then
  log "ERROR: GRPO did not write $GRPO_SAVE_DIR/model.safetensors"
  exit 1
fi

log "✅ [STAGE 5/5] GRPO Alignment complete. Checkpoint saved to $GRPO_SAVE_DIR"
log "🎉 === ALL PIPELINE STAGES COMPLETED SUCCESSFULLY ==="
log "Final aligned model: $GRPO_SAVE_DIR"
if [[ "$PIPELINE_SMOKE" == "1" ]]; then
  log "This was a SMOKE run. Re-run on 8x H100 without PIPELINE_SMOKE for the full recipe."
fi
