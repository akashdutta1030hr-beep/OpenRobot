#!/usr/bin/env bash
# start_pm2_pipeline_8xh100.sh — PM2 launcher for the SFT + GRPO pipeline.
#
# Same entrypoint on 8x H100 and on a 2x3090 smoke box. The orchestration
# script auto-scales nproc / batch / offload from nvidia-smi.

set -Eeuo pipefail

ROOT="/root/OpenRobot"
export PATH="${HOME}/.local/bin:/usr/local/bin:${PATH}"
PM2_BIN="$(command -v pm2 || true)"
if [[ -z "$PM2_BIN" ]]; then
  echo "Error: pm2 is not installed or not in PATH." >&2
  exit 1
fi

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

export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
# Keep OpenPI's own auto-compile off; pipeline --compile uses train_optim.maybe_compile.
export OPENPI_DISABLE_TORCH_COMPILE="${OPENPI_DISABLE_TORCH_COMPILE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
# Hopper DDP defaults (SDPA mem-efficient; FA2 rejected on masked dual-stream).
# FP8/compile left unset — Dynamo+AC crashes; eager FP8 is slower than bf16 here.
export OPENPI_PREFETCH_FACTOR="${OPENPI_PREFETCH_FACTOR:-4}"
export OPENPI_DDP_STATIC_GRAPH="${OPENPI_DDP_STATIC_GRAPH:-1}"
export OPENPI_DDP_FIND_UNUSED="${OPENPI_DDP_FIND_UNUSED:-0}"
export OPENPI_DDP_BUCKET_MB="${OPENPI_DDP_BUCKET_MB:-256}"
export OPENPI_DDP_BROADCAST_BUFFERS="${OPENPI_DDP_BROADCAST_BUFFERS:-0}"
# Do not export TORCH_LOGS= (empty) — torch treats that as a broken LogState.
unset TORCH_LOGS 2>/dev/null || true
export PIPELINE_SMOKE="${PIPELINE_SMOKE:-0}"
export PIPELINE_PROFILE="${PIPELINE_PROFILE:-h100}"
export PIPELINE_SFT_MODE="${PIPELINE_SFT_MODE:-lora}"
export SKIP_SFT="${SKIP_SFT:-0}"
export PIPELINE_FROM="${PIPELINE_FROM:-}"
# Fast <2h GRPO recipe overrides (optional).
export GROUP_SIZE_OVERRIDE="${GROUP_SIZE_OVERRIDE:-}"
export BUDGET_ROLLOUTS_OVERRIDE="${BUDGET_ROLLOUTS_OVERRIDE:-}"
export GRPO_STEPS_OVERRIDE="${GRPO_STEPS_OVERRIDE:-}"
export GRPO_WARMUP_OVERRIDE="${GRPO_WARMUP_OVERRIDE:-}"
export GRPO_CKPT_STEPS_OVERRIDE="${GRPO_CKPT_STEPS_OVERRIDE:-}"
export PLAN_TOP_K="${PLAN_TOP_K:-}"
export PLAN_MAX_TRIALS="${PLAN_MAX_TRIALS:-}"
export BUILD_MAX_EPISODES="${BUILD_MAX_EPISODES:-}"
export BUILD_MAX_COPIES="${BUILD_MAX_COPIES:-}"
export EXTRA_REPO_WEIGHT="${EXTRA_REPO_WEIGHT:-}"
export SKIP_COLLECT="${SKIP_COLLECT:-}"
mkdir -p "$ROOT/logs" "$ROOT/tmp"

chmod +x "$ROOT/run_pipeline_8xh100.sh" "$ROOT/collect_grpo_8xh100.sh"

"$PM2_BIN" delete pipeline_8xh100 2>/dev/null || true

echo "🚀 Launching SFT + GRPO master pipeline under PM2..."
if [[ "$SKIP_SFT" == "1" || "$PIPELINE_FROM" == "collect" || "$PIPELINE_FROM" == "plan" || "$PIPELINE_FROM" == "grpo" ]]; then
  echo "   SKIP_SFT=1 — resuming from GRPO planning/collection with existing SFT checkpoint."
fi
if [[ -n "${BUDGET_ROLLOUTS_OVERRIDE:-}" || -n "${GRPO_STEPS_OVERRIDE:-}" || -n "${GROUP_SIZE_OVERRIDE:-}" ]]; then
  echo "   Fast overrides: GROUP_SIZE=${GROUP_SIZE_OVERRIDE:-default} BUDGET=${BUDGET_ROLLOUTS_OVERRIDE:-default} GRPO_STEPS=${GRPO_STEPS_OVERRIDE:-default} TOP_K=${PLAN_TOP_K:-default} MAX_TRIALS=${PLAN_MAX_TRIALS:-default}"
fi
"$PM2_BIN" start "$ROOT/run_pipeline_8xh100.sh" \
  --name pipeline_8xh100 \
  --interpreter bash \
  --no-autorestart \
  --update-env

echo "--------------------------------------------------------"
echo "✅ PM2 process 'pipeline_8xh100' registered."
echo "--------------------------------------------------------"
echo "Monitor logs:"
echo "  pm2 logs pipeline_8xh100"
echo "  tail -f $ROOT/logs/pipeline_8xh100.log"
echo ""
echo "Status:"
echo "  pm2 status"
echo "--------------------------------------------------------"
echo "On 2x3090 this auto-runs a short smoke recipe (CPU offload, few steps)."
echo "On H100/H200: DDP LoRA Stage 1 (r=16) → merge → GRPO. Full SFT: PIPELINE_SFT_MODE=full."
echo "Force smoke:   PIPELINE_SMOKE=1 ./start_pm2_pipeline_8xh100.sh"
echo "Force full SFT: PIPELINE_SMOKE=0 PIPELINE_PROFILE=h100 PIPELINE_SFT_MODE=full ./start_pm2_pipeline_8xh100.sh"
echo "Force LoRA:    PIPELINE_SMOKE=0 PIPELINE_PROFILE=h100 PIPELINE_SFT_MODE=lora ./start_pm2_pipeline_8xh100.sh"
echo "Resume GRPO:   SKIP_SFT=1 ./start_pm2_pipeline_8xh100.sh"
echo "Fast <2h:      SKIP_SFT=1 GROUP_SIZE_OVERRIDE=8 BUDGET_ROLLOUTS_OVERRIDE=800 PLAN_TOP_K=6 PLAN_MAX_TRIALS=8 GRPO_STEPS_OVERRIDE=500 ./start_pm2_pipeline_8xh100.sh"
echo "Logs:          pm2 logs pipeline_8xh100"
echo "--------------------------------------------------------"
