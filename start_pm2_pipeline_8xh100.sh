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
# nanochrono-aligned Hopper defaults (FA2 excluded — PI0 mask forces mem-efficient SDPA).
export OPENPI_FP8_BACKEND="${OPENPI_FP8_BACKEND:-torchao}"
export OPENPI_COMPILE_MODE="${OPENPI_COMPILE_MODE:-default}"
export OPENPI_PREFETCH_FACTOR="${OPENPI_PREFETCH_FACTOR:-4}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/root/OpenRobot/tmp/torchinductor}"
export OPENPI_DDP_STATIC_GRAPH="${OPENPI_DDP_STATIC_GRAPH:-1}"
export OPENPI_DDP_FIND_UNUSED="${OPENPI_DDP_FIND_UNUSED:-0}"
export OPENPI_DDP_BUCKET_MB="${OPENPI_DDP_BUCKET_MB:-256}"
export OPENPI_DDP_BROADCAST_BUFFERS="${OPENPI_DDP_BROADCAST_BUFFERS:-0}"
export PIPELINE_SMOKE="${PIPELINE_SMOKE:-0}"
export PIPELINE_PROFILE="${PIPELINE_PROFILE:-h100}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$ROOT/logs" "$ROOT/tmp"

chmod +x "$ROOT/run_pipeline_8xh100.sh" "$ROOT/collect_grpo_8xh100.sh"

"$PM2_BIN" delete pipeline_8xh100 2>/dev/null || true

echo "🚀 Launching SFT + GRPO master pipeline under PM2..."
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
echo "On H100/H200: DDP + torchao FP8 + torch.compile + fused AdamW (SDPA, not FA2)."
echo "Force smoke:   PIPELINE_SMOKE=1 ./start_pm2_pipeline_8xh100.sh"
echo "Force full:    PIPELINE_SMOKE=0 PIPELINE_PROFILE=h100 ./start_pm2_pipeline_8xh100.sh"
echo "Logs:          pm2 logs pipeline_8xh100"
echo "--------------------------------------------------------"
