#!/usr/bin/env bash
# start_pm2_pipeline_8xh100.sh — PM2 Process Manager Script for 8x H100 Pipeline.
#
# Sets up the required paths and environment variables, then registers and launches
# the master orchestration pipeline under PM2 to ensure robust execution and logging.

set -Eeuo pipefail

ROOT="/root/OpenRobot"
export PATH="/usr/local/bin:${PATH}"
PM2_BIN="$(command -v pm2 || true)"
if [[ -z "$PM2_BIN" ]]; then
  echo "Error: pm2 is not installed or not in PATH." >&2
  exit 1
fi

# 2. Extract Hugging Face token from existing miner config if available
if [[ -z "${HF_TOKEN:-}" && -f "$ROOT/miner_robot.yaml" ]]; then
  HF_TOKEN="$(awk '/^[[:space:]]*token:/{print $2; exit}' "$ROOT/miner_robot.yaml")"
  export HF_TOKEN
fi

# 3. Clean up any stale PM2 processes with the same name
"$PM2_BIN" delete pipeline_8xh100 2>/dev/null || true

# 4. Start the master pipeline script under PM2
echo "🚀 Launching 8x H100 SFT + GRPO master pipeline under PM2..."
"$PM2_BIN" start "$ROOT/run_pipeline_8xh100.sh" \
  --name pipeline_8xh100 \
  --interpreter bash \
  --no-autorestart

echo "--------------------------------------------------------"
echo "✅ PM2 process 'pipeline_8xh100' successfully registered!"
echo "--------------------------------------------------------"
echo "To monitor the real-time logs of your pipeline, run:"
echo "  pm2 logs pipeline_8xh100"
echo ""
echo "To check the process status, run:"
echo "  pm2 status"
echo "--------------------------------------------------------"
