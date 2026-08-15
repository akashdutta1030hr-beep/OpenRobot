#!/usr/bin/env bash
"""
collect_grpo_8xh100.sh — Parallelized GRPO Rollout Collection on 8x H100 (80GB).

Spawns 8 parallel policy servers on ports 9000-9007 (GPUs 0-7) and round-robins
the planned shards from grpo_plan_shards.py across all 8 GPUs in parallel.
"""

set -Eeuo pipefail

ROOT="/root/OpenRobot"
LOG="$ROOT/logs/grpo_collect_8xh100.log"
mkdir -p "$ROOT/logs" "$ROOT/tmp"

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"
}

# Paths
EVAL_ROOT="$ROOT/openroboto-evaluation"
OPENPI_DIR="$EVAL_ROOT/third_party/openpi"
SERVER_PY="$OPENPI_DIR/.venv/bin/python"
CLIENT_PY="$OPENPI_DIR/examples/libero/.venv/bin/python"
LOCAL_PY="$ROOT/local-venv/bin/python3"
LIBERO_PRO="$EVAL_ROOT/third_party/LIBERO-PRO"
LIBERO_PRO_CFG="/root/.cache/libero_pro/config"

export PATH="${HOME}/.local/bin:/usr/local/bin:${PATH}"
export LD_LIBRARY_PATH="$ROOT/.nvidia-lib:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export OPENPI_DISABLE_TORCH_COMPILE=1

# Arguments
POLICY_DIR="${1:-/root/OpenRobot/tmp/pi05-sft-king-8xh100}"
RD="${2:-/root/OpenRobot/tmp/grpo_rollouts_8xh100/r1}"
PLAN="${3:-/root/OpenRobot/tmp/grpo_plan_grpo-king-v2.txt}"
GROUP_SIZE="${GROUP_SIZE:-16}"
INIT_OFFSET="${INIT_OFFSET:-10}"

log "=== 8x H100 GRPO COLLECT START ==="
log "Policy directory:  $POLICY_DIR"
log "Output directory:  $RD"
log "Plan file:         $PLAN"
log "Group size:        $GROUP_SIZE"
log "Init offset:       $INIT_OFFSET"

# Clean up any leftover servers
log "Cleaning up previous policy servers..."
pkill -9 -f 'serve_policy_batched.py --port 900' || true
sleep 2

SERVER_PIDS=()
cleanup_servers() {
  log "Cleaning up and shutting down policy servers..."
  for pid in "${SERVER_PIDS[@]:-}"; do
    if [[ -n "$pid" ]]; then
      kill -9 "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup_servers EXIT

# 1. Start 8 Parallel Policy Servers (GPUs 0-7)
log "Starting 8 policy servers on GPUs 0-7 in parallel..."
for gpu in {0..7}; do
  port=$((9000 + gpu))
  ( cd "$OPENPI_DIR"
    CUDA_VISIBLE_DEVICES="$gpu" JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 \
    exec "$SERVER_PY" "$EVAL_ROOT/libero_eval/serve_policy_batched.py" \
      --port "$port" --config pi05_libero --dir "$POLICY_DIR" --max-batch 6
  ) > "$ROOT/logs/grpo_server_gpu${gpu}.log" 2>&1 &
  SERVER_PIDS+=("$!")
done

# Wait for all 8 servers to come online
for gpu in {0..7}; do
  port=$((9000 + gpu))
  log "Waiting for policy server on port :$port to be ready..."
  ready=0
  for _ in $(seq 1 180); do
    if "$LOCAL_PY" -c "
import socket,sys
s=socket.socket(); s.settimeout(1)
sys.exit(0 if s.connect_ex(('127.0.0.1',$port))==0 else 1)" 2>/dev/null; then
      log "  server :$port is READY!"
      ready=1
      break
    fi
    sleep 3
  done
  if [[ "$ready" != "1" ]]; then
    log "ERROR: server on port :$port failed to start. Logs:"
    cat "$ROOT/logs/grpo_server_gpu${gpu}.log"
    exit 1
  fi
done

# 2. Round-Robin planned shards across all 8 GPUs
log "Launching parallel GRPO collection shards..."
mkdir -p "$RD"
client_pids=()
i=0

while IFS='|' read -r suite task_id trials; do
  [[ -z "${suite:-}" ]] && continue
  gpu=$(( i % 8 ))
  port=$((9000 + gpu))
  tag="gpu${gpu}_w${i}"
  
  log "  shard $tag: $suite t$task_id trials=$trials on port :$port (GPU $gpu)"
  
  PYTHONPATH="$LIBERO_PRO" \
  LIBERO_CONFIG_PATH="$LIBERO_PRO_CFG" \
  MUJOCO_EGL_DEVICE_ID="$gpu" \
  "$CLIENT_PY" "$ROOT/grpo_collect_groups.py" \
    --host 127.0.0.1 --port "$port" \
    --suites "$suite" --task-ids "$task_id" \
    --group-size "$GROUP_SIZE" \
    --trials-per-task "$trials" \
    --init-offset "$INIT_OFFSET" \
    --shard-tag "$tag" \
    --out-dir "$RD" > "$ROOT/logs/grpo_collect_${tag}.log" 2>&1 < /dev/null &
  
  client_pids+=("$!")
  i=$((i+1))
done < "$PLAN"

# Wait for all collection shards to complete
log "Waiting for all collection shards to finish..."
shard_fail=0
for pid in "${client_pids[@]}"; do
  wait "$pid" || shard_fail=$((shard_fail+1))
done

# Shut down policy servers to reclaim GPU memory
cleanup_servers
trap - EXIT

if [[ "$shard_fail" -gt 0 ]]; then
  log "ERROR: $shard_fail collection shards failed. Check logs under /root/OpenRobot/logs/"
  exit 1
fi

n_kept=$(find "$RD" -name 'ep_*.npz' | wc -l)
n_groups=$(cat "$RD"/groups_*.jsonl 2>/dev/null | wc -l)
log "SUCCESS: Collected $n_groups groups, kept $n_kept positive-advantage frontier episodes."
