#!/usr/bin/env bash
# run_hybrid_oracle_pipeline.sh — Dethrone the king by solving imitation holes.
set -euo pipefail

ROOT="/root/OpenRobot"
LOG="$ROOT/logs/hybrid_oracle_pipeline.log"
mkdir -p "$ROOT/logs" "$ROOT/tmp"

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"
}

log "=== Starting Hybrid Oracle & LoRA Fine-Tuning Pipeline ==="

# ── Clean up and release resources ───────────────────────────────────────────
log "Stopping PM2 processes and previous background tasks to free up 100% of GPUs..."
pm2 stop grpo-king-v2 || true
pkill -f "python.*serve_policy_batched" || true
pkill -f "oracle_hybrid_demos" || true
sleep 3

# Double-check that GPUs are empty
log "Current GPU status:"
nvidia-smi

# ── Start Policy Servers in Parallel ─────────────────────────────────────────
EVAL_ROOT="$ROOT/openroboto-evaluation"
OPENPI_DIR="$EVAL_ROOT/third_party/openpi"
SERVER_PY="$OPENPI_DIR/.venv/bin/python"
CLIENT_PY="$OPENPI_DIR/examples/libero/.venv/bin/python"
LOCAL_PY="$ROOT/local-venv/bin/python3"
KING_PT="/root/OpenRobot/tmp/Roboterr__pi05-4xJrD6TomxRp-da71922505cb-pytorch"

log "Starting policy servers on Port 9000 (GPU 0) and Port 9001 (GPU 1) in parallel..."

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

# Start server on GPU 0
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 OPENPI_DISABLE_TORCH_COMPILE=1 \
"$SERVER_PY" "$EVAL_ROOT/libero_eval/serve_policy_batched.py" \
  --port 9000 --config pi05_libero --dir "$KING_PT" --max-batch 2 > "$ROOT/logs/oracle_server_gpu0.log" 2>&1 &
SERVER_PIDS+=("$!")

# Start server on GPU 1
CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 OPENPI_DISABLE_TORCH_COMPILE=1 \
"$SERVER_PY" "$EVAL_ROOT/libero_eval/serve_policy_batched.py" \
  --port 9001 --config pi05_libero --dir "$KING_PT" --max-batch 2 > "$ROOT/logs/oracle_server_gpu1.log" 2>&1 &
SERVER_PIDS+=("$!")

# Wait for both servers to come online
for port in 9000 9001; do
  log "Waiting for policy server on port :$port to be ready..."
  ready=0
  for _ in $(seq 1 120); do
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
    cat "$ROOT/logs/oracle_server_gpu$((port-9000)).log"
    exit 1
  fi
done

# ── Generate Hybrid Oracle Repair Demos ──────────────────────────────────────
OUT_DIR="$ROOT/tmp/oracle_demos"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

log "Launching parallel Hybrid Oracle collection shards..."

CLIENT_PIDS=()

# Shard 0 (GPU 0): spatial_swap (t2, t3, t4, t6) & goal_swap (t2, t3, t4, t6)
log "  Shard 0: Collecting spatial_swap (t2,t3,t4,t6) and goal_swap (t2,t3,t4,t6) using port 9000..."
PYTHONPATH="$EVAL_ROOT/third_party/LIBERO-PRO" \
LIBERO_CONFIG_PATH="/root/.cache/libero_pro/config" \
MUJOCO_GL="egl" \
MUJOCO_EGL_DEVICE_ID=0 \
"$CLIENT_PY" "$ROOT/oracle_hybrid_demos.py" \
  --host 127.0.0.1 --port 9000 \
  --suites libero_spatial_swap,libero_goal_swap \
  --task-ids 2,3,4,6 \
  --episodes 20 --init-offset 10 \
  --shard-tag gpu0 \
  --out-dir "$OUT_DIR" > "$ROOT/logs/oracle_client_gpu0.log" 2>&1 &
CLIENT_PIDS+=("$!")

# Shard 1 (GPU 1): 10_swap (t1, t8, t9) & goal_swap (t1, t8, t9)
log "  Shard 1: Collecting 10_swap (t1,t8,t9) and goal_swap (t1,t8,t9) using port 9001..."
PYTHONPATH="$EVAL_ROOT/third_party/LIBERO-PRO" \
LIBERO_CONFIG_PATH="/root/.cache/libero_pro/config" \
MUJOCO_GL="egl" \
MUJOCO_EGL_DEVICE_ID=1 \
"$CLIENT_PY" "$ROOT/oracle_hybrid_demos.py" \
  --host 127.0.0.1 --port 9001 \
  --suites libero_10_swap,libero_goal_swap \
  --task-ids 1,8,9 \
  --episodes 20 --init-offset 10 \
  --shard-tag gpu1 \
  --out-dir "$OUT_DIR" > "$ROOT/logs/oracle_client_gpu1.log" 2>&1 &
CLIENT_PIDS+=("$!")

# Wait for both shards to complete
log "Waiting for oracle collection shards to finish..."
shard_fail=0
for pid in "${CLIENT_PIDS[@]}"; do
  wait "$pid" || shard_fail=$((shard_fail+1))
done

# Terminate policy servers to reclaim GPU memory
cleanup_servers
trap - EXIT

if [[ "$shard_fail" -gt 0 ]]; then
  log "ERROR: Oracle collection failed (non-zero exits detected). Check logs under /root/OpenRobot/logs/"
  exit 1
fi

n_oracle=$(find "$OUT_DIR" -name 'ep_*.npz' | wc -l)
log "SUCCESS: Generated $n_oracle clean hybrid oracle episodes."

# ── Build the LeRobot Dataset ────────────────────────────────────────────────
log "Building LeRobot dataset from collected oracle demos..."

/root/OpenRobot/openroboto-evaluation/third_party/openpi/.venv/bin/python \
  "$ROOT/grpo_build_dataset.py" \
  --rollout-dir "$OUT_DIR" \
  --repo-id local/libero_pro_hybrid_oracle \
  --max-episodes 200 \
  --max-copies 1 \
  --prune-converted

log "SUCCESS: LeRobot dataset built."

# ── Run LoRA Fine-Tuning ─────────────────────────────────────────────────────
log "Starting LoRA fine-tuning using our grpo_frontier preset, anchored by official LIBERO..."

# We target GPU 0 for the single-GPU training job to utilize its full capability.
CUDA_VISIBLE_DEVICES=0 \
"$LOCAL_PY" "$ROOT/fine_tune_lora_pipeline.py" \
  --preset grpo_frontier \
  --extra-repo-id local/libero_pro_hybrid_oracle \
  --extra-weight 4.0 \
  --steps 1000 \
  --lr 5e-5 \
  --eval \
  --force

log "=== Pipeline execution finished successfully! ==="
