#!/usr/bin/env bash
# collect_grpo_8xh100.sh — Parallelized GRPO rollout collection.
#
# Spawns one policy server per GPU and round-robins planned shards across them.
# NUM_GPUS is auto-detected (override with NUM_GPUS=N).

set -Eeuo pipefail

ROOT="/root/OpenRobot"
LOG="$ROOT/logs/grpo_collect_8xh100.log"
mkdir -p "$ROOT/logs" "$ROOT/tmp"

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"
}

EVAL_ROOT="$ROOT/openroboto-evaluation"
OPENPI_DIR="$EVAL_ROOT/third_party/openpi"
SERVER_PY="$OPENPI_DIR/.venv/bin/python"
CLIENT_PY="$OPENPI_DIR/examples/libero/.venv/bin/python"
LOCAL_PY="${LOCAL_PY:-$ROOT/local-venv/bin/python3}"
[[ -x "$LOCAL_PY" ]] || LOCAL_PY="$(command -v python3)"
LIBERO_PRO="$EVAL_ROOT/third_party/LIBERO-PRO"
LIBERO_PRO_CFG="${LIBERO_CONFIG_PATH:-/root/.cache/libero_pro/config}"

export PATH="${HOME}/.local/bin:/usr/local/bin:${PATH}"
export LD_LIBRARY_PATH="$ROOT/.nvidia-lib:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export OPENPI_DISABLE_TORCH_COMPILE=1
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false

POLICY_DIR="${1:-/root/OpenRobot/tmp/pi05-sft-king-8xh100}"
RD="${2:-/root/OpenRobot/tmp/grpo_rollouts_8xh100/r1}"
PLAN="${3:-/root/OpenRobot/tmp/grpo_plan_8xh100.txt}"
GROUP_SIZE="${GROUP_SIZE:-16}"
INIT_OFFSET="${INIT_OFFSET:-10}"
NUM_GPUS="${NUM_GPUS:-$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)}"
NUM_GPUS="${NUM_GPUS// /}"
MAX_BATCH="${COLLECT_MAX_BATCH:-6}"
SERVER_WAIT_LOOPS="${SERVER_WAIT_LOOPS:-180}"

if [[ ! -f "$PLAN" ]]; then
  log "ERROR: plan file missing: $PLAN"
  exit 1
fi
if [[ ! -x "$SERVER_PY" ]]; then
  log "ERROR: openpi python missing at $SERVER_PY"
  exit 1
fi
if [[ ! -x "$CLIENT_PY" ]]; then
  log "ERROR: LIBERO client python missing at $CLIENT_PY"
  exit 1
fi

log "=== GRPO COLLECT START (${NUM_GPUS} GPUs) ==="
log "Policy directory:  $POLICY_DIR"
log "Output directory:  $RD"
log "Plan file:         $PLAN"
log "Group size:        $GROUP_SIZE"
log "Init offset:       $INIT_OFFSET"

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

log "Starting $NUM_GPUS policy servers on GPUs 0-$((NUM_GPUS-1))..."
for gpu in $(seq 0 $((NUM_GPUS - 1))); do
  port=$((9000 + gpu))
  ( cd "$OPENPI_DIR"
    CUDA_VISIBLE_DEVICES="$gpu" JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 \
    exec "$SERVER_PY" "$EVAL_ROOT/libero_eval/serve_policy_batched.py" \
      --port "$port" --config pi05_libero --dir "$POLICY_DIR" --max-batch "$MAX_BATCH"
  ) > "$ROOT/logs/grpo_server_gpu${gpu}.log" 2>&1 &
  SERVER_PIDS+=("$!")
done

for gpu in $(seq 0 $((NUM_GPUS - 1))); do
  port=$((9000 + gpu))
  log "Waiting for policy server on port :$port to be ready..."
  ready=0
  for _ in $(seq 1 "$SERVER_WAIT_LOOPS"); do
    if "$LOCAL_PY" -c "
import socket,sys
s=socket.socket(); s.settimeout(1)
sys.exit(0 if s.connect_ex(('127.0.0.1',$port))==0 else 1)" 2>/dev/null; then
      log "  server :$port is READY!"
      ready=1
      break
    fi
    if ! kill -0 "${SERVER_PIDS[$gpu]}" 2>/dev/null; then
      log "ERROR: server on port :$port exited early. Logs:"
      cat "$ROOT/logs/grpo_server_gpu${gpu}.log" || true
      exit 1
    fi
    sleep 3
  done
  if [[ "$ready" != "1" ]]; then
    log "ERROR: server on port :$port failed to start. Logs:"
    cat "$ROOT/logs/grpo_server_gpu${gpu}.log" || true
    exit 1
  fi
done

log "Launching parallel GRPO collection shards..."
mkdir -p "$RD"
client_pids=()
i=0

while IFS='|' read -r suite task_id trials; do
  [[ -z "${suite:-}" ]] && continue
  [[ "$suite" == \#* ]] && continue
  gpu=$(( i % NUM_GPUS ))
  port=$((9000 + gpu))
  tag="gpu${gpu}_w${i}"

  log "  shard $tag: $suite t$task_id trials=$trials on port :$port (GPU $gpu)"

  PYTHONPATH="$LIBERO_PRO${PYTHONPATH:+:$PYTHONPATH}" \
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

if [[ "$i" -eq 0 ]]; then
  log "ERROR: plan file contained no shards: $PLAN"
  exit 1
fi

log "Waiting for $i collection shards to finish..."
shard_fail=0
for pid in "${client_pids[@]}"; do
  wait "$pid" || shard_fail=$((shard_fail+1))
done

cleanup_servers
trap - EXIT

if [[ "$shard_fail" -gt 0 ]]; then
  log "ERROR: $shard_fail collection shards failed. Check logs under $ROOT/logs/"
  exit 1
fi

n_kept=$(find "$RD" -name 'ep_*.npz' 2>/dev/null | wc -l)
n_groups=$(cat "$RD"/groups_*.jsonl 2>/dev/null | wc -l || true)
log "SUCCESS: Collected $n_groups groups, kept $n_kept positive-advantage frontier episodes."
