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

# Host may only ship Mesa's EGL ICD (1 device). Point glvnd at a local NVIDIA
# ICD so MUJOCO_EGL_DEVICE_ID=0..N-1 actually maps onto the H100/H200s.
EGL_VENDOR_DIR="$ROOT/tmp/egl_vendor.d"
mkdir -p "$EGL_VENDOR_DIR"
cat > "$EGL_VENDOR_DIR/10_nvidia.json" <<'EOF'
{
    "file_format_version" : "1.0.0",
    "ICD" : {
        "library_path" : "libEGL_nvidia.so.0"
    }
}
EOF
if [[ -f /usr/share/glvnd/egl_vendor.d/50_mesa.json ]]; then
  cp -f /usr/share/glvnd/egl_vendor.d/50_mesa.json "$EGL_VENDOR_DIR/50_mesa.json"
fi
export __EGL_VENDOR_LIBRARY_DIRS="$EGL_VENDOR_DIR"

# LIBERO-PRO's __init__ prompts interactively (and races on mkdir) when
# config.yaml is missing. Seed it once before launching parallel shards.
log "Preparing LIBERO-Pro config + swap BDDL/init assets..."
"$SERVER_PY" - <<'PY' 2>&1 | tee -a "$LOG"
from pathlib import Path

pro_cache = Path.home() / ".cache/libero_pro"
repo = Path("/root/OpenRobot/openroboto-evaluation/third_party/LIBERO-PRO/libero/libero")
hf = pro_cache / "hf"
need = ["libero_10_swap", "libero_goal_swap", "libero_spatial_swap"]
missing = [
    s for s in need
    if not (repo / "bddl_files" / s).is_dir() and not (hf / "bddl_files" / s).is_dir()
]
if missing:
    from huggingface_hub import snapshot_download
    print("Downloading zhouxueyang/LIBERO-Pro for", missing, flush=True)
    snapshot_download(
        repo_id="zhouxueyang/LIBERO-Pro",
        repo_type="dataset",
        local_dir=str(hf),
    )

for name in ("bddl_files", "init_files"):
    root = pro_cache / name
    root.mkdir(parents=True, exist_ok=True)
    for entry in list(root.iterdir()):
        if entry.is_symlink():
            entry.unlink()
    for src in (repo / name, hf / name):
        if not src.is_dir():
            continue
        for suite_dir in src.iterdir():
            if not suite_dir.is_dir():
                continue
            link = root / suite_dir.name
            if link.is_symlink():
                link.unlink()
            if not link.exists():
                link.symlink_to(suite_dir)

cfg = pro_cache / "config"
cfg.mkdir(parents=True, exist_ok=True)
datasets = pro_cache / "datasets"
datasets.mkdir(parents=True, exist_ok=True)
(cfg / "config.yaml").write_text(
    f"assets: {repo / 'assets'}\n"
    f"bddl_files: {pro_cache / 'bddl_files'}\n"
    f"benchmark_root: {repo}\n"
    f"datasets: {datasets}\n"
    f"init_states: {pro_cache / 'init_files'}\n"
)
for s in need:
    print(
        s,
        "bddl", (pro_cache / "bddl_files" / s).is_dir(),
        "init", (pro_cache / "init_files" / s).is_dir(),
        flush=True,
    )
print("config", cfg / "config.yaml", flush=True)
PY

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

  # Do not set CUDA_VISIBLE_DEVICES on clients: robosuite then requires
  # MUJOCO_EGL_DEVICE_ID ∈ CUDA_VISIBLE_DEVICES as a string substring, which
  # fights single-GPU remapping. With the local NVIDIA EGL ICD above, pin the
  # physical EGL device directly.
  PYTHONPATH="$LIBERO_PRO${PYTHONPATH:+:$PYTHONPATH}" \
  LIBERO_CONFIG_PATH="$LIBERO_PRO_CFG" \
  __EGL_VENDOR_LIBRARY_DIRS="$EGL_VENDOR_DIR" \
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
