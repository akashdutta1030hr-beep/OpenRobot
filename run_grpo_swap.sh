#!/usr/bin/env bash
# run_grpo_swap.sh — GRPO short-hop from king on libero_10_swap + libero_goal_swap
#
# Idea (matches miner plan):
#   1) Load task defs from LIBERO-Pro benchmark (NOT train.json labels)
#   2) Roll out current policy in MuJoCo; reward = SUCCESS/failure (done)
#   3) Group-relative advantages (GRPO) → weighted demos
#   4) LoRA update from king with KL-style anchoring:
#        - init / ref = king checkpoint
#        - small LR + mix official LIBERO BC (extra_weight on GRPO set)
#   5) Repeat for N rounds
#
# King: kyleab/pi05-scmGbsBoEmiQ @ 09ecbfb798b7ab080fd5f54b60b3830d7e1a52e0
set -euo pipefail

ROOT="/root/OpenRobot"
EVAL="$ROOT/openroboto-evaluation"
OPENPI="$EVAL/third_party/openpi"
OPENPI_PY="$OPENPI/.venv/bin/python"
LIBERO_PY="$OPENPI/examples/libero/.venv/bin/python"
SERVE="$EVAL/libero_eval/serve_policy_batched.py"
CONVERT_JAX="$OPENPI/examples/convert_jax_model_to_pytorch.py"

KING_JAX="${KING_JAX:-$ROOT/cache/pi05_king_current}"
KING_PT="${KING_PT:-$ROOT/tmp/kyleab-scmGbsBoEmiQ-pytorch}"
POLICY_DIR="${POLICY_DIR:-$KING_PT}"
SAVE_ROOT="${SAVE_ROOT:-$ROOT/tmp/pi05-challenger-grpo-swap}"
LOG="$ROOT/logs/grpo_swap.log"

ROUNDS="${ROUNDS:-2}"
GROUP_SIZE="${GROUP_SIZE:-4}"
TRIALS_PER_TASK="${TRIALS_PER_TASK:-3}"
SUITES="${SUITES:-libero_10_swap,libero_goal_swap}"
MAX_GROUPS="${MAX_GROUPS:-0}"
STEPS="${STEPS:-800}"
LR="${LR:-1.5e-4}"
EXTRA_WEIGHT="${EXTRA_WEIGHT:-4.0}"
PORT="${PORT:-9000}"
# Keep official LIBERO in the mix so other suites stay stable (KL/anchor proxy)
SUITE_WEIGHTS="${SUITE_WEIGHTS:-libero_10=2.0,libero_goal=2.0,libero_spatial=1.0,libero_object=1.0}"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }

mkdir -p "$(dirname "$LOG")" "$SAVE_ROOT" "$ROOT/tmp" "$ROOT/logs"

log "=== GRPO SWAP PIPELINE START ==="
log "king_jax=$KING_JAX king_pt=$KING_PT policy=$POLICY_DIR"
log "suites=$SUITES rounds=$ROUNDS group_size=$GROUP_SIZE trials=$TRIALS_PER_TASK"

# ── Preconditions ────────────────────────────────────────────────────────────
if [[ ! -x "$OPENPI_PY" ]]; then
  log "ERROR: openpi venv missing. Run: bash $EVAL/setup.sh"
  exit 1
fi
if [[ ! -x "$LIBERO_PY" ]]; then
  log "ERROR: LIBERO client venv missing. Run: bash $EVAL/setup.sh"
  exit 1
fi

# Convert JAX king → PyTorch if needed
if [[ ! -f "$KING_PT/model.safetensors" ]]; then
  if [[ ! -d "$KING_JAX/params" ]]; then
    log "ERROR: king JAX params missing at $KING_JAX/params — download HF first"
    exit 1
  fi
  log "Converting king JAX → PyTorch: $KING_PT"
  mkdir -p "$KING_PT"
  # Prefer openpi's conversion script when present
  if [[ -f "$CONVERT_JAX" ]]; then
    cd "$OPENPI"
    "$OPENPI_PY" "$CONVERT_JAX" \
      --checkpoint_dir "$KING_JAX" \
      --config_name pi05_libero \
      --output_path "$KING_PT" \
      --precision bfloat16 \
      2>&1 | tee -a "$LOG"
  else
    log "ERROR: missing $CONVERT_JAX"
    exit 1
  fi
  # Copy assets / round_info
  mkdir -p "$KING_PT/assets"
  if [[ -d "$KING_JAX/assets" ]]; then
    cp -a "$KING_JAX/assets/." "$KING_PT/assets/" 2>/dev/null || true
  fi
  if [[ -f "$KING_JAX/round_info.json" ]]; then
    cp "$KING_JAX/round_info.json" "$KING_PT/"
  fi
fi

if [[ ! -f "$POLICY_DIR/model.safetensors" ]]; then
  log "ERROR: policy checkpoint missing model.safetensors at $POLICY_DIR"
  exit 1
fi

# Ensure LIBERO-Pro swap BDDL/init assets + non-interactive config
log "Preparing LIBERO-Pro config + HF assets for: $SUITES"
"$OPENPI_PY" - <<'PY' 2>&1 | tee -a "$LOG"
from pathlib import Path
from huggingface_hub import snapshot_download

pro_cache = Path.home() / ".cache/libero_pro"
repo = Path("/root/OpenRobot/openroboto-evaluation/third_party/LIBERO-PRO/libero/libero")
hf = pro_cache / "hf"
need = ["libero_10_swap", "libero_goal_swap"]
missing = [s for s in need if not (repo / "bddl_files" / s).is_dir() and not (hf / "bddl_files" / s).is_dir()]
if missing:
    print("Downloading zhouxueyang/LIBERO-Pro for", missing, flush=True)
    snapshot_download(repo_id="zhouxueyang/LIBERO-Pro", repo_type="dataset", local_dir=str(hf))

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
    print(s, "bddl", (pro_cache / "bddl_files" / s).is_dir(), "init", (pro_cache / "init_files" / s).is_dir())
print("config", cfg / "config.yaml")
PY

pkill -9 -f "serve_policy_batched.py --port ${PORT}" 2>/dev/null || true
pkill -9 -f 'libero_eval/eval_task.py' 2>/dev/null || true
sleep 2

CURRENT_POLICY="$POLICY_DIR"

for ROUND in $(seq 0 $((ROUNDS - 1))); do
  log "========== GRPO ROUND $ROUND / $((ROUNDS - 1)) =========="
  ROLL_DIR="$ROOT/tmp/grpo_rollouts_r${ROUND}"
  REPO_ID="local/libero_pro_grpo_swap_r${ROUND}"
  SAVE="$SAVE_ROOT/round_${ROUND}"
  CKPT="$ROOT/tmp/robot_train_grpo_r${ROUND}"
  ADAPTER="$CKPT/final_adapters"
  mkdir -p "$ROLL_DIR" "$SAVE" "$CKPT"

  # 1) Serve current policy
  log "[r$ROUND 1/3] Serve policy on :$PORT ← $CURRENT_POLICY"
  cd "$EVAL"
  SERVER_LOG="$ROOT/logs/grpo_server_r${ROUND}.log"
  MUJOCO_GL=egl "$OPENPI_PY" "$SERVE" \
    --port "$PORT" --config pi05_libero --dir "$CURRENT_POLICY" --max-batch 1 \
    > "$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  log "server_pid=$SERVER_PID log=$SERVER_LOG"

  ready=0
  for i in $(seq 1 120); do
    if grep -Eqi "Serving on|server listening|Uvicorn running|Application startup complete" "$SERVER_LOG" 2>/dev/null; then
      ready=1
      log "policy server ready"
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      log "ERROR: policy server died"
      tail -n 60 "$SERVER_LOG" | tee -a "$LOG"
      exit 1
    fi
    sleep 2
  done
  if [[ "$ready" -ne 1 ]]; then
    log "ERROR: policy server not ready in time"
    tail -n 60 "$SERVER_LOG" | tee -a "$LOG"
    kill "$SERVER_PID" 2>/dev/null || true
    exit 1
  fi

  # 2) Collect GRPO groups (MuJoCo reward)
  log "[r$ROUND 2/3] Collect GRPO groups → $ROLL_DIR"
  cd "$ROOT"
  export PYTHONPATH="$EVAL/third_party/LIBERO-PRO${PYTHONPATH:+:$PYTHONPATH}"
  export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$HOME/.cache/libero_pro/config}"
  export MUJOCO_GL=egl
  MAX_G_ARGS=()
  if [[ "$MAX_GROUPS" -gt 0 ]]; then
    MAX_G_ARGS=(--max-groups "$MAX_GROUPS")
  fi
  "$LIBERO_PY" -u "$ROOT/grpo_collect_groups.py" \
    --host localhost --port "$PORT" \
    --suites "$SUITES" \
    --group-size "$GROUP_SIZE" \
    --trials-per-task "$TRIALS_PER_TASK" \
    --out-dir "$ROLL_DIR" \
    "${MAX_G_ARGS[@]}" \
    2>&1 | tee -a "$LOG"

  log "Stopping policy server"
  kill "$SERVER_PID" 2>/dev/null || true
  pkill -9 -f "serve_policy_batched.py --port ${PORT}" 2>/dev/null || true
  sleep 2

  if [[ ! -f "$ROLL_DIR/summary.json" ]]; then
    log "ERROR: missing rollout summary"
    exit 1
  fi
  log "Rollout summary: $(cat "$ROLL_DIR/summary.json")"

  # 3) Build advantage-weighted dataset
  log "[r$ROUND 3/3] Build GRPO LeRobot dataset $REPO_ID"
  set +e
  "$OPENPI_PY" -u "$ROOT/grpo_build_dataset.py" \
    --rollout-dir "$ROLL_DIR" \
    --repo-id "$REPO_ID" \
    --also-keep-successes \
    2>&1 | tee -a "$LOG"
  BUILD_RC=$?
  set -e
  if [[ "$BUILD_RC" -ne 0 ]]; then
    log "WARN: GRPO dataset build failed (rc=$BUILD_RC). Likely zero successes — abort round."
    exit 1
  fi

  # 4) LoRA train from KING (KL anchor) with GRPO mix
  #    Always restart adapters from king so we don't drift far (KL proxy).
  log "[r$ROUND train] LoRA from king + GRPO mix (KL-anchor via king init + official LIBERO)"
  "$OPENPI_PY" -u "$ROOT/fine_tune_lora_v1.py" \
    --base-dir "$KING_PT" \
    --save-dir "$SAVE" \
    --checkpoint-dir "$CKPT" \
    --adapter-dir "$ADAPTER" \
    --steps "$STEPS" \
    --warmup-steps 50 \
    --lr "$LR" \
    --batch-size 8 \
    --checkpoint-steps 400 \
    --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
    --suite-weights "$SUITE_WEIGHTS" \
    --repo-id physical-intelligence/libero \
    --extra-repo-id "$REPO_ID" \
    --extra-weight "$EXTRA_WEIGHT" \
    2>&1 | tee -a "$LOG"

  if [[ ! -f "$SAVE/model.safetensors" ]]; then
    log "ERROR: missing $SAVE/model.safetensors after train"
    exit 1
  fi

  CURRENT_POLICY="$SAVE"
  log "[r$ROUND] challenger ready: $CURRENT_POLICY"
  echo "$CURRENT_POLICY" > "$SAVE_ROOT/latest_policy.txt"
done

# Symlink final
FINAL="$SAVE_ROOT/final"
rm -rf "$FINAL"
ln -sfn "$CURRENT_POLICY" "$FINAL"
log "=== GRPO SWAP PIPELINE DONE ==="
log "final_policy=$CURRENT_POLICY"
log "Run local eval next: openrobot-local-tester/real_eval_runner.py --model $CURRENT_POLICY"
