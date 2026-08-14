#!/usr/bin/env bash
# run_swap_distill_auto.sh — beat the king by fixing the double-counted swap cells.
#
# Why this pipeline exists
# ------------------------
# benchmark_worker/scoring.py:120-155 collapses the 16 LIBERO-Pro runtime suites
# into six EQUALLY-WEIGHTED report records: the four base envs (each the mean of
# its object/swap/lan/task variants) PLUS libero_object_swap and
# libero_spatial_swap a second time as standalone records. So:
#
#   libero_spatial_swap  weight 5/24 = 20.8% of total
#   libero_object_swap   weight 5/24 = 20.8% of total
#   every other cell     weight 1/24 =  4.2% of total
#
# King (local eval 0.8258) sits at spatial_swap=0.79 — 21 points of headroom on
# the single most valuable cell on the board. Moving it to ~0.90 is worth
# +0.023 total, which alone is very nearly the +2% dethrone margin.
#
# The previous attempt (run_roboterr_holes_auto.sh) trained on vanilla LIBERO,
# which contains no Pro perturbations at all, at 2000 steps / 1.5e-4. It lost
# 0.13 on spatial_swap — that one cell was 48% of its total 5.6-point drop.
#
# So: self-distill. Roll the king out on the *_swap suites, keep only the
# successful episodes, and LoRA-train the king on its own on-policy successes
# in the perturbed distribution. Gently.
#
# Init states are split so the local score stays honest: collection uses states
# 10..49 (--init-offset 10), local eval scores states 0..9.
#
# Stages (resume with FROM=<stage>):
#   collect  → convert → train → gate → eval → soup → upload
set -Eeuo pipefail

ROOT=/root/OpenRobot
RUN_NAME="${RUN_NAME:-swap-distill-v1}"
KING_PT="${KING_PT:-$ROOT/tmp/Roboterr__pi05-4xJrD6TomxRp-da71922505cb-pytorch}"
BAR="${BAR:-0.8498}"
SOUP_MIN="${SOUP_MIN:-0.83}"
ALPHA="${ALPHA:-0.20}"
FROM="${FROM:-collect}"

RAW="$ROOT/tmp/swap_demos_raw"
REPO_ID="${REPO_ID:-local/libero_pro_swap_success}"
SAVE="$ROOT/tmp/pi05-challenger-$RUN_NAME"
CKPT="$ROOT/tmp/robot_train_$RUN_NAME"
SOUP="$ROOT/tmp/pi05-soup-$RUN_NAME-a20"
LOG="$ROOT/logs/swap_distill_auto.log"
STATUS="$ROOT/tmp/swap_distill_status.json"
KING_SUMMARY="$ROOT/eval_archive/summary_pi05_king_current_libero_pro_20260812T010159Z.json"

EVAL_ROOT="$ROOT/openroboto-evaluation"
OPENPI_DIR="$EVAL_ROOT/third_party/openpi"
SERVER_PY="$OPENPI_DIR/.venv/bin/python"
CLIENT_PY="$OPENPI_DIR/examples/libero/.venv/bin/python"
LOCAL_PY="$ROOT/local-venv/bin/python3"
LIBERO_PRO="$EVAL_ROOT/third_party/LIBERO-PRO"
LIBERO_PRO_CFG=/root/.cache/libero_pro/config

export PATH="${HOME}/.local/bin:/usr/local/bin:${PATH}"
export LD_LIBRARY_PATH="$ROOT/.nvidia-lib:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export OPENPI_DISABLE_TORCH_COMPILE="${OPENPI_DISABLE_TORCH_COMPILE:-1}"

mkdir -p "$ROOT/logs" "$ROOT/tmp"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }
status() { printf '%s\n' "$1" > "$STATUS"; }

# Load HF token from miner yaml without printing it
if [[ -z "${HF_TOKEN:-}" && -f "$ROOT/miner_aiu22.yaml" ]]; then
  HF_TOKEN="$(awk '/^[[:space:]]*token:/{print $2; exit}' "$ROOT/miner_aiu22.yaml")"
  export HF_TOKEN
fi
export HF_USER="${HF_USER:-joseneto023dev}"

SERVER_PIDS=()
cleanup() {
  for pid in "${SERVER_PIDS[@]:-}"; do
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT

stage_index() {
  case "$1" in
    collect) echo 0 ;; convert) echo 1 ;; train) echo 2 ;; gate) echo 3 ;;
    eval)    echo 4 ;; soup)    echo 5 ;; upload) echo 6 ;;
    *) echo "unknown stage: $1" >&2; exit 2 ;;
  esac
}
FROM_IDX="$(stage_index "$FROM")"
should_run() { [[ "$(stage_index "$1")" -ge "$FROM_IDX" ]]; }

log "=== swap-distill pipeline start (run=$RUN_NAME from=$FROM bar=$BAR) ==="
log "king: $KING_PT"

# ── preflight ────────────────────────────────────────────────────────────────
[[ -f "$KING_PT/model.safetensors" ]] || { log "ERROR: king checkpoint missing at $KING_PT"; exit 1; }
[[ -x "$CLIENT_PY" ]] || { log "ERROR: LIBERO client venv missing at $CLIENT_PY"; exit 1; }
avail_gib=$(( $(df -Pk / | awk 'NR==2{print $4}') / 1024 / 1024 ))
log "disk free: ${avail_gib} GiB"
if [[ "$avail_gib" -lt 18 ]]; then
  log "ERROR: need >=18 GiB free (demos + dataset + exported model); have ${avail_gib} GiB"
  exit 1
fi

# ── 1) collect king swap demos ───────────────────────────────────────────────
# Shard plan: "suite|task_ids|target_successes", 6 shards per GPU.
# Episode budget follows leverage, not headroom alone: spatial_swap is worth 5x
# per point, and libero_10_swap only succeeds ~24% of the time so it needs the
# most attempts per usable demo.
# Sharding is TASK-AWARE, from the king's measured per-task rates:
#   spatial_swap  t0:1.0 t1:0.8 t2:1.0 t3:0.3 t4:0.9 t5:1.0 t6:0.2 t7:0.8 t8:1.0 t9:0.9
#   object_swap   t0:1.0 t1:1.0 t2:1.0 t3:0.9 t4:1.0 t5:0.8 t6:0.9 t7:1.0 t8:1.0 t9:1.0
#   goal_swap     t0:0.0 t1:0.6 t2:0.7 t3:1.0 t4:1.0 t5:0.0 t6:0.2 t7:0.8 t8:1.0 t9:0.9
#   10_swap       t0:0.2 t1:0.4 t2:0.0 t3:0.0 t4:0.1 t5:1.0 t6:0.0 t7:0.7 t8:0.0 t9:0.0
#
# Two rules, both learned the hard way in round 1:
#  1. NEVER assign a 0.0 task. Rejection sampling has nothing to filter — a shard
#     on goal_swap t0/t5 or 10_swap t2/t3/t6/t8/t9 burns hours for zero demos.
#  2. Spend on mid-range tasks (0.2-0.9). A task at 1.0 has no headroom left, so
#     its demos are only an anchor; a task at 0.3 is where the score actually is.
# spatial_swap t3/t6 get dedicated shards: they hold most of the recoverable
# points in the highest-weighted cell on the board.
SHARDS=(
  "libero_spatial_swap|3|15"
  "libero_spatial_swap|6|15"
  "libero_spatial_swap|1,7|30"
  "libero_spatial_swap|4,9|30"
  "libero_spatial_swap|0,2|25"
  "libero_spatial_swap|5,8|25"
  "libero_object_swap|3,5,6|20"
  "libero_goal_swap|1,2,6|25"
  "libero_goal_swap|3,4,7,8,9|30"
  "libero_10_swap|0,1|15"
  "libero_10_swap|4,5|15"
  "libero_10_swap|7|15"
)

start_king_servers() {
  for gpu in 0 1; do
    port=$((9000 + gpu))
    slog="$ROOT/logs/swap_server_gpu${gpu}.log"
    log "starting king policy server gpu=$gpu port=$port"
    (
      cd "$OPENPI_DIR"
      CUDA_VISIBLE_DEVICES="$gpu" \
      JAX_PLATFORMS=cpu \
      XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 \
      exec "$SERVER_PY" "$EVAL_ROOT/libero_eval/serve_policy_batched.py" \
        --port "$port" --config pi05_libero --dir "$KING_PT" --max-batch 6
    ) > "$slog" 2>&1 &
    SERVER_PIDS+=("$!")
  done

  log "waiting for policy servers to load the king (up to 15 min)"
  for port in 9000 9001; do
    for _ in $(seq 1 180); do
      if "$LOCAL_PY" -c "
import socket,sys
s=socket.socket()
s.settimeout(1)
sys.exit(0 if s.connect_ex(('127.0.0.1',$port))==0 else 1)
" 2>/dev/null; then
        log "  server on :$port ready"
        break
      fi
      sleep 5
    done
  done
}

if should_run collect; then
  status "{\"stage\":\"collect\",\"run\":\"$RUN_NAME\"}"
  log "[1/7] collecting king swap demos → $RAW"
  mkdir -p "$RAW"
  start_king_servers

  pids=()
  for i in "${!SHARDS[@]}"; do
    IFS='|' read -r suite tasks target <<< "${SHARDS[$i]}"
    gpu=$(( i < 6 ? 0 : 1 ))
    port=$((9000 + gpu))
    # ROUND keeps filenames unique across re-runs — ep_idx restarts at 0 each
    # time, so a repeated tag would overwrite the previous round's demos.
    tag="${ROUND:-r1}g${gpu}w${i}"
    wlog="$ROOT/logs/swap_collect_${tag}.log"
    log "  shard $tag: $suite tasks=$tasks target=$target gpu=$gpu"
    PYTHONPATH="$LIBERO_PRO" \
    LIBERO_CONFIG_PATH="$LIBERO_PRO_CFG" \
    MUJOCO_EGL_DEVICE_ID="$gpu" \
    "$CLIENT_PY" "$ROOT/collect_king_swap_demos.py" \
      --host 127.0.0.1 --port "$port" \
      --suites "$suite" --task-ids "$tasks" \
      --trials 40 --init-offset 10 \
      --target-successes "$target" \
      --shard-tag "$tag" \
      --out-dir "$RAW" > "$wlog" 2>&1 &
    pids+=("$!")
  done

  fail=0
  for pid in "${pids[@]}"; do wait "$pid" || fail=$((fail+1)); done
  cleanup; SERVER_PIDS=()
  n_eps=$(find "$RAW" -name 'ep_*.npz' | wc -l)
  log "collection done: $n_eps episodes ($fail shard(s) exited nonzero)"
  [[ "$n_eps" -ge 80 ]] || { log "ERROR: only $n_eps demos — too few to train on"; exit 1; }
  "$LOCAL_PY" - "$RAW" <<'PY' | tee -a "$LOG"
import pathlib, sys, collections
raw = pathlib.Path(sys.argv[1])
c = collections.Counter()
for f in raw.glob("ep_*.npz"):
    parts = f.stem.split("_")
    c["_".join(parts[2:-2])] += 1
for k, v in sorted(c.items()):
    print(f"  demos {k}: {v}")
PY
fi

# ── 2) convert → LeRobot ─────────────────────────────────────────────────────
if should_run convert; then
  status "{\"stage\":\"convert\",\"repo_id\":\"$REPO_ID\"}"
  log "[2/7] converting demos → LeRobot dataset $REPO_ID"
  n_raw=$(find "$RAW" -name 'ep_*.npz' | wc -l)
  "$SERVER_PY" "$ROOT/convert_swap_demos_to_lerobot.py" \
    --raw-dir "$RAW" --repo-id "$REPO_ID" 2>&1 | tail -20 | tee -a "$LOG"

  # Verify the dataset holds every episode before touching the raw npz.
  DS_DIR="/root/.cache/huggingface/lerobot/$REPO_ID"
  n_conv=$("$LOCAL_PY" -c "
import json,sys
try:
    print(json.load(open('$DS_DIR/meta/info.json'))['total_episodes'])
except Exception:
    print(-1)")
  log "converted episodes: $n_conv (raw: $n_raw)"
  if [[ "${KEEP_RAW:-0}" == "1" ]]; then
    log "KEEP_RAW=1 — keeping $RAW"
  elif [[ "$n_conv" -ge "$n_raw" && "$n_conv" -gt 0 ]]; then
    # Raw npz are only needed to re-convert; training reads the LeRobot dataset.
    # Peak disk with raw + dataset + challenger + soup all live would overflow.
    raw_sz=$(du -sh "$RAW" | cut -f1)
    rm -rf "$RAW"
    log "pruned raw demos ($raw_sz) — dataset verified at $DS_DIR"
  else
    log "WARNING: converted ($n_conv) < raw ($n_raw) — keeping $RAW for inspection"
  fi
fi

# ── 3) gentle LoRA train from king ───────────────────────────────────────────
if should_run train; then
  status "{\"stage\":\"train\",\"save\":\"$SAVE\"}"
  log "[3/7] LoRA self-distill from king (preset swap_distill, extra-weight 2.0)"
  rm -rf "$SAVE"
  HF_HUB_OFFLINE=1 "$LOCAL_PY" "$ROOT/fine_tune_lora_pipeline.py" \
    --king "$KING_PT" \
    --preset swap_distill \
    --run-name "$RUN_NAME" \
    --save-dir "$SAVE" \
    --checkpoint-dir "$CKPT" \
    --extra-repo-id "$REPO_ID" \
    --extra-weight 2.0 \
    --force 2>&1 | tee -a "$LOG"
  [[ -f "$SAVE/model.safetensors" ]] || { log "ERROR: train produced no $SAVE/model.safetensors"; exit 1; }
fi

# ── 4) cheap gate: score only the two 20.8% cells ────────────────────────────
# 200 episodes (~1h) instead of 1800 (~14h). Projects the total by substituting
# the two measured swap cells into the king's other 14 cells; if that projection
# cannot reach the bar, the full eval is not worth the GPU-days.
# Name must contain "libero_pro" and "challenger" so live_score_watch.py mirrors
# it onto the local eval dashboard (live_eval_score.py:63-85).
GATE_DIR="$ROOT/tmp/real_eval_runs/pi05-challenger-${RUN_NAME}-gate_libero_pro_swapcells"
if should_run gate; then
  status "{\"stage\":\"gate\",\"dir\":\"$GATE_DIR\"}"
  log "[4/7] gate eval on libero_spatial_swap + libero_object_swap"
  rm -rf "$GATE_DIR"; mkdir -p "$GATE_DIR"
  ( cd "$EVAL_ROOT" && uv run libero_eval/run_eval.py \
      --model "$SAVE" --commit-id local --benchmark libero_pro \
      --suites libero_spatial_swap,libero_object_swap \
      --num-trials 10 --gpus 0,1 --workers-per-gpu 6 \
      --server-impl batched --max-batch 4 --save-videos 0 \
      --output-dir "$GATE_DIR" ) 2>&1 | tail -30 | tee -a "$LOG"

  GATE_OK=$("$LOCAL_PY" - "$GATE_DIR/summary.json" "$KING_SUMMARY" "$BAR" <<'PY'
import json, sys
gate, king_path, bar = sys.argv[1], sys.argv[2], float(sys.argv[3])
try:
    g = json.load(open(gate))["suites"]
    k = json.load(open(king_path))["suites"]
except Exception as e:
    print(f"GATE_ERROR {e}", file=sys.stderr); print("skip"); raise SystemExit(0)

def rate(d, name):
    v = d.get(name, {}).get("success_rate")
    return None if v is None else float(v)

# Measured cells override the king's; everything else is assumed unchanged.
cells = {n: rate(k, n) for n in k}
for n in ("libero_spatial_swap", "libero_object_swap"):
    r = rate(g, n)
    if r is not None:
        cells[n] = r

dims = ("object", "swap", "lan", "task")
bases = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
envs = [sum(cells[f"{b}_{d}"] for d in dims) / 4 for b in bases]
envs += [cells["libero_object_swap"], cells["libero_spatial_swap"]]
proj = sum(envs) / 6

print(f"spatial_swap {rate(k,'libero_spatial_swap'):.3f} -> {cells['libero_spatial_swap']:.3f}", file=sys.stderr)
print(f"object_swap  {rate(k,'libero_object_swap'):.3f} -> {cells['libero_object_swap']:.3f}", file=sys.stderr)
print(f"projected total {proj:.4f}  bar {bar:.4f}", file=sys.stderr)
# Allow a little slack: the other 14 cells can drift up as well as down.
print("go" if proj >= bar - 0.015 else "stop")
PY
) || GATE_OK="skip"
  log "gate verdict: $GATE_OK"
  if [[ "$GATE_OK" == "stop" ]]; then
    status "{\"stage\":\"gate_failed\",\"note\":\"projected total below bar; full eval skipped\"}"
    log "GATE FAILED — projected total cannot reach $BAR. Stopping before the 14h full eval."
    log "Next lever: raise --extra-weight / add spatial_swap demos, or try an earlier checkpoint in $CKPT"
    exit 0
  fi
fi

# ── 5) full 16-suite eval ────────────────────────────────────────────────────
eval_model() {
  local dir="$1" label="$2"
  log "  real eval ($label): $dir"
  "$LOCAL_PY" "$ROOT/openrobot-local-tester/real_eval_runner.py" \
    --model "$dir" \
    --benchmark libero_pro_custom_1 \
    --num-trials 10 \
    --gpus 0,1 \
    --workers-per-gpu 6 \
    --server-impl batched \
    --max-batch 4 \
    --save-videos 0 \
    --results-json "$dir/real_eval_results.json" 2>&1 | tail -40 | tee -a "$LOG"
}
read_score() { "$LOCAL_PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['total_score'])" "$1"; }

BEST_DIR="$SAVE"
if should_run eval; then
  status "{\"stage\":\"eval\",\"dir\":\"$SAVE\"}"
  log "[5/7] full libero_pro_custom_1 eval"
  eval_model "$SAVE" "swap-distill"
fi
BEST_SCORE="$(read_score "$SAVE/real_eval_results.json")"
log "swap-distill local score = $BEST_SCORE (bar $BAR)"

# ── 6) soup with king if close but short ─────────────────────────────────────
if should_run soup; then
  if "$LOCAL_PY" -c "
import sys
s,bar,lo = float('$BEST_SCORE'), float('$BAR'), float('$SOUP_MIN')
sys.exit(0 if lo <= s < bar else 1)"; then
    status "{\"stage\":\"soup\",\"score\":$BEST_SCORE,\"alpha\":$ALPHA}"
    log "[6/7] score in [$SOUP_MIN,$BAR) — selective soup with king at α=$ALPHA"
    soup_avail=$(( $(df -Pk / | awk 'NR==2{print $4}') / 1024 / 1024 ))
    if [[ "$soup_avail" -lt 9 ]]; then
      log "ERROR: soup needs ~8 GiB for a second checkpoint; only ${soup_avail} GiB free."
      log "Free space and resume with: FROM=soup pm2 restart swap-distill"
      exit 1
    fi
    rm -rf "$SOUP"
    "$SERVER_PY" -u "$ROOT/merge_checkpoints_selective.py" \
      --king "$KING_PT" --challenger "$SAVE" --output "$SOUP" --alpha "$ALPHA" 2>&1 | tee -a "$LOG"
    eval_model "$SOUP" "soup-a20"
    SOUP_SCORE="$(read_score "$SOUP/real_eval_results.json")"
    log "soup score = $SOUP_SCORE"
    if "$LOCAL_PY" -c "import sys; sys.exit(0 if float('$SOUP_SCORE') > float('$BEST_SCORE') else 1)"; then
      BEST_DIR="$SOUP"; BEST_SCORE="$SOUP_SCORE"
    fi
  else
    log "[6/7] soup skipped (score $BEST_SCORE not in [$SOUP_MIN,$BAR))"
  fi
fi

log "BEST dir=$BEST_DIR score=$BEST_SCORE"

# ── 7) upload + submit only if the bar is cleared ────────────────────────────
if should_run upload; then
  if "$LOCAL_PY" -c "import sys; sys.exit(0 if float('$BEST_SCORE') >= float('$BAR') else 1)"; then
    status "{\"stage\":\"upload\",\"dir\":\"$BEST_DIR\",\"score\":$BEST_SCORE}"
    log "[7/7] CLEARS BAR — uploading $BEST_DIR"
    bash "$ROOT/upload_pipeline.sh" \
      --model "$BEST_DIR" \
      --hf-user "$HF_USER" \
      --hotkey-ss58 5GbMw1L3y1zPhHKNgd8bsmnVhCKbqDPp5nr86YM1X5xNCoQZ \
      --write-submit --hotkey-name aiu22 2>&1 | tee -a "$LOG"
  else
    status "{\"stage\":\"done_below_bar\",\"best_dir\":\"$BEST_DIR\",\"best_score\":$BEST_SCORE,\"bar\":$BAR}"
    log "BELOW BAR ($BEST_SCORE < $BAR) — no upload, no submit"
  fi
fi

status "{\"stage\":\"finished\",\"best_dir\":\"$BEST_DIR\",\"best_score\":$BEST_SCORE,\"bar\":$BAR}"
log "=== PIPELINE FINISHED best=$BEST_SCORE dir=$BEST_DIR ==="
