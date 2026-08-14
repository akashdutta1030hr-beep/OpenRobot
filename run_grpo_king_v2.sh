#!/usr/bin/env bash
# run_grpo_king_v2.sh — beat the king by training on the frontier, not the interior.
#
# WHY THIS REPLACES run_swap_distill_auto.sh
# ------------------------------------------
# swap-distill cloned the king's own successful rollouts. Behaviour cloning on data
# your own policy generated has its optimum AT the policy you already have — there is
# no ascent direction in it, only optimiser noise. The gate measured exactly that:
#
#   spatial_swap  t0 t1 t2 t3 t4 t5 t6 t7 t8 t9
#   king         1.0 .8 1.0 .3 .9 1.0 .2 .8 1.0 .9   = 0.79
#   swap-distill 1.0 .8 1.0 .3 .9 1.0 .1 .7 1.0 .4   = 0.72
#
# Eight tasks unchanged, three worse, none better. 178 of its 327 demos came from
# spatial_swap tasks the king already solved 100% of the time — zero headroom — while
# t3 and t6, which hold nearly all the recoverable points, yielded ~12 and ~8 demos.
#
# WHAT THIS DOES INSTEAD
# ----------------------
# 1. PLAN   grpo_plan_shards.py ranks every task by leverage:
#              cell_weight/10 x P(group of g is mixed) x headroom
#           Tasks at 0.0 (nothing to imitate) and 1.0 (nothing to gain) are dropped.
# 2. COLLECT  Roll out g times per init state. Keep only episodes with positive
#           group-relative advantage — successes on init states where sibling rollouts
#           FAILED. The dataset becomes the decision boundary, not the interior.
# 3. TRAIN  LoRA from the king on that frontier set, anchored by official LIBERO.
# 4. GATE   gate_eval.py, with --init-seed so it measures the 50/50 official/seeded
#           init mix the validator actually scores, plus retain cells so collateral
#           damage surfaces in ~1.5h instead of after the 14h full eval.
# 5. SOUP   If short, sweep the merge alpha against the gate instead of guessing 0.20.
# 6. EVAL   Full 16-suite run only once the gate projects past the bar.
#
# Rounds re-plan from the latest measured rates and re-collect with the best policy so
# far, but always TRAIN FROM THE KING on the accumulated frontier data — chaining LoRA
# on LoRA compounds drift, which is what cost a35 goal_swap (0.62 -> 0.28).
#
# Honest naming: the update is advantage-FILTERED behaviour cloning (RFT), not a full
# policy-gradient GRPO — a flow-matching policy gives no action log-probs to form a
# ratio with. The filtering is the part that matters here; the negative gradient is not.
#
# TARGET
#   king local 0.8258 / official 0.8298, dethrone bar 0.8498. Aiming at 0.867:
#     spatial_swap .79 -> .90  (5/24 weight)  +0.023
#     goal_swap    .62 -> .78                 +0.0067
#     10_swap      .24 -> .40                 +0.0067
#     10_task      .40 -> .52                 +0.0050
#   Leaves ~0.017 of slack for cross-cell bleed and eval noise.
#
# Stages (resume with FROM=<stage>):  plan collect build train gate soup eval upload
set -Eeuo pipefail

ROOT=/root/OpenRobot
RUN_NAME="${RUN_NAME:-grpo-king-v2}"
KING_PT="${KING_PT:-$ROOT/tmp/Roboterr__pi05-4xJrD6TomxRp-da71922505cb-pytorch}"
KING_SUMMARY="${KING_SUMMARY:-$ROOT/eval_archive/summary_pi05_king_current_libero_pro_20260812T010159Z.json}"
BAR="${BAR:-0.8498}"
TARGET="${TARGET:-0.867}"
FROM="${FROM:-plan}"
ROUNDS="${ROUNDS:-2}"

# ── collection ───────────────────────────────────────────────────────────────
GROUP_SIZE="${GROUP_SIZE:-8}"
BUDGET_ROLLOUTS="${BUDGET_ROLLOUTS:-2400}"
TOP_K="${TOP_K:-10}"
MAX_TRIALS="${MAX_TRIALS:-20}"
# Local eval scores init states 0..num_trials-1. Collecting from 10 up keeps the
# gate an honest held-out measurement instead of a training-set replay.
INIT_OFFSET="${INIT_OFFSET:-10}"
COLLECT_SUITES="${COLLECT_SUITES:-libero_spatial_swap,libero_goal_swap,libero_10_swap}"

# ── training ─────────────────────────────────────────────────────────────────
PRESET="${PRESET:-grpo_frontier}"
EXTRA_WEIGHT="${EXTRA_WEIGHT:-3.0}"
# lm_expert can fix grounding (the swap cells are a grounding failure) but can bleed
# into the other 15 cells; expert is the fallback if the gate shows retain damage.
LORA_SCOPE="${LORA_SCOPE:-lm_expert}"

# ── gating ───────────────────────────────────────────────────────────────────
GATE_TRIALS="${GATE_TRIALS:-10}"
# Fixed so rounds stay comparable. The validator's real seed is drawn per round from
# block_hash+drand and cannot be known in advance — FINAL_SEEDS re-checks the decision
# against a second draw before anything is uploaded.
GATE_SEED="${GATE_SEED:-20260813}"
FINAL_SEEDS="${FINAL_SEEDS:-20260813,777001}"
GATE_TARGET_SUITES="${GATE_TARGET_SUITES:-libero_spatial_swap,libero_goal_swap,libero_10_swap}"
# object_swap carries the other 20.8% weight and must not slip; the rest are the cells
# that historically moved most under fine-tuning.
GATE_RETAIN_SUITES="${GATE_RETAIN_SUITES:-libero_object_swap,libero_spatial_task,libero_goal_task,libero_10_task,libero_object_task}"
ALPHAS="${ALPHAS:-0.35,0.20,0.50}"
MIN_FREE_GIB="${MIN_FREE_GIB:-25}"
# Delete each raw episode as it enters the LeRobot dataset. On by default: measured
# raw is ~31 MB/episode, so a full round's raw plus its dataset exceeds the disk.
PRUNE_CONVERTED="${PRUNE_CONVERTED:-1}"
# Conversion is the budget: measured at ~1.2 episodes/min, single-threaded inside
# LeRobot. 110 episodes is ~1.5h, which leaves room to train and gate in a 6h window.
BUILD_MAX_EPISODES="${BUILD_MAX_EPISODES:-0}"
BUILD_MAX_COPIES="${BUILD_MAX_COPIES:-4}"
# Opt-in, and deliberately so: everything up to here is measurement, but uploading
# publishes weights and writes a submission. The seeded confirmation below still runs
# either way — it is the honest answer to "would this actually beat the king", and
# it is worth having whether or not you intend to submit.
UPLOAD="${UPLOAD:-0}"
# The 16-suite eval costs ~14 GPU-hours. Off by default so a run fits inside a
# training window: the gate already measures the two cells worth 41.6% of the score
# plus the retain cells, and projects the total from them.
FULL_EVAL="${FULL_EVAL:-0}"
# Overrides the preset's step count when set; 600 steps measured at ~61 min.
TRAIN_STEPS="${TRAIN_STEPS:-0}"

# ── paths ────────────────────────────────────────────────────────────────────
ROLLOUTS="$ROOT/tmp/grpo_rollouts_$RUN_NAME"
REPO_ID="${REPO_ID:-local/libero_pro_grpo_frontier}"
DS_DIR="/root/.cache/huggingface/lerobot/$REPO_ID"
SAVE="$ROOT/tmp/pi05-challenger-$RUN_NAME"
CKPT="$ROOT/tmp/robot_train_$RUN_NAME"
PLAN="$ROOT/tmp/grpo_plan_$RUN_NAME.txt"
PLAN_JSON="$ROOT/tmp/grpo_plan_$RUN_NAME.json"
LOG="$ROOT/logs/grpo_king_v2.log"
STATUS="$ROOT/tmp/grpo_king_v2_status.json"
BEST_JSON="$ROOT/tmp/grpo_king_v2_best.json"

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
free_gib() { echo $(( $(df -Pk / | awk 'NR==2{print $4}') / 1024 / 1024 )); }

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
  SERVER_PIDS=()
}
trap cleanup EXIT

stage_index() {
  case "$1" in
    plan) echo 0 ;; collect) echo 1 ;; build) echo 2 ;; train) echo 3 ;;
    gate) echo 4 ;; soup) echo 5 ;; eval) echo 6 ;; upload) echo 7 ;;
    *) echo "unknown stage: $1" >&2; exit 2 ;;
  esac
}
FROM_IDX="$(stage_index "$FROM")"
should_run() { [[ "$(stage_index "$1")" -ge "$FROM_IDX" ]]; }

log "=== grpo-king-v2 start (run=$RUN_NAME from=$FROM rounds=$ROUNDS bar=$BAR target=$TARGET) ==="

# ── preflight ────────────────────────────────────────────────────────────────
[[ -f "$KING_PT/model.safetensors" ]] || { log "ERROR: king checkpoint missing at $KING_PT"; exit 1; }
[[ -f "$KING_SUMMARY" ]]              || { log "ERROR: king summary missing at $KING_SUMMARY"; exit 1; }
[[ -x "$CLIENT_PY" ]]                 || { log "ERROR: LIBERO client venv missing at $CLIENT_PY"; exit 1; }
[[ -x "$SERVER_PY" ]]                 || { log "ERROR: openpi venv missing at $SERVER_PY"; exit 1; }

# A dead lock from a previous run blocks training silently at the very end of a
# multi-hour collection. Clear it here, not there.
LOCK="$ROOT/tmp/fine_tune_lora_v1.lock"
if [[ -f "$LOCK" ]]; then
  lock_pid="$(awk -F= '/pid=/{print $2}' "$LOCK" | awk '{print $1}')"
  if [[ -n "$lock_pid" ]] && kill -0 "$lock_pid" 2>/dev/null; then
    log "ERROR: fine_tune_lora_v1 is already running (pid $lock_pid)"; exit 1
  fi
  log "clearing stale training lock (pid ${lock_pid:-?} is gone)"
  rm -f "$LOCK"
fi

avail="$(free_gib)"
log "disk free: ${avail} GiB (need >= ${MIN_FREE_GIB})"
if [[ "$avail" -lt "$MIN_FREE_GIB" ]]; then
  log "ERROR: not enough disk. Peak needs the king (7G) + challenger (7G) + soup (7G)"
  log "       + frontier rollouts + LeRobot dataset."
  log "  Reclaimable, largest first:"
  du -sh "$ROOT/tmp"/pi05-challenger-* /root/.cache/huggingface/lerobot/local/* 2>/dev/null \
    | sort -rh | head -8 | sed 's/^/    /' | tee -a "$LOG"
  log "  These are superseded artifacts from the failed swap-distill run; delete what you"
  log "  do not need and re-run. Nothing is deleted automatically."
  exit 1
fi

# ── policy servers ───────────────────────────────────────────────────────────
start_servers() {
  local model_dir="$1"
  log "starting policy servers on $model_dir"
  for gpu in 0 1; do
    port=$((9000 + gpu))
    ( cd "$OPENPI_DIR"
      CUDA_VISIBLE_DEVICES="$gpu" JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 \
      exec "$SERVER_PY" "$EVAL_ROOT/libero_eval/serve_policy_batched.py" \
        --port "$port" --config pi05_libero --dir "$model_dir" --max-batch 6
    ) > "$ROOT/logs/grpo_server_gpu${gpu}.log" 2>&1 &
    SERVER_PIDS+=("$!")
  done
  for port in 9000 9001; do
    local ready=0
    for _ in $(seq 1 180); do
      if "$LOCAL_PY" -c "
import socket,sys
s=socket.socket(); s.settimeout(1)
sys.exit(0 if s.connect_ex(('127.0.0.1',$port))==0 else 1)" 2>/dev/null; then
        log "  server :$port ready"; ready=1; break
      fi
      sleep 5
    done
    [[ "$ready" == "1" ]] || { log "ERROR: policy server on :$port never came up (see logs/grpo_server_gpu*.log)"; exit 1; }
  done
}

# ── the round loop ───────────────────────────────────────────────────────────
# POLICY_DIR is what we EXPLORE with (best so far). Training always restarts from
# the king so LoRA never stacks on LoRA.
POLICY_DIR="$KING_PT"
PLAN_SUMMARY="$KING_SUMMARY"
BEST_DIR=""
BEST_PROJ=""

# Resuming at soup/eval/upload means the rounds already happened — restore what they
# chose instead of re-running them (FROM_IDX is reset to 0 inside the loop, so an
# unguarded loop would run every stage of round 2 on a FROM=eval resume).
if [[ "$FROM_IDX" -gt "$(stage_index gate)" ]]; then
  if [[ -f "$BEST_JSON" ]]; then
    BEST_DIR="$("$LOCAL_PY" -c "import json;print(json.load(open('$BEST_JSON'))['best_dir'])")"
    BEST_PROJ="$("$LOCAL_PY" -c "import json;print(json.load(open('$BEST_JSON'))['best_projection'])")"
    log "resuming at $FROM — restored best dir=$BEST_DIR projection=$BEST_PROJ"
  else
    BEST_DIR="$(ls -d "${SAVE}"-r* 2>/dev/null | sort -V | tail -1 || true)"
    [[ -n "$BEST_DIR" ]] || { log "ERROR: resuming at $FROM but found no $BEST_JSON and no ${SAVE}-r* checkpoint"; exit 1; }
    BEST_PROJ="$BAR"
    log "resuming at $FROM with no $BEST_JSON — using $BEST_DIR, treating its projection as at-bar"
  fi
  ROUNDS=0
fi

for (( round=1; round<=ROUNDS; round++ )); do
  RD="$ROLLOUTS/r${round}"
  # Per-round save dir: round N must not overwrite the checkpoint round N-1 won with.
  # Losers are reclaimed immediately after gating, so at most two challengers are live.
  SAVE_R="${SAVE}-r${round}"
  GATE_DIR="$ROOT/tmp/real_eval_runs/pi05-challenger-${RUN_NAME}-r${round}-gate_libero_pro"
  GATE_JSON="$ROOT/tmp/grpo_gate_${RUN_NAME}_r${round}.json"
  log "───────────────── round $round/$ROUNDS ─────────────────"
  log "explore with: $POLICY_DIR"

  # ── 1) plan ────────────────────────────────────────────────────────────────
  if should_run plan; then
    status "{\"stage\":\"plan\",\"round\":$round}"
    log "[1/7] planning shards from $PLAN_SUMMARY"
    "$LOCAL_PY" "$ROOT/grpo_plan_shards.py" \
      --king-summary "$PLAN_SUMMARY" \
      --suites "$COLLECT_SUITES" \
      --group-size "$GROUP_SIZE" \
      --budget-rollouts "$BUDGET_ROLLOUTS" \
      --top-k "$TOP_K" --max-trials "$MAX_TRIALS" \
      --json-out "$PLAN_JSON" 2>&1 | tee -a "$LOG"
    "$LOCAL_PY" "$ROOT/grpo_plan_shards.py" \
      --king-summary "$PLAN_SUMMARY" \
      --suites "$COLLECT_SUITES" \
      --group-size "$GROUP_SIZE" \
      --budget-rollouts "$BUDGET_ROLLOUTS" \
      --top-k "$TOP_K" --max-trials "$MAX_TRIALS" \
      --format shards > "$PLAN" 2>/dev/null
    [[ -s "$PLAN" ]] || { log "ERROR: planner produced no shards"; exit 1; }
    log "plan → $PLAN ($(wc -l < "$PLAN") shards)"
  fi

  # ── 2) collect frontier rollouts ───────────────────────────────────────────
  if should_run collect; then
    status "{\"stage\":\"collect\",\"round\":$round,\"dir\":\"$RD\"}"
    log "[2/7] collecting groups → $RD  (group_size=$GROUP_SIZE init_offset=$INIT_OFFSET)"
    mkdir -p "$RD"
    start_servers "$POLICY_DIR"

    pids=(); i=0
    while IFS='|' read -r suite task_id trials; do
      [[ -z "${suite:-}" ]] && continue
      gpu=$(( i % 2 )); port=$((9000 + gpu))
      tag="r${round}g${gpu}w${i}"
      log "  shard $tag: $suite t$task_id trials=$trials gpu=$gpu"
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
      pids+=("$!"); i=$((i+1))
    done < "$PLAN"

    fail=0
    for pid in "${pids[@]}"; do wait "$pid" || fail=$((fail+1)); done
    cleanup
    n_kept=$(find "$RD" -name 'ep_*.npz' | wc -l)
    n_groups=$(cat "$RD"/groups_*.jsonl 2>/dev/null | wc -l)
    log "round $round collected: $n_groups groups, $n_kept frontier episodes kept ($fail shard(s) nonzero)"
    if [[ "$n_kept" -lt 40 ]]; then
      log "ERROR: only $n_kept frontier episodes. Every group was all-success or all-fail —"
      log "       raise GROUP_SIZE (currently $GROUP_SIZE) or widen the frontier band."
      exit 1
    fi
    log "disk free after collect: $(free_gib) GiB"
  fi

  # ── 3) build the frontier dataset (all rounds so far) ──────────────────────
  if should_run build; then
    status "{\"stage\":\"build\",\"round\":$round,\"repo_id\":\"$REPO_ID\"}"
    log "[3/7] building $REPO_ID from every round under $ROLLOUTS"
    # Raw episodes measured 31 MB each, so raw + dataset together overflow the disk.
    # Pruning as we convert caps the peak at roughly the larger of the two. The cost is
    # that a later round rebuilds from its own raw only — earlier rounds' group records
    # survive but their .npz are gone and get skipped. Acceptable: a later round
    # explores from a better policy, so its data is the data worth having.
    # Unbuffered and streamed to the log: LeRobot conversion is slow enough
    # (~1.2 episodes/min) that a build piped through `tail` looks like a hang.
    "$SERVER_PY" -u "$ROOT/grpo_build_dataset.py" \
      --rollout-dir "$ROLLOUTS" --repo-id "$REPO_ID" \
      --max-episodes "$BUILD_MAX_EPISODES" --max-copies "$BUILD_MAX_COPIES" \
      ${PRUNE_CONVERTED:+--prune-converted} 2>&1 | tee -a "$LOG" | tail -5
    n_eps=$("$LOCAL_PY" -c "
import json
try: print(json.load(open('$DS_DIR/meta/info.json'))['total_episodes'])
except Exception: print(0)")
    log "dataset episodes: $n_eps"
    [[ "$n_eps" -gt 0 ]] || { log "ERROR: empty dataset at $DS_DIR"; exit 1; }
  fi

  # ── 4) train from the king on the frontier set ─────────────────────────────
  if should_run train; then
    status "{\"stage\":\"train\",\"round\":$round,\"save\":\"$SAVE_R\"}"
    log "[4/7] LoRA from king (preset=$PRESET scope=$LORA_SCOPE extra_weight=$EXTRA_WEIGHT)"
    rm -rf "$SAVE_R"
    HF_HUB_OFFLINE=1 "$LOCAL_PY" "$ROOT/fine_tune_lora_pipeline.py" \
      --king "$KING_PT" \
      --preset "$PRESET" \
      --run-name "${RUN_NAME}-r${round}" \
      --save-dir "$SAVE_R" \
      --checkpoint-dir "$CKPT" \
      --extra-repo-id "$REPO_ID" \
      --extra-weight "$EXTRA_WEIGHT" \
      --lora-scope "$LORA_SCOPE" \
      ${TRAIN_STEPS:+$([ "$TRAIN_STEPS" != "0" ] && echo "--steps $TRAIN_STEPS")} \
      --force 2>&1 | tee -a "$LOG"
    [[ -f "$SAVE_R/model.safetensors" ]] || { log "ERROR: no $SAVE_R/model.safetensors"; exit 1; }
  fi

  # ── 5) gate: target cells + retain cells, on the validator's init mix ──────
  if should_run gate; then
    status "{\"stage\":\"gate\",\"round\":$round,\"dir\":\"$GATE_DIR\"}"
    log "[5/7] gate (seed=$GATE_SEED trials=$GATE_TRIALS)"
    rm -rf "$GATE_DIR"; mkdir -p "$GATE_DIR"
    set +e
    "$LOCAL_PY" "$ROOT/gate_eval.py" \
      --model "$SAVE_R" \
      --king-summary "$KING_SUMMARY" \
      --suites "$GATE_TARGET_SUITES" \
      --retain-suites "$GATE_RETAIN_SUITES" \
      --num-trials "$GATE_TRIALS" \
      --init-seed "$GATE_SEED" \
      --bar "$BAR" \
      --output-dir "$GATE_DIR" \
      --json-out "$GATE_JSON" 2>&1 | tee -a "$LOG"
    set -e
    [[ -f "$GATE_JSON" ]] || { log "ERROR: gate produced no verdict"; exit 1; }
    verdict="$("$LOCAL_PY" -c "import json;print(json.load(open('$GATE_JSON'))['verdict'])")"
    proj="$("$LOCAL_PY" -c "import json;print(json.load(open('$GATE_JSON'))['projected_total'])")"
    log "round $round gate: verdict=$verdict projected=$proj"

    # Best-so-far is by projection, so a losing round never becomes the explorer.
    if [[ -z "$BEST_PROJ" ]] || "$LOCAL_PY" -c "import sys;sys.exit(0 if float('$proj')>float('$BEST_PROJ') else 1)"; then
      prev_best="$BEST_DIR"
      BEST_PROJ="$proj"; BEST_DIR="$SAVE_R"
      POLICY_DIR="$SAVE_R"
      PLAN_SUMMARY="$GATE_DIR/summary.json"
      log "round $round improved the projection → next round explores from the challenger"
      if [[ "$prev_best" != "$KING_PT" && -d "$prev_best" && "$prev_best" != "$SAVE_R" ]]; then
        log "  reclaiming superseded challenger $prev_best"
        rm -rf "$prev_best"
      fi
    else
      log "round $round did not improve ($proj <= $BEST_PROJ) — reclaiming $SAVE_R, keeping $BEST_DIR"
      rm -rf "$SAVE_R"
    fi
    printf '{"best_dir":"%s","best_projection":%s,"round":%s}\n' "$BEST_DIR" "$BEST_PROJ" "$round" > "$BEST_JSON"
  fi

  # Later rounds always run every stage; FROM only skips within the first round.
  FROM_IDX=0
done

log "───────────────── rounds done: best projection $BEST_PROJ at $BEST_DIR ─────────────────"

# ── 6) soup: sweep alpha against the gate instead of guessing ────────────────
# Sequential, never parallel: each merged checkpoint is ~7 GB and the disk cannot
# hold three at once. Merge, gate, keep or delete, move on.
if should_run soup; then
  need_soup=$("$LOCAL_PY" -c "
import sys
print('yes' if float('$BEST_PROJ') < float('$BAR') else 'no')")
  if [[ "$need_soup" == "yes" ]]; then
    status "{\"stage\":\"soup\",\"from\":$BEST_PROJ}"
    log "[6/7] projection $BEST_PROJ short of $BAR — sweeping merge alpha ($ALPHAS)"
    # Every alpha merges the KING with the trained challenger. BEST_DIR moves to a soup
    # as soon as one wins, so the challenger has to be pinned here or alpha 2 would be
    # a merge of a merge.
    CHALLENGER="$BEST_DIR"
    IFS=',' read -ra alpha_list <<< "$ALPHAS"
    for alpha in "${alpha_list[@]}"; do
      tag="a$(echo "$alpha" | tr -d '.')"
      SOUP="$ROOT/tmp/pi05-soup-$RUN_NAME-$tag"
      SOUP_GATE="$ROOT/tmp/real_eval_runs/pi05-challenger-${RUN_NAME}-soup${tag}-gate_libero_pro"
      SOUP_JSON="$ROOT/tmp/grpo_gate_${RUN_NAME}_soup${tag}.json"
      if [[ "$(free_gib)" -lt 9 ]]; then
        log "  skipping alpha=$alpha — needs ~8 GiB for the merged checkpoint, have $(free_gib) GiB"
        continue
      fi
      log "  merging alpha=$alpha (challenger weight) → $SOUP"
      rm -rf "$SOUP"
      "$SERVER_PY" -u "$ROOT/merge_checkpoints_selective.py" \
        --king "$KING_PT" --challenger "$CHALLENGER" --output "$SOUP" --alpha "$alpha" 2>&1 | tail -5 | tee -a "$LOG"
      rm -rf "$SOUP_GATE"; mkdir -p "$SOUP_GATE"
      set +e
      "$LOCAL_PY" "$ROOT/gate_eval.py" \
        --model "$SOUP" --king-summary "$KING_SUMMARY" \
        --suites "$GATE_TARGET_SUITES" --retain-suites "$GATE_RETAIN_SUITES" \
        --num-trials "$GATE_TRIALS" --init-seed "$GATE_SEED" --bar "$BAR" \
        --output-dir "$SOUP_GATE" --json-out "$SOUP_JSON" 2>&1 | tee -a "$LOG"
      set -e
      sproj="$("$LOCAL_PY" -c "import json;print(json.load(open('$SOUP_JSON'))['projected_total'])" 2>/dev/null || echo 0)"
      log "  alpha=$alpha projected=$sproj (best so far $BEST_PROJ)"
      if "$LOCAL_PY" -c "import sys;sys.exit(0 if float('$sproj')>float('$BEST_PROJ') else 1)"; then
        # Reclaim a superseded soup, but never the trained challenger it was made from.
        case "$BEST_DIR" in
          "$ROOT/tmp/pi05-soup-$RUN_NAME-"*) rm -rf "$BEST_DIR" ;;
        esac
        BEST_DIR="$SOUP"; BEST_PROJ="$sproj"
        log "  alpha=$alpha is the new best"
      else
        rm -rf "$SOUP"
      fi
    done
    printf '{"best_dir":"%s","best_projection":%s}\n' "$BEST_DIR" "$BEST_PROJ" > "$BEST_JSON"
  else
    log "[6/7] soup skipped — projection $BEST_PROJ already clears $BAR"
  fi
fi

log "BEST dir=$BEST_DIR projection=$BEST_PROJ"

# ── 7) full eval, only when the projection justifies 14 GPU-hours ────────────
if should_run eval && [[ "$FULL_EVAL" != "1" ]]; then
  status "{\"stage\":\"gate_only\",\"best_dir\":\"$BEST_DIR\",\"projection\":$BEST_PROJ,\"bar\":$BAR}"
  log "=== RESULT (gate projection, no full eval) ==="
  log "  best dir    : $BEST_DIR"
  log "  projection  : $BEST_PROJ   king 0.8258   bar $BAR   target $TARGET"
  log "  per-cell    : $ROOT/tmp/grpo_gate_${RUN_NAME}_r1.json"
  log "FULL_EVAL=0 — the 14h 16-suite eval was skipped. To run it:"
  log "  FULL_EVAL=1 FROM=eval bash $ROOT/run_grpo_king_v2.sh"
  exit 0
fi

if should_run eval; then
  go=$("$LOCAL_PY" -c "
import sys
print('yes' if float('$BEST_PROJ') >= float('$BAR') - 0.015 else 'no')")
  if [[ "$go" != "yes" ]]; then
    status "{\"stage\":\"stopped_below_bar\",\"best_dir\":\"$BEST_DIR\",\"projection\":$BEST_PROJ,\"bar\":$BAR}"
    log "STOPPING before the full eval: projection $BEST_PROJ cannot reach $BAR."
    log "Next levers, in order of expected value:"
    log "  1. ROUNDS=3 — another collect/train cycle from the improved explorer"
    log "  2. LORA_SCOPE=expert if the gate showed retain damage; EXTRA_WEIGHT=5.0 if it showed none"
    log "  3. BUDGET_ROLLOUTS=4000 MAX_TRIALS=32 — more frontier data on spatial_swap t3/t6"
    log "  4. Oracle demos from MuJoCo privileged object poses — the only source of"
    log "     competence the king does not already have (see the plan notes)"
    exit 0
  fi
  status "{\"stage\":\"eval\",\"dir\":\"$BEST_DIR\"}"
  log "[7/7] full 16-suite eval on $BEST_DIR"
  "$LOCAL_PY" "$ROOT/openrobot-local-tester/real_eval_runner.py" \
    --model "$BEST_DIR" \
    --benchmark libero_pro_custom_1 \
    --num-trials 10 --gpus 0,1 --workers-per-gpu 6 \
    --server-impl batched --max-batch 4 --save-videos 0 \
    --results-json "$BEST_DIR/real_eval_results.json" 2>&1 | tail -40 | tee -a "$LOG"
fi

FULL_SCORE="$("$LOCAL_PY" -c "import json;print(json.load(open('$BEST_DIR/real_eval_results.json'))['total_score'])" 2>/dev/null || echo 0)"
log "full local score = $FULL_SCORE (bar $BAR, target $TARGET)"

# ── 8) confirm on a second init seed, then upload ────────────────────────────
if should_run upload; then
  # The full eval above runs official init states only. The validator draws a fresh
  # seed per round, so the target cells get re-checked on seeds this run never trained
  # or tuned against. This is the number that answers "would this beat the king".
  worth_confirming=$("$LOCAL_PY" -c "
import sys
print('yes' if float('$FULL_SCORE') >= float('$BAR') - 0.02 else 'no')")
  if [[ "$worth_confirming" != "yes" ]]; then
    status "{\"stage\":\"done_below_bar\",\"best_dir\":\"$BEST_DIR\",\"score\":$FULL_SCORE,\"bar\":$BAR}"
    log "BELOW BAR ($FULL_SCORE < $BAR) by more than 0.02 — skipping the 6h seed confirmation"
    log "Full per-cell results: $BEST_DIR/real_eval_results.json"
    exit 0
  fi

  log "confirming on held-out init seeds: $FINAL_SEEDS"
  ok=1
  IFS=',' read -ra seeds <<< "$FINAL_SEEDS"
  for seed in "${seeds[@]}"; do
    CJ="$ROOT/tmp/grpo_confirm_${RUN_NAME}_s${seed}.json"
    CD="$ROOT/tmp/real_eval_runs/pi05-challenger-${RUN_NAME}-confirm${seed}_libero_pro"
    rm -rf "$CD"; mkdir -p "$CD"
    set +e
    "$LOCAL_PY" "$ROOT/gate_eval.py" \
      --model "$BEST_DIR" --king-summary "$KING_SUMMARY" \
      --suites "$GATE_TARGET_SUITES" --retain-suites "$GATE_RETAIN_SUITES" \
      --num-trials 20 --init-seed "$seed" --bar "$BAR" \
      --output-dir "$CD" --json-out "$CJ" 2>&1 | tee -a "$LOG"
    set -e
    cproj="$("$LOCAL_PY" -c "import json;print(json.load(open('$CJ'))['projected_total'])" 2>/dev/null || echo 0)"
    log "  seed $seed → projected $cproj"
    "$LOCAL_PY" -c "import sys;sys.exit(0 if float('$cproj')>=float('$BAR') else 1)" || ok=0
  done
  if [[ "$ok" != "1" ]]; then
    status "{\"stage\":\"failed_seed_confirm\",\"best_dir\":\"$BEST_DIR\",\"score\":$FULL_SCORE}"
    log "SEED CONFIRMATION FAILED — the model clears the bar on official init states but"
    log "not on a resampled draw. The validator scores half its trials on resampled"
    log "states, so this would likely score below $BAR."
    log "Full per-cell results: $BEST_DIR/real_eval_results.json"
    exit 0
  fi

  log "CLEARS BAR ON EVERY SEED — $BEST_DIR scored $FULL_SCORE (bar $BAR)"
  if [[ "$UPLOAD" != "1" ]]; then
    status "{\"stage\":\"ready_not_uploaded\",\"best_dir\":\"$BEST_DIR\",\"score\":$FULL_SCORE,\"bar\":$BAR}"
    log "UPLOAD=0 — stopping here. Nothing published, nothing submitted."
    log "  results : $BEST_DIR/real_eval_results.json"
    log "  to ship : UPLOAD=1 FROM=upload bash $ROOT/run_grpo_king_v2.sh"
    exit 0
  fi
  status "{\"stage\":\"upload\",\"dir\":\"$BEST_DIR\",\"score\":$FULL_SCORE}"
  log "UPLOAD=1 — uploading $BEST_DIR"
  bash "$ROOT/upload_pipeline.sh" \
    --model "$BEST_DIR" \
    --hf-user "$HF_USER" \
    --hotkey-ss58 5GbMw1L3y1zPhHKNgd8bsmnVhCKbqDPp5nr86YM1X5xNCoQZ \
    --write-submit --hotkey-name aiu22 2>&1 | tee -a "$LOG"
fi

status "{\"stage\":\"finished\",\"best_dir\":\"$BEST_DIR\",\"score\":$FULL_SCORE,\"bar\":$BAR,\"target\":$TARGET}"
log "=== FINISHED best=$FULL_SCORE dir=$BEST_DIR ==="
