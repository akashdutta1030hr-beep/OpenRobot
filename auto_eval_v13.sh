#!/usr/bin/env bash
# auto_eval_v13.sh — score Fine_Tune_v13 king→short-hop checkpoints.
#
# - Watches robot_train_vla_miner_v13_{a,b,c}/epoch_* + pi05-challenger-v13_{a,b,c}
# - NEVER reads/writes pi05-challenger-v10 (champion stays untouched)
# - Sequential only: wait until no v13 trainer holds the GPU
# - Mid-sweep: after each hop exits, drain pending evals before next hop
#   (sweep sleeps 15s between hops; we eval while that window + between trains)
# - Skip early undertrained snaps (default min epoch 2000)
# - Hard reject for "promoted best": object_swap < 0.85 OR spatial_swap < 0.65
#   (still logged; just not written as BEST_FILE / challenger pick)

set -u

ROOT="/root/OpenRobot"
EVALUATED_FILE="${ROOT}/tmp/auto_eval_v13_evaluated.txt"
BEST_FILE="${ROOT}/tmp/best_checkpoint_v13.json"
ALL_SCORES="${ROOT}/tmp/v13_all_scores.jsonl"
LOG_DIR="${ROOT}/logs"
PY="${ROOT}/local-venv/bin/python3"
WORKERS_PER_GPU="${REAL_EVAL_WORKERS_PER_GPU:-10}"
MAX_BATCH="${REAL_EVAL_MAX_BATCH:-1}"
# Only eval epoch_N with N >= MIN and N % STRIDE == 0 (finals always).
MIN_EPOCH="${V13_EVAL_MIN_EPOCH:-2000}"
STRIDE="${V13_EVAL_STRIDE:-500}"
# Hard-reject thresholds (promoted best only).
MIN_OBJECT_SWAP="${V13_MIN_OBJECT_SWAP:-0.85}"
MIN_SPATIAL_SWAP="${V13_MIN_SPATIAL_SWAP:-0.65}"
V10_SCORE_FILE="${ROOT}/tmp/best_checkpoint_v10.json"
SWEEP_DONE_FLAG="${ROOT}/tmp/v13_sweep_done.flag"

mkdir -p "$LOG_DIR"
touch "$EVALUATED_FILE" "$ALL_SCORES"

log() { echo "[$(date -u +%FT%TZ)] $*"; }
already_evaluated() { grep -qxF "$1" "$EVALUATED_FILE" 2>/dev/null; }
mark_evaluated() { echo "$1" >> "$EVALUATED_FILE"; }

training_running() {
  # GPU holders only — do NOT include the sweep orchestrator, or we would
  # never eval during the intentional pause between hops.
  pgrep -f '/fine_tune_and_push\.py .*--save-dir .*pi05-challenger-v13_' >/dev/null 2>&1 \
    || pgrep -f 'run_fine_tune_v13_hop\.sh' >/dev/null 2>&1
}

sweep_alive() {
  # Sweep process OR hop still expected (flag not written yet AND something started).
  if [ -f "$SWEEP_DONE_FLAG" ]; then
    return 1
  fi
  pgrep -f 'run_fine_tune_v13_sweep\.sh' >/dev/null 2>&1 \
    || pgrep -f 'run_fine_tune_v13_hop\.sh' >/dev/null 2>&1 \
    || pgrep -f '/fine_tune_and_push\.py .*--save-dir .*pi05-challenger-v13_' >/dev/null 2>&1
}

should_eval_epoch_dir() {
  local d="$1"
  local base name num
  base=$(basename "$d")
  # finals are named pi05-challenger-v13_* — handled separately
  case "$base" in
    epoch_*)
      num="${base#epoch_}"
      if ! [[ "$num" =~ ^[0-9]+$ ]]; then return 1; fi
      if [ "$num" -lt "$MIN_EPOCH" ]; then return 1; fi
      if [ $((num % STRIDE)) -ne 0 ]; then return 1; fi
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

update_best() {
  local ckpt="$1" score="$2" obj_swap="$3" spat_swap="$4" rejected="$5"
  "$PY" - "$ckpt" "$score" "$obj_swap" "$spat_swap" "$rejected" "$BEST_FILE" "$V10_SCORE_FILE" <<'PY'
import json, os, sys
ckpt, score, obj_swap, spat_swap, rejected, best_path, v10_path = sys.argv[1:8]
score = float(score)
obj_swap = float(obj_swap) if obj_swap not in ("", "None") else None
spat_swap = float(spat_swap) if spat_swap not in ("", "None") else None
rejected = rejected == "1"

v10 = None
if os.path.exists(v10_path):
    try:
        v10 = float(json.load(open(v10_path)).get("score"))
    except Exception:
        v10 = None

rec = {
    "checkpoint": ckpt,
    "score": score,
    "object_swap": obj_swap,
    "spatial_swap": spat_swap,
    "rejected": rejected,
    "v10_score": v10,
    "beats_v10": (v10 is not None and score > v10 and not rejected),
}

# Always append-style record is handled by caller jsonl; here only promoted best.
if rejected:
    print(f"REJECTED (swap guard): score={score} obj_swap={obj_swap} spat_swap={spat_swap} @ {ckpt}")
    sys.exit(0)

best = {}
if os.path.exists(best_path):
    try:
        best = json.load(open(best_path))
    except Exception:
        best = {}
if not best or score > float(best.get("score", float("-inf"))):
    json.dump(rec, open(best_path, "w"), indent=2)
    tag = "NEW BEST"
    if rec["beats_v10"]:
        tag += " (beats v10)"
    print(f"{tag}: {score} @ {ckpt}")
else:
    print(f"keep best={best.get('score')}; this={score}")
PY
}

eval_one() {
  local ckpt_dir="$1"
  local name
  name=$(echo "$ckpt_dir" | sed "s|^${ROOT}/tmp/||; s|/|_|g")
  local eval_log="$LOG_DIR/auto_eval_v13_${name}.log"
  local results_json="$ckpt_dir/real_eval_results.json"

  # Safety: never point at v10 champion path.
  case "$ckpt_dir" in
    *pi05-challenger-v10*|*robot_train_vla_miner_v10*)
      log "REFUSING to eval/write v10 path: $ckpt_dir"
      mark_evaluated "$ckpt_dir"
      return 1
      ;;
  esac

  log "Evaluating: $ckpt_dir (log: $eval_log)"
  if [ ! -f "$ckpt_dir/model.safetensors" ]; then
    log "  -> model.safetensors missing, skip (retry later)"
    return 1
  fi

  (
    cd "${ROOT}/openrobot-local-tester"
    "$PY" real_eval_runner.py \
      --model "$ckpt_dir" \
      --benchmark libero_pro_custom_1 \
      --num-trials 10 \
      --gpus 0 \
      --workers-per-gpu "$WORKERS_PER_GPU" \
      --server-impl batched \
      --max-batch "$MAX_BATCH" \
      --save-videos 0 \
      --results-json "$results_json"
  ) > "$eval_log" 2>&1
  local rc=$?
  mark_evaluated "$ckpt_dir"

  if [ $rc -eq 0 ] && [ -f "$results_json" ]; then
    local score obj_swap spat_swap rejected
    read -r score obj_swap spat_swap rejected < <("$PY" - "$results_json" "$MIN_OBJECT_SWAP" "$MIN_SPATIAL_SWAP" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
score = d.get("total_score", "")
envs = {e["env_name"]: float(e["score"]) for e in d.get("env_scores", []) if "env_name" in e}
obj = envs.get("libero_object_swap")
spat = envs.get("libero_spatial_swap")
min_obj, min_spat = float(sys.argv[2]), float(sys.argv[3])
rejected = 0
if obj is not None and obj < min_obj:
    rejected = 1
if spat is not None and spat < min_spat:
    rejected = 1
print(score, obj if obj is not None else "None", spat if spat is not None else "None", rejected)
PY
)
    if [ -n "$score" ] && [ "$score" != "None" ]; then
      log "  -> score=$score obj_swap=$obj_swap spat_swap=$spat_swap rejected=$rejected"
      echo "{\"checkpoint\": \"$ckpt_dir\", \"score\": $score, \"object_swap\": \"$obj_swap\", \"spatial_swap\": \"$spat_swap\", \"rejected\": $rejected}" >> "$ALL_SCORES"
      update_best "$ckpt_dir" "$score" "$obj_swap" "$spat_swap" "$rejected"
    else
      log "  -> no total_score in $results_json"
    fi
  else
    log "  -> eval FAILED rc=$rc (see $eval_log)"
  fi
  return $rc
}

collect_pending() {
  local d hop
  for hop in a b c; do
    local ckpt_root="${ROOT}/tmp/robot_train_vla_miner_v13_${hop}"
    local final="${ROOT}/tmp/pi05-challenger-v13_${hop}"
    if [ -d "$ckpt_root" ]; then
      mapfile -t steps < <(ls -1d "$ckpt_root"/epoch_* 2>/dev/null | sort -V)
      for d in "${steps[@]:-}"; do
        [ -d "$d" ] || continue
        should_eval_epoch_dir "$d" || continue
        already_evaluated "$d" && continue
        echo "$d"
      done
    fi
    if [ -f "$final/model.safetensors" ] && ! already_evaluated "$final"; then
      echo "$final"
    fi
  done
}

log "Auto-eval watcher started for Fine_Tune_v13"
log "Eval knobs: workers/gpu=$WORKERS_PER_GPU max_batch=$MAX_BATCH min_epoch=$MIN_EPOCH stride=$STRIDE"
log "Hard reject if object_swap < $MIN_OBJECT_SWAP or spatial_swap < $MIN_SPATIAL_SWAP"
log "Champion v10 is never touched."

# Clear stale done flag from prior runs so we wait for THIS sweep.
rm -f "$SWEEP_DONE_FLAG"

idle_rounds=0
while true; do
  if training_running; then
    idle_rounds=0
    sleep 20
    continue
  fi

  mapfile -t pending < <(collect_pending)
  if [ "${#pending[@]}" -gt 0 ]; then
    idle_rounds=0
    log "Trainer idle; ${#pending[@]} checkpoint(s) pending"
    for d in "${pending[@]}"; do
      # Stop draining if next hop started (sweep only sleeps ~15s; a new
      # trainer may appear mid-queue — yield GPU immediately).
      if training_running; then
        log "Trainer resumed — pausing eval drain"
        break
      fi
      eval_one "$d" || true
    done
    continue
  fi

  if sweep_alive; then
    idle_rounds=0
    sleep 20
    continue
  fi

  # Sweep done + no pending. One more settle pass for late final writes.
  idle_rounds=$((idle_rounds + 1))
  if [ "$idle_rounds" -lt 3 ]; then
    sleep 10
    continue
  fi
  break
done

log "=== Auto-eval v13 summary ==="
if [ -f "$BEST_FILE" ]; then
  cat "$BEST_FILE"
else
  log "No promoted best (all rejected or none scored)."
fi
log "All scores: $ALL_SCORES"
if [ -f "$ALL_SCORES" ]; then
  "$PY" - "$ALL_SCORES" "$V10_SCORE_FILE" <<'PY'
import json, sys
rows = []
for line in open(sys.argv[1]):
    line = line.strip()
    if line:
        rows.append(json.loads(line))
v10 = None
try:
    v10 = json.load(open(sys.argv[2])).get("score")
except Exception:
    pass
print(f"scored={len(rows)}  v10={v10}")
for r in sorted(rows, key=lambda x: -float(x.get("score") or 0)):
    flag = "REJECT" if r.get("rejected") else ("BEAT_V10" if v10 and float(r["score"]) > float(v10) else "ok")
    print(f"  {float(r['score']):.4f}  {flag:8s}  {r['checkpoint']}")
PY
fi
