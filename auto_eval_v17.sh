#!/usr/bin/env bash
# auto_eval_v17.sh — FINAL first (fast feedback), then epoch_>=2000.
# King bar 80.9583% + 0.02 = 82.9583%.

set -u
ROOT="/root/OpenRobot"
CKPT_DIR="${ROOT}/tmp/robot_train_vla_miner_v17"
FINAL_DIR="${ROOT}/tmp/pi05-challenger-v17"
EVALUATED_FILE="${ROOT}/tmp/auto_eval_v17_evaluated.txt"
BEST_FILE="${ROOT}/tmp/best_checkpoint_v17.json"
LOG_DIR="${ROOT}/logs"
PY="${ROOT}/local-venv/bin/python3"
WORKERS_PER_GPU="${REAL_EVAL_WORKERS_PER_GPU:-20}"
MAX_BATCH="${REAL_EVAL_MAX_BATCH:-1}"
MIN_EPOCH="${V17_EVAL_MIN_EPOCH:-2000}"
MIN_OBJECT_SWAP="${V17_MIN_OBJECT_SWAP:-0.85}"
MIN_SPATIAL_SWAP="${V17_MIN_SPATIAL_SWAP:-0.70}"
KING_SCORE="${V17_KING_SCORE:-0.809583}"

mkdir -p "$LOG_DIR" "$CKPT_DIR"
touch "$EVALUATED_FILE"

log() { echo "[$(date -u +%FT%TZ)] $*"; }
already_evaluated() { grep -qxF "$1" "$EVALUATED_FILE" 2>/dev/null; }
mark_evaluated() { echo "$1" >> "$EVALUATED_FILE"; }

training_running() {
  pgrep -f '/fine_tune_and_push\.py .*--save-dir .*pi05-challenger-v17' >/dev/null 2>&1 \
    || pgrep -f 'run_fine_tune_v17\.sh' >/dev/null 2>&1
}

update_best() {
  local ckpt="$1" score="$2" obj_swap="$3" spat_swap="$4" rejected="$5"
  "$PY" - "$ckpt" "$score" "$obj_swap" "$spat_swap" "$rejected" "$BEST_FILE" "$KING_SCORE" <<'PY'
import json, os, sys
ckpt, score, obj, spat, rejected, best_path, king_s = sys.argv[1:8]
score = float(score)
obj = float(obj) if obj not in ("", "None") else None
spat = float(spat) if spat not in ("", "None") else None
rejected = rejected == "1"
king = float(king_s)
need = king + 0.02
rec = {
    "checkpoint": ckpt,
    "score": score,
    "object_swap": obj,
    "spatial_swap": spat,
    "rejected": rejected,
    "king_score": king,
    "need": need,
    "beats_king": bool(score > king and not rejected),
    "clears_bar": bool(score >= need and not rejected),
}
if rejected:
    print(f"REJECTED swap-guard: {score} obj={obj} spat={spat} @ {ckpt}")
    raise SystemExit(0)
best = {}
if os.path.exists(best_path):
    try:
        best = json.load(open(best_path))
    except Exception:
        best = {}
if not best or score > float(best.get("score", float("-inf"))):
    json.dump(rec, open(best_path, "w"), indent=2)
    tag = "NEW BEST"
    if rec["clears_bar"]:
        tag += " (CLEARS +0.02 BAR)"
    elif rec["beats_king"]:
        tag += " (beats king)"
    print(f"{tag}: {score} @ {ckpt}")
else:
    print(f"keep best={best.get('score')}; this={score}")
PY
}

eval_one() {
  local ckpt_dir="$1"
  local name
  name=$(echo "$ckpt_dir" | sed "s|^${ROOT}/tmp/||; s|/|_|g")
  local eval_log="$LOG_DIR/auto_eval_v17_${name}.log"
  local results_json="$ckpt_dir/real_eval_results.json"

  log "Evaluating: $ckpt_dir"
  if [ ! -f "$ckpt_dir/model.safetensors" ]; then
    log "  -> missing model.safetensors"; return 1
  fi

  (
    cd "${ROOT}/openrobot-local-tester"
    REAL_EVAL_TORCH_COMPILE=1 \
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
envs = {e["env_name"]: float(e["score"]) for e in d.get("env_scores", [])}
obj, spat = envs.get("libero_object_swap"), envs.get("libero_spatial_swap")
rej = 0
if obj is not None and obj < float(sys.argv[2]): rej = 1
if spat is not None and spat < float(sys.argv[3]): rej = 1
print(score, obj if obj is not None else "None", spat if spat is not None else "None", rej)
PY
)
    log "  -> score=$score obj_swap=$obj_swap spat_swap=$spat_swap rejected=$rejected"
    update_best "$ckpt_dir" "$score" "$obj_swap" "$spat_swap" "$rejected"
  else
    log "  -> FAILED rc=$rc (see $eval_log)"
  fi
  return $rc
}

log "Auto-eval v17 started (dsaddsaf king bar=${KING_SCORE}+0.02); FINAL first"
while training_running; do sleep 20; done
log "Training finished. Evaluating FINAL then mid-ckpts..."
sleep 10

if [ -f "$FINAL_DIR/model.safetensors" ]; then
  already_evaluated "$FINAL_DIR" || eval_one "$FINAL_DIR" || true
fi

if [ -d "$CKPT_DIR" ]; then
  mapfile -t steps < <(ls -1d "$CKPT_DIR"/epoch_* 2>/dev/null | sort -V)
  for d in "${steps[@]:-}"; do
    [ -d "$d" ] || continue
    base=$(basename "$d"); num="${base#epoch_}"
    [[ "$num" =~ ^[0-9]+$ ]] || continue
    [ "$num" -lt "$MIN_EPOCH" ] && continue
    already_evaluated "$d" && { log "skip $d"; continue; }
    eval_one "$d" || true
  done
fi

log "=== v17 summary ==="
[ -f "$BEST_FILE" ] && cat "$BEST_FILE" || log "No promoted best"
