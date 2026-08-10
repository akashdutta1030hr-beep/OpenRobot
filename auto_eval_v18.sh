#!/usr/bin/env bash
# auto_eval_v18.sh — FINAL first, then step_500 / step_1000.
# Skips step_1500 (same weights as FINAL when steps % checkpoint_steps == 0).
# King local bar: 80.9583% + 0.02 = 82.9583%.
# Swap guards: object_swap>=0.90, spatial_swap>=0.75.

set -u
ROOT="/root/OpenRobot"
CKPT_DIR="${ROOT}/tmp/robot_train_vla_miner_v18"
FINAL_DIR="${ROOT}/tmp/pi05-challenger-v18"
EVALUATED_FILE="${ROOT}/tmp/auto_eval_v18_evaluated.txt"
BEST_FILE="${ROOT}/tmp/best_checkpoint_v18.json"
LOG_DIR="${ROOT}/logs"
PY="${ROOT}/local-venv/bin/python3"
WORKERS_PER_GPU="${REAL_EVAL_WORKERS_PER_GPU:-20}"
MAX_BATCH="${REAL_EVAL_MAX_BATCH:-1}"
MIN_STEP="${V18_EVAL_MIN_STEP:-500}"
SKIP_STEP="${V18_SKIP_STEP:-1500}"
MIN_OBJECT_SWAP="${V18_MIN_OBJECT_SWAP:-0.90}"
MIN_SPATIAL_SWAP="${V18_MIN_SPATIAL_SWAP:-0.75}"
KING_SCORE="${V18_KING_SCORE:-0.809583}"

mkdir -p "$LOG_DIR" "$CKPT_DIR"
touch "$EVALUATED_FILE"

log() { echo "[$(date -u +%FT%TZ)] $*"; }
already_evaluated() { grep -qxF "$1" "$EVALUATED_FILE" 2>/dev/null; }
mark_evaluated() { echo "$1" >> "$EVALUATED_FILE"; }

training_running() {
  pgrep -f '/fine_tune_real_v1\.py .*--save-dir .*pi05-challenger-v18' >/dev/null 2>&1 \
    || pgrep -f 'run_fine_tune_v18\.sh' >/dev/null 2>&1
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
  local eval_log="$LOG_DIR/auto_eval_v18_${name}.log"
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

log "Auto-eval v18 started (king local bar=${KING_SCORE}+0.02); FINAL first"
log "Swap guards: object_swap>=${MIN_OBJECT_SWAP} spatial_swap>=${MIN_SPATIAL_SWAP}"
log "Skip mid-ckpt step_${SKIP_STEP} (redundant with FINAL)"
while training_running; do sleep 20; done
log "Training finished. Evaluating FINAL then mid-ckpts..."
sleep 10

if [ -f "$FINAL_DIR/model.safetensors" ]; then
  already_evaluated "$FINAL_DIR" || eval_one "$FINAL_DIR" || true
fi

if [ -d "$CKPT_DIR" ]; then
  mapfile -t steps < <(ls -1d "$CKPT_DIR"/step_* 2>/dev/null | sort -V)
  for d in "${steps[@]:-}"; do
    [ -d "$d" ] || continue
    base=$(basename "$d"); num="${base#step_}"
    [[ "$num" =~ ^[0-9]+$ ]] || continue
    [ "$num" -lt "$MIN_STEP" ] && continue
    [ "$num" -eq "$SKIP_STEP" ] && { log "skip redundant $d (=FINAL)"; continue; }
    already_evaluated "$d" && { log "skip $d"; continue; }
    eval_one "$d" || true
  done
fi

log "=== v18 summary ==="
[ -f "$BEST_FILE" ] && cat "$BEST_FILE" || log "No promoted best"
