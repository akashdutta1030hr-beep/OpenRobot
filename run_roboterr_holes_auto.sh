#!/usr/bin/env bash
# run_roboterr_holes_auto.sh — LoRA from Roboterr king → dual-GPU eval → optional soup → upload/submit if bar cleared
set -euo pipefail

ROOT="/root/OpenRobot"
KING_PT="${KING_PT:-$ROOT/tmp/Roboterr__pi05-4xJrD6TomxRp-da71922505cb-pytorch}"
RUN_NAME="${RUN_NAME:-roboterr-holes-v1}"
SAVE="$ROOT/tmp/pi05-challenger-${RUN_NAME}"
CKPT="$ROOT/tmp/robot_train_${RUN_NAME}"
SOUP="$ROOT/tmp/pi05-soup-${RUN_NAME}-a20"
LOG="$ROOT/logs/roboterr_holes_auto.log"
STATUS="$ROOT/tmp/roboterr_holes_auto_status.json"
BAR="${BAR:-0.8498}"
SOUP_MIN="${SOUP_MIN:-0.83}"
ALPHA="${ALPHA:-0.20}"

LOCAL_PY="$ROOT/local-venv/bin/python3"
OPENPI_PY="$ROOT/openroboto-evaluation/third_party/openpi/.venv/bin/python"
RUNNER="$ROOT/openrobot-local-tester/real_eval_runner.py"
MERGE_PY="$ROOT/merge_checkpoints_selective.py"

# Load HF token from miner yaml without printing it
if [[ -z "${HF_TOKEN:-}" && -f "$ROOT/miner_aiu22.yaml" ]]; then
  HF_TOKEN="$(awk '/^[[:space:]]*token:/{print $2; exit}' "$ROOT/miner_aiu22.yaml")"
  export HF_TOKEN
fi
export HF_USER="${HF_USER:-joseneto023dev}"
export PATH="${HOME}/.local/bin:/usr/local/bin:${PATH}"
export LD_LIBRARY_PATH="${ROOT}/.nvidia-lib:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export OPENPI_DISABLE_TORCH_COMPILE="${OPENPI_DISABLE_TORCH_COMPILE:-1}"
export PYTHONUNBUFFERED=1

mkdir -p "$(dirname "$LOG")" "$ROOT/tmp" "$ROOT/logs"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }

write_status() {
  local json="$1"
  "$LOCAL_PY" -c 'import json,sys; from datetime import datetime, timezone; from pathlib import Path
path=Path(sys.argv[1]); payload=json.loads(sys.argv[2]); payload["updated_at"]=datetime.now(timezone.utc).isoformat(); path.write_text(json.dumps(payload, indent=2)+"\n")' \
    "$STATUS" "$json"
}

eval_model() {
  local model_dir="$1"
  local label="$2"
  log "=== EVAL ${label} === ${model_dir}"
  write_status "{\"stage\":\"eval\",\"label\":\"${label}\",\"model_dir\":\"${model_dir}\",\"bar\":${BAR}}"
  cd "$ROOT/openrobot-local-tester"
  "$LOCAL_PY" "$RUNNER" \
    --model "$model_dir" \
    --benchmark libero_pro_custom_1 \
    --num-trials 10 \
    --gpus 0,1 \
    --workers-per-gpu 6 \
    --server-impl batched \
    --max-batch 4 \
    --save-videos 0 \
    --results-json "${model_dir}/real_eval_results.json" \
    2>&1 | tee -a "$LOG"
}

read_score() {
  local results="$1"
  "$LOCAL_PY" - "$results" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print("missing")
    raise SystemExit(2)
d = json.loads(p.read_text())
print(f"{float(d.get('total_score') or 0):.6f}")
PY
}

clean_round_info() {
  local d="$1"
  "$LOCAL_PY" - "$d" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path
out = Path(sys.argv[1])
(out / "round_info.json").write_text(json.dumps({
    "model": "pi05",
    "config": "pi05_libero",
    "round_num": 1,
    "created_at": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
print("round_info cleaned", out)
PY
}

maybe_upload_submit() {
  local model_dir="$1"
  local score="$2"
  log "Bar cleared (${score} >= ${BAR}). Uploading ${model_dir}"
  write_status "{\"stage\":\"upload\",\"model_dir\":\"${model_dir}\",\"score\":${score},\"bar\":${BAR}}"
  clean_round_info "$model_dir"
  "$LOCAL_PY" "$ROOT/upload_pipeline.py" \
    --model "$model_dir" \
    --hf-user joseneto023dev \
    --hotkey-ss58 5GbMw1L3y1zPhHKNgd8bsmnVhCKbqDPp5nr86YM1X5xNCoQZ \
    --write-submit --hotkey-name aiu22 \
    --coldkey ai \
    --miner-config "$ROOT/miner_aiu22.yaml" \
    2>&1 | tee -a "$LOG"

  write_status "{\"stage\":\"uploaded\",\"model_dir\":\"${model_dir}\",\"score\":${score},\"bar\":${BAR},\"submit_sh\":\"$ROOT/submit_aiu22_upload.sh\"}"

  if [[ -x "$ROOT/submit_aiu22_upload.sh" ]]; then
    log "Attempting on-chain submit (needs wallet password if not in env)"
    set +e
    timeout 180 bash "$ROOT/submit_aiu22_upload.sh" >>"$LOG" 2>&1
    rc=$?
    set -e
    if [[ $rc -eq 0 ]]; then
      log "Submit finished OK"
      write_status "{\"stage\":\"submitted\",\"model_dir\":\"${model_dir}\",\"score\":${score},\"bar\":${BAR}}"
    else
      log "Submit did not complete (rc=$rc). Run: bash $ROOT/submit_aiu22_upload.sh"
      write_status "{\"stage\":\"upload_done_submit_pending\",\"model_dir\":\"${model_dir}\",\"score\":${score},\"bar\":${BAR},\"submit_rc\":${rc}}"
    fi
  fi
}

# ── preflight ────────────────────────────────────────────────────────────────
log "=== ROBOTERR HOLES AUTO PIPELINE START ==="
log "king=$KING_PT run=$RUN_NAME bar=$BAR soup_min=$SOUP_MIN alpha=$ALPHA"

[[ -f "$KING_PT/model.safetensors" ]] || { log "ERROR: missing king pytorch $KING_PT"; exit 1; }
[[ -x "$OPENPI_PY" ]] || { log "ERROR: missing openpi python $OPENPI_PY"; exit 1; }
[[ -f "$ROOT/fine_tune_lora_pipeline.py" ]] || { log "ERROR: missing LoRA pipeline"; exit 1; }

# After LIBERO is cached, training mainly needs room for checkpoints (~10–15 GiB).
# Full 40 GiB was for first-time dataset download only.
avail_kb="$(df -Pk / | awk 'NR==2{print $4}')"
libero_ready=0
if [[ -f /root/.cache/huggingface/lerobot/physical-intelligence/libero/meta/info.json ]]; then
  libero_ready=1
fi
if [[ "$libero_ready" -eq 1 ]]; then
  need_kb=$((12 * 1024 * 1024))  # ~12 GiB
else
  need_kb=$((40 * 1024 * 1024))  # ~40 GiB first download
fi
if [[ "${avail_kb:-0}" -lt "$need_kb" ]]; then
  log "ERROR: disk too full (${avail_kb} KB free; need $((need_kb/1024/1024)) GiB). Free space then re-run."
  exit 1
fi
log "disk free: $((avail_kb / 1024 / 1024)) GiB (libero_ready=$libero_ready)"

write_status "{\"stage\":\"train\",\"king\":\"$KING_PT\",\"save\":\"$SAVE\",\"bar\":${BAR}}"

# ── 1) LoRA train from king ──────────────────────────────────────────────────
log "[1/4] LoRA train from Roboterr king"
"$LOCAL_PY" "$ROOT/fine_tune_lora_pipeline.py" \
  --king "$KING_PT" \
  --preset king_holes \
  --run-name "$RUN_NAME" \
  --save-dir "$SAVE" \
  --checkpoint-dir "$CKPT" \
  --steps 2000 \
  --lr 1.5e-4 \
  --suite-weights "libero_10=3.5,libero_goal=2.5,libero_spatial=1.2,libero_object=0.7" \
  --force \
  2>&1 | tee -a "$LOG"

[[ -f "$SAVE/model.safetensors" ]] || { log "ERROR: train finished without $SAVE/model.safetensors"; exit 1; }
clean_round_info "$SAVE"

# ── 2) Eval LoRA ─────────────────────────────────────────────────────────────
eval_model "$SAVE" "lora"
LORA_SCORE="$(read_score "$SAVE/real_eval_results.json")"
log "LoRA local score=$LORA_SCORE  bar=$BAR"
BEST_DIR="$SAVE"
BEST_SCORE="$LORA_SCORE"

# ── 3) Soup if close but below bar ───────────────────────────────────────────
"$LOCAL_PY" - "$LORA_SCORE" "$BAR" "$SOUP_MIN" <<'PY' && SOUP_NEEDED=1 || SOUP_NEEDED=0
import sys
s, bar, lo = map(float, sys.argv[1:4])
sys.exit(0 if lo <= s < bar else 1)
PY

if [[ "$SOUP_NEEDED" -eq 1 ]]; then
  log "[3/4] LoRA in [${SOUP_MIN}, ${BAR}) — selective soup α=${ALPHA}"
  write_status "{\"stage\":\"soup\",\"lora_score\":${LORA_SCORE},\"alpha\":${ALPHA},\"soup\":\"$SOUP\"}"
  rm -rf "$SOUP"
  "$OPENPI_PY" -u "$MERGE_PY" \
    --king "$KING_PT" \
    --challenger "$SAVE" \
    --output "$SOUP" \
    --alpha "$ALPHA" \
    2>&1 | tee -a "$LOG"
  clean_round_info "$SOUP"
  eval_model "$SOUP" "soup-a20"
  SOUP_SCORE="$(read_score "$SOUP/real_eval_results.json")"
  log "Soup local score=$SOUP_SCORE  LoRA=$LORA_SCORE"
  "$LOCAL_PY" - "$SOUP_SCORE" "$LORA_SCORE" <<'PY' && BEST_IS_SOUP=1 || BEST_IS_SOUP=0
import sys
sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)
PY
  if [[ "$BEST_IS_SOUP" -eq 1 ]]; then
    BEST_DIR="$SOUP"
    BEST_SCORE="$SOUP_SCORE"
  fi
else
  log "[3/4] Skip soup (score=$LORA_SCORE not in [${SOUP_MIN}, ${BAR}))"
fi

log "BEST dir=$BEST_DIR score=$BEST_SCORE"

# ── 4) Upload/submit only if above bar ───────────────────────────────────────
"$LOCAL_PY" - "$BEST_SCORE" "$BAR" <<'PY' && ABOVE=1 || ABOVE=0
import sys
sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)
PY

if [[ "$ABOVE" -eq 1 ]]; then
  maybe_upload_submit "$BEST_DIR" "$BEST_SCORE"
else
  log "BELOW BAR ($BEST_SCORE < $BAR) — no upload/submit"
  write_status "{\"stage\":\"done_below_bar\",\"best_dir\":\"$BEST_DIR\",\"best_score\":${BEST_SCORE},\"bar\":${BAR},\"lora_score\":${LORA_SCORE}}"
fi

log "=== PIPELINE FINISHED best=$BEST_SCORE dir=$BEST_DIR ==="
