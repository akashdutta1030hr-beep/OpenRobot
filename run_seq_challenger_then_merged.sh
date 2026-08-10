#!/usr/bin/env bash
# Sequential local eval:
#   1) Wait for kyleab scmGbsBoEmiQ challenger eval to finish
#   2) Then eval merged model (akashdutta1030/pi05-Vp4ctFRKAf5G soup)
set -u
ROOT="/root/OpenRobot"
PY="${ROOT}/local-venv/bin/python3"
LOG="${ROOT}/logs/sequential_challenger_then_merged.log"
CHALL_RUN_GLOB="${ROOT}/tmp/real_eval_runs/kyleab__pi05-scmGbsBoEmiQ@09ecbfb798b7_libero_pro_*"
MERGED_DIR="${ROOT}/tmp/pi05-king-kyleab-scm-selective-35"
MERGED_RESULTS="${MERGED_DIR}/real_eval_results.json"

mkdir -p "${ROOT}/logs"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

challenger_done() {
  # Prefer newest run dir with 160 result JSONs, or no active challenger eval procs
  local newest
  newest=$(ls -dt $CHALL_RUN_GLOB 2>/dev/null | head -1 || true)
  if [[ -n "$newest" && -d "$newest/results" ]]; then
    local n
    n=$(find "$newest/results" -name '*.json' 2>/dev/null | wc -l)
    if [[ "$n" -ge 160 ]]; then
      echo "$newest"
      return 0
    fi
  fi
  # If no run_eval for this model is alive and a run dir exists with summary, treat as done
  if ! pgrep -af 'kyleab__pi05-scmGbsBoEmiQ@09ecbfb798b7' | grep -E 'run_eval|real_eval_runner|serve_policy' >/dev/null 2>&1; then
    if [[ -n "$newest" ]]; then
      echo "$newest"
      return 0
    fi
  fi
  return 1
}

log "Watcher started — waiting for challenger scmGbs eval to finish"
for i in $(seq 1 720); do
  if done_dir=$(challenger_done); then
    log "Challenger finished: $done_dir"
    break
  fi
  newest=$(ls -dt $CHALL_RUN_GLOB 2>/dev/null | head -1 || true)
  n=0
  [[ -n "$newest" && -d "$newest/results" ]] && n=$(find "$newest/results" -name '*.json' 2>/dev/null | wc -l)
  log "waiting… results=${n}/160 run=${newest:-none}"
  sleep 60
done

if ! done_dir=$(challenger_done); then
  log "ERROR: timed out waiting for challenger"
  exit 1
fi

# Brief settle so GPU frees
sleep 10
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tee -a "$LOG" || true

if [[ ! -f "${MERGED_DIR}/model.safetensors" ]]; then
  log "ERROR: missing merged model at ${MERGED_DIR}"
  exit 1
fi

log "Starting merged-model local eval: ${MERGED_DIR}"
log "  (= HF akashdutta1030/pi05-Vp4ctFRKAf5G@784f4d8286f1bc8a7cdad7027235f02ac4c0dc1c)"
(
  cd "${ROOT}/openrobot-local-tester"
  REAL_EVAL_TORCH_COMPILE=1 \
  "$PY" real_eval_runner.py \
    --model "$MERGED_DIR" \
    --benchmark libero_pro_custom_1 \
    --num-trials 10 \
    --gpus 0 \
    --workers-per-gpu 10 \
    --server-impl batched \
    --max-batch 1 \
    --save-videos 0 \
    --results-json "$MERGED_RESULTS"
) >>"$LOG" 2>&1
rc=$?
log "Merged eval exited rc=$rc"
if [[ -f "$MERGED_RESULTS" ]]; then
  "$PY" - "$MERGED_RESULTS" <<'PY' | tee -a "$LOG"
import json,sys
d=json.load(open(sys.argv[1]))
print(f"Merged total_score={d.get('total_score')}")
for e in d.get('env_scores') or []:
  print(f"  {e.get('env_name')}: {e.get('score')}")
PY
fi
exit $rc
