#!/usr/bin/env bash
# Queue the merged soup eval on the local tester (dashboard-visible) and
# stay attached so PM2 shows the job as online until the eval finishes.
set -euo pipefail
ROOT="/root/OpenRobot"
TESTER="http://127.0.0.1:5678"
STATE="${ROOT}/tmp/eval_edward56_soup_state.json"
export PATH="${HOME}/.local/bin:${PATH}"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

for i in $(seq 1 30); do
  if curl -sf "${TESTER}/api/harness" >/dev/null; then
    break
  fi
  log "waiting for local tester on :5678 ($i/30)"
  sleep 1
done

if ! curl -sf "${TESTER}/api/harness" >/dev/null; then
  log "local tester not up — cannot queue dashboard eval"
  exit 1
fi

log "harness:"
curl -sS "${TESTER}/api/harness"
echo

log "stop leftover evals + clear zombie pending jobs"
curl -sf -X POST "${TESTER}/api/runs/stop-all" >/dev/null || true
curl -sf -X POST "${TESTER}/api/runs/clear-pending" >/dev/null || true
sleep 3

log "POST /api/run model_id=pi05-merge-edward56-CqAkpFWmxR1X-a35"
curl -sS -X POST "${TESTER}/api/run" \
  -H "Content-Type: application/json" \
  -d '{"model_id":"pi05-merge-edward56-CqAkpFWmxR1X-a35"}' \
  | tee "$STATE"
echo

run_id="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("id") or "")' "$STATE")"
if [[ -z "$run_id" ]]; then
  log "API did not return a run id"
  exit 1
fi

log "eval queued: $run_id"
log "dashboard: http://127.0.0.1:5678"
log "polling until this run leaves pending/running (PM2 stays attached)"

last=""
while true; do
  curl -sf "${TESTER}/api/runs" > "${STATE}.runs" || echo '[]' > "${STATE}.runs"
  line="$(python3 -c '
import json, sys
rid = sys.argv[1]
runs = json.load(open(sys.argv[2]))
for r in runs:
    if r.get("id") == rid:
        logs = r.get("logs") or []
        tail = logs[-1] if logs else ""
        print("%s|%s|%s" % (r.get("status"), r.get("progress"), tail.replace("|","/")))
        break
else:
    print("missing|0|")
' "$run_id" "${STATE}.runs")"
  status="${line%%|*}"
  rest="${line#*|}"
  prog="${rest%%|*}"
  tail="${rest#*|}"
  msg="run=$run_id status=$status progress=${prog}% ${tail}"
  if [[ "$msg" != "$last" ]]; then
    log "$msg"
    last="$msg"
  fi
  case "$status" in
    completed|failed|stopped|cancelled) exit 0 ;;
  esac
  sleep 8
done
