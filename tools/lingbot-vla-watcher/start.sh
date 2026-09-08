#!/usr/bin/env bash
# Start lingbot-vla HF model watcher under PM2 → downloads into /root/OpenRobot/temps
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="/root/OpenRobot"
PYTHON="${LINGBOT_PYTHON:-$ROOT/local-venv/bin/python}"
NAME="lingbot-vla-watcher"
TEMPS="${LINGBOT_TEMPS_DIR:-$ROOT/temps}"

log() { printf '[lingbot-vla-watcher] %s\n' "$*"; }

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    log "missing required command: $1"
    exit 1
  fi
}

need_cmd pm2
need_cmd "$PYTHON"

mkdir -p "$TEMPS" "$ROOT/logs"

# Ensure huggingface_hub is available in the project venv.
if ! "$PYTHON" -c "import huggingface_hub" >/dev/null 2>&1; then
  log "installing huggingface_hub into local-venv…"
  "$PYTHON" -m pip install -q "huggingface_hub>=0.24.0"
fi

export LINGBOT_TEMPS_DIR="$TEMPS"
export LINGBOT_PYTHON="$PYTHON"
export HF_SEARCH="${HF_SEARCH:-lingbot-vla}"
export HF_NAME_CONTAINS="${HF_NAME_CONTAINS:-lingbot-vla}"
export HF_AUTHORS="${HF_AUTHORS:-}"
export LINGBOT_POLL_SECONDS="${LINGBOT_POLL_SECONDS:-30}"
export LINGBOT_FROM_NOW_ONLY="${LINGBOT_FROM_NOW_ONLY:-1}"
export LINGBOT_RECENT_HOURS="${LINGBOT_RECENT_HOURS:-48}"
export HF_LIST_LIMIT="${HF_LIST_LIMIT:-100}"

log "stopping previous PM2 app (if any)…"
pm2 delete "$NAME" >/dev/null 2>&1 || true

log "starting $NAME under PM2…"
log "  temps=$TEMPS"
log "  search=$HF_SEARCH name_contains=$HF_NAME_CONTAINS authors=${HF_AUTHORS:-ANY}"
log "  poll=${LINGBOT_POLL_SECONDS}s from_now_only=$LINGBOT_FROM_NOW_ONLY recent_hours=$LINGBOT_RECENT_HOURS"

pm2 start "$SCRIPT_DIR/watch_and_download.py" \
  --name "$NAME" \
  --interpreter "$PYTHON" \
  --cwd "$ROOT" \
  --output "$ROOT/logs/lingbot-vla-watcher.out.log" \
  --error "$ROOT/logs/lingbot-vla-watcher.err.log" \
  --update-env \
  --time

pm2 save >/dev/null 2>&1 || true
sleep 2
pm2 status "$NAME"

log "logs: pm2 logs $NAME --lines 50"
log "state: $TEMPS/.lingbot_vla_watcher_state.json"
