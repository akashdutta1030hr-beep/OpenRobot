#!/usr/bin/env bash
# Start OpenRobot Dashboard under PM2 (backend :8897 + frontend :5297)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND="$ROOT/backend"
FRONTEND="$ROOT/frontend"
ECOSYSTEM="$ROOT/ecosystem.config.cjs"

API_PORT="${OR_DASH_API_PORT:-8897}"
UI_PORT="${OR_DASH_UI_PORT:-5297}"
API_HOST="${OR_DASH_API_HOST:-127.0.0.1}"
UI_HOST="${OR_DASH_UI_HOST:-127.0.0.1}"

log() { printf '[openrobot-dashboard] %s\n' "$*"; }

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    log "missing required command: $1"
    exit 1
  fi
}

need_cmd pm2
need_cmd python3
need_cmd npm
need_cmd node

if [[ ! -d "$BACKEND/.venv" ]]; then
  log "creating backend venv…"
  python3 -m venv "$BACKEND/.venv"
fi

# shellcheck disable=SC1091
source "$BACKEND/.venv/bin/activate"
if ! python -c "import fastapi, uvicorn, httpx" >/dev/null 2>&1; then
  log "installing backend requirements…"
  pip install -r "$BACKEND/requirements.txt"
fi
deactivate

if [[ ! -d "$FRONTEND/node_modules" ]]; then
  log "installing frontend dependencies…"
  (cd "$FRONTEND" && npm install)
fi

free_port() {
  local port="$1"
  if command -v fuser >/dev/null 2>&1; then
    fuser -k "${port}/tcp" >/dev/null 2>&1 || true
  elif command -v lsof >/dev/null 2>&1; then
    local pids
    pids="$(lsof -t -iTCP:"$port" -sTCP:LISTEN 2>/dev/null || true)"
    if [[ -n "${pids:-}" ]]; then
      # shellcheck disable=SC2086
      kill $pids >/dev/null 2>&1 || true
    fi
  fi
}

log "stopping previous PM2 apps (if any)…"
pm2 delete openrobot-dashboard-api >/dev/null 2>&1 || true
pm2 delete openrobot-dashboard-ui >/dev/null 2>&1 || true

log "freeing ports ${API_PORT} / ${UI_PORT}…"
free_port "$API_PORT"
free_port "$UI_PORT"
sleep 1

export OR_DASH_API_HOST="$API_HOST"
export OR_DASH_API_PORT="$API_PORT"
export OR_DASH_UI_HOST="$UI_HOST"
export OR_DASH_UI_PORT="$UI_PORT"

log "starting with PM2…"
pm2 start "$ECOSYSTEM"
pm2 save >/dev/null 2>&1 || true

sleep 2
pm2 status

log "UI  → http://${UI_HOST}:${UI_PORT}"
log "API → http://${API_HOST}:${API_PORT}/api/health"
log "logs: pm2 logs openrobot-dashboard-api --lines 50"
log "logs: pm2 logs openrobot-dashboard-ui --lines 50"
