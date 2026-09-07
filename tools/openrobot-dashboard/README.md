# OpenRobot Dashboard

Local mining dashboard for [OpenRoboto](https://www.openroboto.ai/#/benchmark) (Bittensor netuid 80).

Aggregates live public APIs from `https://api.openroboto.ai` into one UI:

- all miner submissions + counts / status (done, failed, rejected, evaluating…)
- scores, weights, king challenge bar
- Hugging Face model links (click miner → open checkpoint)
- audit fields, derived logs, env-score breakdowns
- round train/val dataset summary
- pin **your** hotkey so your row stays highlighted

## Stack

- **Backend**: FastAPI (`backend/`) on port `8897`
- **Frontend**: React + Vite (`frontend/`) on port `5297`

## Quick start (PM2)

```bash
cd tools/openrobot-dashboard
./start.sh
```

Open http://127.0.0.1:5297

PM2 process names:
- `openrobot-dashboard-api` (port 8897)
- `openrobot-dashboard-ui` (port 5297)

```bash
pm2 status
pm2 logs openrobot-dashboard-api
pm2 logs openrobot-dashboard-ui
pm2 restart openrobot-dashboard-api openrobot-dashboard-ui
```

Optional env:

```bash
export OR_DASH_UPSTREAM_BASE=https://api.openroboto.ai
export OR_DASH_CACHE_TTL_SECONDS=20
```

## API

| Endpoint | Description |
|---|---|
| `GET /api/health` | Local service health |
| `GET /api/dashboard?force=true` | Aggregated live snapshot |
| `GET /api/miners/{task_id}` | Full miner detail + history |
| `GET /api/proxy/score/{task_id}` | Env scores / logs shortcut |
