# OpenRobot Local Testing System (Port 5678)

Standalone evaluator for OpenRoboto (netuid 80). Separate from the mining dashboard.

## What it does

- Fetches the **live current king** from `https://api.openroboto.ai/api/v1/leaderboard`
- Optionally downloads the king's Hugging Face checkpoint into `cache/pi05_king_current`
- Discovers your last trained model at `tmp/pi05-challenger-build`
- Runs structural checks + offline trajectory scoring
- Compares your local score against the official king score + `0.02` champion margin

## Start

```bash
bash /root/OpenRobot/tools/openrobot-local-tester/start_tester.sh
```

Open: http://127.0.0.1:5678

## UI actions

1. **Refresh** — reload live king metadata / official score
2. **Download King** — pull current champion weights (multi-GB)
3. **Compare My Model** — evaluate `pi05-challenger-build` vs live king bar
4. **Run Offline Evaluation** — evaluate any ready model in the dropdown

## Useful API / CLI

```bash
# Live king metadata
curl http://127.0.0.1:5678/api/king

# Download king weights (background)
curl -X POST http://127.0.0.1:5678/api/king/download

# Compare last trained model vs king
curl -X POST http://127.0.0.1:5678/api/compare \
  -H 'Content-Type: application/json' \
  -d '{"challenger_id":"pi05-challenger-build","include_king_local_eval":true}'

# CLI eval one model directory
./run_eval.sh /root/OpenRobot/tmp/pi05-challenger-build

# CLI fetch + download king
/root/OpenRobot/local-venv/bin/python3 king_sync.py --download
```

## PM2

```bash
pm2 logs openrobot-local-tester
pm2 restart openrobot-local-tester
```
