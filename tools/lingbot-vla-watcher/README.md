# lingbot-vla Hugging Face watcher

PM2 process that polls Hugging Face for models matching **lingbot-vla** and
downloads new / updated snapshots into `/root/OpenRobot/temps`.

## Start

```bash
/root/OpenRobot/tools/lingbot-vla-watcher/start.sh
```

## Behavior

- Polls every `LINGBOT_POLL_SECONDS` (default **30s**).
- Matches model ids containing `HF_NAME_CONTAINS` (default `lingbot-vla`).
- With `LINGBOT_FROM_NOW_ONLY=1` (default): tracks older repos without downloading;
  immediately downloads repos updated within `LINGBOT_RECENT_HOURS` (default 48),
  plus any brand-new or SHA-updated repos after start.
- State file: `temps/.lingbot_vla_watcher_state.json`
- Local path layout: `temps/<author>__<repo>/`

## Useful env overrides

```bash
# Only watch dent1s2 (as in the HF profile screenshot)
HF_AUTHORS=dent1s2 ./start.sh

# Download every matching historical model (disk-heavy)
LINGBOT_FROM_NOW_ONLY=0 ./start.sh

# Faster / slower poll
LINGBOT_POLL_SECONDS=15 ./start.sh
```

## Ops

```bash
pm2 logs lingbot-vla-watcher
pm2 restart lingbot-vla-watcher
pm2 stop lingbot-vla-watcher
```
