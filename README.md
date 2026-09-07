# OpenRobot — miner workspace

Clean layout for **OpenRoboto (Bittensor netuid 80)** after the 2026-09 season change.

> **Live sim track = LingBot-VLA 2.0** (competition 2). π0.5 sim is archived.
> Submit only through the packaged CLI — not legacy `rt.py`.

## Current mining path

```bash
pip install -U openroboto          # need 1.2.0+ (prefer latest)
openroboto --version

openroboto init my-miner           # or: openroboto init --refresh
cd my-miner
# edit miner.yaml (hotkey, HF token)

openroboto doctor
openroboto build
openroboto train
openroboto check                   # free; must pass before paying
openroboto submit                  # upload → burn → announce
openroboto status
```

Docs: [openroboto-cli](https://github.com/openroboto-ai/openroboto-cli) · [LingBot miner guide](https://github.com/openroboto-ai/openroboto-cli/blob/main/docs/MINER_LINGBOT.md) · [Migration](https://github.com/openroboto-ai/openroboto-cli/blob/main/docs/MIGRATION.md)

Live competitions (`GET /api/v1/competitions`):

| ID | Track | Model | Fee |
|----|-------|-------|-----|
| 2 | sim | LingBot-VLA 2.0 | 0.2 TAO burn |
| 3 | real | π0.5 xArm6 | 1.5 TAO transfer |
| 4 | real | LingBot xArm6 | 1.5 TAO transfer |

Emission allocation (owner docs): **15% sim / 42.5% real π0.5 / 42.5% real LingBot**.

## Repo layout

```text
OpenRobot/
├── README.md                 ← you are here
├── openroboto-subnet/        ← owner protocol reference (season-1 record; rt.py deprecated)
├── tools/
│   ├── openrobot-dashboard/  ← local leaderboard UI
│   └── openrobot-local-tester/
└── archive/
    └── pi05-season/          ← old π0.5 train/eval/submit lab (not for live sim submit)
```

## Local tools

```bash
# Dashboard (http://127.0.0.1:5297)
cd tools/openrobot-dashboard && ./start.sh

# Local tester (http://127.0.0.1:5678)
bash tools/openrobot-local-tester/start_tester.sh
```

These still contain π0.5-era assumptions; retarget them to `competition=2` before trusting scores for LingBot.

## Archive (`archive/pi05-season/`)

Preserved for reference — **do not burn TAO submitting these checkpoints to the live sim season**.

| Folder | Contents |
|--------|----------|
| `pipeline-8xh100/` | LoRA SFT → GRPO 8×H100 pipeline |
| `experiments/` | versioned `v4`–`v20` train/eval/PM2 one-offs |
| `ops/` | older fine-tune / merge / oracle / upload scripts |
| `identities/` | per-hotkey `miner_*.yaml`, `submit_*`, env files |
| `soup/` / `eval_archive/` | model-soup + saved eval JSON |

## Warnings

- Do **not** use archived `submit.sh` / `rt.py` for the live LingBot season — fee may burn on a rejected layout.
- Champion margin default is **0.01** (strictly greater), not 0.02.
- Use a **new HF repo per season**; leftover π0.5 files can cause `LEFTOVER_UPLOAD_STATE`.
- Keep secrets out of git (`miner.yaml`, `*.env`, wallet passwords).
