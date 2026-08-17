# OpenRobot — Training Pipeline

π₀.₅ VLA training for OpenRoboto: **DDP LoRA SFT** on LIBERO (merged to a full checkpoint), then **GRPO** on frontier rollouts. Orchestrated by `run_pipeline_8xh100.sh`; normally launched under **PM2**.

---

## How to start training

### 1. One-time setup

```bash
cd /root/OpenRobot

# OpenPI venv (torchrun + training deps)
bash openroboto-evaluation/setup.sh

# LoRA Stage 1 needs peft in the OpenPI venv (pin for torchao 0.12 compatibility):
openroboto-evaluation/third_party/openpi/.venv/bin/python -m pip install 'peft==0.14.0'
```

Requirements:

- NVIDIA GPUs (8× H100/H200 for the full recipe; smaller boxes auto-smoke)
- `pm2` on `PATH` for the managed launcher
- Hugging Face token: export `HF_TOKEN`, or put `token:` in `miner_robot.yaml` / another `miner_*.yaml`
- Disk: tens of GB free under `cache/`, `tmp/`, and HF / LeRobot caches

### 2. Download the base (king) checkpoint

```bash
./local-venv/bin/python3 download_king_8xh100.py
# → cache/pi05_king_current/model.safetensors
```

Or set `KING_DIR` to any directory that already contains `model.safetensors`.

### 3. Launch the pipeline

```bash
cd /root/OpenRobot
./start_pm2_pipeline_8xh100.sh
```

On Hopper this defaults to `PIPELINE_PROFILE=h100`, `PIPELINE_SMOKE=0`, and **`PIPELINE_SFT_MODE=lora`**.

### 4. Watch progress

```bash
pm2 logs pipeline_8xh100
# or
tail -f logs/pipeline_8xh100.log logs/sft_training.log
```

Healthy LoRA SFT logs show `DDP LoRA SFT` in the banner and step rows:

```text
STEP | LR | LOSS | VRAM (GB) | STEP TIME
```

Stop / remove the PM2 job:

```bash
pm2 stop pipeline_8xh100
pm2 delete pipeline_8xh100
```

Foreground (no PM2):

```bash
PIPELINE_SMOKE=0 PIPELINE_PROFILE=h100 ./run_pipeline_8xh100.sh
```

---

## What the pipeline does

`run_pipeline_8xh100.sh` runs five stages:

| Stage | What | Main script | Output |
|------:|------|-------------|--------|
| 1 | DDP LoRA SFT from king on `physical-intelligence/libero`, then **merge** to full weights | `train_sft_8xh100.py --lora` | `tmp/pi05-sft-king-8xh100/` |
| 2 | Rank swap-suite tasks by leverage / headroom | `grpo_plan_shards.py` | `tmp/grpo_plan_8xh100.txt` |
| 3 | Parallel MuJoCo rollouts (policy servers + clients) | `collect_grpo_8xh100.sh` | `tmp/grpo_rollouts_8xh100/` |
| 4 | Advantage-filtered LeRobot dataset | `grpo_build_dataset.py` | local GRPO repo id |
| 5 | KL-regularized GRPO (β=`0.04`) vs frozen SFT ref | `train_grpo_8xh100.py` | `tmp/pi05-grpo-king-8xh100/` |

```text
king checkpoint
      │
      ▼  Stage 1 — DDP LoRA SFT (2k steps) → merge
SFT model  →  tmp/pi05-sft-king-8xh100/model.safetensors
      │
      ▼  Stage 2 — plan leverage shards
task plan
      │
      ▼  Stage 3 — parallel rollouts
frontier trajectories
      │
      ▼  Stage 4 — build LeRobot dataset
      │
      ▼  Stage 5 — GRPO + action-space KL
aligned model  →  tmp/pi05-grpo-king-8xh100/model.safetensors
```

Before stage 1, the orchestrator caches the LIBERO dataset once (avoids multi-rank download races).

**Timing (8× H200, LoRA Stage 1):** SFT ≈ **~1–2 h** (2 000 steps). Full SFT rollback is ~9 h. End-to-end (LoRA → collect → GRPO) is typically much shorter than the old full-SFT path.

---

## Hopper recipe (8× H100 / H200)

### Stage 1 — LoRA (default)

| Setting | Value |
|---------|--------|
| Mode | `--ddp --lora` |
| LoRA | r=16, α=32, dropout=0.05, scope=`lm_expert` |
| Also full-FT | `action_in/out_proj`, `time_mlp_in/out` (`modules_to_save`) |
| Vision | frozen |
| Steps / warmup / LR | 2000 / 150 / `2e-4` |
| Local BS | **32** |
| Save | merge adapters → full `model.safetensors` (GRPO-compatible) |
| FP8 / `torch.compile` | **off** |

### Stage 5 — GRPO (unchanged)

Full-weight DDP; base + frozen ref = Stage 1 merged checkpoint. 1000 steps, local BS 24, KL coeff `0.04`.

### Rollback to full-parameter SFT

```bash
PIPELINE_SMOKE=0 PIPELINE_PROFILE=h100 PIPELINE_SFT_MODE=full ./start_pm2_pipeline_8xh100.sh
```

That restores 10 000 steps, LR `1.6e-4`, local BS 64, no `--lora`.

Kernel / DDP details: see [`optimization.md`](optimization.md).

### Consumer / smoke (2×3090, etc.)

If VRAM is &lt; ~70 GB, auto profile is `consumer` with `PIPELINE_SMOKE=1` (FSDP2 + CPU offload, short steps).

```bash
PIPELINE_SMOKE=1 ./start_pm2_pipeline_8xh100.sh
```

---

## Useful overrides

| Env var | Purpose |
|---------|---------|
| `PIPELINE_PROFILE=h100\|consumer` | Force recipe |
| `PIPELINE_SMOKE=0\|1` | Full vs short run |
| `PIPELINE_SFT_MODE=lora\|full` | LoRA Stage 1 (default) vs full FT |
| `SFT_BS_OVERRIDE` / `GRPO_BS_OVERRIDE` | Local batch sizes |
| `KING_DIR` | Alternate base checkpoint directory |
| `OPENPI_DDP_BUCKET_MB` | DDP bucket cap (default `256`) |
| `OPENPI_PREFETCH_FACTOR` | DataLoader prefetch (default `4`) |

---

## Logs

| Path | Content |
|------|---------|
| `pm2 logs pipeline_8xh100` | Live PM2 stream |
| `logs/pipeline_8xh100.log` | Stage markers / orchestration |
| `logs/sft_training.log` | SFT step / loss / VRAM / step time |
| `logs/grpo_training.log` | GRPO (after stage 5) |

---

## Key files

| File | Role |
|------|------|
| `start_pm2_pipeline_8xh100.sh` | PM2 entrypoint |
| `run_pipeline_8xh100.sh` | Five-stage orchestrator |
| `train_sft_8xh100.py` / `train_grpo_8xh100.py` | Trainers (`--lora` on SFT) |
| `fine_tune_lora_v1.py` | PEFT inject / freeze / merge helpers |
| `fsdp_train_utils.py` / `train_optim.py` | DDP wrap, kernels |
| `collect_grpo_8xh100.sh` | Parallel rollout collection |
| `download_king_8xh100.py` | Fetch live king weights |
| `optimization.md` | Hopper optimization notes |

---

## Other workspace pieces

- `openroboto-subnet/` — miner / validator / protocol
- `openrobot-dashboard/` — local dashboard (`cd openrobot-dashboard && ./start.sh` → http://127.0.0.1:5297)
- `README_8xH100.md` — older notes; prefer **this README** + `optimization.md` for current defaults
