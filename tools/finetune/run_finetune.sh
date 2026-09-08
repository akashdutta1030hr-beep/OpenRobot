#!/usr/bin/env bash
# Portable round-1 fine-tune launcher — works on ANY machine / GPU count.
#
#   WORKSPACE=/data/challenger bash run_finetune.sh
#
# Auto-detects GPUs and derives gradient accumulation so the effective global
# batch is always GLOBAL_BS (64, same as the king's run). See OPTIMIZATION.md.
#
# Expected layout under $WORKSPACE (built by setup_finetune_machine.sh):
#   lingbot-vla-v2/            repo @ pinned commit, .venv created, patch applied
#   models/king_ckpt/          ApexUltron/pi05-KsYerY3Q8siH @ 4ac5fea
#   models/base/               robbyant/lingbot-vla-v2-6b @ 11c703bf (depth/ + dino_video/)
#   models/qwen3vl/            Qwen/Qwen3-VL-4B-Instruct @ ebb281ec (processor+tokenizer)
#   models/moge/model.pt       Ruicheng/moge-2-vitb-normal @ 54ad3a69
#   corpus/owner_libero/       lerobot/libero @ a1aaacb  (or HuggingFaceVLA/libero)
#   corpus/king_selfplay_v1/   converted self-play LeRobot dataset
#   corpus/train_tasks.txt     repo_file (auto-generated below if missing)
set -euo pipefail

WORKSPACE="${WORKSPACE:-$(pwd)}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export LINGBOT_REPO="${LINGBOT_REPO:-$WORKSPACE/lingbot-vla-v2}"
export KING_CKPT="${KING_CKPT:-$WORKSPACE/models/king_ckpt}"
export BASE_MODEL_DIR="${BASE_MODEL_DIR:-$WORKSPACE/models/base}"
export QWEN3VL_DIR="${QWEN3VL_DIR:-$WORKSPACE/models/qwen3vl}"
export MOGE_PT="${MOGE_PT:-$WORKSPACE/models/moge/model.pt}"
export CORPUS="${CORPUS:-$WORKSPACE/corpus}"
export OUTPUT_DIR="${OUTPUT_DIR:-$WORKSPACE/output/challenger_r1}"
export ROBOT_CONFIG_ROOT="${ROBOT_CONFIG_ROOT:-$SCRIPT_DIR/king_recipe/robot_configs}"
export NORM_STATS_JSON="${NORM_STATS_JSON:-$SCRIPT_DIR/king_recipe/norm_stats.json}"
export TRAIN_TASKS_TXT="${TRAIN_TASKS_TXT:-$CORPUS/train_tasks.txt}"

# ── FT hyperparameters (override via env) ────────────────────────────
export LR="${LR:-1.0e-05}"
export LR_MIN="${LR_MIN:-1.0e-06}"
export MAX_STEPS="${MAX_STEPS:-8000}"
export SAVE_STEPS="${SAVE_STEPS:-1000}"
export GLOBAL_BS="${GLOBAL_BS:-64}"
export DATA_WORKERS="${DATA_WORKERS:-4}"

# ── GPU auto-scaling: micro_bs * n_gpus * grad_accum == GLOBAL_BS ────
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
else
  NGPU=$(nvidia-smi -L | wc -l)
fi
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ -z "${MICRO_BS:-}" ]; then
  if   [ "$GPU_MEM_MB" -ge 75000 ]; then MICRO_BS=8; GRAD_CKPT=false   # H100/A100-80G
  elif [ "$GPU_MEM_MB" -ge 40000 ]; then MICRO_BS=4; GRAD_CKPT=true    # A100-40G/L40S
  else                                    MICRO_BS=1; GRAD_CKPT=true   # 24G cards
  fi
fi
export MICRO_BS GRAD_CKPT="${GRAD_CKPT:-false}"
DENOM=$(( MICRO_BS * NGPU ))
export GRAD_ACCUM=$(( (GLOBAL_BS + DENOM - 1) / DENOM ))
export GLOBAL_BS=$(( MICRO_BS * NGPU * GRAD_ACCUM ))
echo "[ft] GPUs=$NGPU mem=${GPU_MEM_MB}MB micro_bs=$MICRO_BS grad_accum=$GRAD_ACCUM global_bs=$GLOBAL_BS grad_ckpt=$GRAD_CKPT"

# ── train_tasks.txt (mix pointer): "<data_name> <dataset_path>" ──────
if [ ! -f "$TRAIN_TASKS_TXT" ]; then
  mkdir -p "$(dirname "$TRAIN_TASKS_TXT")"
  OWNER=$(ls -d "$CORPUS"/owner_libero "$CORPUS"/HuggingFaceVLA_libero 2>/dev/null | head -1)
  cat > "$TRAIN_TASKS_TXT" <<EOF
libero $OWNER
libero $CORPUS/king_selfplay_v1
EOF
  echo "[ft] wrote $TRAIN_TASKS_TXT:"; cat "$TRAIN_TASKS_TXT"
fi

# ── render config + launch (python expandvars: no envsubst dependency) ──
mkdir -p "$OUTPUT_DIR"
CFG="$OUTPUT_DIR/finetune_rendered.yaml"
python3 -c 'import os,sys; sys.stdout.write(os.path.expandvars(sys.stdin.read()))' \
  < "$SCRIPT_DIR/finetune_libero_selfplay.template.yaml" > "$CFG"
if rg -q '\$\{' "$CFG" 2>/dev/null || grep -q '\${' "$CFG"; then
  echo "[ft] ERROR: unresolved placeholders in $CFG:"; grep -n '\${' "$CFG"; exit 1
fi
echo "[ft] rendered config -> $CFG"

cd "$LINGBOT_REPO"
source .venv/bin/activate 2>/dev/null || true
exec bash train.sh tasks/vla/train_lingbotvla.py "$CFG"
