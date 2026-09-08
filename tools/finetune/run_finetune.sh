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

# ── GPU auto-scaling: micro_bs * n_gpus * grad_accum ≈ GLOBAL_BS ─────
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
else
  NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
fi
[ "$NGPU" -ge 1 ] || { echo "[ft] ERROR: no GPUs detected (nvidia-smi)"; exit 1; }
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
# grad checkpointing from GPU memory (independent of MICRO_BS override)
if [ -z "${GRAD_CKPT:-}" ]; then
  if [ "$GPU_MEM_MB" -ge 75000 ]; then GRAD_CKPT=false; else GRAD_CKPT=true; fi
fi
if [ -z "${MICRO_BS:-}" ]; then
  if   [ "$GPU_MEM_MB" -ge 75000 ]; then MICRO_BS=8    # H100/A100-80G
  elif [ "$GPU_MEM_MB" -ge 40000 ]; then MICRO_BS=4    # A100-40G/L40S
  else                                    MICRO_BS=1   # 24G cards
  fi
fi
export MICRO_BS GRAD_CKPT
# Pick grad_accum so the ACTUAL global batch (micro*ngpu*accum) lands closest
# to the target GLOBAL_BS (ceil-only inflated it badly on odd GPU counts,
# e.g. 6x80G: ceil gave 96 instead of 64; closest gives 48).
DENOM=$(( MICRO_BS * NGPU ))
A_LO=$(( GLOBAL_BS / DENOM )); [ "$A_LO" -ge 1 ] || A_LO=1
A_HI=$(( A_LO + 1 ))
D_LO=$(( GLOBAL_BS - MICRO_BS * NGPU * A_LO )); [ "$D_LO" -lt 0 ] && D_LO=$(( -D_LO ))
D_HI=$(( MICRO_BS * NGPU * A_HI - GLOBAL_BS )); [ "$D_HI" -lt 0 ] && D_HI=$(( -D_HI ))
if [ "$D_LO" -le "$D_HI" ]; then GRAD_ACCUM=$A_LO; else GRAD_ACCUM=$A_HI; fi
export GRAD_ACCUM
ACTUAL_BS=$(( MICRO_BS * NGPU * GRAD_ACCUM ))
if [ "$ACTUAL_BS" -ne "$GLOBAL_BS" ]; then
  echo "[ft] NOTE: exact global_bs=$GLOBAL_BS impossible with $NGPU GPUs; using closest $ACTUAL_BS"
fi
export GLOBAL_BS=$ACTUAL_BS
echo "[ft] GPUs=$NGPU mem=${GPU_MEM_MB}MB micro_bs=$MICRO_BS grad_accum=$GRAD_ACCUM global_bs=$GLOBAL_BS grad_ckpt=$GRAD_CKPT"

# ── robot_configs: render with OUR frozen norm stats path ────────────
# CRITICAL: at the pinned lingbot commit, training loads norm stats from the
# robot config's `norm_stats:` key (data.norm_stats_file is parsed but unused
# by the training dataset). The king's file points at his internal
# /data/openpi/... path, so we render a copy with our frozen stats path.
RENDERED_RC="$WORKSPACE/output/robot_configs"
mkdir -p "$RENDERED_RC"
for rc in "$ROBOT_CONFIG_ROOT"/*.yaml; do
  sed "s|^norm_stats:.*|norm_stats: $NORM_STATS_JSON|" "$rc" > "$RENDERED_RC/$(basename "$rc")"
done
grep -q "^norm_stats: $NORM_STATS_JSON" "$RENDERED_RC/libero.yaml" || {
  echo "[ft] ERROR: failed to render norm_stats path into robot config"; exit 1; }
export ROBOT_CONFIG_ROOT="$RENDERED_RC"
echo "[ft] robot_configs rendered -> $RENDERED_RC (norm_stats: $NORM_STATS_JSON)"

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

# ── locate training python (built by setup_finetune_machine.sh) ──────
TRAIN_PY=""
if [ -f "$WORKSPACE/.train_python" ] && [ -x "$(cat "$WORKSPACE/.train_python")" ]; then
  TRAIN_PY="$(cat "$WORKSPACE/.train_python")"
else
  for c in "$LINGBOT_REPO/.venv/bin/python" \
           "$WORKSPACE/miniconda3/envs/lingbotvla/bin/python" \
           "$HOME/miniconda3/envs/lingbotvla/bin/python" \
           "$HOME/anaconda3/envs/lingbotvla/bin/python" \
           "/opt/conda/envs/lingbotvla/bin/python"; do
    [ -x "$c" ] && { TRAIN_PY="$c"; break; }
  done
fi
[ -n "$TRAIN_PY" ] || { echo "[ft] ERROR: training env not found — run setup_finetune_machine.sh first"; exit 1; }
echo "[ft] training python: $TRAIN_PY"

# ── render config + launch (python expandvars: no envsubst dependency) ──
mkdir -p "$OUTPUT_DIR"
CFG="$OUTPUT_DIR/finetune_rendered.yaml"
"$TRAIN_PY" -c 'import os,sys; sys.stdout.write(os.path.expandvars(sys.stdin.read()))' \
  < "$SCRIPT_DIR/finetune_libero_selfplay.template.yaml" > "$CFG"
if grep -q '\${' "$CFG"; then
  echo "[ft] ERROR: unresolved placeholders in $CFG:"; grep -n '\${' "$CFG"; exit 1
fi
echo "[ft] rendered config -> $CFG"

cd "$LINGBOT_REPO"
# put the training env's bin dir first so train.sh's torchrun resolves to it
export PATH="$(dirname "$TRAIN_PY"):$PATH"
exec bash train.sh tasks/vla/train_lingbotvla.py "$CFG"
