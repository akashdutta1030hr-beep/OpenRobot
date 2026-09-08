#!/usr/bin/env bash
# Portable round-1 fine-tune launcher — works on ANY machine / GPU count.
#
#   WORKSPACE=/data/challenger bash run_finetune.sh
#   WORKSPACE=/data/challenger bash run_finetune.sh --dry-run   # print plan only
#
# Auto-detects GPUs and derives gradient accumulation so the effective global
# batch is always GLOBAL_BS (64, same as the king's run). See OPTIMIZATION.md.
#
# 8xH100 expected line:
#   GPUs=8 mem=~81559MB micro_bs=8 grad_accum=1 global_bs=64 grad_ckpt=false
#   attn=flex_cached fp32=true full_shard=false freeze_vision=false opt=muon
set -euo pipefail

DRY_RUN=0
if [ "${1:-}" = "--dry-run" ] || [ "${1:-}" = "plan" ]; then
  DRY_RUN=1
fi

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
  NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c '[0-9]')
else
  NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
fi
NGPU=$(echo "$NGPU" | tr -d ' ')
[ "$NGPU" -ge 1 ] || { echo "[ft] ERROR: no GPUs detected (nvidia-smi)"; exit 1; }
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')

# Tiering:
#   ≥75GB (H100/A100-80G): king recipe — micro=8, flex_cached, fp32, muon, no ckpt
#   ≥40GB (A100-40/L40S):  micro=4, eager, bf16, grad ckpt
#   <40GB (5090/4090/24G): micro=1 + memory adapters (full shard, freeze vision, …)
if [ -z "${GRAD_CKPT:-}" ]; then
  if [ "$GPU_MEM_MB" -ge 75000 ]; then GRAD_CKPT=false; else GRAD_CKPT=true; fi
fi
if [ -z "${MICRO_BS:-}" ]; then
  if   [ "$GPU_MEM_MB" -ge 75000 ]; then MICRO_BS=8
  elif [ "$GPU_MEM_MB" -ge 40000 ]; then MICRO_BS=4
  else                                    MICRO_BS=1
  fi
fi
if [ -z "${ATTN_IMPL:-}" ]; then
  if [ "$GPU_MEM_MB" -ge 75000 ]; then ATTN_IMPL=flex_cached; else ATTN_IMPL=eager; fi
fi
if [ -z "${ENABLE_FP32:-}" ]; then
  if [ "$GPU_MEM_MB" -ge 75000 ]; then ENABLE_FP32=true; else ENABLE_FP32=false; fi
fi
if [ -z "${ENABLE_FULL_SHARD:-}" ]; then
  if [ "$GPU_MEM_MB" -lt 40000 ] && [ "$NGPU" -ge 2 ]; then ENABLE_FULL_SHARD=true; else ENABLE_FULL_SHARD=false; fi
fi
if [ -z "${FREEZE_VISION:-}" ]; then
  if [ "$GPU_MEM_MB" -lt 40000 ]; then FREEZE_VISION=true; else FREEZE_VISION=false; fi
fi
if [ -z "${OPTIMIZER:-}" ]; then
  OPTIMIZER=muon
fi
if [ -z "${MUON_MEGABATCH_MAX_GROUP_SIZE:-}" ]; then
  if [ "$GPU_MEM_MB" -lt 40000 ]; then MUON_MEGABATCH_MAX_GROUP_SIZE=1; else MUON_MEGABATCH_MAX_GROUP_SIZE=32; fi
fi
if [ -z "${ENABLE_ACTIVATION_OFFLOAD:-}" ]; then
  if [ "$GPU_MEM_MB" -lt 40000 ]; then ENABLE_ACTIVATION_OFFLOAD=true; else ENABLE_ACTIVATION_OFFLOAD=false; fi
fi
export MICRO_BS GRAD_CKPT ATTN_IMPL ENABLE_FP32 ENABLE_FULL_SHARD FREEZE_VISION OPTIMIZER ENABLE_ACTIVATION_OFFLOAD
export MUON_MEGABATCH_MAX_GROUP_SIZE
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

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

echo "[ft] GPUs=$NGPU mem=${GPU_MEM_MB}MB micro_bs=$MICRO_BS grad_accum=$GRAD_ACCUM global_bs=$GLOBAL_BS grad_ckpt=$GRAD_CKPT attn=$ATTN_IMPL fp32=$ENABLE_FP32 full_shard=$ENABLE_FULL_SHARD freeze_vision=$FREEZE_VISION opt=$OPTIMIZER act_offload=$ENABLE_ACTIVATION_OFFLOAD muon_mb=$MUON_MEGABATCH_MAX_GROUP_SIZE"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[ft] dry-run only — not launching training"
  if [ "$GPU_MEM_MB" -ge 75000 ] && [ "$NGPU" -eq 8 ] && [ "$MICRO_BS" -eq 8 ] && [ "$GRAD_ACCUM" -eq 1 ] && [ "$GLOBAL_BS" -eq 64 ]; then
    echo "[ft] OK: matches expected 8xH100 king plan (micro=8 accum=1 global=64)"
  fi
  exit 0
fi

# ── robot_configs: render with OUR frozen norm stats path ────────────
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
  [ -n "$OWNER" ] || { echo "[ft] ERROR: owner dataset missing under $CORPUS"; exit 1; }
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

# Ensure portable overlays exist even if setup was run before overlays were added.
if [ -x "$SCRIPT_DIR/apply_train_overlays.sh" ]; then
  bash "$SCRIPT_DIR/apply_train_overlays.sh" "$LINGBOT_REPO" || true
fi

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
export PATH="$(dirname "$TRAIN_PY"):$PATH"
exec bash train.sh tasks/vla/train_lingbotvla.py "$CFG"
