#!/usr/bin/env bash
# Bootstrap ANY fresh GPU machine for the challenger fine-tune.
#
#   export HF_TOKEN=hf_...           # needed for the private SniperMinion/Lingbot dataset
#   WORKSPACE=/data/challenger bash setup_finetune_machine.sh
#
# Or end-to-end under PM2 (preferred):
#   WORKSPACE=/data/challenger bash tools/finetune/pm2_finetune.sh
#
# Downloads everything from pinned sources (see king_recipe/pins.json), applies
# our patches, converts the self-play staging data, and leaves the machine ready
# for:  WORKSPACE=... bash run_finetune.sh
set -euo pipefail

if [ -z "${HF_TOKEN:-}" ]; then
  echo "ERROR: export HF_TOKEN=hf_... first (needed for the private SniperMinion/Lingbot dataset)"; exit 1
fi
export HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-$HF_TOKEN}"

WORKSPACE="${WORKSPACE:-$(pwd)/challenger_ws}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
mkdir -p "$WORKSPACE"/{models,corpus,output,wheels}
cd "$WORKSPACE"

# Prefer workspace miniconda if a prior run already installed it.
if [ -x "$WORKSPACE/miniconda3/bin/conda" ]; then
  export PATH="$WORKSPACE/miniconda3/bin:$PATH"
  # shellcheck disable=SC1091
  source "$WORKSPACE/miniconda3/etc/profile.d/conda.sh"
fi

need_cmd () {
  command -v "$1" >/dev/null 2>&1 || {
    echo "ERROR: missing required command: $1"
    echo "  Install it (e.g. apt-get install -y $1) and re-run."
    exit 1
  }
}
need_cmd curl
need_cmd git

# Pinned revisions (from king_recipe/pins.json + our repo pins)
LINGBOT_GIT=951475ae1b1d87553e7dc47c97b53a3d695c0d13
KING_REPO=ApexUltron/pi05-KsYerY3Q8siH ; KING_REV=4ac5fea918107a26ba525e3d1b6bdbe615d4ee72
BASE_REPO=robbyant/lingbot-vla-v2-6b   ; BASE_REV=11c703bf6a5c1f45b3b69168482da11fdbba53d7
QWEN_REPO=Qwen/Qwen3-VL-4B-Instruct    ; QWEN_REV=ebb281ec70b05090aa6165b016eac8ec08e71b17
MOGE_REPO=Ruicheng/moge-2-vitb-normal  ; MOGE_REV=54ad3a693e61907ea4633d13dec6ee682fa09419
OWNER_REPO=lerobot/libero              ; OWNER_REV=a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4
SELFPLAY_REPO=SniperMinion/Lingbot     # private; our generated dataset + recipe backup

# Official flash-attn 2.8.3 wheel (torch2.8 / cu12 / cp312 / cxx11abiTRUE)
FLASH_ATTN_WHEEL_URL="${FLASH_ATTN_WHEEL_URL:-https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl}"
FLASH_ATTN_WHEEL_DEFAULT="$WORKSPACE/wheels/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

ensure_flash_attn_wheel () {
  if [ -n "${FLASH_ATTN_WHEEL:-}" ] && [ -f "$FLASH_ATTN_WHEEL" ]; then
    return 0
  fi
  # Prefer prebuilt wheel whenever missing — avoids slow/fragile nvcc source builds
  # on fresh machines (H100 and consumer alike).
  if [ ! -f "$FLASH_ATTN_WHEEL_DEFAULT" ]; then
    echo "[setup] downloading prebuilt flash-attn wheel"
    curl -fL --retry 3 -o "$FLASH_ATTN_WHEEL_DEFAULT" "$FLASH_ATTN_WHEEL_URL"
  fi
  export FLASH_ATTN_WHEEL="$FLASH_ATTN_WHEEL_DEFAULT"
  echo "[setup] FLASH_ATTN_WHEEL=$FLASH_ATTN_WHEEL"
}

accept_conda_tos () {
  command -v conda >/dev/null 2>&1 || return 0
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true
}

# ── 1. LingBot repo @ pin + our patch + training env ─────────────────
if [ ! -d lingbot-vla-v2 ]; then
  git clone https://github.com/Robbyant/lingbot-vla-v2.git
  git -C lingbot-vla-v2 checkout "$LINGBOT_GIT"
  git -C lingbot-vla-v2 apply "$REPO_ROOT/migration/patches/lingbot-vla-v2.patch" || \
    echo "WARN: lingbot patch failed; only needed for machines without flash-attn (adds eager fallbacks)"
fi
# Always (re)apply portable train overlays — idempotent; needed for ≤40GB Muon.
bash "$SCRIPT_DIR/apply_train_overlays.sh" "$WORKSPACE/lingbot-vla-v2"

# The upstream env script (tools/create_train_env.sh) is CONDA-based and builds
# the COMPLETE training env: torch 2.8.0 stack, flash-attn 2.8.3, lerobot 0.4.2,
# and the depth/video teacher packages (moge, mdm, utils3d) that training
# imports at startup. A plain pip venv is NOT sufficient. If conda is missing,
# bootstrap miniconda into the workspace first.
find_train_py () {
  for c in "$WORKSPACE/lingbot-vla-v2/.venv/bin/python" \
           "$WORKSPACE/miniconda3/envs/lingbotvla/bin/python" \
           "$HOME/miniconda3/envs/lingbotvla/bin/python" \
           "$HOME/anaconda3/envs/lingbotvla/bin/python" \
           "${CONDA_PREFIX_ROOT:-/opt/conda}/envs/lingbotvla/bin/python"; do
    [ -x "$c" ] && { echo "$c"; return 0; }
  done
  command -v conda >/dev/null 2>&1 && {
    local prefix p
    # Match env name at start of line only. Empty awk → "/bin/python" would
    # falsely skip create_train_env.sh.
    prefix="$(conda env list 2>/dev/null | awk '/^lingbotvla[[:space:]]/{print $NF; exit}')"
    if [ -n "$prefix" ]; then
      p="${prefix}/bin/python"
      [ -x "$p" ] && { echo "$p"; return 0; }
    fi
  }
  return 1
}

if ! PY="$(find_train_py)"; then
  if ! command -v conda >/dev/null 2>&1; then
    if [ -x "$WORKSPACE/miniconda3/bin/conda" ]; then
      export PATH="$WORKSPACE/miniconda3/bin:$PATH"
      # shellcheck disable=SC1091
      source "$WORKSPACE/miniconda3/etc/profile.d/conda.sh"
    else
      echo "[setup] conda not found — bootstrapping miniconda into $WORKSPACE/miniconda3"
      curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/miniconda.sh
      bash /tmp/miniconda.sh -b -p "$WORKSPACE/miniconda3"
      export PATH="$WORKSPACE/miniconda3/bin:$PATH"
      # shellcheck disable=SC1091
      source "$WORKSPACE/miniconda3/etc/profile.d/conda.sh"
    fi
  fi
  accept_conda_tos
  ensure_flash_attn_wheel
  CREATE_ARGS=(--env-name lingbotvla)
  if [ -n "${FLASH_ATTN_WHEEL:-}" ]; then
    CREATE_ARGS+=(--flash-attn-wheel "$FLASH_ATTN_WHEEL")
  fi
  # Resume if a previous env dir exists from a failed flash-attn build.
  if [ -d "$WORKSPACE/miniconda3/envs/lingbotvla" ] || \
     conda env list 2>/dev/null | awk '{print $1}' | grep -Fxq lingbotvla; then
    CREATE_ARGS+=(--resume)
  fi
  ( cd lingbot-vla-v2 && bash tools/create_train_env.sh "${CREATE_ARGS[@]}" ) || {
    echo "ERROR: create_train_env.sh failed. Most common cause: flash-attn source"
    echo "build (needs nvcc). Fix: download a prebuilt wheel for torch2.8/cu12/cp312"
    echo "from https://github.com/Dao-AILab/flash-attention/releases and re-run with:"
    echo "  FLASH_ATTN_WHEEL=/path/to/wheel bash tools/create_train_env.sh --env-name lingbotvla --resume"
    exit 1
  }
  PY="$(find_train_py)" || { echo "ERROR: lingbotvla env not found after create_train_env.sh"; exit 1; }
fi
echo "[setup] training python: $PY"
# run_finetune.sh discovers the env the same way; also drop a pointer file.
echo "$PY" > "$WORKSPACE/.train_python"

# ── 2. models: king init, base teachers, qwen processor, moge ────────
dl () {  # dl <repo> <rev> <dest> [--include ...]
  "$PY" - "$@" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
repo, rev, dest = sys.argv[1:4]
patterns = sys.argv[5:] if len(sys.argv) > 5 and sys.argv[4] == "--include" else None
snapshot_download(repo, revision=rev, local_dir=dest, allow_patterns=patterns, max_workers=8)
print("downloaded", repo, "->", dest)
PYEOF
}
[ -d models/king_ckpt/training ]     || dl "$KING_REPO" "$KING_REV" models/king_ckpt
[ -d models/base/dino_video ]        || dl "$BASE_REPO" "$BASE_REV" models/base --include 'depth/*' 'dino_video/*'
[ -f models/qwen3vl/tokenizer.json ] || dl "$QWEN_REPO" "$QWEN_REV" models/qwen3vl
[ -f models/moge/model.pt ]          || dl "$MOGE_REPO" "$MOGE_REV" models/moge

# ── 3. corpus: owner data + our self-play dataset ────────────────────
[ -d corpus/owner_libero/meta ] || "$PY" - <<PYEOF
from huggingface_hub import snapshot_download
snapshot_download("$OWNER_REPO", repo_type="dataset", revision="$OWNER_REV",
                  local_dir="corpus/owner_libero", max_workers=8)
PYEOF
[ -d corpus/hf_backup ] || "$PY" - <<PYEOF
from huggingface_hub import snapshot_download
snapshot_download("$SELFPLAY_REPO", repo_type="dataset",
                  local_dir="corpus/hf_backup", max_workers=8)
PYEOF

# Use pre-converted LeRobot dataset if the backup has it; else convert staging.
if [ -d corpus/hf_backup/lerobot/king_selfplay_v1/meta ]; then
  ln -sfn "$WORKSPACE/corpus/hf_backup/lerobot/king_selfplay_v1" corpus/king_selfplay_v1
else
  if [ ! -d corpus/hf_backup/staging ] && [ -f corpus/hf_backup/staging.tar ]; then
    tar -xf corpus/hf_backup/staging.tar -C corpus/hf_backup/
  fi
  [ -d corpus/hf_backup/staging ] || { echo "ERROR: backup has neither lerobot/ nor staging"; exit 1; }
  "$PY" "$REPO_ROOT/tools/datagen/convert_to_lerobot.py" \
    --staging corpus/hf_backup/staging \
    --root "$WORKSPACE/corpus/king_selfplay_v1" \
    --repo-id king_selfplay_v1
fi

# Always rewrite train_tasks.txt with THIS machine's absolute paths
# (HF backup's train_tasks.txt points at the data-gen machine — ignore it).
cat > corpus/train_tasks.txt <<EOF
libero $WORKSPACE/corpus/owner_libero
libero $WORKSPACE/corpus/king_selfplay_v1
EOF
echo "[setup] wrote corpus/train_tasks.txt:"
cat corpus/train_tasks.txt

# Sanity: datasets + king shards present
[ -d corpus/owner_libero/meta ] || { echo "ERROR: owner_libero missing meta/"; exit 1; }
[ -d corpus/king_selfplay_v1/meta ] || { echo "ERROR: king_selfplay_v1 missing meta/"; exit 1; }
NSAF=$(ls models/king_ckpt/model-*-of-*.safetensors 2>/dev/null | wc -l)
[ "$NSAF" -eq 6 ] || { echo "ERROR: expected 6 king safetensor shards, got $NSAF"; exit 1; }
[ -f models/king_ckpt/training/norm_stats.json ] || \
  echo "WARN: king_ckpt/training/norm_stats.json missing (we use king_recipe/norm_stats.json for FT)"

echo "════════════════════════════════════════════════════════════"
echo "Setup complete. Launch training with:"
echo "  WORKSPACE=$WORKSPACE bash $SCRIPT_DIR/run_finetune.sh"
echo "  # or under PM2:"
echo "  WORKSPACE=$WORKSPACE bash $SCRIPT_DIR/pm2_finetune.sh"
echo "════════════════════════════════════════════════════════════"
