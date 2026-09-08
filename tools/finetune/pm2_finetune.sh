#!/usr/bin/env bash
# PM2 end-to-end challenger fine-tune: setup (if needed) → train.
#
#   export HF_TOKEN=hf_...          # session env only — never commit / never put in files
#   WORKSPACE=/data/challenger bash tools/finetune/pm2_finetune.sh
#
# Optional dry-run of the GPU plan (no PM2 / no training):
#   WORKSPACE=/data/challenger bash tools/finetune/run_finetune.sh --dry-run
#
# Creates/updates two PM2 apps (both --no-autorestart):
#   ft-setup  — one-shot bootstrap
#   ft-train  — long-running fine-tune
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE="${WORKSPACE:-/data/challenger}"
export WORKSPACE
export HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-${HF_TOKEN:-}}"

if [ -z "${HF_TOKEN:-}" ]; then
  echo "ERROR: export HF_TOKEN=hf_... first"; exit 1
fi
command -v pm2 >/dev/null 2>&1 || { echo "ERROR: pm2 not found (npm i -g pm2)"; exit 1; }

mkdir -p "$WORKSPACE"/{models,corpus,output,wheels,logs}

setup_ready () {
  [ -x "$WORKSPACE/miniconda3/envs/lingbotvla/bin/python" ] \
    || [ -x "$HOME/miniconda3/envs/lingbotvla/bin/python" ] \
    || [ -x "/opt/conda/envs/lingbotvla/bin/python" ] || return 1
  local nsa
  nsa=$(ls "$WORKSPACE"/models/king_ckpt/model-*-of-*.safetensors 2>/dev/null | wc -l | tr -d ' ')
  [ "$nsa" -eq 6 ] || return 1
  [ -d "$WORKSPACE/corpus/owner_libero/meta" ] || return 1
  [ -d "$WORKSPACE/corpus/king_selfplay_v1/meta" ] || return 1
  [ -f "$WORKSPACE/corpus/train_tasks.txt" ] || return 1
  return 0
}

if [ -x "$WORKSPACE/miniconda3/bin/conda" ]; then
  export PATH="$WORKSPACE/miniconda3/bin:$PATH"
fi

# Wrapper scripts keep secrets out of `ps` / PM2 dump argv.
SETUP_WRAP="$WORKSPACE/logs/pm2_ft_setup_wrap.sh"
TRAIN_WRAP="$WORKSPACE/logs/pm2_ft_train_wrap.sh"
cat > "$SETUP_WRAP" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PATH="$WORKSPACE/miniconda3/bin:\${PATH}"
[ -f "$WORKSPACE/miniconda3/etc/profile.d/conda.sh" ] && source "$WORKSPACE/miniconda3/etc/profile.d/conda.sh"
export WORKSPACE="$WORKSPACE"
export HUGGING_FACE_HUB_TOKEN="\${HUGGING_FACE_HUB_TOKEN:-\${HF_TOKEN:-}}"
exec bash "$SCRIPT_DIR/setup_finetune_machine.sh"
EOF
cat > "$TRAIN_WRAP" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PATH="$WORKSPACE/miniconda3/bin:\${PATH}"
[ -f "$WORKSPACE/miniconda3/etc/profile.d/conda.sh" ] && source "$WORKSPACE/miniconda3/etc/profile.d/conda.sh"
export WORKSPACE="$WORKSPACE"
export HUGGING_FACE_HUB_TOKEN="\${HUGGING_FACE_HUB_TOKEN:-\${HF_TOKEN:-}}"
export PYTORCH_CUDA_ALLOC_CONF="\${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
exec bash "$SCRIPT_DIR/run_finetune.sh"
EOF
chmod +x "$SETUP_WRAP" "$TRAIN_WRAP"

pm2 delete ft-setup 2>/dev/null || true
pm2 delete ft-train 2>/dev/null || true

if setup_ready; then
  echo "[pm2] workspace already ready — skipping setup"
else
  echo "[pm2] launching ft-setup (one-shot)…"
  # --update-env inherits HF_TOKEN from this shell without embedding it in argv.
  pm2 start "$SETUP_WRAP" --name ft-setup --cwd "$REPO_ROOT" --no-autorestart --time --update-env
  echo "[pm2] waiting for ft-setup to finish…"
  while pm2 jlist | python3 -c 'import json,sys; d=json.load(sys.stdin); p=next((x for x in d if x["name"]=="ft-setup"),None); st=(p or {}).get("pm2_env",{}).get("status"); sys.exit(0 if st in ("online","launching","stopping") else 1)'; do
    sleep 15
  done
  EXIT_CODE="$(pm2 jlist | python3 -c 'import json,sys; d=json.load(sys.stdin); p=next((x for x in d if x["name"]=="ft-setup"),None); print((p or {}).get("pm2_env",{}).get("exit_code",1))')"
  if [ "$EXIT_CODE" != "0" ] || ! setup_ready; then
    echo "ERROR: ft-setup failed (exit=$EXIT_CODE). Check: pm2 logs ft-setup"
    exit 1
  fi
  echo "[pm2] ft-setup complete"
fi

echo "[pm2] launching ft-train…"
pm2 start "$TRAIN_WRAP" --name ft-train --cwd "$REPO_ROOT" --no-autorestart --time --update-env
pm2 save
pm2 list
echo "[pm2] follow logs:  pm2 logs ft-train"
echo "[pm2] checkpoints:  $WORKSPACE/output/challenger_r1/"
echo "[pm2] dry-run plan: WORKSPACE=$WORKSPACE bash $SCRIPT_DIR/run_finetune.sh --dry-run"
