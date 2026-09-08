#!/usr/bin/env bash
# Final prep: waits for collection + owner download, converts staged rollouts
# to a LeRobot dataset, and writes the mixed-corpus repo_file for fine-tuning.
#   pm2 start pm2_prepare.sh --name datagen-prepare
set -uo pipefail

ROOT=/root/OpenRobot
STAGING=$ROOT/data/king_selfplay_v1/staging
CORPUS=$ROOT/data/finetune_corpus
SELF_DS=$CORPUS/king_selfplay_v1
OWNER_DS=$CORPUS/HuggingFaceVLA_libero
PY=$ROOT/third_party/lingbot-vla-v2/.venv/bin/python
DONE=$CORPUS/.prep_done

export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
mkdir -p "$CORPUS"

if [ -f "$DONE" ]; then echo "[prepare] already done"; sleep infinity; fi

echo "[prepare] waiting for collection + owner download ..."
while [ ! -f "$STAGING/.collection_done" ] || [ ! -f "$OWNER_DS/.download_done" ]; do
  sleep 60
done
echo "[prepare] inputs ready; converting staged rollouts -> LeRobot v3"

"$PY" "$ROOT/tools/datagen/convert_to_lerobot.py" \
  --staging "$STAGING" \
  --root "$SELF_DS" \
  --repo-id king_selfplay_v1 || { echo "[prepare] convert FAILED"; exit 1; }

# repo_file for LingBot MultiVLADataset: "<data_name> <repo_id/path>" per line.
# Both use data_name "libero" so training/libero.yaml + frozen norm stats apply.
cat > "$CORPUS/train_tasks.txt" <<EOF
libero $OWNER_DS
libero $SELF_DS
EOF

EPS=$(find "$STAGING" -name meta.json | wc -l)
cat > "$CORPUS/MANIFEST.md" <<EOF
# Fine-tune corpus (built $(date -u +%FT%TZ))
- owner dataset : $OWNER_DS  (HuggingFaceVLA/libero, 1693 eps / 273465 frames)
- self-play     : $SELF_DS   ($EPS successful king rollouts on libero_10 + libero_goal)
- repo_file     : $CORPUS/train_tasks.txt
- norm stats    : keep frozen king stats ($ROOT/cache/lingbot_king_current/training/norm_stats.json)
EOF

touch "$DONE"
echo "[prepare] ALL DONE — corpus ready at $CORPUS"
sleep infinity
