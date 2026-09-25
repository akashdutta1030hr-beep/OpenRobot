#!/usr/bin/env bash
# Package an openpi checkpoint as a competition-6 submission root and run the format gate.
#   bash tools/axis-train/export_submission.sh <ckpt_dir> <out_dir>
# Result: <out_dir>/{params/, assets/axis-v0.1-task501-runtime-v1/norm_stats.json, axis_vla_metadata.json}
#
# No README.md on purpose: the user keeps the method private. The HF repo root holds only what the
# evaluator needs (the CLI adds run_info.json on upload).
#
# axis_vla_metadata.json is NOT optional: on prod, 74.67%-lineage copies shipped without it scored ~0.33
# (kitchen collapse) while the same lineage with it scored 0.71-0.75. META= overrides the file.
# params/ is hard-linked (no extra disk). `openroboto submit --output-dir <out_dir>` uploads it verbatim.
set -euo pipefail
CKPT="$1"; OUT="$2"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
ASSET=axis-v0.1-task501-runtime-v1
[ -d "$CKPT/params" ] || { echo "no params/ in $CKPT"; exit 1; }
[ -f "$CKPT/assets/$ASSET/norm_stats.json" ] || { echo "no assets/$ASSET/norm_stats.json in $CKPT"; exit 1; }
rm -rf "$OUT"; mkdir -p "$OUT/assets/$ASSET"
cp -al "$CKPT/params" "$OUT/params"
cp "$CKPT/assets/$ASSET/norm_stats.json" "$OUT/assets/$ASSET/norm_stats.json"
META="${META:-/data/axis/meta/axis_vla_metadata_74p67.json}"
[ -f "$META" ] || { echo "missing $META (the base's axis_vla_metadata.json)"; exit 1; }
cp "$META" "$OUT/axis_vla_metadata.json"
cd "$REPO/axisminer"
../.venv/bin/openroboto check "$OUT"
