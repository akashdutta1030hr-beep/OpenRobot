#!/usr/bin/env bash
# Merge edward56 challenger into current king, then upload for hotkey kkk.
# Wallet coldkey=ai hotkey=kkk → HF joseneto023dev/pi05-BRVeJ37DuryX
set -euo pipefail
ROOT="/root/OpenRobot"
export PATH="${HOME}/.local/bin:${PATH}"
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN}"

PY_LOCAL="${ROOT}/local-venv/bin/python3"
OPENPI_PY="${ROOT}/openroboto-evaluation/third_party/openpi/.venv/bin/python"
CONVERT="${ROOT}/openroboto-evaluation/third_party/openpi/examples/convert_jax_model_to_pytorch.py"
MERGE="${ROOT}/merge_checkpoints_selective.py"
UPLOAD="${ROOT}/upload_pipeline.py"

CHALL_URL="https://huggingface.co/edward56/pi05-sn80-CqAkpFWmxR1X/tree/4dd783926330e70dc80a50da203ea839001c6e38"
CHALL_RAW="${ROOT}/cache/peer_models/edward56__pi05-sn80-CqAkpFWmxR1X@4dd783926330"
KING_RAW="${ROOT}/cache/pi05_king_current"
KING_PT="${ROOT}/cache/pi05_king_current_pytorch"
CHALL_PT="${ROOT}/tmp/edward56__pi05-sn80-CqAkpFWmxR1X-4dd783926330-pytorch"
OUT="${ROOT}/tmp/pi05-merge-edward56-CqAkpFWmxR1X-a35"
ALPHA="${ALPHA:-0.35}"

HOTKEY="5GQydi7KcTc8gtHfSAJfrJQ7xKLZPXfdpnEqBRVeJ37DuryX"
HF_USER="joseneto023dev"
HOTKEY_NAME="kkk"
COLDKEY="ai"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

need() { command -v "$1" >/dev/null || { echo "missing $1"; exit 1; }; }
need "$OPENPI_PY"
[[ -x "$OPENPI_PY" ]] || { echo "openpi python missing"; exit 1; }
"$OPENPI_PY" -c "import torch,jax,orbax,openpi" || {
  echo "ERROR: openpi venv missing conversion deps"; exit 1;
}

[[ -d "$KING_RAW/params" ]] || { echo "missing king at $KING_RAW"; exit 1; }
[[ -d "$CHALL_RAW/params" ]] || { echo "missing challenger at $CHALL_RAW"; exit 1; }

convert_one() {
  local src="$1" dst="$2" label="$3"
  if [[ -f "$dst/model.safetensors" ]]; then
    log "reuse $label pytorch: $dst"
    return 0
  fi
  log "convert JAX→PyTorch $label → $dst"
  mkdir -p "$(dirname "$dst")"
  (cd "${ROOT}/openroboto-evaluation/third_party/openpi" && \
    "$OPENPI_PY" "$CONVERT" \
      --checkpoint_dir "$src" \
      --config_name pi05_libero \
      --output_path "$dst" \
      --precision bfloat16)
  [[ -f "$dst/model.safetensors" ]] || { echo "convert failed for $label"; exit 1; }
  if [[ -d "$src/assets" && ! -d "$dst/assets" ]]; then
    cp -a "$src/assets" "$dst/assets"
  fi
}

convert_one "$KING_RAW" "$KING_PT" "king"
convert_one "$CHALL_RAW" "$CHALL_PT" "challenger"

log "selective merge α=${ALPHA}"
rm -rf "$OUT"
"$OPENPI_PY" "$MERGE" \
  --king "$KING_PT" \
  --challenger "$CHALL_PT" \
  --output "$OUT" \
  --alpha "$ALPHA"

"$PY_LOCAL" - <<PY
from pathlib import Path
import json
from datetime import datetime, timezone
out = Path("$OUT")
payload = {
  "model": "pi05",
  "config": "pi05_libero",
  "round_num": 1,
  "created_at": datetime.now(timezone.utc).isoformat(),
}
(out / "round_info.json").write_text(json.dumps(payload, indent=2) + "\n")
txt = (out / "round_info.json").read_text().lower()
assert "soup" not in txt and "selective" not in txt
print("clean round_info OK")
PY

log "upload → ${HF_USER}/pi05-${HOTKEY: -12}"
"$PY_LOCAL" "$UPLOAD" \
  --model "$OUT" \
  --hf-user "$HF_USER" \
  --hotkey-ss58 "$HOTKEY" \
  --hf-token "$HF_TOKEN" \
  --write-submit \
  --hotkey-name "$HOTKEY_NAME" \
  --coldkey "$COLDKEY"

log "DONE — see tmp/upload_pipeline_result.json"
cat "${ROOT}/tmp/upload_pipeline_result.json"
