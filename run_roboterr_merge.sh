#!/usr/bin/env bash
# Merge Roboterr challenger into kyleab king (selective soup α=0.35). Local only.
set -euo pipefail
ROOT="/root/OpenRobot"
export PATH="${HOME}/.local/bin:${PATH}"

OPENPI_PY="${ROOT}/openroboto-evaluation/third_party/openpi/.venv/bin/python"
CONVERT="${ROOT}/openroboto-evaluation/third_party/openpi/examples/convert_jax_model_to_pytorch.py"
MERGE="${ROOT}/merge_checkpoints_selective.py"
LOCAL_PY="${ROOT}/local-venv/bin/python3"

CHALL_REPO="Roboterr/pi05-4xJrD6TomxRp"
CHALL_REV="da71922505cbd397194fddc4221c4c0172544f5b"
CHALL_RAW="${ROOT}/cache/peer_models/Roboterr__pi05-4xJrD6TomxRp@da71922505cb"
KING_PT="${ROOT}/cache/pi05_king_current_pytorch"
CHALL_PT="${ROOT}/tmp/Roboterr__pi05-4xJrD6TomxRp-da71922505cb-pytorch"
OUT="${ROOT}/tmp/pi05-merge-Roboterr-4xJrD6TomxRp-a35"
ALPHA="${ALPHA:-0.35}"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

[[ -f "$KING_PT/model.safetensors" ]] || { echo "missing king pytorch: $KING_PT"; exit 1; }
"$OPENPI_PY" -c "import torch,jax,orbax,openpi" >/dev/null

# 1) Download challenger if needed
if [[ ! -d "$CHALL_RAW/params" || ! -f "$CHALL_RAW/.download_complete" ]]; then
  log "downloading ${CHALL_REPO}@${CHALL_REV:0:12} → $CHALL_RAW"
  mkdir -p "$CHALL_RAW"
  touch "$CHALL_RAW/.download_in_progress"
  "$LOCAL_PY" - <<PY
from huggingface_hub import snapshot_download
from pathlib import Path
from datetime import datetime, timezone
dest = Path("$CHALL_RAW")
snapshot_download(repo_id="$CHALL_REPO", revision="$CHALL_REV", local_dir=str(dest))
(dest / ".download_in_progress").unlink(missing_ok=True)
(dest / ".download_complete").write_text(datetime.now(timezone.utc).isoformat() + "\n")
print("download OK")
PY
else
  log "reuse challenger cache: $CHALL_RAW"
fi

# 2) Convert JAX → PyTorch
if [[ -f "$CHALL_PT/model.safetensors" ]]; then
  log "reuse challenger pytorch: $CHALL_PT"
else
  log "convert JAX→PyTorch challenger → $CHALL_PT"
  mkdir -p "$(dirname "$CHALL_PT")"
  (cd "${ROOT}/openroboto-evaluation/third_party/openpi" && \
    "$OPENPI_PY" "$CONVERT" \
      --checkpoint_dir "$CHALL_RAW" \
      --config_name pi05_libero \
      --output_path "$CHALL_PT" \
      --precision bfloat16)
  [[ -f "$CHALL_PT/model.safetensors" ]] || { echo "convert failed"; exit 1; }
  if [[ -d "$CHALL_RAW/assets" && ! -d "$CHALL_PT/assets" ]]; then
    cp -a "$CHALL_RAW/assets" "$CHALL_PT/assets"
  fi
fi

# 3) Selective merge
log "selective merge α=${ALPHA}"
log "  king =$KING_PT"
log "  chall=$CHALL_PT"
log "  out  =$OUT"
rm -rf "$OUT"
"$OPENPI_PY" "$MERGE" \
  --king "$KING_PT" \
  --challenger "$CHALL_PT" \
  --output "$OUT" \
  --alpha "$ALPHA"

"$LOCAL_PY" - <<PY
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
print("merged:", out)
print("size:", round((out / "model.safetensors").stat().st_size / 1e9, 2), "GB")
PY

# Structural precheck
"$LOCAL_PY" "${ROOT}/openrobot-local-tester/check_model.py" --model "$OUT"

log "DONE → $OUT"
