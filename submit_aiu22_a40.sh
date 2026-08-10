#!/usr/bin/env bash
# Submit selective soup alpha=0.40 for hotkey aiu22
# HF: joseneto023dev/pi05-6YM1X5xNCoQZ @ 92f3e9a6fcaf8c820ea7a834730642ba4cdfea59
set -euo pipefail
ROOT="/root/OpenRobot"
ENV_FILE="${ROOT}/submit_aiu22_a40.env"
STATE_DIR="${ROOT}/openroboto-subnet/state"
HF_REPO="joseneto023dev/pi05-6YM1X5xNCoQZ"
HF_COMMIT="0ddc0a37b9e690e9d1d72e1ffcda05110998ffbb"
HF_URL="https://huggingface.co/${HF_REPO}"

cp "${ENV_FILE}" "${ROOT}/submit.env"
chmod 600 "${ROOT}/submit.env"
set -a
# shellcheck disable=SC1090
source "${ENV_FILE}"
set +a

# Pre-seed round state with already-uploaded HF commit so rt.py skips re-upload
mkdir -p "${STATE_DIR}"
"${ROOT}/local-venv/bin/python3" - <<PY
import json
from datetime import datetime, timezone
from pathlib import Path
path = Path("${STATE_DIR}") / f"round_${ROUND}.json"
state = {
    "round": int("${ROUND}"),
    "round_output": "${MODEL_DIR}",
    "status": "completed",
    "step": "upload",
    "hf_repo_id": "${HF_REPO}",
    "hf_url": "${HF_URL}",
    "hf_commit": "${HF_COMMIT}",
    "hotkey_ss58": "${HOTKEY_SS58}",
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
path.write_text(json.dumps(state, indent=2))
print("pre-seeded", path)
PY

# Keep HF commit; only burn + announce (eval gate skipped)
export FORCE_SUBMIT=0
export SKIP_EVAL_GATE=1
exec bash "${ROOT}/submit.sh"
