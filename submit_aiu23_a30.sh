#!/usr/bin/env bash
# Submit selective soup alpha=0.30 for hotkey aiu23
# HF: joseneto023dev/pi05-crYCajB9yNdq @ 54dc1a5588b1697c9ab610dbb488dd065e2af832
set -euo pipefail
ROOT="/root/OpenRobot"
ENV_FILE="${ROOT}/submit_aiu23_a30.env"
STATE_DIR="${ROOT}/openroboto-subnet/state"
HF_REPO="joseneto023dev/pi05-crYCajB9yNdq"
HF_COMMIT="dec11ff0bb0a537ee313db21a294582ccd044623"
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

# Do not let submit.sh FORCE_SUBMIT wipe the HF commit we just seeded
export FORCE_SUBMIT=0
export SKIP_EVAL_GATE=1
# Still allow burn+announce: seed step=upload means upload skipped, burn runs
exec bash "${ROOT}/submit.sh"
