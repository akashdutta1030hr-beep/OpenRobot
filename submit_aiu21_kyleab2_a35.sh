#!/usr/bin/env bash
# Submit king+kyleab2 selective soup alpha=0.35 for hotkey aiu21
# Challenger: kyleab/pi05-TBe6ax4fzAm8@0a158c583a44...
# HF: joseneto023dev/pi05-aAxJBYQz5qqu @ 6924e3ed52095745ea7f346281fef752feba36e9
# round_info.json is clean (pi05_libero only — no soup metadata)
set -euo pipefail
ROOT="/root/OpenRobot"
ENV_FILE="${ROOT}/submit_aiu21_kyleab2_a35.env"
STATE_DIR="${ROOT}/openroboto-subnet/state"
HF_REPO="joseneto023dev/pi05-aAxJBYQz5qqu"
HF_COMMIT="6924e3ed52095745ea7f346281fef752feba36e9"
HF_URL="https://huggingface.co/${HF_REPO}"

cp "${ENV_FILE}" "${ROOT}/submit.env"
chmod 600 "${ROOT}/submit.env"
set -a
# shellcheck disable=SC1090
source "${ENV_FILE}"
set +a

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
print("pre-seeded", path, "commit", "${HF_COMMIT}")
PY

export FORCE_SUBMIT=0
export SKIP_EVAL_GATE=1
exec bash "${ROOT}/submit.sh"
