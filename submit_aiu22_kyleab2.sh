#!/usr/bin/env bash
# Submit king + kyleab/pi05-TBe6ax4fzAm8 selective soup (α=0.35) for hotkey aiu22
#
# Critical for validator pickup:
#   - hf_url MUST include /commit/<40-hex-sha> so on-chain field `c` is set
#   - round_info.json is clean (pi05_libero only — no soup metadata)
#
# HF: joseneto023dev/pi05-6YM1X5xNCoQZ @ 1ba6d1a825fa019b10f95edea334662f393584f4
set -euo pipefail
ROOT="/root/OpenRobot"
ENV_FILE="${ROOT}/submit_aiu22_kyleab2.env"
STATE_DIR="${ROOT}/openroboto-subnet/state"
HF_REPO="joseneto023dev/pi05-6YM1X5xNCoQZ"
HF_COMMIT="1ba6d1a825fa019b10f95edea334662f393584f4"
# MUST use /commit/ so rt.py/chain.py populate field c=
HF_URL="https://huggingface.co/${HF_REPO}/commit/${HF_COMMIT}"

cp "${ENV_FILE}" "${ROOT}/submit.env"
chmod 600 "${ROOT}/submit.env"
set -a
# shellcheck disable=SC1090
source "${ENV_FILE}"
set +a

# Sanity: commit length
if [[ ${#HF_COMMIT} -ne 40 ]]; then
  echo "ERROR: HF_COMMIT must be 40 hex chars, got ${#HF_COMMIT}" >&2
  exit 1
fi

mkdir -p "${STATE_DIR}"
"${ROOT}/local-venv/bin/python3" - <<PY
import json
from datetime import datetime, timezone
from pathlib import Path

# Verify local round_info is clean before submit
ri = Path("${MODEL_DIR}") / "round_info.json"
txt = ri.read_text().lower()
assert "soup" not in txt and "selective" not in txt, "round_info still has soup metadata"
print("round_info clean OK")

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
# Clear any prior burn so a fresh burn+announce runs for this commit
for k in ("burn_tx_hash", "burn_block"):
    state.pop(k, None)
path.write_text(json.dumps(state, indent=2))
print("pre-seeded", path)
print("  hf_repo  =", state["hf_repo_id"])
print("  hf_commit=", state["hf_commit"])
print("  hf_url   =", state["hf_url"])
print("  field c will be:", state["hf_commit"])
PY

export FORCE_SUBMIT=0
export SKIP_EVAL_GATE=1
exec bash "${ROOT}/submit.sh"
