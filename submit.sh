#!/usr/bin/env bash
# submit.sh — OpenRoboto upload → burn → announce (PM2 oneshot, foreground)
# Start via: bash /root/OpenRobot/start_pm2_submit.sh
set -euo pipefail

ROOT="/root/OpenRobot"
SUBNET="${ROOT}/openroboto-subnet"
ENV_FILE="${ROOT}/submit.env"

# Preserve CLI / pre-exported overrides so `FORCE_SUBMIT=1 ./submit.sh` wins
# over whatever is stored in submit.env.
_CLI_FORCE_SUBMIT="${FORCE_SUBMIT-}"
_CLI_SKIP_EVAL_GATE="${SKIP_EVAL_GATE-}"
_CLI_MODEL_DIR="${MODEL_DIR-}"
_CLI_HOTKEY_SS58="${HOTKEY_SS58-}"
_CLI_COLDKEY="${COLDKEY-}"
_CLI_HOTKEY_NAME="${HOTKEY_NAME-}"
_CLI_HF_USER="${HF_USER-}"

# Load env file if present (simple KEY=value lines)
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

# Restore CLI overrides (empty string means "was unset" — keep file/default)
[[ -n "${_CLI_FORCE_SUBMIT}" ]] && FORCE_SUBMIT="${_CLI_FORCE_SUBMIT}"
[[ -n "${_CLI_SKIP_EVAL_GATE}" ]] && SKIP_EVAL_GATE="${_CLI_SKIP_EVAL_GATE}"
[[ -n "${_CLI_MODEL_DIR}" ]] && MODEL_DIR="${_CLI_MODEL_DIR}"
[[ -n "${_CLI_HOTKEY_SS58}" ]] && HOTKEY_SS58="${_CLI_HOTKEY_SS58}"
[[ -n "${_CLI_COLDKEY}" ]] && COLDKEY="${_CLI_COLDKEY}"
[[ -n "${_CLI_HOTKEY_NAME}" ]] && HOTKEY_NAME="${_CLI_HOTKEY_NAME}"
[[ -n "${_CLI_HF_USER}" ]] && HF_USER="${_CLI_HF_USER}"

# Final trained challenger (Fine_Tune_v4) + miner identity (ai / aiu21)
MODEL_DIR="${MODEL_DIR:-${ROOT}/tmp/pi05-challenger-v4}"
ROUND="${ROUND:-1}"
MINER_CONFIG="${MINER_CONFIG:-${ROOT}/miner.yaml}"
FORCE_SUBMIT="${FORCE_SUBMIT:-0}"
SKIP_EVAL_GATE="${SKIP_EVAL_GATE:-0}"
HF_USER="${HF_USER:-joseneto023dev}"
HOTKEY_SS58="${HOTKEY_SS58:-5E9dGEA9i2382kocUdCfxReCXAajzdzHKdW7aAxJBYQz5qqu}"
COLDKEY="${COLDKEY:-ai}"
HOTKEY_NAME="${HOTKEY_NAME:-aiu21}"
STATE_DIR="${SUBNET}/state"
PYTHON_LOCAL="/usr/bin/python3"
PYTHON_SUBNET="/usr/bin/python3"
export PATH="${HOME}/.local/bin:${PATH}"
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export COLDKEY HOTKEY_NAME HF_USER HOTKEY_SS58

mkdir -p "${ROOT}/logs" "${STATE_DIR}" "${ROOT}/tmp"

log()  { printf '[openrobot-submit] %s\n' "$*"; }
die()  { log "ERROR: $*"; exit 1; }

ensure_subnet_venv() {
  "${PYTHON_SUBNET}" -c "import bittensor, yaml, huggingface_hub" \
    || die "system python missing bittensor/yaml/huggingface_hub"
}

ensure_miner_yaml() {
  if [[ ! -f "${MINER_CONFIG}" ]]; then
    [[ -f "${ROOT}/miner.yaml.example" ]] || die "missing miner.yaml.example"
    cp "${ROOT}/miner.yaml.example" "${MINER_CONFIG}"
    die "Created ${MINER_CONFIG} from template — fill token/wallet, then re-run"
  fi

  HOTKEY_SS58="${HOTKEY_SS58}" HF_USER="${HF_USER}" HF_TOKEN="${HF_TOKEN:-}" \
  WALLET_PASSWORD="${WALLET_PASSWORD:-}" COLDKEY="${COLDKEY:-}" HOTKEY_NAME="${HOTKEY_NAME:-}" \
  WALLET_PATH="${WALLET_PATH:-}" NETWORK="${NETWORK:-}" NETUID="${NETUID:-}" \
  MINER_CONFIG="${MINER_CONFIG}" \
  "${PYTHON_LOCAL}" - <<'PY'
import os, yaml
from pathlib import Path
p = Path(os.environ["MINER_CONFIG"])
data = yaml.safe_load(p.read_text()) or {}
subnet = data.setdefault("subnet", {})
hf = data.setdefault("huggingface", {})
urls = data.setdefault("urls", {})
if os.environ.get("HOTKEY_SS58"):
    subnet["hotkey_ss58"] = os.environ["HOTKEY_SS58"].strip()
if os.environ.get("COLDKEY"):
    subnet["coldkey"] = os.environ["COLDKEY"].strip()
if os.environ.get("HOTKEY_NAME"):
    subnet["hotkey"] = os.environ["HOTKEY_NAME"].strip()
if os.environ.get("WALLET_PATH"):
    subnet["wallet_path"] = os.environ["WALLET_PATH"].strip()
if os.environ.get("WALLET_PASSWORD"):
    subnet["wallet_password"] = os.environ["WALLET_PASSWORD"]
if os.environ.get("NETWORK"):
    subnet["network"] = os.environ["NETWORK"].strip()
if os.environ.get("NETUID"):
    subnet["netuid"] = int(os.environ["NETUID"])
if os.environ.get("HF_TOKEN"):
    hf["token"] = os.environ["HF_TOKEN"].strip()
if os.environ.get("HF_USER"):
    hf["username"] = os.environ["HF_USER"].strip()
urls.setdefault("control_json", "https://api.openroboto.ai/control.json")
p.write_text(yaml.safe_dump(data, sort_keys=False))
hk = (subnet.get("hotkey_ss58") or "").strip()
token = (hf.get("token") or "").strip()
user = (hf.get("username") or "").strip()
assert hk.startswith("5") and len(hk) >= 12, "invalid hotkey_ss58"
assert token and not token.startswith("hf_xxx"), "huggingface.token missing"
assert user and not user.startswith("<"), "huggingface.username missing"
print(f"protocol_repo={user}/pi05-{hk[-12:]}")
PY
}

check_eval_gate() {
  if [[ "${FORCE_SUBMIT}" == "1" || "${SKIP_EVAL_GATE}" == "1" ]]; then
    log "Eval gate SKIPPED (FORCE_SUBMIT=${FORCE_SUBMIT})"
    return 0
  fi
  log "Checking local real-eval submit recommendation..."
  "${PYTHON_LOCAL}" - <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "/root/OpenRobot/openrobot-local-tester")
from recommendation import build_recommendation
ROOT = Path("/root/OpenRobot")
king = {}
kp = ROOT / "cache" / "current_king.json"
if kp.exists():
    king = json.loads(kp.read_text())
runs_path = ROOT / "openrobot-local-tester" / "tester_runs.json"
best = None
if runs_path.exists():
    for r in (json.loads(runs_path.read_text()).get("runs") or []):
        if r.get("status") == "completed" and r.get("eval_mode") == "real":
            best = r
            break
real = ROOT / "tmp" / "pi05-challenger-build" / "real_eval_results.json"
if best is None and real.exists():
    d = json.loads(real.read_text())
    best = {
        "status": "completed", "eval_mode": "real",
        "avg_score": d.get("total_score"),
        "king_score": d.get("king_score") or king.get("official_score"),
        "required_to_dethrone": d.get("required_to_dethrone"),
        "delta_vs_king": d.get("delta_vs_king"),
        "beats_king": d.get("beats_king"),
        "suite_scores": {},
    }
if best is None:
    print("BLOCKED: no REAL completed local eval for challenger")
    sys.exit(3)
rec = build_recommendation(best, king)
print("VERDICT:", rec.get("verdict"))
print("HEADLINE:", rec.get("headline"))
print("CAN_SUBMIT:", rec.get("can_submit"))
if not rec.get("can_submit"):
    print("BLOCKED: set FORCE_SUBMIT=1 to bypass (burns TAO)")
    sys.exit(3)
print("GATE PASSED")
PY
}

seed_round_state() {
  [[ -d "${MODEL_DIR}" ]] || die "MODEL_DIR missing: ${MODEL_DIR}"
  [[ -f "${MODEL_DIR}/model.safetensors" || -d "${MODEL_DIR}/params" ]] \
    || die "MODEL_DIR needs model.safetensors or params/"
  ROUND="${ROUND}" MODEL_DIR="${MODEL_DIR}" STATE_DIR="${STATE_DIR}" FORCE_SUBMIT="${FORCE_SUBMIT}" \
  HOTKEY_SS58="${HOTKEY_SS58}" \
  "${PYTHON_LOCAL}" - <<'PY'
import json, os
from pathlib import Path
from datetime import datetime, timezone
state_dir = Path(os.environ["STATE_DIR"]); state_dir.mkdir(parents=True, exist_ok=True)
round_num = int(os.environ["ROUND"])
model_dir = Path(os.environ["MODEL_DIR"]).resolve()
path = state_dir / f"round_{round_num}.json"
metrics = {}
ri = model_dir / "round_info.json"
if ri.exists():
    metrics = (json.loads(ri.read_text()).get("metrics") or {})
existing = json.loads(path.read_text()) if path.exists() else {}
hotkey = os.environ.get("HOTKEY_SS58", "")
state = {**existing, "round": round_num, "round_output": str(model_dir),
         "training_metrics": metrics or existing.get("training_metrics") or {},
         "status": "completed", "updated_at": datetime.now(timezone.utc).isoformat(),
         "hotkey_ss58": hotkey or existing.get("hotkey_ss58")}
wrong_wallet = bool(hotkey and existing.get("hotkey_ss58") and existing.get("hotkey_ss58") != hotkey)
if os.environ.get("FORCE_SUBMIT") == "1" or wrong_wallet:
    state["step"] = "train"
    for k in ("burn_tx_hash", "burn_block"):
        state.pop(k, None)
    if wrong_wallet:
        print("dropped burn receipt: state hotkey !=", hotkey[-12:])
    for k in ("hf_repo_id", "hf_url", "hf_commit"):
        if os.environ.get("FORCE_SUBMIT") == "1":
            state.pop(k, None)
path.write_text(json.dumps(state, indent=2))
print("seeded", path)
PY
}

main() {
  local repo_id="${HF_USER}/pi05-${HOTKEY_SS58: -12}"
  log "============================================================"
  log "OpenRoboto SUBMIT  netuid=80"
  log "wallet      coldkey=${COLDKEY}  hotkey=${HOTKEY_NAME}"
  log "hotkey_ss58=${HOTKEY_SS58}"
  log "hotkey_tail=${HOTKEY_SS58: -12}"
  log "hf_user    =${HF_USER}"
  log "hf_repo    =${repo_id}"
  log "hf_url     =https://huggingface.co/${repo_id}"
  log "model_dir  =${MODEL_DIR}"
  log "FORCE_SUBMIT=${FORCE_SUBMIT}"
  log "============================================================"
  [[ -f "${MODEL_DIR}/model.safetensors" || -d "${MODEL_DIR}/params" ]] \
    || die "MODEL_DIR missing weights: ${MODEL_DIR}"
  [[ -f "${MODEL_DIR}/assets/physical-intelligence/libero/norm_stats.json" ]] \
    || die "MODEL_DIR missing norm_stats.json under assets/physical-intelligence/libero/"
  ensure_miner_yaml
  check_eval_gate
  seed_round_state
  ensure_subnet_venv
  cd "${SUBNET}"
  ARGS=(submit --config "${MINER_CONFIG}" --round "${ROUND}" --output-dir "${MODEL_DIR}")
  [[ "${FORCE_SUBMIT}" == "1" ]] && ARGS+=(--force)
  # exec keeps PM2 attached to rt.py (no orphan bash exit)
  exec "${PYTHON_SUBNET}" "${SUBNET}/rt.py" "${ARGS[@]}"
}

main "$@"
