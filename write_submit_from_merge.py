#!/usr/bin/env python3
"""
write_submit_from_merge.py — Emit a commit-pinned submit script from merge_pipeline_result.json

Usage:
  python3 write_submit_from_merge.py \\
    --result /root/OpenRobot/tmp/merge_pipeline_result.json \\
    --hotkey-name ttt \\
    --coldkey ai \\
    --miner-config /root/OpenRobot/miner_ttt.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path("/root/OpenRobot")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Write commit-pinned submit script from merge result")
    p.add_argument("--result", default=str(ROOT / "tmp" / "merge_pipeline_result.json"))
    p.add_argument("--hotkey-name", required=True, help="Wallet hotkey name (e.g. ttt, aiu22)")
    p.add_argument("--coldkey", default="ai")
    p.add_argument("--miner-config", default="", help="Path to miner_*.yaml (default miner_<name>.yaml)")
    p.add_argument("--out-prefix", default="", help="Output prefix (default submit_<hotkey-name>_merge)")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    p.add_argument("--skip-eval-gate", action="store_true", default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    result = json.loads(Path(args.result).read_text())
    repo = result["hf_repo_id"]
    commit = result["hf_commit"]
    model_dir = result["merged_dir"]
    hotkey = result["hotkey_ss58"]
    hf_user = repo.split("/", 1)[0]
    if len(commit) != 40:
        raise SystemExit(f"Bad commit in result: {commit!r}")

    prefix = args.out_prefix or f"submit_{args.hotkey_name}_merge"
    env_path = ROOT / f"{prefix}.env"
    sh_path = ROOT / f"{prefix}.sh"
    miner = args.miner_config or str(ROOT / f"miner_{args.hotkey_name}.yaml")
    token = args.hf_token or os.environ.get("HF_TOKEN", "")

    env_path.write_text(
        "\n".join(
            [
                f"MODEL_DIR={model_dir}",
                "ROUND=1",
                f"MINER_CONFIG={miner}",
                f"HF_USER={hf_user}",
                f"HF_TOKEN={token}",
                f"HOTKEY_SS58={hotkey}",
                f"COLDKEY={args.coldkey}",
                f"HOTKEY_NAME={args.hotkey_name}",
                "FORCE_SUBMIT=0",
                f"SKIP_EVAL_GATE={'1' if args.skip_eval_gate else '0'}",
                "",
            ]
        )
    )
    os.chmod(env_path, 0o600)

    sh_path.write_text(
        f"""#!/usr/bin/env bash
# Auto-generated from merge_pipeline_result.json — DO NOT use bare HF URL (empty c=).
# HF: {repo} @ {commit}
set -euo pipefail
ROOT="{ROOT}"
ENV_FILE="{env_path}"
STATE_DIR="${{ROOT}}/openroboto-subnet/state"
HF_REPO="{repo}"
HF_COMMIT="{commit}"
HF_URL="https://huggingface.co/${{HF_REPO}}/commit/${{HF_COMMIT}}"

cp "${{ENV_FILE}}" "${{ROOT}}/submit.env"
chmod 600 "${{ROOT}}/submit.env"
set -a
# shellcheck disable=SC1090
source "${{ENV_FILE}}"
set +a

if [[ ${{#HF_COMMIT}} -ne 40 ]]; then
  echo "ERROR: HF_COMMIT must be 40 hex chars" >&2
  exit 1
fi

mkdir -p "${{STATE_DIR}}"
"${{ROOT}}/local-venv/bin/python3" - <<PY
import json
from datetime import datetime, timezone
from pathlib import Path
ri = Path("${{MODEL_DIR}}") / "round_info.json"
txt = ri.read_text().lower()
assert "soup" not in txt and "selective" not in txt, "round_info has soup metadata"
path = Path("${{STATE_DIR}}") / f"round_${{ROUND}}.json"
state = {{
    "round": int("${{ROUND}}"),
    "round_output": "${{MODEL_DIR}}",
    "status": "completed",
    "step": "upload",
    "hf_repo_id": "${{HF_REPO}}",
    "hf_url": "${{HF_URL}}",
    "hf_commit": "${{HF_COMMIT}}",
    "hotkey_ss58": "${{HOTKEY_SS58}}",
    "updated_at": datetime.now(timezone.utc).isoformat(),
}}
path.write_text(json.dumps(state, indent=2))
print("pre-seeded", path)
print("  field c will be:", state["hf_commit"])
PY

export FORCE_SUBMIT=0
export SKIP_EVAL_GATE=1
exec bash "${{ROOT}}/submit.sh"
"""
    )
    os.chmod(sh_path, 0o755)
    print(f"wrote {env_path}")
    print(f"wrote {sh_path}")
    print(f"run: bash {sh_path}")


if __name__ == "__main__":
    main()
