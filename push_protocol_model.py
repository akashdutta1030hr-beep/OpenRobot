#!/usr/bin/env python3
"""
push_protocol_model.py — Upload challenger checkpoint under the official HF repo name.

Protocol rule (SUBNET_OVERVIEW / miner.build_hf_repo_id):
  {hf_username}/pi05-{hotkey_ss58_last_12}

The dashboard "MODEL / HF" green line is this repo id.
The separate HF git commit SHA (40-hex) is pinned later in the chain commitment
field `c` by rt.py — it is NOT the repo suffix.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, create_repo, login, upload_folder


DEFAULT_MODEL_DIR = "/root/OpenRobot/tmp/pi05-challenger-build"
DEFAULT_HF_USER = "joseneto023dev"
# Token already used by fine_tune_and_push.py in this workspace.
DEFAULT_HF_TOKEN = os.environ.get("HF_TOKEN", "")


def build_repo_id(hf_user: str, hotkey_ss58: str) -> str:
    hotkey = (hotkey_ss58 or "").strip()
    if not hotkey.startswith("5") or len(hotkey) < 12:
        raise SystemExit(
            "Invalid --hotkey-ss58. Provide your full Bittensor hotkey SS58 "
            "(starts with '5'). Repo must be named pi05-{last_12_chars}."
        )
    return f"{hf_user}/pi05-{hotkey[-12:]}"


def parse_args():
    p = argparse.ArgumentParser(description="Push model to protocol-correct HF repo name")
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--hf-user", default=os.environ.get("HF_USER", DEFAULT_HF_USER))
    p.add_argument("--hf-token", default=DEFAULT_HF_TOKEN)
    p.add_argument("--hotkey-ss58", required=True, help="Full miner hotkey SS58 (last 12 chars become repo suffix)")
    p.add_argument("--dry-run", action="store_true", help="Print target repo id only")
    return p.parse_args()


def main():
    args = parse_args()
    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        raise SystemExit(f"Model dir not found: {model_dir}")

    has_pt = (model_dir / "model.safetensors").exists()
    has_jax = (model_dir / "params").is_dir()
    if not (has_pt or has_jax):
        raise SystemExit("Model dir missing model.safetensors or params/")

    repo_id = build_repo_id(args.hf_user, args.hotkey_ss58)
    print("=" * 60)
    print("Protocol HF repo naming")
    print("=" * 60)
    print(f"hotkey_ss58 : {args.hotkey_ss58}")
    print(f"hotkey_tail : {args.hotkey_ss58[-12:]}")
    print(f"repo_id     : {repo_id}")
    print(f"model_dir   : {model_dir}")
    print()
    print("Note: other miners' green names like pi05-11MGiDwjQu4y are")
    print("hotkey-tail suffixes, NOT git commits. The git commit SHA is")
    print("shown separately as revision and pinned on-chain as field 'c'.")

    if args.dry_run:
        print("\n[dry-run] skipping upload")
        return

    login(token=args.hf_token)
    create_repo(repo_id=repo_id, token=args.hf_token, repo_type="model", exist_ok=True, private=False)
    upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        token=args.hf_token,
        commit_message=f"Protocol challenger upload for hotkey tail {args.hotkey_ss58[-12:]}",
    )

    api = HfApi(token=args.hf_token)
    info = api.repo_info(repo_id, repo_type="model")
    commit = info.sha
    meta = {
        "hf_repo_id": repo_id,
        "hf_commit": commit,
        "hotkey_ss58": args.hotkey_ss58,
        "hotkey_tail": args.hotkey_ss58[-12:],
        "model_dir": str(model_dir),
        "hf_url": f"https://huggingface.co/{repo_id}/tree/{commit}",
    }
    out = Path("/root/OpenRobot/tmp/protocol_push_info.json")
    out.write_text(json.dumps(meta, indent=2))
    print("\n🎉 Upload complete")
    print(f"   repo   : https://huggingface.co/{repo_id}")
    print(f"   commit : {commit}")
    print(f"   saved  : {out}")
    print("\nNext: use this repo+commit with rt.py submit (burn+announce).")


if __name__ == "__main__":
    main()
