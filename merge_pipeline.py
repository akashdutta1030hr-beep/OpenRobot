#!/usr/bin/env python3
"""
merge_pipeline.py — One-shot OpenRoboto selective soup pipeline.

Given any challenger HF model + your hotkey / HF account:
  1) Download challenger (JAX params/ or PyTorch model.safetensors)
  2) Convert JAX → PyTorch bf16 when needed
  3) Selective-merge with current king (attention kept from king)
  4) Write clean round_info.json (no soup metadata)
  5) Upload to {hf_user}/pi05-{hotkey_last_12}
  6) Emit commit-pinned URLs for a safe on-chain announce

Examples:
  export HF_TOKEN=hf_xxx
  python3 merge_pipeline.py \\
    --challenger https://huggingface.co/kyleab/pi05-scmGbsBoEmiQ/tree/09ecbfb798b7ab080fd5f54b60b3830d7e1a52e0 \\
    --hotkey-ss58 5HY59A1UQNePS6k2AyPFCezppRTYkxHcaJHjVp4ctFRKAf5G \\
    --hf-user akashdutta1030 \\
    --alpha 0.35

  # Local-only (no upload):
  python3 merge_pipeline.py \\
    --challenger kyleab/pi05-TBe6ax4fzAm8@0a158c583a44 \\
    --hotkey-ss58 5HY59... \\
    --hf-user akashdutta1030 \\
    --skip-upload
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path("/root/OpenRobot")
KING_DEFAULT = ROOT / "cache" / "pi05_king_current_pytorch"
PEER_CACHE = ROOT / "cache" / "peer_models"
TMP = ROOT / "tmp"
OPENPI = ROOT / "openroboto-evaluation" / "third_party" / "openpi"
CONVERT_SCRIPT = OPENPI / "examples" / "convert_jax_model_to_pytorch.py"
OPENPI_PY = OPENPI / ".venv" / "bin" / "python"
MERGE_SCRIPT = ROOT / "merge_checkpoints_selective.py"
CHECK_MODEL = ROOT / "openrobot-local-tester" / "check_model.py"
LOCAL_PY = ROOT / "local-venv" / "bin" / "python3"
RESULT_JSON = TMP / "merge_pipeline_result.json"


def log(msg: str = "") -> None:
    print(msg, flush=True)


def die(msg: str, code: int = 1) -> None:
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def parse_challenger_ref(ref: str) -> tuple[str, str | None]:
    """Return (repo_id, revision|None) from URL or user/repo[@rev]."""
    ref = (ref or "").strip()
    if not ref:
        die("--challenger is required")

    # Bare path to local dir
    p = Path(ref)
    if p.is_dir() and ((p / "model.safetensors").exists() or (p / "params").is_dir()):
        return f"local/{p.name}", None  # special — handled by caller via local_dir

    # user/repo@rev
    if re.match(r"^[^/]+/[^/@]+@.+$", ref) and "://" not in ref:
        repo, rev = ref.split("@", 1)
        return repo, rev.strip() or None

    # user/repo
    if re.match(r"^[^/]+/[^/]+$", ref) and "://" not in ref:
        return ref, None

    # HF URL
    if "huggingface.co" in ref or ref.startswith("http"):
        path = urlparse(ref).path.strip("/")
        # user/repo[/tree|commit|blob/rev]/...]
        parts = path.split("/")
        if len(parts) < 2:
            die(f"Cannot parse HF URL: {ref}")
        repo = f"{parts[0]}/{parts[1]}"
        rev = None
        if len(parts) >= 4 and parts[2] in ("tree", "commit", "blob"):
            rev = parts[3]
        return repo, rev

    die(f"Unrecognized --challenger ref: {ref}")


def peer_cache_dir(repo_id: str, revision: str | None) -> Path:
    safe_repo = repo_id.replace("/", "__")
    rev = (revision or "main")[:12]
    return PEER_CACHE / f"{safe_repo}@{rev}"


def model_ready(path: Path) -> bool:
    if not path.is_dir():
        return False
    if (path / ".download_in_progress").exists():
        return False
    has_pt = (path / "model.safetensors").exists()
    has_jax = (path / "params").is_dir()
    has_stats = (
        (path / "norm_stats.json").exists()
        or (path / "assets" / "physical-intelligence" / "libero" / "norm_stats.json").exists()
    )
    return (has_pt or has_jax) and has_stats


def download_challenger(repo_id: str, revision: str | None, token: str | None) -> Path:
    dest = peer_cache_dir(repo_id, revision)
    if model_ready(dest) and (dest / ".download_complete").exists():
        log(f"[1/5] Challenger already cached: {dest}")
        return dest

    log(f"[1/5] Downloading {repo_id}" + (f"@{revision}" if revision else "") + f" → {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / ".download_in_progress").write_text("1\n")
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(dest),
            local_dir_use_symlinks=False,
            token=token,
        )
    except Exception as e:
        (dest / ".download_in_progress").unlink(missing_ok=True)
        die(f"Download failed: {e}")
    (dest / ".download_in_progress").unlink(missing_ok=True)
    (dest / ".download_complete").write_text(datetime.now(timezone.utc).isoformat() + "\n")
    if not model_ready(dest):
        die(f"Download finished but checkpoint incomplete under {dest}")
    log(f"      OK ({_du(dest)})")
    return dest


def _du(path: Path) -> str:
    try:
        out = subprocess.check_output(["du", "-sh", str(path)], text=True)
        return out.split()[0]
    except Exception:
        return "?"


def ensure_pytorch(chall_dir: Path, label: str) -> Path:
    """Return a dir with model.safetensors (convert JAX if needed)."""
    if (chall_dir / "model.safetensors").exists():
        log(f"[2/5] Challenger already PyTorch: {chall_dir}/model.safetensors")
        return chall_dir

    if not (chall_dir / "params").is_dir():
        die(f"No model.safetensors or params/ under {chall_dir}")

    if not CONVERT_SCRIPT.exists() or not OPENPI_PY.exists():
        die(f"Missing OpenPI converter at {CONVERT_SCRIPT} / {OPENPI_PY}")

    out = TMP / f"{label}-pytorch"
    if (out / "model.safetensors").exists():
        log(f"[2/5] Reusing prior conversion: {out}")
        return out

    log(f"[2/5] Converting JAX → PyTorch bf16 → {out}")
    cmd = [
        str(OPENPI_PY),
        str(CONVERT_SCRIPT),
        "--checkpoint_dir",
        str(chall_dir),
        "--config_name",
        "pi05_libero",
        "--output_path",
        str(out),
        "--precision",
        "bfloat16",
    ]
    rc = subprocess.call(cmd, cwd=str(OPENPI))
    if rc != 0 or not (out / "model.safetensors").exists():
        die(f"JAX→PyTorch conversion failed (rc={rc})")
    # Copy norm stats if converter omitted them
    src_stats = chall_dir / "assets"
    if src_stats.is_dir() and not (out / "assets").exists():
        shutil.copytree(src_stats, out / "assets")
    log(f"      OK ({_du(out / 'model.safetensors')})")
    return out


def write_clean_round_info(out_dir: Path) -> None:
    payload = {
        "model": "pi05",
        "config": "pi05_libero",
        "round_num": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "round_info.json").write_text(json.dumps(payload, indent=2) + "\n")


def selective_merge(king_dir: Path, chall_pt: Path, out_dir: Path, alpha: float) -> Path:
    log(f"[3/5] Selective merge α={alpha:.2f}")
    log(f"      king={king_dir}")
    log(f"      chall={chall_pt}")
    log(f"      out ={out_dir}")
    if not (king_dir / "model.safetensors").exists():
        die(f"King PyTorch missing: {king_dir}/model.safetensors")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [
        str(OPENPI_PY if OPENPI_PY.exists() else LOCAL_PY),
        str(MERGE_SCRIPT),
        "--king",
        str(king_dir),
        "--challenger",
        str(chall_pt),
        "--output",
        str(out_dir),
        "--alpha",
        str(alpha),
    ]
    rc = subprocess.call(cmd)
    if rc != 0 or not (out_dir / "model.safetensors").exists():
        die(f"Merge failed (rc={rc})")
    write_clean_round_info(out_dir)
    txt = (out_dir / "round_info.json").read_text().lower()
    if "soup" in txt or "selective" in txt:
        die("round_info still contains soup metadata")
    log("      clean round_info OK")
    return out_dir


def run_precheck(model_dir: Path) -> None:
    log("[4/5] Pre-eval structural check")
    py = str(LOCAL_PY if LOCAL_PY.exists() else sys.executable)
    if not CHECK_MODEL.exists():
        log("      skip (check_model.py missing)")
        return
    rc = subprocess.call([py, str(CHECK_MODEL), "--model", str(model_dir)])
    if rc != 0:
        die(f"Pre-eval check failed (rc={rc})")


def build_repo_id(hf_user: str, hotkey_ss58: str) -> str:
    hotkey = hotkey_ss58.strip()
    if not hotkey.startswith("5") or len(hotkey) < 12:
        die("Invalid --hotkey-ss58 (need full SS58 starting with 5)")
    return f"{hf_user.strip()}/pi05-{hotkey[-12:]}"


def upload_model(
    model_dir: Path,
    repo_id: str,
    token: str,
    hotkey_ss58: str,
    commit_message: str | None = None,
) -> dict[str, Any]:
    log(f"[5/5] Uploading → https://huggingface.co/{repo_id}")
    from huggingface_hub import HfApi, create_repo, login, upload_folder

    msg = commit_message or f"OpenRoboto model upload for hotkey tail {hotkey_ss58[-12:]}"
    login(token=token)
    create_repo(repo_id=repo_id, token=token, repo_type="model", exist_ok=True, private=False)
    upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        token=token,
        commit_message=msg,
    )
    api = HfApi(token=token)
    info = api.repo_info(repo_id, repo_type="model")
    commit = info.sha
    if not commit or len(commit) != 40:
        die(f"Upload succeeded but commit SHA invalid: {commit!r}")
    meta = {
        "hf_repo_id": repo_id,
        "hf_commit": commit,
        "hf_url_tree": f"https://huggingface.co/{repo_id}/tree/{commit}",
        "hf_url_commit": f"https://huggingface.co/{repo_id}/commit/{commit}",
        "hotkey_ss58": hotkey_ss58,
        "hotkey_tail": hotkey_ss58[-12:],
        "model_dir": str(model_dir),
    }
    log(f"      commit={commit}")
    log(f"      pin this for announce: {meta['hf_url_commit']}")
    return meta


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", s)[:80].strip("-")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download challenger → selective-merge with king → upload to your HF repo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--challenger",
        required=True,
        help="HF URL, user/repo, user/repo@rev, or local checkpoint dir",
    )
    p.add_argument("--hotkey-ss58", required=True, help="Full miner hotkey SS58")
    p.add_argument("--hf-user", required=True, help="Your Hugging Face username")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""), help="HF write token (or HF_TOKEN)")
    p.add_argument("--alpha", type=float, default=0.35, help="Challenger mix for non-attention layers")
    p.add_argument("--king", default=str(KING_DEFAULT), help="Local king PyTorch dir")
    p.add_argument(
        "--output",
        default="",
        help="Merged output dir (default: tmp/pi05-merge-<challenger>-aXX)",
    )
    p.add_argument("--skip-upload", action="store_true", help="Stop after local merge + precheck")
    p.add_argument("--skip-precheck", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Print plan only")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    king_dir = Path(args.king)
    token = (args.hf_token or "").strip() or None
    local_chall: Path | None = None

    # Local dir shortcut
    chall_path = Path(args.challenger)
    if chall_path.is_dir() and (
        (chall_path / "model.safetensors").exists() or (chall_path / "params").is_dir()
    ):
        local_chall = chall_path.resolve()
        repo_id, revision = f"local/{chall_path.name}", None
    else:
        repo_id, revision = parse_challenger_ref(args.challenger)

    target_repo = build_repo_id(args.hf_user, args.hotkey_ss58)
    label = slug(f"{repo_id.replace('/', '__')}-{(revision or 'main')[:12]}")
    out_dir = Path(args.output) if args.output else TMP / f"pi05-merge-{label}-a{int(args.alpha * 100):02d}"

    log("=" * 72)
    log("OpenRoboto merge pipeline")
    log("=" * 72)
    log(f"  challenger : {args.challenger}")
    log(f"  parsed     : {repo_id}" + (f"@{revision}" if revision else ""))
    log(f"  king       : {king_dir}")
    log(f"  alpha      : {args.alpha}")
    log(f"  output     : {out_dir}")
    log(f"  hf repo    : {target_repo}")
    log(f"  hotkey     : {args.hotkey_ss58} (tail={args.hotkey_ss58[-12:]})")
    log(f"  upload     : {not args.skip_upload}")
    log("=" * 72)

    if args.dry_run:
        log("[dry-run] exiting")
        return

    if not args.skip_upload and not token:
        die("HF write token required for upload (pass --hf-token or export HF_TOKEN)")

    if local_chall is not None:
        log(f"[1/5] Using local challenger: {local_chall}")
        chall_dir = local_chall
    else:
        chall_dir = download_challenger(repo_id, revision, token)

    chall_pt = ensure_pytorch(chall_dir, label)
    selective_merge(king_dir, chall_pt, out_dir, args.alpha)

    if not args.skip_precheck:
        run_precheck(out_dir)
    else:
        log("[4/5] Precheck skipped")

    result: dict[str, Any] = {
        "challenger_ref": args.challenger,
        "challenger_repo": repo_id,
        "challenger_revision": revision,
        "challenger_local": str(chall_dir),
        "challenger_pytorch": str(chall_pt),
        "king": str(king_dir),
        "alpha": args.alpha,
        "merged_dir": str(out_dir),
        "hf_repo_id": target_repo,
        "hotkey_ss58": args.hotkey_ss58,
        "hotkey_tail": args.hotkey_ss58[-12:],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    if args.skip_upload:
        log("[5/5] Upload skipped")
    else:
        assert token
        up = upload_model(out_dir, target_repo, token, args.hotkey_ss58)
        result.update(up)

    TMP.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    # Also drop a copy next to the merge
    (out_dir / "merge_pipeline_result.json").write_text(json.dumps(result, indent=2) + "\n")

    log()
    log("=" * 72)
    log("DONE")
    log(f"  merged_dir : {out_dir}")
    log(f"  result     : {RESULT_JSON}")
    if result.get("hf_commit"):
        log(f"  hf_repo    : https://huggingface.co/{result['hf_repo_id']}")
        log(f"  hf_commit  : {result['hf_commit']}")
        log(f"  announce c : must use /commit/{result['hf_commit']}")
        log()
        log("Next submit (example):")
        log(f"  HF_REPO={result['hf_repo_id']}")
        log(f"  HF_COMMIT={result['hf_commit']}")
        log(f"  HF_URL=https://huggingface.co/{result['hf_repo_id']}/commit/{result['hf_commit']}")
    log("=" * 72)


if __name__ == "__main__":
    main()
