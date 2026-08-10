#!/usr/bin/env python3
"""
fine_tune_and_push_pipeline.py — Auto fine-tune from king using fine_tune_and_push.py

This is the Multimodal-V3 / train.json path (NOT the real LeRobot openpi trainer).
For the real LIBERO pipeline, use fine_tune_pipeline.py instead.

Pipeline:
  1) Resolve king (live / HF URL / local)
  2) Download + convert JAX→PyTorch if needed
  3) Run fine_tune_and_push.py with --base-dir=<king_pt>
  4) Optional HF upload (protocol repo name)
  5) Optional local MuJoCo eval
  6) Write fine_tune_and_push_pipeline_result.json

Examples:
  python3 fine_tune_and_push_pipeline.py --preset gentle --run-name v21m --skip-upload

  export HF_TOKEN=hf_xxx
  python3 fine_tune_and_push_pipeline.py \\
    --king https://huggingface.co/dsaddsaf/pi05-kppXFPDgR7Tj/tree/f5dc973... \\
    --preset king_hop \\
    --run-name v22m \\
    --upload \\
    --hf-user akashdutta1030 \\
    --hotkey-ss58 5HY59A1UQNePS6k2AyPFCezppRTYkxHcaJHjVp4ctFRKAf5G
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path("/root/OpenRobot")
sys.path.insert(0, str(ROOT))

from fine_tune_pipeline import (  # noqa: E402
    LOCAL_PY,
    ensure_king_pytorch,
    fetch_live_king_meta,
    gpu_busy,
    resolve_king_source,
    run_local_eval,
    slug,
)
from merge_pipeline import (  # noqa: E402
    build_repo_id,
    parse_challenger_ref,
    upload_model,
    write_clean_round_info,
)

TRAIN_SCRIPT = ROOT / "fine_tune_and_push.py"
RESULT_JSON = ROOT / "tmp" / "fine_tune_and_push_pipeline_result.json"
PY = LOCAL_PY if LOCAL_PY.exists() else Path(sys.executable)

PRESETS: dict[str, dict[str, Any]] = {
    # Short gentle hop from a strong king (v14-style)
    "gentle": {
        "epochs": 4000,
        "lr": 4e-6,
        "batch_size": 24,
        "checkpoint_epochs": 500,
        "noise": 0.015,
        "stretch": 0.03,
        "rotate": 0.04,
        "smoothness_beta": 0.05,
        "suite_weights": "libero_10=3.0,libero_goal=2.0,libero_spatial=1.0,libero_object=0.8",
    },
    # Mildly longer hop from king
    "king_hop": {
        "epochs": 5000,
        "lr": 5e-6,
        "batch_size": 24,
        "checkpoint_epochs": 500,
        "noise": 0.015,
        "stretch": 0.03,
        "rotate": 0.04,
        "smoothness_beta": 0.05,
        "suite_weights": "libero_10=3.0,libero_goal=2.0,libero_spatial=1.0,libero_object=0.8",
    },
    # Default Multimodal-V3 boost profile, medium length
    "boost": {
        "epochs": 8000,
        "lr": 2e-5,
        "batch_size": 24,
        "checkpoint_epochs": 1000,
        "noise": 0.015,
        "stretch": 0.03,
        "rotate": 0.04,
        "smoothness_beta": 0.03,
        "suite_weights": "libero_10=3.0,libero_goal=2.0,libero_spatial=1.0,libero_object=0.8",
    },
    # Full original-length run
    "aggressive": {
        "epochs": 20000,
        "lr": 2e-5,
        "batch_size": 24,
        "checkpoint_epochs": 2000,
        "noise": 0.015,
        "stretch": 0.03,
        "rotate": 0.04,
        "smoothness_beta": 0.03,
        "suite_weights": "libero_10=3.0,libero_goal=2.0,libero_spatial=1.0,libero_object=0.8",
    },
}


def log(msg: str = "") -> None:
    print(msg, flush=True)


def die(msg: str, code: int = 1) -> None:
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def apply_preset(args: argparse.Namespace) -> None:
    p = PRESETS[args.preset]
    if not args.epochs:
        args.epochs = p["epochs"]
    if not args.lr:
        args.lr = p["lr"]
    if not args.batch_size:
        args.batch_size = p["batch_size"]
    if not args.checkpoint_epochs:
        args.checkpoint_epochs = p["checkpoint_epochs"]
    if args.noise is None:
        args.noise = p["noise"]
    if args.stretch is None:
        args.stretch = p["stretch"]
    if args.rotate is None:
        args.rotate = p["rotate"]
    if args.smoothness_beta is None:
        args.smoothness_beta = p["smoothness_beta"]
    if not args.suite_weights:
        args.suite_weights = p["suite_weights"]


def run_train(args: argparse.Namespace, base_dir: Path, save_dir: Path, ckpt_dir: Path) -> int:
    log("[3/5] Starting fine_tune_and_push.py")
    log(f"      base={base_dir}")
    log(f"      save={save_dir}")
    log(f"      ckpt={ckpt_dir}")
    log(f"      epochs={args.epochs} lr={args.lr} bs={args.batch_size}")
    log(f"      suite_weights={args.suite_weights}")

    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if args.hf_token:
        env["HF_TOKEN"] = args.hf_token
    if args.hf_user:
        env["HF_USER"] = args.hf_user
    if args.hotkey_ss58:
        env["HOTKEY_SS58"] = args.hotkey_ss58

    cmd = [
        str(PY),
        "-u",
        str(TRAIN_SCRIPT),
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
        "--batch-size",
        str(args.batch_size),
        "--noise",
        str(args.noise),
        "--stretch",
        str(args.stretch),
        "--rotate",
        str(args.rotate),
        "--smoothness-beta",
        str(args.smoothness_beta),
        "--base-dir",
        str(base_dir),
        "--checkpoint-dir",
        str(ckpt_dir),
        "--checkpoint-epochs",
        str(args.checkpoint_epochs),
        "--save-dir",
        str(save_dir),
        "--suite-weights",
        args.suite_weights,
    ]

    # Prefer pipeline-controlled upload so we always pin /commit after and
    # write a consistent result JSON. Trainer's built-in upload is disabled here.
    cmd.append("--skip-upload")
    if args.hotkey_ss58:
        cmd.extend(["--hotkey-ss58", args.hotkey_ss58])
    if args.hf_user:
        cmd.extend(["--hf-user", args.hf_user])

    log("      cmd: " + " ".join(cmd))
    return subprocess.call(cmd, env=env)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Auto fine-tune from king using fine_tune_and_push.py (Multimodal V3)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--king", default="", help="Omit=live king, or HF URL/repo@rev, or local dir")
    p.add_argument("--preset", choices=sorted(PRESETS), default="gentle")
    p.add_argument("--run-name", default="")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--checkpoint-epochs", type=int, default=0)
    p.add_argument("--noise", type=float, default=None)
    p.add_argument("--stretch", type=float, default=None)
    p.add_argument("--rotate", type=float, default=None)
    p.add_argument("--smoothness-beta", type=float, default=None)
    p.add_argument("--suite-weights", default="")
    p.add_argument("--save-dir", default="")
    p.add_argument("--checkpoint-dir", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--skip-upload", action="store_true", help="Alias: do not upload (default)")
    p.add_argument("--hf-user", default=os.environ.get("HF_USER", ""))
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    p.add_argument("--hotkey-ss58", default=os.environ.get("HOTKEY_SS58", ""))
    p.add_argument("--eval", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    apply_preset(args)
    # --upload wins; --skip-upload is default behavior
    do_upload = bool(args.upload) and not args.skip_upload

    run_name = args.run_name.strip() or datetime.now(timezone.utc).strftime("ftp_%Y%m%dT%H%M%SZ")
    run_name = slug(run_name)
    save_dir = Path(args.save_dir) if args.save_dir else ROOT / "tmp" / f"pi05-challenger-{run_name}"
    ckpt_dir = (
        Path(args.checkpoint_dir)
        if args.checkpoint_dir
        else ROOT / "tmp" / f"robot_train_vla_miner_{run_name}"
    )

    log("=" * 72)
    log("OpenRoboto fine_tune_and_push pipeline (from king)")
    log("=" * 72)
    log(f"  trainer     : fine_tune_and_push.py (train.json Multimodal V3)")
    log(f"  king source : {args.king or '(live leaderboard)'}")
    log(f"  preset      : {args.preset}")
    log(f"  run_name    : {run_name}")
    log(f"  epochs/lr   : {args.epochs} / {args.lr}")
    log(f"  suite       : {args.suite_weights}")
    log(f"  save_dir    : {save_dir}")
    log(f"  ckpt_dir    : {ckpt_dir}")
    log(f"  upload      : {do_upload}")
    log(f"  eval        : {args.eval}")
    log("=" * 72)

    if do_upload:
        if not args.hf_user or not args.hotkey_ss58:
            die("--upload requires --hf-user and --hotkey-ss58")
        if not (args.hf_token or os.environ.get("HF_TOKEN")):
            die("--upload requires --hf-token or HF_TOKEN")

    if args.dry_run:
        try:
            if not args.king:
                live = fetch_live_king_meta()
                log(f"  live king   : {live.get('hf_repo')}@{live.get('revision')}")
                log(f"  king score  : {live.get('official_score')}  bar={live.get('required_to_dethrone')}")
            else:
                repo, rev = parse_challenger_ref(args.king)
                log(f"  parsed king : {repo}@{rev}")
        except Exception as e:
            log(f"  (king preview failed: {e})")
        log("[dry-run] exiting")
        return

    busy = gpu_busy()
    if busy and not args.force:
        die(busy)

    if not TRAIN_SCRIPT.exists():
        die(f"Missing trainer: {TRAIN_SCRIPT}")

    king_raw, king_meta = resolve_king_source(args)
    king_pt = ensure_king_pytorch(king_raw)

    t0 = time.time()
    rc = run_train(args, king_pt, save_dir, ckpt_dir)
    if rc != 0:
        die(f"Training failed (rc={rc})", code=rc)

    if not (save_dir / "model.safetensors").exists():
        die(f"Training finished but missing {save_dir}/model.safetensors")

    write_clean_round_info(save_dir)

    result: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "trainer": "fine_tune_and_push.py",
        "run_name": run_name,
        "preset": args.preset,
        "king": king_meta,
        "king_pytorch": str(king_pt),
        "save_dir": str(save_dir),
        "checkpoint_dir": str(ckpt_dir),
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "suite_weights": args.suite_weights,
        "noise": args.noise,
        "stretch": args.stretch,
        "rotate": args.rotate,
        "smoothness_beta": args.smoothness_beta,
        "train_seconds": round(time.time() - t0, 1),
    }

    if do_upload:
        log("[4/5] Uploading fine-tuned checkpoint")
        token = (args.hf_token or os.environ.get("HF_TOKEN") or "").strip()
        repo_id = build_repo_id(args.hf_user, args.hotkey_ss58)
        up = upload_model(save_dir, repo_id, token, args.hotkey_ss58)
        result.update(up)
    else:
        log("[4/5] Upload skipped (pass --upload to push)")

    if args.eval:
        erc = run_local_eval(save_dir)
        result["eval_rc"] = erc
        results_path = save_dir / "real_eval_results.json"
        if results_path.exists():
            try:
                result["eval_total_score"] = json.loads(results_path.read_text()).get("total_score")
            except Exception:
                pass
    else:
        log("[5/5] Eval skipped (pass --eval to run local MuJoCo)")

    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    (save_dir / "fine_tune_and_push_pipeline_result.json").write_text(json.dumps(result, indent=2) + "\n")

    log()
    log("=" * 72)
    log("DONE")
    log(f"  save_dir : {save_dir}")
    log(f"  result   : {RESULT_JSON}")
    if result.get("hf_commit"):
        log(f"  hf_repo  : https://huggingface.co/{result['hf_repo_id']}")
        log(f"  hf_commit: {result['hf_commit']}")
        log(f"  announce : use /commit/{result['hf_commit']}")
    log("=" * 72)


if __name__ == "__main__":
    main()
