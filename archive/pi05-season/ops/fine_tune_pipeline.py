#!/usr/bin/env python3
"""
fine_tune_pipeline.py — Auto fine-tune starting from the current king (or any base).

Pipeline:
  1) Resolve king (live leaderboard / HF URL / local dir)
  2) Download if needed
  3) Convert JAX → PyTorch bf16 when needed
  4) Fine-tune with fine_tune_real_v1.py (real PI0Pytorch + LeRobot LIBERO)
  5) Optional: upload to {hf_user}/pi05-{hotkey_last_12}
  6) Optional: kick local MuJoCo eval
  7) Write fine_tune_pipeline_result.json

Examples:
  # From live king, gentle hop, local only
  python3 fine_tune_pipeline.py --preset gentle --run-name v21

  # From explicit king HF URL + upload
  export HF_TOKEN=hf_xxx
  python3 fine_tune_pipeline.py \\
    --king https://huggingface.co/dsaddsaf/pi05-kppXFPDgR7Tj/tree/f5dc973ac3f2... \\
    --preset gentle \\
    --hotkey-ss58 5HY59A1UQNePS6k2AyPFCezppRTYkxHcaJHjVp4ctFRKAf5G \\
    --hf-user akashdutta1030 \\
    --upload

  # Dry-run plan
  python3 fine_tune_pipeline.py --preset spatial --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path("/root/OpenRobot")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "openrobot-local-tester"))

from merge_pipeline import (  # noqa: E402
    CONVERT_SCRIPT,
    LOCAL_PY,
    OPENPI_PY,
    build_repo_id,
    download_challenger,
    ensure_pytorch,
    model_ready,
    parse_challenger_ref,
    upload_model,
    write_clean_round_info,
)

KING_PT_DEFAULT = ROOT / "cache" / "pi05_king_current_pytorch"
KING_RAW_DEFAULT = ROOT / "cache" / "pi05_king_current"
KING_META = ROOT / "cache" / "current_king.json"
TRAIN_SCRIPT = ROOT / "fine_tune_real_v1.py"
RESULT_JSON = ROOT / "tmp" / "fine_tune_pipeline_result.json"
OPENPI_PY_BIN = OPENPI_PY if OPENPI_PY.exists() else LOCAL_PY

PRESETS: dict[str, dict[str, Any]] = {
    # Ultra-gentle hop from a strong king (v18 recipe)
    "gentle": {
        "steps": 1500,
        "warmup_steps": 150,
        "lr": 2.5e-6,
        "batch_size": 16,
        "checkpoint_steps": 500,
        "suite_weights": "libero_10=1.5,libero_goal=1.3,libero_spatial=1.0,libero_object=1.0",
    },
    # Mild spatial/object emphasis (swap-friendly)
    "spatial": {
        "steps": 2000,
        "warmup_steps": 100,
        "lr": 1.69e-6,
        "batch_size": 16,
        "checkpoint_steps": 500,
        "suite_weights": "libero_spatial=1.4,libero_object=1.4,libero_10=1.0,libero_goal=1.0",
    },
    # Longer balanced run
    "balanced": {
        "steps": 3000,
        "warmup_steps": 200,
        "lr": 3.0e-6,
        "batch_size": 16,
        "checkpoint_steps": 500,
        "suite_weights": "libero_10=1.2,libero_goal=1.1,libero_spatial=1.2,libero_object=1.2",
    },
}


def log(msg: str = "") -> None:
    print(msg, flush=True)


def die(msg: str, code: int = 1) -> None:
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", s)[:64].strip("-") or "run"


def fetch_live_king_meta() -> dict[str, Any]:
    try:
        from king_sync import fetch_live_king

        return fetch_live_king()
    except Exception as e:
        if KING_META.exists():
            log(f"  (live king fetch failed: {e}; using cache {KING_META})")
            return json.loads(KING_META.read_text())
        die(f"Cannot resolve live king: {e}")


def gpu_busy() -> str | None:
    """Return a short reason if GPU looks occupied by eval/train."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        mem = int(float(out.splitlines()[0]))
    except Exception:
        mem = 0
    procs = subprocess.check_output(["ps", "ax", "-o", "args="], text=True, errors="replace")
    if (
        "fine_tune_real_v1.py" in procs
        or "fine_tune_and_push.py" in procs
        or "fine_tune_lora_v1.py" in procs
    ):
        return "another fine-tune process is already running"
    if mem > 8000 and ("run_eval.py" in procs or "serve_policy" in procs):
        return f"GPU busy with eval (~{mem} MiB); stop eval first or pass --force"
    return None


def resolve_king_source(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    """Return (local_dir_with_weights, meta)."""
    meta: dict[str, Any] = {}
    if args.king:
        # Local dir?
        p = Path(args.king)
        if p.is_dir() and (model_ready(p) or (p / "model.safetensors").exists() or (p / "params").is_dir()):
            meta = {"hf_repo": f"local/{p.name}", "revision": None, "source": "local"}
            return p.resolve(), meta
        # HF ref
        repo, rev = parse_challenger_ref(args.king)
        token = (args.hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
        local = download_challenger(repo, rev, token)
        meta = {"hf_repo": repo, "revision": rev, "source": "hf_ref"}
        return local, meta

    # Live king
    live = fetch_live_king_meta()
    repo = live.get("hf_repo") or ""
    rev = live.get("revision") or None
    if not repo:
        die("Live king has no hf_repo")
    token = (args.hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
    # Prefer existing ready caches
    for cand in (KING_RAW_DEFAULT, KING_PT_DEFAULT, Path(live.get("local_dir") or "")):
        if cand and model_ready(cand) and (
            (cand / "model.safetensors").exists() or (cand / "params").is_dir()
        ):
            # If cached king matches repo name loosely, reuse
            log(f"[1/5] Reusing local king cache: {cand}")
            meta = {
                "hf_repo": repo,
                "revision": rev,
                "official_score": live.get("official_score"),
                "source": "cache",
                "required_to_dethrone": live.get("required_to_dethrone"),
            }
            return cand, meta
    local = download_challenger(repo, rev, token)
    meta = {
        "hf_repo": repo,
        "revision": rev,
        "official_score": live.get("official_score"),
        "source": "live_download",
        "required_to_dethrone": live.get("required_to_dethrone"),
    }
    return local, meta


def ensure_king_pytorch(king_dir: Path) -> Path:
    """Ensure a PyTorch king dir exists (updates KING_PT_DEFAULT when converting)."""
    import shutil

    if (king_dir / "model.safetensors").exists():
        log(f"[2/5] King already PyTorch: {king_dir}")
        return king_dir

    log("[2/5] Converting king JAX → PyTorch bf16")
    pt = ensure_pytorch(king_dir, "pi05_king_current")
    if pt.resolve() == KING_PT_DEFAULT.resolve():
        return pt

    # Refresh canonical PT king cache for other scripts (merge / v18 runners)
    KING_PT_DEFAULT.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "config.json", "assets", "round_info.json"):
        src, dst = pt / name, KING_PT_DEFAULT / name
        if not src.exists():
            continue
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    log(f"      synced → {KING_PT_DEFAULT}")
    return KING_PT_DEFAULT


def run_train(args: argparse.Namespace, base_dir: Path, save_dir: Path, ckpt_dir: Path) -> int:
    log("[3/5] Starting fine_tune_real_v1.py")
    log(f"      base={base_dir}")
    log(f"      save={save_dir}")
    log(f"      ckpt={ckpt_dir}")
    log(f"      steps={args.steps} lr={args.lr} warmup={args.warmup_steps} bs={args.batch_size}")
    log(f"      suite_weights={args.suite_weights}")

    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(OPENPI_PY_BIN),
        "-u",
        str(TRAIN_SCRIPT),
        "--steps",
        str(args.steps),
        "--warmup-steps",
        str(args.warmup_steps),
        "--lr",
        str(args.lr),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--checkpoint-steps",
        str(args.checkpoint_steps),
        "--base-dir",
        str(base_dir),
        "--checkpoint-dir",
        str(ckpt_dir),
        "--save-dir",
        str(save_dir),
        "--suite-weights",
        args.suite_weights,
        "--log-interval",
        str(args.log_interval),
    ]
    if args.smoke_test:
        cmd.append("--smoke-test")

    log("      cmd: " + " ".join(cmd))
    return subprocess.call(cmd)


def run_local_eval(model_dir: Path) -> int:
    log("[extra] Local MuJoCo eval (libero_pro_custom_1)")
    runner = ROOT / "openrobot-local-tester" / "real_eval_runner.py"
    results = model_dir / "real_eval_results.json"
    cmd = [
        str(LOCAL_PY if LOCAL_PY.exists() else sys.executable),
        str(runner),
        "--model",
        str(model_dir),
        "--benchmark",
        "libero_pro_custom_1",
        "--num-trials",
        "10",
        "--gpus",
        "0,1",
        "--workers-per-gpu",
        "6",
        "--server-impl",
        "batched",
        "--max-batch",
        "1",
        "--save-videos",
        "0",
        "--results-json",
        str(results),
    ]
    return subprocess.call(cmd, cwd=str(ROOT / "openrobot-local-tester"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Auto fine-tune from current king (or any king HF/local path)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--king",
        default="",
        help="King source: omit=live leaderboard, or HF URL/user/repo@rev, or local dir",
    )
    p.add_argument("--preset", choices=sorted(PRESETS), default="gentle", help="Hyperparameter preset")
    p.add_argument("--run-name", default="", help="Name tag for save/ckpt dirs (default: timestamp)")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--checkpoint-steps", type=int, default=0)
    p.add_argument("--suite-weights", default="", help="Override preset suite weights")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--save-dir", default="", help="Final checkpoint dir")
    p.add_argument("--checkpoint-dir", default="", help="Intermediate step_N dir")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--force", action="store_true", help="Ignore GPU-busy warning")
    p.add_argument("--dry-run", action="store_true")
    # upload
    p.add_argument("--upload", action="store_true", help="Upload final checkpoint to HF")
    p.add_argument("--hf-user", default=os.environ.get("HF_USER", ""))
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    p.add_argument("--hotkey-ss58", default="", help="Required with --upload")
    # eval
    p.add_argument("--eval", action="store_true", help="Run local libero_pro_custom_1 after train")
    return p.parse_args()


def apply_preset(args: argparse.Namespace) -> None:
    preset = PRESETS[args.preset]
    if not args.steps:
        args.steps = preset["steps"]
    if not args.warmup_steps:
        args.warmup_steps = preset["warmup_steps"]
    if not args.lr:
        args.lr = preset["lr"]
    if not args.batch_size:
        args.batch_size = preset["batch_size"]
    if not args.checkpoint_steps:
        args.checkpoint_steps = preset["checkpoint_steps"]
    if not args.suite_weights:
        args.suite_weights = preset["suite_weights"]


def main() -> None:
    args = parse_args()
    apply_preset(args)

    run_name = args.run_name.strip() or datetime.now(timezone.utc).strftime("ft_%Y%m%dT%H%M%SZ")
    run_name = slug(run_name)
    save_dir = Path(args.save_dir) if args.save_dir else ROOT / "tmp" / f"pi05-challenger-{run_name}"
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else ROOT / "tmp" / f"robot_train_{run_name}"

    log("=" * 72)
    log("OpenRoboto fine-tune pipeline (from king)")
    log("=" * 72)
    log(f"  king source : {args.king or '(live leaderboard)'}")
    log(f"  preset      : {args.preset}")
    log(f"  run_name    : {run_name}")
    log(f"  steps/lr    : {args.steps} / {args.lr}")
    log(f"  suite       : {args.suite_weights}")
    log(f"  save_dir    : {save_dir}")
    log(f"  ckpt_dir    : {ckpt_dir}")
    log(f"  upload      : {args.upload}")
    log(f"  eval        : {args.eval}")
    log("=" * 72)

    if args.upload:
        if not args.hf_user or not args.hotkey_ss58:
            die("--upload requires --hf-user and --hotkey-ss58")
        if not (args.hf_token or os.environ.get("HF_TOKEN")):
            die("--upload requires --hf-token or HF_TOKEN")

    if args.dry_run:
        # Still resolve king for visibility
        try:
            if not args.king:
                live = fetch_live_king_meta()
                log(f"  live king   : {live.get('hf_repo')}@{live.get('revision')}")
                log(f"  king score  : {live.get('official_score')}  bar={live.get('required_to_dethrone')}")
            else:
                repo, rev = parse_challenger_ref(args.king) if "://" in args.king or "/" in args.king else (args.king, None)
                log(f"  parsed king : {repo}@{rev}")
        except Exception as e:
            log(f"  (king resolve preview failed: {e})")
        log("[dry-run] exiting")
        return

    busy = gpu_busy()
    if busy and not args.force:
        die(busy)

    if not TRAIN_SCRIPT.exists():
        die(f"Missing trainer: {TRAIN_SCRIPT}")
    if not CONVERT_SCRIPT.exists():
        die(f"Missing converter: {CONVERT_SCRIPT}")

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
        "run_name": run_name,
        "preset": args.preset,
        "king": king_meta,
        "king_pytorch": str(king_pt),
        "save_dir": str(save_dir),
        "checkpoint_dir": str(ckpt_dir),
        "steps": args.steps,
        "lr": args.lr,
        "warmup_steps": args.warmup_steps,
        "batch_size": args.batch_size,
        "suite_weights": args.suite_weights,
        "train_seconds": round(time.time() - t0, 1),
    }

    if args.upload:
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
    (save_dir / "fine_tune_pipeline_result.json").write_text(json.dumps(result, indent=2) + "\n")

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
