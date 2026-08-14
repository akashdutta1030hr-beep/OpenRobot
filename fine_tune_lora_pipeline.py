#!/usr/bin/env python3
"""
fine_tune_lora_pipeline.py — LoRA-from-king auto pipeline.

  1) Resolve king (live / HF / local)
  2) Ensure PyTorch weights
  3) Train with fine_tune_lora_v1.py (PEFT LoRA + suite-weighted LIBERO)
  4) Trainer merges adapters → full openpi checkpoint
  5) Optional upload + local MuJoCo eval (gated report vs dethrone bar)

Examples:
  python3 fine_tune_lora_pipeline.py \\
    --king /root/OpenRobot/tmp/kyleab-scmGbsBoEmiQ-pytorch \\
    --preset king_holes \\
    --run-name lora-v1 \\
    --eval --force

  python3 fine_tune_lora_pipeline.py --preset king_holes --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path("/root/OpenRobot")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "openrobot-local-tester"))

from fine_tune_pipeline import (  # noqa: E402
    OPENPI_PY_BIN,
    die,
    ensure_king_pytorch,
    fetch_live_king_meta,
    gpu_busy,
    log,
    resolve_king_source,
    run_local_eval,
    slug,
)
from merge_pipeline import (  # noqa: E402
    CONVERT_SCRIPT,
    build_repo_id,
    parse_challenger_ref,
    upload_model,
    write_clean_round_info,
)

TRAIN_SCRIPT = ROOT / "fine_tune_lora_v1.py"
RESULT_JSON = ROOT / "tmp" / "fine_tune_lora_pipeline_result.json"

PRESETS: dict[str, dict[str, Any]] = {
    # Target king weak suites (10 / goal / spatial) from local eval gaps
    "king_holes": {
        "steps": 1500,
        "warmup_steps": 100,
        "lr": 2e-4,
        "batch_size": 16,
        "checkpoint_steps": 500,
        "suite_weights": "libero_10=3.0,libero_goal=2.0,libero_spatial=1.5,libero_object=0.8",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
    },
    # Self-distillation on king rollouts from the Pro *_swap suites. The scoring
    # profile double-counts libero_{object,spatial}_swap (scoring.py:120-155), so
    # swap robustness is worth ~5x any other cell. Deliberately gentle: the
    # king_holes run at 2000 steps / 1.5e-4 lost 13 pts on spatial_swap alone.
    "swap_distill": {
        "steps": 600,
        "warmup_steps": 60,
        "lr": 3e-5,
        "batch_size": 16,
        "checkpoint_steps": 200,
        # Primary LIBERO is an anchor against forgetting, not the learning signal —
        # keep it near-uniform and let --extra-weight carry the swap demos.
        "suite_weights": "libero_10=1.0,libero_goal=1.0,libero_spatial=1.0,libero_object=1.0",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
    },
    # Advantage-filtered frontier data from grpo_build_dataset.py. Unlike swap_distill
    # (which cloned the king's own successes and so had no ascent direction), every
    # episode here is a success on an init state where sibling rollouts FAILED — the
    # dataset is the decision boundary, not the interior.
    #
    # Still deliberately small: the extra set is a few hundred episodes against the
    # full official LIBERO anchor, and the failure mode we are guarding against is
    # cross-cell bleed, not underfitting. Raise --extra-weight before raising steps.
    "grpo_frontier": {
        "steps": 900,
        "warmup_steps": 90,
        "lr": 5e-5,
        "batch_size": 16,
        "checkpoint_steps": 150,
        # Near-uniform anchor: the official suites exist to hold the other 14 cells
        # still, so they must not themselves become a training target.
        "suite_weights": "libero_10=1.2,libero_goal=1.0,libero_spatial=1.2,libero_object=1.0",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
    },
    "gentle_lora": {
        "steps": 1000,
        "warmup_steps": 80,
        "lr": 1e-4,
        "batch_size": 16,
        "checkpoint_steps": 500,
        "suite_weights": "libero_10=2.5,libero_goal=2.0,libero_spatial=1.2,libero_object=0.9",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
    },
    "strong_lora": {
        "steps": 2000,
        "warmup_steps": 150,
        "lr": 3e-4,
        "batch_size": 16,
        "checkpoint_steps": 500,
        "suite_weights": "libero_10=3.0,libero_goal=2.2,libero_spatial=1.6,libero_object=0.7",
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LoRA fine-tune from current king → merged openpi checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--king", default="", help="King source: omit=live, HF URL/repo@rev, or local dir")
    p.add_argument("--preset", choices=sorted(PRESETS), default="king_holes")
    p.add_argument("--run-name", default="")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--checkpoint-steps", type=int, default=0)
    p.add_argument("--suite-weights", default="")
    p.add_argument(
        "--extra-repo-id",
        default="",
        help="Second LeRobot dataset mixed into training (e.g. local/libero_pro_swap_success)",
    )
    p.add_argument("--extra-weight", type=float, default=2.0, help="Sampling mass of --extra-repo-id vs primary")
    p.add_argument("--lora-r", type=int, default=0)
    p.add_argument("--lora-alpha", type=int, default=0)
    p.add_argument("--lora-dropout", type=float, default=-1.0)
    p.add_argument(
        "--lora-scope",
        choices=("lm_expert", "expert"),
        default="lm_expert",
        help="Towers LoRA may touch (see fine_tune_lora_v1.py --lora-scope)",
    )
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--save-dir", default="")
    p.add_argument("--checkpoint-dir", default="")
    p.add_argument("--adapter-dir", default="")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--hf-user", default=os.environ.get("HF_USER", ""))
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    p.add_argument("--hotkey-ss58", default="")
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
    if not args.lora_r:
        args.lora_r = preset["lora_r"]
    if not args.lora_alpha:
        args.lora_alpha = preset["lora_alpha"]
    if args.lora_dropout < 0:
        args.lora_dropout = preset["lora_dropout"]


def run_train(args: argparse.Namespace, base_dir: Path, save_dir: Path, ckpt_dir: Path) -> int:
    log("[3/5] Starting fine_tune_lora_v1.py")
    log(f"      base={base_dir}")
    log(f"      save={save_dir}")
    log(f"      ckpt={ckpt_dir}")
    log(f"      steps={args.steps} lr={args.lr} warmup={args.warmup_steps} bs={args.batch_size}")
    log(f"      lora r={args.lora_r} alpha={args.lora_alpha} dropout={args.lora_dropout} scope={args.lora_scope}")
    log(f"      suite_weights={args.suite_weights}")

    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else ckpt_dir / "final_adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)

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
        "--adapter-dir",
        str(adapter_dir),
        "--suite-weights",
        args.suite_weights,
        "--lora-r",
        str(args.lora_r),
        "--lora-alpha",
        str(args.lora_alpha),
        "--lora-dropout",
        str(args.lora_dropout),
        "--lora-scope",
        args.lora_scope,
        "--log-interval",
        str(args.log_interval),
    ]
    if args.extra_repo_id:
        cmd += [
            "--extra-repo-id",
            args.extra_repo_id,
            "--extra-weight",
            str(args.extra_weight),
        ]
    if args.smoke_test:
        cmd.append("--smoke-test")
    log("      cmd: " + " ".join(cmd))
    return subprocess.call(cmd)


def report_eval_gate(save_dir: Path, king_meta: dict[str, Any]) -> dict[str, Any]:
    results_path = save_dir / "real_eval_results.json"
    out: dict[str, Any] = {"results_path": str(results_path)}
    if not results_path.exists():
        out["status"] = "no_results"
        return out
    data = json.loads(results_path.read_text())
    score = float(data.get("total_score") or 0.0)
    required = float(
        data.get("required_to_dethrone")
        or king_meta.get("required_to_dethrone")
        or ((king_meta.get("official_score") or 0.8048) + 0.02)
    )
    out.update(
        {
            "status": "scored",
            "total_score": score,
            "required_to_dethrone": required,
            "above_bar": score >= required,
            "delta": score - required,
        }
    )
    log(f"[gate] score={score:.6f} required={required:.6f} above_bar={score >= required}")
    if score < required:
        log("[gate] BELOW BAR — do not upload/submit yet")
    else:
        log("[gate] ABOVE BAR — safe to upload commit-pinned HF + submit")
    return out


def main() -> None:
    args = parse_args()
    apply_preset(args)

    run_name = slug(args.run_name.strip() or datetime.now(timezone.utc).strftime("lora_%Y%m%dT%H%M%SZ"))
    save_dir = Path(args.save_dir) if args.save_dir else ROOT / "tmp" / f"pi05-challenger-{run_name}"
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else ROOT / "tmp" / f"robot_train_{run_name}"

    log("=" * 72)
    log("OpenRoboto LoRA fine-tune pipeline (from king)")
    log("=" * 72)
    log(f"  king source : {args.king or '(live leaderboard)'}")
    log(f"  preset      : {args.preset}")
    log(f"  run_name    : {run_name}")
    log(f"  steps/lr    : {args.steps} / {args.lr}")
    log(f"  lora        : r={args.lora_r} alpha={args.lora_alpha} dropout={args.lora_dropout}")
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
        try:
            if not args.king:
                live = fetch_live_king_meta()
                log(f"  live king   : {live.get('hf_repo')}@{live.get('revision')}")
                log(f"  king score  : {live.get('official_score')}  bar={live.get('required_to_dethrone')}")
            else:
                p = Path(args.king)
                if p.is_dir():
                    log(f"  local king  : {p}")
                else:
                    repo, rev = parse_challenger_ref(args.king)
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
        die(f"Missing convert script: {CONVERT_SCRIPT}")

    king_dir, king_meta = resolve_king_source(args)
    log(f"[1/5] King resolved: {king_dir} ({king_meta.get('source')})")
    base_dir = ensure_king_pytorch(king_dir)

    rc = run_train(args, base_dir, save_dir, ckpt_dir)
    if rc != 0:
        die(f"LoRA trainer exited with code {rc}", code=rc)

    # Smoke test writes under checkpoint_dir/smoke_merged
    artifact = save_dir if (save_dir / "model.safetensors").exists() else ckpt_dir / "smoke_merged"
    if not (artifact / "model.safetensors").exists():
        die(f"Expected merged checkpoint missing under {artifact}")

    write_clean_round_info(artifact)
    # Keep training metadata alongside clean round_info required by validators
    meta_path = artifact / "lora_pipeline_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "pipeline": "fine_tune_lora_pipeline",
                "run_name": run_name,
                "preset": args.preset,
                "king": king_meta,
                "lora": {
                    "r": args.lora_r,
                    "alpha": args.lora_alpha,
                    "dropout": args.lora_dropout,
                },
                "suite_weights": args.suite_weights,
            },
            indent=2,
        )
        + "\n"
    )

    upload_info: dict[str, Any] = {}
    if args.upload and not args.smoke_test:
        log("[4/5] Uploading merged checkpoint to HF")
        token = (args.hf_token or os.environ.get("HF_TOKEN") or "").strip()
        repo_id = build_repo_id(args.hf_user, args.hotkey_ss58)
        commit_info = upload_model(
            artifact,
            repo_id,
            token,
            args.hotkey_ss58,
            commit_message=f"LoRA-from-king {run_name}",
        )
        upload_info = commit_info if isinstance(commit_info, dict) else {"hf_repo_id": repo_id, "hf_commit": commit_info}
        log(f"      uploaded {upload_info.get('hf_repo_id', repo_id)}@{upload_info.get('hf_commit')}")
    else:
        log("[4/5] Upload skipped")

    eval_info: dict[str, Any] = {}
    if args.eval and not args.smoke_test:
        log("[5/5] Local eval")
        erc = run_local_eval(artifact)
        eval_info = {"eval_exit_code": erc, **report_eval_gate(artifact, king_meta)}
        if erc != 0:
            die(f"Local eval exited with code {erc}", code=erc)
    else:
        log("[5/5] Eval skipped (pass --eval)")

    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "preset": args.preset,
        "base_dir": str(base_dir),
        "save_dir": str(artifact),
        "checkpoint_dir": str(ckpt_dir),
        "king": king_meta,
        "train": {
            "steps": args.steps,
            "lr": args.lr,
            "suite_weights": args.suite_weights,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
        },
        "upload": upload_info,
        "eval": eval_info,
    }
    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(result, indent=2))
    log("")
    log("=" * 72)
    log("DONE")
    log(f"  save_dir : {artifact}")
    log(f"  result   : {RESULT_JSON}")
    log("=" * 72)


if __name__ == "__main__":
    main()
