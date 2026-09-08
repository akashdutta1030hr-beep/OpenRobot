#!/usr/bin/env python3
"""
real_eval_runner.py — Run the REAL OpenRoboto validator harness locally.

Uses github.com/openroboto-ai/openroboto-evaluation:
  1) libero_eval/check_model.py  (structural legality)
  2) libero_eval/run_eval.py     (MuJoCo LIBERO / LIBERO-Pro)
  3) benchmark_worker/scoring.py (libero_pro_custom_1 total_score)

This replaces the previous mimic/heuristic scorer when the harness is installed.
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

EVAL_ROOT = Path("/root/OpenRobot/openroboto-evaluation")
KING_META = Path("/root/OpenRobot/cache/current_king.json")
OUT_ROOT = Path("/root/OpenRobot/tmp/real_eval_runs")


def run_real_check(model_dir: str) -> int:
    # Auto-detect family so LingBot kings use lingbot rules, not pi05_libero.
    cmd = [
        "uv", "run", "libero_eval/check_model.py",
        "--model", model_dir,
        "--model-family", "auto",
    ]
    print(">>>", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(EVAL_ROOT))


def harness_ready() -> tuple[bool, str]:
    if not EVAL_ROOT.is_dir():
        return False, f"missing {EVAL_ROOT} — clone openroboto-evaluation"
    check = EVAL_ROOT / "libero_eval" / "check_model.py"
    run = EVAL_ROOT / "libero_eval" / "run_eval.py"
    if not check.exists() or not run.exists():
        return False, "evaluation scripts missing"
    # setup.sh creates .venv via uv and third_party/openpi
    openpi = EVAL_ROOT / "third_party" / "openpi"
    if not openpi.is_dir():
        return False, "harness not set up yet — run: bash openroboto-evaluation/setup.sh"
    client_py = openpi / "examples" / "libero" / ".venv" / "bin" / "python"
    if not client_py.exists():
        return False, "LIBERO client venv missing — setup.sh still running or incomplete"
    # LingBot server venv (optional until running a lingbot checkpoint)
    lingbot_py = Path("/root/OpenRobot/third_party/lingbot-vla-v2/.venv/bin/python")
    serve = EVAL_ROOT / "libero_eval" / "serve_lingbot.py"
    if serve.exists() and not lingbot_py.exists():
        return False, "LingBot server venv missing — install third_party/lingbot-vla-v2/.venv"
    return True, "ready"


def load_king_bar() -> dict:
    if KING_META.exists():
        try:
            return json.loads(KING_META.read_text())
        except Exception:
            pass
    return {"official_score": None, "champion_margin": 0.01, "required_to_dethrone": None}


def extract_failure_reason(run_dir: Path | None) -> str:
    """Pull a human root-cause from the first task log under a failed run."""
    if not run_dir or not run_dir.is_dir():
        return "unknown failure (no run dir)"
    patterns = (
        "libGL.so.1",
        "ImportError",
        "ModuleNotFoundError",
        "CUDA",
        "EGL",
        "MuJoCo",
        "Connection refused",
        "Address already in use",
        "OutOfMemory",
    )
    logs = sorted((run_dir / "logs").glob("*.log")) if (run_dir / "logs").is_dir() else []
    for log in logs[:8]:
        try:
            text = log.read_text(errors="replace")
        except Exception:
            continue
        for pat in patterns:
            if pat in text:
                # Prefer the last matching error-ish line
                for line in reversed(text.splitlines()):
                    if pat in line or "Error" in line or "Exception" in line:
                        return line.strip()[:240]
                return f"{pat} (see {log.name})"
        if "Traceback" in text:
            for line in reversed(text.splitlines()):
                if "Error" in line or "Exception" in line:
                    return line.strip()[:240]
    # summary with zero episodes
    summary = run_dir / "summary.json"
    if summary.exists():
        try:
            data = json.loads(summary.read_text())
            if int(data.get("total_episodes") or 0) == 0:
                return "all MuJoCo tasks failed before producing episodes (check task logs)"
        except Exception:
            pass
    return "run_eval.py failed (see execution console / task logs)"


def _is_lingbot_checkpoint(model_dir: str) -> bool:
    cfg = Path(model_dir) / "config.json"
    if not cfg.is_file():
        return False
    try:
        data = json.loads(cfg.read_text())
    except Exception:
        return False
    mt = str(data.get("model_type") or "").lower()
    arches = data.get("architectures") or []
    return mt.startswith("lingbot") or any("lingbot" in str(a).lower() for a in arches)


def run_real_eval(
    model_dir: str,
    *,
    benchmark: str,
    num_trials: int,
    init_seed: int | None,
    gpus: str,
    workers_per_gpu: int = 3,
    server_impl: str = "upstream",
    max_batch: int = 8,
    save_videos: int = 0,
) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = OUT_ROOT / f"{Path(model_dir).name}_{benchmark}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Production libero_pro_custom_1 is π0.5-era; LingBot local screen uses standard
    # LIBERO suites until the private LingBot validator profile is published.
    runtime_benchmark = benchmark
    extra: list[str] = []
    if _is_lingbot_checkpoint(model_dir):
        if benchmark in ("libero_pro_custom_1", "libero_pro"):
            runtime_benchmark = "libero"
            extra.extend([
                "--suites",
                "libero_spatial,libero_object,libero_goal,libero_10",
            ])
        workers_per_gpu = min(workers_per_gpu, 1)
        server_impl = "upstream"

    cmd = [
        "uv", "run", "libero_eval/run_eval.py",
        "--model", model_dir,
        "--commit-id", "local",
        "--benchmark", runtime_benchmark if runtime_benchmark != "libero_pro_custom_1" else "libero_pro",
        "--num-trials", str(num_trials),
        "--output-dir", str(run_dir),
        "--workers-per-gpu", str(workers_per_gpu),
        "--server-impl", server_impl,
        "--max-batch", str(max_batch),
        "--save-videos", str(save_videos),
        "--server-timeout", "1800",
        *extra,
    ]
    if init_seed is not None:
        cmd.extend(["--init-seed", str(init_seed)])
    if gpus:
        cmd.extend(["--gpus", gpus])

    env = os.environ.copy()
    # Headless MuJoCo / OpenGL defaults for server machines
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PYOPENGL_PLATFORM", "egl")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("LIBERO_CONFIG_PATH", str(Path.home() / ".libero"))
    env.setdefault("LINGBOT_FORCE_EAGER", "1")
    env.setdefault("LINGBOT_VLA_ROOT", "/root/OpenRobot/third_party/lingbot-vla-v2")
    env.setdefault("LINGBOT_EVAL_WS", "/root/OpenRobot/cache/lingbot_eval_ws")
    env.setdefault(
        "QWEN3VL_PATH",
        str(Path.home() / ".cache/huggingface/hub/qwen3vl-processor"),
    )
    # Ensure uv is on PATH for PM2-spawned workers
    local_bin = str(Path.home() / ".local" / "bin")
    env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    env.pop("VIRTUAL_ENV", None)

    print(">>>", " ".join(cmd), flush=True)
    print(f">>> output: {run_dir}", flush=True)
    print(f">>> MUJOCO_GL={env.get('MUJOCO_GL')}", flush=True)
    print(
        f">>> workers/gpu={workers_per_gpu} server={server_impl} "
        f"max_batch={max_batch} save_videos={save_videos}",
        flush=True,
    )
    rc = subprocess.call(cmd, cwd=str(EVAL_ROOT), env=env)
    if rc != 0:
        reason = extract_failure_reason(run_dir)
        print(f"FAILURE_REASON: {reason}", flush=True)
        raise SystemExit(f"run_eval.py failed with exit code {rc} | {reason}")
    return run_dir


def score_summary(summary_path: Path, benchmark: str) -> dict:
    summary = json.loads(summary_path.read_text())
    # Prefer native summary fields (works for libero + libero_pro).
    if "total_success_rate" in summary:
        suites = {
            name: float(info.get("success_rate") or 0.0)
            for name, info in (summary.get("suites") or {}).items()
        }
        return {
            "total_score": float(summary.get("total_success_rate") or 0.0),
            "env_scores": suites,
            "total_episodes": summary.get("total_episodes"),
            "total_successes": summary.get("total_successes"),
        }
    sys.path.insert(0, str(EVAL_ROOT))
    from benchmark_worker.scoring import build_score_payload

    payload = build_score_payload(
        {},
        summary,
        duration_sec=float(summary.get("duration_s") or summary.get("wall_time_s") or 0.0),
        benchmark=benchmark,
    )
    return payload


def find_summary(run_dir: Path) -> Path:
    matches = list(run_dir.rglob("summary.json"))
    if not matches:
        raise FileNotFoundError(f"summary.json not found under {run_dir}")
    return matches[0]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Local checkpoint directory")
    p.add_argument("--benchmark", default="libero_pro_custom_1", help="Worker profile / benchmark name")
    p.add_argument("--num-trials", type=int, default=10, help="Use 50 to match production worker profile")
    p.add_argument("--init-seed", type=int, default=None, help="Optional mixed-init seed (subnet uses commitment+drand seed)")
    p.add_argument("--gpus", default="0", help="GPU id list for run_eval.py")
    p.add_argument(
        "--workers-per-gpu",
        type=int,
        default=int(os.environ.get("REAL_EVAL_WORKERS_PER_GPU", "10")),
        help="Concurrent eval clients per GPU (run_eval.py)",
    )
    p.add_argument(
        "--server-impl",
        choices=("upstream", "batched"),
        default=os.environ.get("REAL_EVAL_SERVER_IMPL", "batched"),
        help="Policy server: upstream (batch1) or batched",
    )
    p.add_argument(
        "--max-batch",
        type=int,
        default=int(os.environ.get("REAL_EVAL_MAX_BATCH", "1")),
        help="Max greedy batch size for batched server",
    )
    p.add_argument(
        "--save-videos",
        type=int,
        default=int(os.environ.get("REAL_EVAL_SAVE_VIDEOS", "0")),
        help="Save videos for first N trials per task (0=off, faster)",
    )
    p.add_argument("--skip-eval", action="store_true", help="Only run legality check")
    p.add_argument("--results-json", default="", help="Where to write scored payload")
    return p.parse_args()


def main():
    args = parse_args()
    ready, reason = harness_ready()
    print("=" * 60)
    print("OpenRoboto REAL validator harness")
    print("=" * 60)
    print(f"harness: {EVAL_ROOT}")
    print(f"status : {'READY' if ready else 'NOT READY'} ({reason})")
    print(f"model  : {args.model}")
    print(
        f"bench  : {args.benchmark}  trials={args.num_trials} "
        f"workers/gpu={args.workers_per_gpu} server={args.server_impl} "
        f"max_batch={args.max_batch} save_videos={args.save_videos}"
    )

    if not ready:
        print("\nInstall with:")
        print("  cd /root/OpenRobot/openroboto-evaluation && bash setup.sh")
        raise SystemExit(2)

    # Resolve runtime benchmark for run_eval.py
    runtime_benchmark = "libero_pro" if args.benchmark == "libero_pro_custom_1" else args.benchmark

    rc = run_real_check(args.model)
    if rc != 0:
        print("❌ Real check_model.py rejected this checkpoint")
        raise SystemExit(rc)
    print("✅ Real structural check passed")

    if args.skip_eval:
        return

    t0 = time.time()
    run_dir = run_real_eval(
        args.model,
        benchmark=runtime_benchmark,
        num_trials=args.num_trials,
        init_seed=args.init_seed,
        gpus=args.gpus,
        workers_per_gpu=args.workers_per_gpu,
        server_impl=args.server_impl,
        max_batch=args.max_batch,
        save_videos=args.save_videos,
    )
    summary_path = find_summary(run_dir)
    payload = score_summary(summary_path, args.benchmark)
    king = load_king_bar()
    king_score = king.get("official_score")
    margin = float(king.get("champion_margin") or 0.01)
    total = float(payload.get("total_score") or 0.0)
    required = (king_score + margin) if king_score is not None else None
    beats = (total >= required) if required is not None else None

    result = {
        "mode": "real_validator_harness",
        "model_dir": args.model,
        "benchmark": args.benchmark,
        "runtime_benchmark": runtime_benchmark,
        "num_trials": args.num_trials,
        "init_seed": args.init_seed,
        "workers_per_gpu": args.workers_per_gpu,
        "server_impl": args.server_impl,
        "max_batch": args.max_batch,
        "save_videos": args.save_videos,
        "run_dir": str(run_dir),
        "summary_path": str(summary_path),
        "total_score": total,
        "env_scores": payload.get("env_scores"),
        "king_score": king_score,
        "king_margin": margin,
        "required_to_dethrone": required,
        "delta_vs_king": (round(total - king_score, 6) if king_score is not None else None),
        "beats_king": beats,
        "duration_sec": round(time.time() - t0, 1),
        "scored_at": datetime.now(timezone.utc).isoformat(),
    }

    out = Path(args.results_json) if args.results_json else Path(args.model) / "real_eval_results.json"
    out.write_text(json.dumps(result, indent=2))

    print("\n" + "=" * 60)
    print("REAL SCORE SUMMARY")
    print("=" * 60)
    print(f"total_score           : {total:.6f}")
    if king_score is not None:
        print(f"live king official    : {king_score:.6f}")
        print(f"required (+{margin})   : {required:.6f}")
        print(f"delta vs king         : {result['delta_vs_king']:+.6f}")
        print(f"clears challenge bar  : {beats}")
    print(f"results json          : {out}")
    for env in payload.get("env_scores") or []:
        print(f"  - {env.get('env_name')}: {env.get('score')}  (n={env.get('samples')})")


if __name__ == "__main__":
    main()
