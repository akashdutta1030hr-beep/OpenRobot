#!/usr/bin/env python3
"""
gate_eval.py — score a challenger on a subset of cells and project the total honestly.

Three things this fixes about the swap-distill gate
---------------------------------------------------
1. IT MEASURES THE DISTRIBUTION THE VALIDATOR SCORES.
   benchmark_worker/worker.py:805-807 always randomises init states (unless
   --no-init-randomization) from a seed the backend derives as
   sha256(block_hash:round_num:drand_random) — unpredictable before you submit,
   reproducible after. libero_eval/init_mix.py then runs HALF of each task's trials
   on the official frozen init states and half on states resampled from that seed.

   Every local eval in eval_archive/ ran with init_seed=null, i.e. 100% official
   states. Anything gained by fitting the official layouts is worth only half of
   what such a run reports. Pass --init-seed here; use several different seeds when
   the decision is close, because the round's seed is a draw you do not control.

2. IT CHECKS THE CELLS IT IS NOT TRAINING.
   The old gate substituted two measured cells into the king's other fourteen and
   assumed those fourteen were unchanged. They never are: the a35 merge moved
   libero_goal_swap 0.62 -> 0.28 (-0.34, i.e. -0.014 on the total) while gaining on
   spatial. Pass --retain-suites so a regression elsewhere is caught in an hour
   instead of surviving to the 14-hour full eval.

3. IT REPORTS ITS OWN NOISE.
   At 10 trials x 10 tasks a cell carries a standard error near 0.04. On a cell
   weighted 5/24 that is +/-0.008 on the total — a third of the 0.024 needed to
   dethrone. A projection quoted without that band invites uploading noise.

Scoring profile (benchmark_worker/scoring.py:120-155): 16 runtime suites collapse to
six equally weighted records — four base envs (mean of object/swap/lan/task) plus
libero_object_swap and libero_spatial_swap again standalone.

Usage:
  # measure and score
  local-venv/bin/python3 gate_eval.py --model DIR --init-seed 12345 \\
      --suites libero_spatial_swap,libero_goal_swap,libero_10_swap \\
      --retain-suites libero_object_swap,libero_spatial_task,libero_10_task \\
      --king-summary eval_archive/summary_..._king_....json --bar 0.8498

  # re-score an existing run without touching a GPU
  local-venv/bin/python3 gate_eval.py --summary path/to/summary.json \\
      --king-summary ... --bar 0.8498
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys

ROOT = pathlib.Path("/root/OpenRobot")
EVAL_ROOT = ROOT / "openroboto-evaluation"

DIMENSIONS = ("object", "swap", "lan", "task")
BASES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
DOUBLE_COUNTED = ("libero_object_swap", "libero_spatial_swap")
ALL_CELLS = tuple(f"{b}_{d}" for b in BASES for d in DIMENSIONS)


def cell_weight(suite: str) -> float:
    """Fraction of the total score this cell's success rate controls."""
    return 1.0 / 24.0 + (1.0 / 6.0 if suite in DOUBLE_COUNTED else 0.0)


def total_from_cells(cells: dict[str, float]) -> float:
    """Reproduce scoring.py's six-record mean from the 16 runtime cells."""
    envs = [sum(cells[f"{b}_{d}"] for d in DIMENSIONS) / len(DIMENSIONS) for b in BASES]
    envs += [cells[c] for c in DOUBLE_COUNTED]
    return sum(envs) / len(envs)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="", help="Checkpoint dir to evaluate (omit with --summary)")
    p.add_argument("--summary", default="", help="Score an existing run_eval summary.json instead")
    p.add_argument("--king-summary", required=True, help="Baseline run_eval summary.json for the king")
    p.add_argument("--bar", type=float, default=0.8498, help="Score required to dethrone")
    p.add_argument("--suites", default="libero_spatial_swap,libero_goal_swap,libero_10_swap")
    p.add_argument(
        "--retain-suites",
        default="",
        help="Cells not being trained but checked for collateral damage",
    )
    p.add_argument("--num-trials", type=int, default=10)
    p.add_argument("--init-seed", type=int, default=None, help="Validator-style 50/50 official/seeded init mix")
    p.add_argument("--output-dir", default="", help="run_eval output dir (required unless --summary)")
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--workers-per-gpu", type=int, default=6)
    p.add_argument("--max-batch", type=int, default=4)
    p.add_argument(
        "--slack",
        type=float,
        default=0.015,
        help="Go if the projection lands within this of the bar — the untrained cells can drift up too",
    )
    p.add_argument(
        "--retain-tolerance",
        type=float,
        default=0.05,
        help="Flag a retain cell that falls more than this below the king",
    )
    p.add_argument("--json-out", default="", help="Write the verdict here")
    return p.parse_args()


def suite_rates(summary_path: pathlib.Path) -> dict[str, float]:
    data = json.loads(summary_path.read_text())
    out = {}
    for name, rec in (data.get("suites") or {}).items():
        rate = rec.get("success_rate") if isinstance(rec, dict) else None
        if rate is not None:
            out[name] = float(rate)
    return out


def task_rates(summary_path: pathlib.Path) -> dict[str, list[float]]:
    """Per-suite list of per-task rates, for the standard-error estimate."""
    data = json.loads(summary_path.read_text())
    out: dict[str, list[float]] = {}
    for rec in (data.get("tasks") or {}).values():
        if not isinstance(rec, dict):
            continue
        suite, rate = rec.get("task_suite_name"), rec.get("success_rate")
        if suite and rate is not None:
            out.setdefault(suite, []).append(float(rate))
    return out


def run_eval(args: argparse.Namespace, suites: list[str], out_dir: pathlib.Path) -> pathlib.Path:
    cmd = [
        "uv", "run", "libero_eval/run_eval.py",
        "--model", str(args.model),
        "--commit-id", "local",
        "--benchmark", "libero_pro",
        "--suites", ",".join(suites),
        "--num-trials", str(args.num_trials),
        "--gpus", args.gpus,
        "--workers-per-gpu", str(args.workers_per_gpu),
        "--server-impl", "batched",
        "--max-batch", str(args.max_batch),
        "--save-videos", "0",
        "--output-dir", str(out_dir),
    ]
    if args.init_seed is not None:
        cmd += ["--init-seed", str(args.init_seed)]
    print("[gate] " + " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=str(EVAL_ROOT))
    summary = out_dir / "summary.json"
    if rc != 0 and not summary.exists():
        raise SystemExit(f"run_eval exited {rc} without a summary at {summary}")
    if not summary.exists():
        raise SystemExit(f"missing {summary}")
    return summary


def main() -> int:
    args = parse_args()
    target = [s.strip() for s in args.suites.split(",") if s.strip()]
    retain = [s.strip() for s in args.retain_suites.split(",") if s.strip()]
    measured_suites = target + [s for s in retain if s not in target]

    unknown = [s for s in measured_suites if s not in ALL_CELLS]
    if unknown:
        raise SystemExit(f"not LIBERO-Pro runtime cells: {', '.join(unknown)}")

    king_cells = suite_rates(pathlib.Path(args.king_summary))
    missing = [c for c in ALL_CELLS if c not in king_cells]
    if missing:
        raise SystemExit(f"king summary is missing cells: {', '.join(missing)}")
    king_total = total_from_cells(king_cells)

    if args.summary:
        summary_path = pathlib.Path(args.summary)
    else:
        if not args.model or not args.output_dir:
            raise SystemExit("need --model and --output-dir (or --summary)")
        out_dir = pathlib.Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = run_eval(args, measured_suites, out_dir)

    measured = suite_rates(summary_path)
    per_task = task_rates(summary_path)
    got = [c for c in measured_suites if c in measured]
    if not got:
        raise SystemExit(f"{summary_path} scored none of: {', '.join(measured_suites)}")

    cells = dict(king_cells)
    cells.update({c: measured[c] for c in got})
    projected = total_from_cells(cells)

    # Standard error of the projection from the cells we actually measured. Trials
    # within a task are more correlated than independent Bernoulli draws, so this is
    # a floor on the true uncertainty, not a bound.
    variance = 0.0
    for c in got:
        rates = per_task.get(c) or []
        if not rates:
            continue
        cell_var = sum(p * (1.0 - p) / args.num_trials for p in rates) / (len(rates) ** 2)
        variance += (cell_weight(c) ** 2) * cell_var
    sd = math.sqrt(variance)

    rows = []
    for c in measured_suites:
        if c not in measured:
            continue
        delta = measured[c] - king_cells[c]
        rows.append(
            {
                "cell": c,
                "role": "target" if c in target else "retain",
                "king": king_cells[c],
                "measured": measured[c],
                "delta": delta,
                "weight": cell_weight(c),
                "contribution": delta * cell_weight(c),
            }
        )
    rows.sort(key=lambda r: r["contribution"])

    damage = [r for r in rows if r["role"] == "retain" and r["delta"] < -args.retain_tolerance]
    frozen = [c for c in ALL_CELLS if c not in measured]

    print()
    print(f"gate summary   : {summary_path}")
    print(f"init_seed      : {args.init_seed if args.init_seed is not None else 'OFF (official states only — NOT what the validator scores)'}")
    print(f"trials/task    : {args.num_trials}")
    print()
    print(f"{'cell':24}{'role':>8}{'king':>7}{'model':>8}{'delta':>8}{'weight':>8}{'total impact':>14}")
    print("-" * 77)
    for r in rows:
        print(
            f"{r['cell']:24}{r['role']:>8}{r['king']:7.2f}{r['measured']:8.2f}"
            f"{r['delta']:+8.2f}{r['weight'] * 100:7.1f}%{r['contribution']:+14.4f}"
        )
    print("-" * 77)
    net = sum(r["contribution"] for r in rows)
    print(f"{'net measured change':56}{net:+14.4f}")
    print()
    print(f"king total       {king_total:.4f}")
    print(f"projected total  {projected:.4f}  +/- {sd:.4f}   (bar {args.bar:.4f})")
    if frozen:
        print(f"assumed unchanged: {len(frozen)} cells — {', '.join(frozen)}")

    verdict = "go" if projected >= args.bar - args.slack else "stop"
    confident = (projected - sd) >= args.bar if verdict == "go" else (projected + sd) < args.bar
    if damage:
        verdict = "stop"
        print()
        for r in damage:
            print(f"RETAIN DAMAGE  {r['cell']}: {r['king']:.2f} -> {r['measured']:.2f} ({r['contribution']:+.4f})")

    print()
    print(f"VERDICT {verdict}" + ("" if confident else "  (inside the noise band — re-run with more trials or another --init-seed)"))

    out = {
        "summary": str(summary_path),
        "model": args.model,
        "init_seed": args.init_seed,
        "num_trials": args.num_trials,
        "king_total": round(king_total, 6),
        "projected_total": round(projected, 6),
        "projected_sd": round(sd, 6),
        "bar": args.bar,
        "net_measured_change": round(net, 6),
        "verdict": verdict,
        "confident": bool(confident),
        "retain_damage": [r["cell"] for r in damage],
        "frozen_cells": frozen,
        "cells": rows,
    }
    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(out, indent=2))
    return 0 if verdict == "go" else 1


if __name__ == "__main__":
    raise SystemExit(main())
