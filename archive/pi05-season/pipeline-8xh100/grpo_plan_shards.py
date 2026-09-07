#!/usr/bin/env python3
"""
grpo_plan_shards.py — pick which tasks to spend rollouts on, from measured king rates.

Why this exists
---------------
run_swap_distill_auto.sh hardcoded its shard plan from per-task rates pasted into a
comment. Two things went wrong with that:

  1. Rollouts went to tasks at rate 1.0, which have zero headroom. 178 of 327
     collected spatial_swap demos came from tasks the king already solves perfectly.
  2. Rollouts went to tasks at rate 0.0-0.2, which yield almost nothing per hour.

Self-improvement can only learn from a task where the policy *sometimes* succeeds:
you need a success to imitate and a failure to contrast it against. That is exactly
the Bernoulli group variance, so the signal a task can supply is

    P(group of g contains both a success and a failure) = 1 - p^g - (1-p)^g

and what it is worth is that, times the headroom (1-p), times the cell's weight in
the scoring profile. This script ranks every task by that product and hands out the
rollout budget in proportion.

Scoring weights (benchmark_worker/scoring.py:120-155): the 16 runtime suites collapse
to six equally-weighted records — four base envs (each the mean of its four
perturbation variants) plus libero_object_swap and libero_spatial_swap AGAIN as
standalone records. So a point on a *_swap-doubled cell is worth 5x any other cell:

    libero_spatial_swap   5/24 = 20.8%      every other cell   1/24 = 4.2%
    libero_object_swap    5/24 = 20.8%

Usage:
  local-venv/bin/python3 grpo_plan_shards.py \\
      --king-summary eval_archive/summary_pi05_king_current_libero_pro_...json \\
      --suites libero_spatial_swap,libero_goal_swap,libero_10_swap \\
      --group-size 8 --budget-rollouts 2400
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

DIMENSIONS = ("object", "swap", "lan", "task")
BASES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
DOUBLE_COUNTED = ("libero_object_swap", "libero_spatial_swap")

# Episode length caps per base suite (mirrors grpo_collect_groups.BASE_MAX_STEPS).
BASE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
# Wall-clock per env step per worker, measured from the swap-distill gate run
# (200 episodes / 1275 s / 12 workers over 220-280 step suites). Episodes that
# succeed terminate early, so an ETA built on max_steps is an upper bound.
SEC_PER_STEP = 0.30


def cell_weight(suite: str) -> float:
    """Fraction of the total score this suite's success rate controls."""
    base = 1.0 / (len(DIMENSIONS) * 6.0)  # inside its base-env average
    return base + (1.0 / 6.0 if suite in DOUBLE_COUNTED else 0.0)


def max_steps_for(suite: str) -> int:
    for base in sorted(BASE_MAX_STEPS, key=len, reverse=True):
        if suite == base or suite.startswith(base + "_"):
            return BASE_MAX_STEPS[base]
    return 520


def mixed_group_prob(p: float, g: int) -> float:
    """P(a group of g rollouts holds at least one success AND one failure)."""
    return 1.0 - p**g - (1.0 - p) ** g


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--king-summary", required=True, help="run_eval summary.json for the king")
    p.add_argument(
        "--suites",
        default="libero_spatial_swap,libero_goal_swap,libero_10_swap",
        help="Comma-separated suites to consider for collection",
    )
    p.add_argument("--group-size", type=int, default=8, help="Rollouts per (task, init) group")
    p.add_argument("--budget-rollouts", type=int, default=2400, help="Total rollout budget to allocate")
    p.add_argument("--min-trials", type=int, default=3, help="Init states per selected task (floor)")
    p.add_argument("--max-trials", type=int, default=20, help="Init states per selected task (ceiling)")
    p.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Keep only the K highest-leverage tasks. The tail is not free: a task worth "
        "1/50th of the top task still costs a full shard of wall-clock.",
    )
    p.add_argument(
        "--min-rate",
        type=float,
        default=0.05,
        help="Drop tasks at or below this rate: too few successes to filter, hours for nothing",
    )
    p.add_argument(
        "--max-rate",
        type=float,
        default=0.95,
        help="Drop tasks at or above this rate: no headroom left, demos are only an anchor",
    )
    p.add_argument("--workers", type=int, default=12, help="Parallel collector shards, for the ETA")
    p.add_argument("--json-out", default="", help="Also write the plan as JSON here")
    p.add_argument(
        "--format",
        choices=("table", "shards"),
        default="table",
        help="shards = machine-readable 'suite|task_id|trials' lines for the pipeline",
    )
    return p.parse_args()


def load_task_rates(summary_path: pathlib.Path, suites: list[str]) -> dict[str, dict[int, float]]:
    data = json.loads(summary_path.read_text())
    tasks = data.get("tasks") or {}
    if not isinstance(tasks, dict):
        raise SystemExit(f"{summary_path}: unexpected 'tasks' shape {type(tasks).__name__}")

    rates: dict[str, dict[int, float]] = {s: {} for s in suites}
    for rec in tasks.values():
        if not isinstance(rec, dict):
            continue
        suite = rec.get("task_suite_name")
        if suite not in rates:
            continue
        rate = rec.get("success_rate")
        task_id = rec.get("task_id")
        if rate is None or task_id is None:
            continue
        rates[suite][int(task_id)] = float(rate)

    missing = [s for s, v in rates.items() if not v]
    if missing:
        raise SystemExit(f"{summary_path} has no per-task records for: {', '.join(missing)}")
    return rates


def main() -> int:
    args = parse_args()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    rates = load_task_rates(pathlib.Path(args.king_summary), suites)

    candidates = []
    for suite in suites:
        weight = cell_weight(suite)
        for task_id, rate in sorted(rates[suite].items()):
            signal = mixed_group_prob(rate, args.group_size)
            headroom = 1.0 - rate
            # Per-task share of the cell: each of the 10 tasks moves the cell by 1/10.
            leverage = (weight / 10.0) * signal * headroom
            candidates.append(
                {
                    "suite": suite,
                    "task_id": task_id,
                    "rate": rate,
                    "signal": signal,
                    "headroom": headroom,
                    "leverage": leverage,
                    "eligible": args.min_rate < rate < args.max_rate,
                }
            )

    eligible = [c for c in candidates if c["eligible"]]
    if not eligible:
        print("No eligible frontier tasks — widen --min-rate/--max-rate.", file=sys.stderr)
        return 2

    eligible.sort(key=lambda c: c["leverage"], reverse=True)
    dropped_tail = eligible[args.top_k :]
    eligible = eligible[: args.top_k]

    total_leverage = sum(c["leverage"] for c in eligible)
    budget_groups = max(1, args.budget_rollouts // args.group_size)

    # Proportional to leverage, clamped to [min, max].
    for c in eligible:
        share = c["leverage"] / total_leverage
        c["trials"] = int(min(args.max_trials, max(args.min_trials, round(share * budget_groups))))

    # Over budget: shave the lowest-leverage tasks first, never below --min-trials.
    spent = sum(c["trials"] for c in eligible)
    while spent > budget_groups:
        shrinkable = [c for c in eligible if c["trials"] > args.min_trials]
        if not shrinkable:
            break
        shrinkable.sort(key=lambda c: c["leverage"])
        shrinkable[0]["trials"] -= 1
        spent -= 1

    # Under budget means the top tasks hit --max-trials. Say so rather than inflating
    # low-leverage tasks to spend it — that is exactly how swap-distill ended up with
    # 178 demos on tasks the king already solved.
    slack = budget_groups - spent
    if slack > 0:
        capped = [f"{c['suite']}/t{c['task_id']:02d}" for c in eligible if c["trials"] >= args.max_trials]
        if capped:
            print(
                f"note: {slack * args.group_size} rollouts of budget unspent — "
                f"{len(capped)} task(s) at the --max-trials={args.max_trials} ceiling "
                f"({', '.join(capped[:4])}). Raise --max-trials to spend it there.",
                file=sys.stderr,
            )

    if args.format == "shards":
        for c in eligible:
            print(f"{c['suite']}|{c['task_id']}|{c['trials']}")
    else:
        print(f"king summary : {args.king_summary}")
        print(f"group size   : {args.group_size}   frontier band: ({args.min_rate}, {args.max_rate})")
        print()
        print(f"{'suite':22}{'task':>5}{'rate':>7}{'signal':>8}{'weight':>8}{'leverage':>10}{'trials':>8}{'rollouts':>10}")
        print("-" * 78)
        for c in eligible:
            print(
                f"{c['suite']:22}{c['task_id']:5}{c['rate']:7.2f}{c['signal']:8.2f}"
                f"{cell_weight(c['suite']) * 100:7.1f}%{c['leverage'] * 1000:10.3f}"
                f"{c['trials']:8}{c['trials'] * args.group_size:10}"
            )
        skipped = [c for c in candidates if not c["eligible"]]
        if skipped or dropped_tail:
            print()
            print("skipped:")
            for c in sorted(skipped, key=lambda c: (c["suite"], c["task_id"])):
                why = "already solved" if c["rate"] >= args.max_rate else "never solved"
                print(f"  {c['suite']:22} t{c['task_id']:02d} rate={c['rate']:.2f}  {why}")
            for c in dropped_tail:
                print(
                    f"  {c['suite']:22} t{c['task_id']:02d} rate={c['rate']:.2f}  "
                    f"below --top-k={args.top_k} (leverage {c['leverage'] * 1000:.2f})"
                )

    n_rollouts = sum(c["trials"] * args.group_size for c in eligible)
    seconds = sum(c["trials"] * args.group_size * max_steps_for(c["suite"]) * SEC_PER_STEP for c in eligible)
    eta_h = seconds / max(1, args.workers) / 3600.0
    summary = {
        "suites": suites,
        "group_size": args.group_size,
        "tasks": len(eligible),
        "groups": sum(c["trials"] for c in eligible),
        "rollouts": n_rollouts,
        "eta_hours_upper_bound": round(eta_h, 2),
        "workers": args.workers,
        "plan": [
            {k: c[k] for k in ("suite", "task_id", "rate", "leverage", "trials")}
            for c in eligible
        ],
    }
    if args.format == "table":
        print()
        print(
            f"TOTAL {len(eligible)} tasks  {summary['groups']} groups  {n_rollouts} rollouts  "
            f"ETA <= {eta_h:.1f}h on {args.workers} workers"
        )
    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
