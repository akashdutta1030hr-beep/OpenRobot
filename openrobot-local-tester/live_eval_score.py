#!/usr/bin/env python3
"""live_eval_score.py — Real-time partial score from an in-progress real eval run."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

RUNS_ROOT = Path("/root/OpenRobot/tmp/real_eval_runs")
KING_DEFAULT = 0.7077
TRIAL_RE = re.compile(
    r"\[(?P<suite>[^\]]+)/(?:task)?(?P<tid>\d+)\] trial (?P<trial>\d+)/(?P<ntrials>\d+) -> (?P<outcome>SUCCESS|failure|SUCCESS)",
    re.I,
)
# log format: [libero_10_object/task1] trial 3/10 -> SUCCESS (3/3 successes so far)
TRIAL_RE2 = re.compile(
    r"\[(?P<label>[^\]]+)\] trial (?P<trial>\d+)/(?P<ntrials>\d+) -> (?P<outcome>SUCCESS|failure)",
    re.I,
)


def latest_challenger_run() -> Path | None:
    patterns = (
        "pi05-challenger-build_libero_pro_*",
        "pi05-challenger-v2_libero_pro_*",
        "pi05-challenger-v3_libero_pro_*",
        "pi05-challenger-v4_libero_pro_*",
        "pi05-challenger-v5_libero_pro_*",
        "pi05-challenger-v6_libero_pro_*",
        "pi05-challenger-v7_libero_pro_*",
        "pi05-challenger-v8_libero_pro_*",
        "pi05-challenger-v9_libero_pro_*",
        "pi05-challenger-v10_libero_pro_*",
        "pi05-challenger-v11_libero_pro_*",
        "pi05-challenger-v12_libero_pro_*",
        "pi05-challenger-v13_a_libero_pro_*",
        "pi05-challenger-v13_b_libero_pro_*",
        "pi05-challenger-v13_c_libero_pro_*",
        "pi05-challenger-v14_libero_pro_*",
        "pi05-challenger-v15_libero_pro_*",
        "pi05-challenger-v16_libero_pro_*",
        "pi05-challenger-real-v4_libero_pro_*",
        "pi05_king_current_libero_pro_*",
        "pi05_king_*_libero_pro_*",
        "step_*_libero_pro_*",
        "epoch_*_libero_pro_*",
        "my-model-*_libero_pro_*",
        "Fine_Tune_v4*_libero_pro_*",
    )
    cands: list[Path] = []
    for pat in patterns:
        cands.extend(RUNS_ROOT.glob(pat))
    if not cands:
        return None

    def _freshness(p: Path) -> float:
        # Prefer dirs with recent activity (logs or results mtime).
        newest = p.stat().st_mtime
        for sub in ("logs", "results"):
            d = p / sub
            if not d.is_dir():
                continue
            try:
                for child in d.iterdir():
                    try:
                        newest = max(newest, child.stat().st_mtime)
                    except OSError:
                        pass
            except OSError:
                pass
        return newest

    def _is_in_progress(p: Path) -> bool:
        results = p / "results"
        n = 0
        if results.is_dir():
            try:
                n = sum(1 for f in results.glob("*.json"))
            except OSError:
                n = 0
        # Incomplete AND touched in the last 3 minutes counts as live.
        # Stale unfinished runs (e.g. killed mid-eval) must not masquerade as live.
        if n < 160 and (_freshness(p) > time.time() - 180):
            return True
        return False

    # Prefer currently-running / incomplete evals over old finished ones.
    live = [p for p in cands if _is_in_progress(p)]
    pool = live or cands
    return max(pool, key=_freshness)


def env_of(suite: str) -> str:
    if "object_swap" in suite:
        return "libero_object_swap"
    if "spatial_swap" in suite:
        return "libero_spatial_swap"
    if suite.startswith("libero_spatial"):
        return "libero_spatial"
    if suite.startswith("libero_object"):
        return "libero_object"
    if suite.startswith("libero_goal"):
        return "libero_goal"
    if suite.startswith("libero_10"):
        return "libero_10"
    return suite


def collect_live(run_dir: Path) -> dict:
    # Prefer finished task JSONs
    by_suite: dict[str, list[float]] = defaultdict(list)
    finished = 0
    successes = 0
    trials = 0

    for f in sorted(glob.glob(str(run_dir / "results" / "*.json"))):
        d = json.loads(Path(f).read_text())
        suite = d.get("task_suite_name") or "unknown"
        sr = float(d.get("success_rate") or 0.0)
        by_suite[suite].append(sr)
        finished += 1
        successes += int(d.get("num_successes") or 0)
        trials += int(d.get("num_trials") or 10)

    # Also parse in-progress trials from logs (not yet written to results/)
    # Track best (latest) success count per task label
    live_task: dict[str, tuple[int, int]] = {}  # label -> (succ, seen_trials)
    for log in glob.glob(str(run_dir / "logs" / "libero_*.log")):
        text = Path(log).read_text(errors="replace")
        for line in text.splitlines():
            m = TRIAL_RE2.search(line)
            if not m:
                continue
            label = m.group("label")  # e.g. libero_10_object/task1
            trial = int(m.group("trial"))
            # parse "(X/Y successes so far)" if present
            sm = re.search(r"\((\d+)/(\d+) successes so far\)", line)
            if sm:
                succ_so_far = int(sm.group(1))
                seen = int(sm.group(2))
            else:
                outcome = m.group("outcome").lower()
                prev = live_task.get(label, (0, 0))
                succ_so_far = prev[0] + (1 if outcome == "success" else 0)
                seen = trial
            live_task[label] = (succ_so_far, seen)

    result_stems = {Path(f).stem for f in glob.glob(str(run_dir / "results" / "*.json"))}

    partial_succ = 0
    partial_seen = 0
    for label, (succ, seen) in live_task.items():
        # label: libero_10_object/task1 -> suite libero_10_object
        suite = label.split("/")[0]
        tid_m = re.search(r"task(\d+)", label)
        tid = int(tid_m.group(1)) if tid_m else -1
        stem = f"{suite}_task{tid:02d}"
        if stem in result_stems or seen <= 0:
            continue
        # unfinished task: fold partial success rate into live estimate
        partial_succ += succ
        partial_seen += seen
        by_suite[suite].append(succ / max(seen, 1))

    live_succ = successes + partial_succ
    live_trials = trials + partial_seen
    live_rate = (live_succ / live_trials) if live_trials else None

    env_vals: dict[str, list[float]] = defaultdict(list)
    for suite, vals in by_suite.items():
        env_vals[env_of(suite)].extend(vals)

    env_means = {e: sum(v) / len(v) for e, v in env_vals.items() if v}

    # Rough weighted estimate mirroring common libero_pro_custom_1 env set
    # (equal weight over observed envs — honest partial, not final official score)
    est = sum(env_means.values()) / len(env_means) if env_means else live_rate

    return {
        "run_dir": str(run_dir),
        "finished_tasks": finished,
        "total_tasks": 160,
        "finished_trials": trials,
        "live_trials": live_trials or 0,
        "live_successes": live_succ,
        "live_rate": live_rate,
        "estimate_score": est,
        "env_means": env_means,
        "suite_means": {s: sum(v) / len(v) for s, v in by_suite.items()},
        "in_progress_tasks": sum(1 for _, (_, seen) in live_task.items() if 0 < seen < 10),
    }


def load_king() -> float:
    p = Path("/root/OpenRobot/cache/current_king.json")
    if p.exists():
        try:
            return float(json.loads(p.read_text()).get("official_score") or KING_DEFAULT)
        except Exception:
            pass
    return KING_DEFAULT


def render(stats: dict, *, king: float) -> str:
    need = king + 0.02
    rate = stats.get("live_rate")
    est = stats.get("estimate_score")
    lines = []
    lines.append("=" * 60)
    lines.append(f"LIVE EVAL  {Path(stats['run_dir']).name}")
    lines.append("=" * 60)
    lines.append(
        f"tasks finished : {stats['finished_tasks']}/{stats['total_tasks']}   "
        f"in-progress: {stats['in_progress_tasks']}"
    )
    if rate is not None:
        lines.append(
            f"trials so far  : {stats['live_successes']}/{stats['live_trials']}   "
            f"raw success={rate:.4f}"
        )
    else:
        lines.append("trials so far  : (waiting…)")
    if est is not None:
        lines.append(f"live estimate  : {est:.4f}   (partial; not final weighted score)")
        lines.append(f"king / need    : {king:.4f} / {need:.4f}   delta={est - king:+.4f}")
        lines.append(f"vs submit bar  : {est - need:+.4f}   ({'ABOVE' if est >= need else 'below'} bar)")
    lines.append("-" * 60)
    for env, m in sorted((stats.get("env_means") or {}).items()):
        lines.append(f"  {env:22s} {m:.4f}")
    lines.append("=" * 60)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="", help="Eval run directory (default: latest challenger)")
    ap.add_argument("--watch", type=float, default=0, help="Refresh every N seconds (0=once)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    run = Path(args.run_dir) if args.run_dir else latest_challenger_run()
    if not run or not run.is_dir():
        raise SystemExit("No eval run directory found")
    king = load_king()
    while True:
        stats = collect_live(run)
        if args.json:
            print(json.dumps({**stats, "king": king, "required": king + 0.02}, indent=2))
        else:
            os.system("clear" if os.name != "nt" else "cls")
            print(render(stats, king=king))
            print(time.strftime("%Y-%m-%d %H:%M:%S"))
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
