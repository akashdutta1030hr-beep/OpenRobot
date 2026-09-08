#!/usr/bin/env python3
"""live_eval_score.py — Real-time partial score from an in-progress real eval run."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

RUNS_ROOT = Path("/root/OpenRobot/tmp/real_eval_runs")
CACHE_PATH = Path("/root/OpenRobot/tools/openrobot-local-tester/live_score_cache.json")
KING_DEFAULT = 0.7077
TRIAL_RE2 = re.compile(
    r"\[(?P<label>[^\]]+)\] trial (?P<trial>\d+)/(?P<ntrials>\d+) -> (?P<outcome>SUCCESS|failure)",
    re.I,
)


def _dir_activity_mtime(p: Path) -> float:
    """Cheap freshness: dir mtime + newest among a few key children (not full tree)."""
    newest = p.stat().st_mtime
    for sub in ("logs", "results"):
        d = p / sub
        if not d.is_dir():
            continue
        try:
            # Only sample up to 40 entries — enough to detect live workers.
            for i, child in enumerate(d.iterdir()):
                if i >= 40:
                    break
                try:
                    newest = max(newest, child.stat().st_mtime)
                except OSError:
                    pass
        except OSError:
            pass
    return newest


def _result_count(p: Path) -> int:
    results = p / "results"
    if not results.is_dir():
        return 0
    try:
        return sum(1 for f in results.glob("*.json"))
    except OSError:
        return 0


def _is_in_progress(p: Path, *, now: float | None = None, total_tasks: int | None = None) -> bool:
    now = now or time.time()
    n = _result_count(p)
    expected = total_tasks if total_tasks is not None else _infer_total_tasks(p)
    if expected > 0 and n >= expected:
        # Still live briefly if summary.json is missing (rollup in progress).
        if (p / "summary.json").is_file():
            return False
    # Live if touched in the last 4 minutes.
    return _dir_activity_mtime(p) > now - 240


def _infer_total_tasks(p: Path) -> int:
    """Guess expected task count for progress bars (LingBot screen vs π0.5 pro)."""
    summary = p / "summary.json"
    if summary.is_file():
        try:
            data = json.loads(summary.read_text())
            tasks = data.get("tasks")
            if isinstance(tasks, dict) and tasks:
                return len(tasks)
            suites = data.get("suites") or {}
            if isinstance(suites, dict) and suites:
                return int(sum(int(v.get("tasks") or 0) for v in suites.values()))
        except Exception:
            pass
    # Parse run_eval banner: "[run_eval] 40 tasks (4 suites, ...)"
    for log_name in ("",):
        pass
    parent_log_hints = [
        Path("/root/OpenRobot/tmp/king-local-eval-4suite.log"),
        Path("/root/OpenRobot/tmp/king-local-eval-spatial.log"),
        Path("/root/OpenRobot/tmp/king-local-eval.log"),
    ]
    for hint in parent_log_hints:
        if not hint.is_file():
            continue
        try:
            text = hint.read_text(errors="replace")[-8000:]
        except OSError:
            continue
        if p.name not in text and str(p) not in text:
            continue
        m = re.search(r"\[run_eval\]\s+(\d+)\s+tasks\b", text)
        if m:
            return int(m.group(1))
    # Fallbacks from directory naming
    name = p.name.lower()
    if "libero4" in name or "lingbot_local_libero4" in name:
        return 40
    if "libero_spatial" in name and "libero4" not in name and "object" not in name:
        return 10
    if "lingbot" in name and "libero" in name:
        return 40
    if "libero_pro" in name:
        return 160
    # Default: if we already have results under a small run, don't claim 160
    n = _result_count(p)
    if 0 < n <= 40:
        return 40
    return 160


def latest_challenger_run() -> Path | None:
    """Pick the newest currently-running eval dir (LingBot or π0.5)."""
    if not RUNS_ROOT.is_dir():
        return None

    now = time.time()
    cands = [
        p
        for p in RUNS_ROOT.iterdir()
        if p.is_dir()
        and (
            "libero" in p.name
            or "lingbot" in p.name
            or "king_" in p.name
            or "challenger" in p.name
            or "pi05" in p.name
        )
        # Skip official score mirrors / empty stubs
        and "official_ref" not in p.name
    ]
    if not cands:
        return None

    live = [p for p in cands if _is_in_progress(p, now=now)]
    pool = live or cands

    def rank(p: Path) -> tuple:
        name = p.name
        is_live = 1 if (live and p in live) else 0
        is_king = 1 if ("king" in name or "lingbot_king" in name) else 0
        is_challenger = 1 if ("challenger" in name or name.startswith("pi05-challenger")) else 0
        is_stale_epoch = 1 if name.startswith(("epoch_", "step_")) else 0
        return (is_live, is_king, is_challenger, -is_stale_epoch, _dir_activity_mtime(p))

    return max(pool, key=rank)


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


def _read_tail(path: Path, max_bytes: int = 256_000) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > max_bytes:
                f.seek(-max_bytes, os.SEEK_END)
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def collect_live(run_dir: Path) -> dict:
    by_suite: dict[str, list[float]] = defaultdict(list)
    finished = 0
    successes = 0
    trials = 0

    results_dir = run_dir / "results"
    result_stems: set[str] = set()
    if results_dir.is_dir():
        for f in results_dir.glob("*.json"):
            try:
                d = json.loads(f.read_text())
            except Exception:
                continue
            suite = d.get("task_suite_name") or "unknown"
            sr = float(d.get("success_rate") or 0.0)
            by_suite[suite].append(sr)
            finished += 1
            successes += int(d.get("num_successes") or 0)
            trials += int(d.get("num_trials") or 10)
            result_stems.add(f.stem)

    # Parse only recently-touched worker logs; read tails only (fast under 20 workers).
    live_task: dict[str, tuple[int, int]] = {}
    logs_dir = run_dir / "logs"
    if logs_dir.is_dir():
        now = time.time()
        log_files = []
        for log in logs_dir.glob("libero_*.log"):
            try:
                mt = log.stat().st_mtime
            except OSError:
                continue
            if mt < now - 600 and finished > 0:
                # Skip cold logs when we already have finished tasks.
                continue
            log_files.append((mt, log))
        log_files.sort(reverse=True)
        for _, log in log_files[:24]:
            text = _read_tail(log)
            for line in text.splitlines():
                m = TRIAL_RE2.search(line)
                if not m:
                    continue
                label = m.group("label")
                trial = int(m.group("trial"))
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

    partial_succ = 0
    partial_seen = 0
    in_progress = 0
    for label, (succ, seen) in live_task.items():
        suite = label.split("/")[0]
        tid_m = re.search(r"task(\d+)", label)
        tid = int(tid_m.group(1)) if tid_m else -1
        stem = f"{suite}_task{tid:02d}"
        if stem in result_stems or seen <= 0:
            continue
        if 0 < seen < 10:
            in_progress += 1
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
    est = sum(env_means.values()) / len(env_means) if env_means else live_rate
    total_tasks = _infer_total_tasks(run_dir)

    return {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "finished_tasks": finished,
        "total_tasks": total_tasks,
        "finished_trials": trials,
        "live_trials": live_trials or 0,
        "live_successes": live_succ,
        "live_rate": live_rate,
        "estimate_score": est,
        "env_means": env_means,
        "suite_means": {s: sum(v) / len(v) for s, v in by_suite.items()},
        "in_progress_tasks": in_progress,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def load_king() -> float:
    p = Path("/root/OpenRobot/cache/current_king.json")
    if p.exists():
        try:
            return float(json.loads(p.read_text()).get("official_score") or KING_DEFAULT)
        except Exception:
            pass
    return KING_DEFAULT


def build_payload(run_dir: Path | None = None) -> dict:
    root = run_dir or latest_challenger_run()
    if root is None or not root.is_dir():
        return {
            "run_dir": None,
            "finished_tasks": 0,
            "total_tasks": 160,
            "estimate_score": None,
            "in_progress_tasks": 0,
            "live": False,
        }
    stats = collect_live(root)
    king = load_king()
    need = king + 0.01
    est = stats.get("estimate_score")
    finished = int(stats.get("finished_tasks") or 0)
    total = max(1, int(stats.get("total_tasks") or 160))
    in_prog = int(stats.get("in_progress_tasks") or 0)
    live = finished < total and (
        in_prog > 0 or (stats.get("live_trials") or 0) > 0 or _is_in_progress(root, total_tasks=total)
    )
    return {
        **stats,
        "king": king,
        "required": need,
        "delta_vs_king": (est - king) if est is not None else None,
        "delta_vs_required": (est - need) if est is not None else None,
        "above_bar": bool(est is not None and est >= need),
        "live": live,
        "progress_pct": min(99, int(round(finished / total * 100))) if finished < total else 100,
    }


def write_cache(payload: dict | None = None) -> dict:
    payload = payload or build_payload()
    CACHE_PATH.write_text(json.dumps(payload, indent=2))
    return payload


def read_cache(max_age_s: float = 8.0) -> dict | None:
    if not CACHE_PATH.exists():
        return None
    try:
        age = time.time() - CACHE_PATH.stat().st_mtime
        if age > max_age_s:
            return None
        return json.loads(CACHE_PATH.read_text())
    except Exception:
        return None


def render(stats: dict, *, king: float) -> str:
    need = king + 0.01
    rate = stats.get("live_rate")
    est = stats.get("estimate_score")
    lines = [
        "=" * 60,
        f"LIVE EVAL  {Path(stats['run_dir']).name}",
        "=" * 60,
        f"tasks finished : {stats['finished_tasks']}/{stats['total_tasks']}   "
        f"in-progress: {stats['in_progress_tasks']}",
    ]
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
    ap.add_argument("--write-cache", action="store_true")
    args = ap.parse_args()
    run = Path(args.run_dir) if args.run_dir else latest_challenger_run()
    if not run or not run.is_dir():
        raise SystemExit("No eval run directory found")
    king = load_king()
    while True:
        stats = collect_live(run)
        payload = {
            **stats,
            "king": king,
            "required": king + 0.01,
            "delta_vs_king": (stats["estimate_score"] - king) if stats.get("estimate_score") is not None else None,
            "live": True,
        }
        if args.write_cache:
            write_cache(payload)
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            os.system("clear" if os.name != "nt" else "cls")
            print(render(stats, king=king))
            print(time.strftime("%Y-%m-%d %H:%M:%S"))
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
