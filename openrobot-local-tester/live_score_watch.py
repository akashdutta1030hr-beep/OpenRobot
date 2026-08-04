#!/usr/bin/env python3
"""Push live partial scores into tester_runs.json while a real eval is running."""

from __future__ import annotations

import json
import time
from pathlib import Path

from live_eval_score import collect_live, latest_challenger_run, load_king, render

HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "tester_runs.json"
LOG_PATH = HERE / "live_score.log"


def _active_run_dir(db: dict) -> Path | None:
    for r in db.get("runs") or []:
        if r.get("status") != "running":
            continue
        for line in reversed(r.get("logs") or []):
            if "/root/OpenRobot/tmp/real_eval_runs/" in line:
                start = line.index("/root/OpenRobot/tmp/real_eval_runs/")
                chunk = line[start:].split()[0]
                # trim trailing /logs/... if present
                parts = chunk.split("/real_eval_runs/", 1)[1]
                rid = parts.split("/", 1)[0]
                return Path("/root/OpenRobot/tmp/real_eval_runs") / rid
    return latest_challenger_run()


def tick() -> str:
    db = json.loads(DB_PATH.read_text()) if DB_PATH.exists() else {"runs": []}
    run_dir = _active_run_dir(db)
    if not run_dir or not run_dir.is_dir():
        return "no run dir"
    stats = collect_live(run_dir)
    king = load_king()
    need = king + 0.02
    est = stats.get("estimate_score")
    rate = stats.get("live_rate")
    text = render(stats, king=king)
    LOG_PATH.write_text(text + "\n")
    meta = (
        f"{stats.get('live_successes', 0)}/{stats.get('live_trials', 0)} trials · "
        f"tasks {stats.get('finished_tasks', 0)}/{stats.get('total_tasks', 160)} · "
        f"need {need:.1%} · partial"
    )
    for r in db.get("runs") or []:
        if r.get("status") != "running":
            continue
        if est is not None:
            r["avg_score"] = float(est)
            r["live_score"] = float(est)
        if rate is not None:
            r["live_rate"] = float(rate)
        r["live_meta"] = meta
        r["live_above_bar"] = bool(est is not None and est >= need)
        r["live_successes"] = stats.get("live_successes")
        r["live_trials"] = stats.get("live_trials")
        r["live_finished_tasks"] = stats.get("finished_tasks")
        r["live_updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    DB_PATH.write_text(json.dumps(db, indent=2))
    return text.splitlines()[3] if est is not None else "waiting"


def main():
    print(f"watching → {LOG_PATH}", flush=True)
    while True:
        try:
            msg = tick()
            print(time.strftime("%H:%M:%S"), msg, flush=True)
        except Exception as e:
            print("error:", e, flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
