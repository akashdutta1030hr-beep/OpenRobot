#!/usr/bin/env python3
"""Push live partial scores into tester_runs.json while a real eval is running.

Works for both dashboard-owned runs and external evals (e.g. auto_eval_v4.sh
calling real_eval_runner.py directly). External in-progress evals are mirrored
into a synthetic History card named Fine_Tune_v4 so the UI can show live scores.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from live_eval_score import collect_live, latest_challenger_run, load_king, render

HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "tester_runs.json"
LOG_PATH = HERE / "live_score.log"
EXTERNAL_RUN_ID = "live-external-fine-tune-v4"


def _friendly_model_name(run_dir: Path) -> str:
    name = run_dir.name
    # epoch_1000_libero_pro_... or my-model-robot_train_vla_miner_v4-epoch_1000_...
    if "vla_miner_v4" in name or "challenger-v4" in name or name.startswith("epoch_"):
        if name.startswith("epoch_"):
            epoch = name.split("_libero_", 1)[0]
            return f"Fine_Tune_v4 ({epoch})"
        for part in name.replace("-", "_").split("_"):
            if part.startswith("epoch") and part[5:].isdigit():
                return f"Fine_Tune_v4 ({part})"
        return "Fine_Tune_v4"
    if "vla_miner_v2" in name or "challenger-v2" in name:
        return "My Challenger v2"
    if "robot_train_real_v1" in name or "challenger-v3" in name or name.startswith("step_"):
        step = name.split("_libero_", 1)[0] if "_libero_" in name else None
        return f"Real-pipeline FT ({step})" if step else "Real-pipeline FT"
    return name.split("_libero_", 1)[0]


def _active_run_dir(db: dict) -> Path | None:
    for r in db.get("runs") or []:
        if r.get("status") != "running":
            continue
        for line in reversed(r.get("logs") or []):
            if "/root/OpenRobot/tmp/real_eval_runs/" in line:
                start = line.index("/root/OpenRobot/tmp/real_eval_runs/")
                chunk = line[start:].split()[0]
                parts = chunk.split("/real_eval_runs/", 1)[1]
                rid = parts.split("/", 1)[0]
                return Path("/root/OpenRobot/tmp/real_eval_runs") / rid
    return latest_challenger_run()


def _suite_scores_from_live(stats: dict) -> dict:
    out = {}
    for suite, mean in (stats.get("suite_means") or {}).items():
        out[suite] = {
            "success_rate": float(mean),
            "samples": None,
            "live": True,
        }
    # Prefer env-level rollups when suite_means is empty / sparse
    if not out:
        for env, mean in (stats.get("env_means") or {}).items():
            out[env] = {
                "success_rate": float(mean),
                "samples": None,
                "live": True,
            }
    return out


def _is_live(stats: dict) -> bool:
    finished = int(stats.get("finished_tasks") or 0)
    in_prog = int(stats.get("in_progress_tasks") or 0)
    trials = int(stats.get("live_trials") or 0)
    if finished >= 160 and in_prog == 0:
        return False
    run_dir = stats.get("run_dir")
    if run_dir:
        try:
            # Require recent filesystem activity so killed mid-eval runs don't stick as live.
            p = Path(run_dir)
            newest = p.stat().st_mtime
            for sub in ("logs", "results"):
                d = p / sub
                if d.is_dir():
                    for child in d.iterdir():
                        try:
                            newest = max(newest, child.stat().st_mtime)
                        except OSError:
                            pass
            if newest < time.time() - 180:
                return False
        except OSError:
            return False
    return trials > 0 or finished > 0 or in_prog > 0


def _upsert_external_run(db: dict, run_dir: Path, stats: dict, king: float, need: float) -> None:
    """Mirror an externally-launched eval into History as Fine_Tune_v4."""
    est = stats.get("estimate_score")
    rate = stats.get("live_rate")
    live = _is_live(stats)
    model_name = _friendly_model_name(run_dir)
    runs = db.setdefault("runs", [])
    existing = next((r for r in runs if r.get("id") == EXTERNAL_RUN_ID), None)
    payload = {
        "id": EXTERNAL_RUN_ID,
        "model_id": "fine-tune-v4-live",
        "model_name": model_name,
        "source": f"Live eval · {run_dir.name}",
        "status": "running" if live else "completed",
        "progress": int(min(99, (stats.get("finished_tasks") or 0) / 160 * 100)) if live else 100,
        "eval_mode": "real",
        "avg_score": float(est) if est is not None else None,
        "live_score": float(est) if est is not None else None,
        "live_rate": float(rate) if rate is not None else None,
        "live_meta": (
            f"{stats.get('live_successes', 0)}/{stats.get('live_trials', 0)} trials · "
            f"tasks {stats.get('finished_tasks', 0)}/{stats.get('total_tasks', 160)} · "
            f"need {need:.1%} · partial"
        ),
        "live_above_bar": bool(est is not None and est >= need),
        "live_successes": stats.get("live_successes"),
        "live_trials": stats.get("live_trials"),
        "live_finished_tasks": stats.get("finished_tasks"),
        "live_updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suite_scores": _suite_scores_from_live(stats),
        "king_score": king,
        "required_to_dethrone": need,
        "beats_king": bool(est is not None and est > king) if est is not None else None,
        "logs": [
            f"Live external eval: {run_dir}",
            f"tasks {stats.get('finished_tasks', 0)}/{stats.get('total_tasks', 160)}",
            f"estimate={est}",
        ],
    }
    if existing is None:
        runs.insert(0, payload)
    else:
        existing.update(payload)


def tick() -> str:
    try:
        db = json.loads(DB_PATH.read_text()) if DB_PATH.exists() else {"runs": []}
    except Exception:
        db = {"runs": []}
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
    suite_scores = _suite_scores_from_live(stats)
    owned = False
    for r in db.get("runs") or []:
        if r.get("status") != "running":
            continue
        if r.get("id") == EXTERNAL_RUN_ID:
            continue
        owned = True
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
        if suite_scores:
            r["suite_scores"] = suite_scores
        # Keep progress roughly honest while real_eval_runner is still going
        finished = int(stats.get("finished_tasks") or 0)
        if finished:
            r["progress"] = max(int(r.get("progress") or 0), int(min(95, finished / 160 * 100)))

    # If no dashboard-owned run is active, mirror external eval (auto_eval_v4 etc.)
    if not owned and _is_live(stats):
        _upsert_external_run(db, run_dir, stats, king, need)

    try:
        DB_PATH.write_text(json.dumps(db, indent=2))
    except Exception as e:
        return f"db write failed: {e}"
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
