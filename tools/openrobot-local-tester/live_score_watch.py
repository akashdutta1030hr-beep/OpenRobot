#!/usr/bin/env python3
"""Push live partial scores into tester_runs.json while a real eval is running.

Works for both dashboard-owned runs and external evals (e.g. auto_eval_v7.sh
calling real_eval_runner.py directly). External in-progress evals are mirrored
into a synthetic History card so the UI can show live scores.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from live_eval_score import (
    build_payload,
    collect_live,
    latest_challenger_run,
    load_king,
    render,
    write_cache,
)

HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "tester_runs.json"
LOG_PATH = HERE / "live_score.log"
EXTERNAL_RUN_ID = "live-external-challenger"


def _friendly_model_name(run_dir: Path) -> str:
    name = run_dir.name
    if "lingbot_king" in name or name.startswith("king_lingbot") or "lingbot_local" in name:
        return "Current King (LingBot local)"
    if "pi05_king_current" in name or name.startswith("pi05_king_"):
        return "Current King (local)"
    if "grpo-real-v2" in name or "grpo_real_v2" in name or "challenger-grpo-real-v2" in name:
        if "phase_a" in name:
            return "GRPO_real_v2 (phase_a)"
        if "phase_b" in name:
            return "GRPO_real_v2 (phase_b)"
        return "GRPO_real_v2"
    if "swap-distill" in name:
        # Gate runs score only the two double-weighted swap cells, not all 16.
        return "Swap-Distill (gate: swap cells)" if "-gate_" in name else "Swap-Distill"
    if "challenger-v18" in name or "vla_miner_v18" in name:
        return "Fine_Tune_v18"
    # Mid-ckpts are named step_N_*; map to v18 when that ckpt dir exists.
    if name.startswith("step_"):
        step_name = name.split("_libero_", 1)[0]
        v18_ckpt = Path("/root/OpenRobot/tmp/robot_train_vla_miner_v18") / step_name
        if v18_ckpt.is_dir():
            return f"Fine_Tune_v18 ({step_name})"
    if "challenger-v16" in name or "vla_miner_v16" in name:
        return "Fine_Tune_v16"
    if "challenger-v15" in name or "vla_miner_v15" in name:
        return "Fine_Tune_v15"
    if "challenger-v14" in name or "vla_miner_v14" in name:
        return "Fine_Tune_v14"
    if "challenger-v12" in name or "vla_miner_v12" in name:
        return "Fine_Tune_v12"
    if "challenger-real-v4" in name or "robot_train_real_v4" in name:
        return "Fine_Tune_real_v4"
    if "challenger-v11" in name or "vla_miner_v11" in name:
        return "Fine_Tune_v11"
    if "challenger-v10" in name or "vla_miner_v10" in name:
        return "Fine_Tune_v10"
    if "challenger-v9" in name or "robot_train_real_v3" in name:
        return "Fine_Tune_real_v3"
    if "challenger-v8" in name or "vla_miner_v8" in name:
        return "Fine_Tune_v8"
    if "challenger-v7" in name or "vla_miner_v7" in name:
        return "Fine_Tune_v7"
    if "challenger-v6" in name or "vla_miner_v6" in name:
        return "Fine_Tune_v6"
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
    if "challenger-v5" in name or "robot_train_real_v2" in name:
        return "Real_FT_v2 (weak-suite)"
    return name.split("_libero_", 1)[0]


def _path_from_running_logs(db: dict) -> Path | None:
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
    return None


def _active_run_dir(db: dict) -> Path | None:
    """Prefer the newest live eval on disk; fall back to DB running path only if still live."""
    latest = latest_challenger_run()
    if latest is not None:
        stats = collect_live(latest)
        if _is_live(stats):
            return latest

    hinted = _path_from_running_logs(db)
    if hinted is not None and hinted.is_dir():
        stats = collect_live(hinted)
        if _is_live(stats):
            return hinted

    return latest


def _suite_scores_from_live(stats: dict) -> dict:
    out = {}
    for suite, mean in (stats.get("suite_means") or {}).items():
        out[suite] = {
            "success_rate": float(mean),
            "samples": None,
            "live": True,
        }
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
    total = max(1, int(stats.get("total_tasks") or 40))
    if finished >= total and in_prog == 0:
        return False
    run_dir = stats.get("run_dir")
    if run_dir:
        try:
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
    """Mirror an externally-launched eval into History."""
    est = stats.get("estimate_score")
    rate = stats.get("live_rate")
    live = _is_live(stats)
    model_name = _friendly_model_name(run_dir)
    runs = db.setdefault("runs", [])
    # Migrate old id if present
    existing = next((r for r in runs if r.get("id") == EXTERNAL_RUN_ID), None)
    if existing is None:
        existing = next((r for r in runs if r.get("id") == "live-external-fine-tune-v4"), None)
        if existing is not None:
            existing["id"] = EXTERNAL_RUN_ID
    payload = {
        "id": EXTERNAL_RUN_ID,
        "model_id": "fine-tune-live",
        "model_name": model_name,
        "source": f"Live eval · {run_dir.name}",
        "status": "running" if live else "completed",
        # Count in-flight workers so the UI does not sit at 0% for the first
        # ~10–15 min while 20 MuJoCo tasks are mid-episode.
        "progress": (
            int(
                min(
                    99,
                    (
                        (stats.get("finished_tasks") or 0)
                        + 0.5 * (stats.get("in_progress_tasks") or 0)
                    )
                    / max(1, stats.get("total_tasks") or 40)
                    * 100,
                )
            )
            if live
            else 100
        ),
        "eval_mode": "real",
        "avg_score": float(est) if est is not None else None,
        "live_score": float(est) if est is not None else None,
        "live_rate": float(rate) if rate is not None else None,
        "live_meta": (
            f"{stats.get('live_successes', 0)}/{stats.get('live_trials', 0)} trials · "
            f"tasks {stats.get('finished_tasks', 0)}/{stats.get('total_tasks', 40)} · "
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
            f"tasks {stats.get('finished_tasks', 0)}/{stats.get('total_tasks', 40)}",
            f"estimate={est}",
        ],
    }
    if existing is None:
        runs.insert(0, payload)
    else:
        existing.update(payload)
        # Keep the live card at the top of History so the dashboard shows it.
        try:
            runs.remove(existing)
        except ValueError:
            pass
        runs.insert(0, existing)


def _mark_stale_external_completed(db: dict) -> None:
    for r in db.get("runs") or []:
        if r.get("id") in (EXTERNAL_RUN_ID, "live-external-fine-tune-v4") and r.get("status") == "running":
            # Will be refreshed if a live run is found; otherwise close it out.
            r["status"] = "completed"
            r["progress"] = 100


def _write_db(db: dict) -> None:
    tmp = DB_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(db, indent=2))
    tmp.replace(DB_PATH)


def tick() -> str:
    try:
        db = json.loads(DB_PATH.read_text() or "{}") if DB_PATH.exists() else {"runs": []}
    except Exception:
        db = {"runs": []}
    run_dir = _active_run_dir(db)
    if not run_dir or not run_dir.is_dir():
        _mark_stale_external_completed(db)
        try:
            _write_db(db)
        except Exception:
            pass
        write_cache(
            {
                "run_dir": None,
                "finished_tasks": 0,
                "total_tasks": 160,
                "estimate_score": None,
                "in_progress_tasks": 0,
                "live": False,
            }
        )
        return "no run dir"
    stats = collect_live(run_dir)
    king = load_king()
    need = king + 0.01
    est = stats.get("estimate_score")
    rate = stats.get("live_rate")
    text = render(stats, king=king)
    LOG_PATH.write_text(text + "\n")
    # Fast path for UI / companion API — reuse collect_live stats (avoid double scan).
    finished = int(stats.get("finished_tasks") or 0)
    in_prog = int(stats.get("in_progress_tasks") or 0)
    total = max(1, int(stats.get("total_tasks") or 160))
    live = finished < total and (
        in_prog > 0 or (stats.get("live_trials") or 0) > 0 or _is_live(stats)
    )
    write_cache(
        {
            **stats,
            "king": king,
            "required": need,
            "delta_vs_king": (est - king) if est is not None else None,
            "delta_vs_required": (est - need) if est is not None else None,
            "above_bar": bool(est is not None and est >= need),
            "live": live,
            "progress_pct": min(99, int(round(finished / total * 100))) if finished < total else 100,
        }
    )
    meta = (
        f"{stats.get('live_successes', 0)}/{stats.get('live_trials', 0)} trials · "
        f"tasks {stats.get('finished_tasks', 0)}/{stats.get('total_tasks', total)} · "
        f"need {need:.1%} · partial"
    )
    suite_scores = _suite_scores_from_live(stats)
    owned = False
    for r in db.get("runs") or []:
        if r.get("status") != "running":
            continue
        if r.get("id") in (EXTERNAL_RUN_ID, "live-external-fine-tune-v4"):
            continue
        # Only treat as owned if this DB run is the same eval dir (or has no path yet).
        src = str(r.get("source") or "")
        if run_dir.name not in src and "Live eval" in src:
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
        finished = int(stats.get("finished_tasks") or 0)
        total = max(1, int(stats.get("total_tasks") or 40))
        if finished:
            r["progress"] = max(int(r.get("progress") or 0), int(min(95, finished / total * 100)))

    # Mirror external eval (auto_eval_v10 etc.) — always upsert live external card.
    if not owned:
        if _is_live(stats) or any(
            r.get("id") in (EXTERNAL_RUN_ID, "live-external-fine-tune-v4") and r.get("status") == "running"
            for r in (db.get("runs") or [])
        ):
            _upsert_external_run(db, run_dir, stats, king, need)

    try:
        _write_db(db)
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
