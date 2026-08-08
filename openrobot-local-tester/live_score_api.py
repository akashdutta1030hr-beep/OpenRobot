#!/usr/bin/env python3
from __future__ import annotations
import json
import re
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from live_eval_score import collect_live, latest_challenger_run, load_king

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
DB = Path(__file__).resolve().parent / "tester_runs.json"


def _is_live(stats: dict) -> bool:
    finished = int(stats.get("finished_tasks") or 0)
    in_prog = int(stats.get("in_progress_tasks") or 0)
    if finished >= 160 and in_prog == 0:
        return False
    return bool(
        (stats.get("live_trials") or 0) > 0
        or finished > 0
        or in_prog > 0
    )


@app.get("/api/live-score")
def live():
    root = None
    # Prefer newest live challenger run on disk (handles auto_eval outside the UI).
    latest = latest_challenger_run()
    if latest is not None and latest.is_dir():
        stats_latest = collect_live(latest)
        if _is_live(stats_latest):
            root = latest

    if root is None and DB.exists():
        try:
            db = json.loads(DB.read_text() or "{}")
        except Exception:
            db = {}
        for r in db.get("runs") or []:
            if r.get("status") != "running":
                continue
            for line in reversed(r.get("logs") or []):
                m = re.search(r"(/root/OpenRobot/tmp/real_eval_runs/[^\s/]+)", line)
                if m:
                    cand = Path(m.group(1))
                    if cand.is_dir():
                        stats_cand = collect_live(cand)
                        if _is_live(stats_cand):
                            root = cand
                    break
            if root is not None:
                break

    if root is None:
        root = latest

    if root is None or not Path(root).is_dir():
        return {"run_dir": None, "finished_tasks": 0, "total_tasks": 160, "estimate_score": None}
    stats = collect_live(root)
    king = load_king()
    need = king + 0.02
    est = stats.get("estimate_score")
    return {
        **stats,
        "king": king,
        "required": need,
        "delta_vs_king": (est - king) if est is not None else None,
        "delta_vs_required": (est - need) if est is not None else None,
        "above_bar": bool(est is not None and est >= need),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=5679, log_level="warning")
