#!/usr/bin/env python3
"""Queue the merged soup eval on the local tester and stay attached for PM2."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

TESTER = "http://127.0.0.1:5678"
MODEL_ID = "pi05-merge-edward56-CqAkpFWmxR1X-a35"
STATE = "/root/OpenRobot/tmp/eval_edward56_soup_state.json"


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def http_json(method: str, path: str, body: dict | None = None, timeout: int = 15):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{TESTER}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json", "User-Agent": "eval-kick/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def wait_tester() -> None:
    for i in range(1, 31):
        try:
            payload = http_json("GET", "/api/harness")
            log(f"tester ready: {json.dumps(payload)}")
            return
        except Exception as exc:
            log(f"waiting for local tester on :5678 ({i}/30) {exc}")
            time.sleep(1)
    raise SystemExit("local tester not up")


def main() -> int:
    wait_tester()
    log("stop leftover evals + clear zombie pending jobs")
    for path in ("/api/runs/stop-all", "/api/runs/clear-pending"):
        try:
            http_json("POST", path)
        except Exception as exc:
            log(f"{path} ignored: {exc}")
    time.sleep(3)

    log(f"POST /api/run model_id={MODEL_ID}")
    try:
        run = http_json("POST", "/api/run", {"model_id": MODEL_ID, "init_seed": 1575832882})
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        log(f"API error {exc.code}: {detail}")
        return 1

    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2)
    run_id = run.get("id")
    if not run_id:
        log(f"API did not return a run id: {run}")
        return 1

    log(f"eval queued: {run_id}")
    log("dashboard: http://127.0.0.1:5678")
    last = ""
    while True:
        try:
            runs = http_json("GET", "/api/runs")
        except Exception as exc:
            log(f"poll failed: {exc}")
            time.sleep(8)
            continue
        rec = next((r for r in runs if r.get("id") == run_id), None)
        if rec is None:
            status, prog, tail = "missing", 0, ""
        else:
            logs = rec.get("logs") or []
            status = rec.get("status")
            prog = rec.get("progress")
            tail = logs[-1] if logs else ""
        msg = f"run={run_id} status={status} progress={prog}% {tail}"
        if msg != last:
            log(msg)
            last = msg
        if status in {"completed", "failed", "stopped", "cancelled"}:
            return 0
        time.sleep(8)


if __name__ == "__main__":
    raise SystemExit(main())
