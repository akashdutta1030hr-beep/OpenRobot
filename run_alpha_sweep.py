#!/usr/bin/env python3
"""run_alpha_sweep.py — Sweep alphas for selective model soup and evaluate on edward56's seed."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = "/root/OpenRobot"
TESTER = "http://127.0.0.1:5678"
OPENPI_PY = f"{ROOT}/openroboto-evaluation/third_party/openpi/.venv/bin/python"
MERGE_SCRIPT = f"{ROOT}/merge_checkpoints_selective.py"
KING_PT = f"{ROOT}/cache/pi05_king_current_pytorch"
CHALL_PT = f"{ROOT}/tmp/edward56__pi05-sn80-CqAkpFWmxR1X-3c0e278c20cb-pytorch"
INIT_SEED = 2483741957

def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

def http_json(method: str, path: str, body: dict | None = None, timeout: int = 15):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{TESTER}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json", "User-Agent": "eval-sweep/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}

def wait_tester() -> None:
    for i in range(1, 31):
        try:
            payload = http_json("GET", "/api/harness")
            log(f"Tester ready: {json.dumps(payload)}")
            return
        except Exception as exc:
            log(f"Waiting for local tester on :5678 ({i}/30): {exc}")
            time.sleep(1)
    raise SystemExit("Local tester not up")

def merge_model(alpha: float, out_dir: str) -> None:
    log(f"🥣 Merging models with alpha={alpha} -> {out_dir}")
    if os.path.exists(out_dir):
        subprocess.run(["rm", "-rf", out_dir], check=True)
    
    cmd = [
        OPENPI_PY, MERGE_SCRIPT,
        "--king", KING_PT,
        "--challenger", CHALL_PT,
        "--output", out_dir,
        "--alpha", str(alpha)
    ]
    subprocess.run(cmd, check=True)

    # Package clean round_info.json
    out_path = Path(out_dir)
    payload = {
        "model": "pi05",
        "config": "pi05_libero",
        "round_num": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_path / "round_info.json").write_text(json.dumps(payload, indent=2) + "\n")
    log(f"✓ Packaged clean round_info.json for alpha={alpha}")

def evaluate_alpha(alpha: float) -> float | None:
    model_id = f"pi05-merge-edward56-CqAkpFWmxR1X-a{int(alpha*100)}"
    out_dir = f"{ROOT}/tmp/{model_id}"
    
    # 1. Merge
    merge_model(alpha, out_dir)

    # 2. Queue evaluation
    log(f"🚀 Queueing evaluation for alpha={alpha} (model_id={model_id})")
    try:
        run = http_json("POST", "/api/run", {"model_id": model_id, "init_seed": INIT_SEED})
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        log(f"❌ API error {exc.code}: {detail}")
        return None

    run_id = run.get("id")
    if not run_id:
        log(f"❌ API did not return a run id: {run}")
        return None

    log(f"✓ Evaluation queued: {run_id}")
    last_msg = ""
    
    # 3. Poll status
    while True:
        try:
            runs = http_json("GET", "/api/runs")
        except Exception as exc:
            log(f"⚠️ Poll failed: {exc}")
            time.sleep(8)
            continue
        
        rec = next((r for r in runs if r.get("id") == run_id), None)
        if rec is None:
            status, prog, tail, score = "missing", 0, "", None
        else:
            logs = rec.get("logs") or []
            status = rec.get("status")
            prog = rec.get("progress")
            tail = logs[-1] if logs else ""
            score = rec.get("avg_score")

        msg = f"run={run_id} status={status} progress={prog}% {tail}"
        if msg != last_msg:
            log(msg)
            last_msg = msg

        if status == "completed":
            log(f"🎉 Alpha {alpha} evaluation COMPLETED! Score: {score:.6f}")
            return score
        elif status in {"failed", "stopped", "cancelled"}:
            log(f"❌ Alpha {alpha} evaluation {status.upper()}!")
            return None
            
        time.sleep(8)

def main():
    wait_tester()
    
    # Stop any leftover evaluations
    log("Stopping leftover evals + clearing zombie pending jobs")
    for path in ("/api/runs/stop-all", "/api/runs/clear-pending"):
        try:
            http_json("POST", path)
        except Exception as exc:
            log(f"{path} ignored: {exc}")
    time.sleep(2)

    alphas = [0.35, 0.40, 0.45]
    results = {}

    log("=" * 60)
    log(f"🏁 STARTING ALPHA SWEEP ON SEED {INIT_SEED}")
    log("=" * 60)

    for alpha in alphas:
        log("\n" + "-" * 60)
        log(f"🌟 Evaluating Alpha: {alpha}")
        log("-" * 60)
        score = evaluate_alpha(alpha)
        results[alpha] = score
        
        # Stop and clear between runs to be safe
        try:
            http_json("POST", "/api/runs/stop-all")
            http_json("POST", "/api/runs/clear-pending")
        except Exception:
            pass
        time.sleep(3)

    log("\n" + "=" * 60)
    log("📊 SWEEP RESULTS SUMMARY")
    log("=" * 60)
    for alpha, score in results.items():
        score_str = f"{score:.6f}" if score is not None else "FAILED"
        log(f"  Alpha {alpha:.2f}: {score_str}")
    log("=" * 60)

if __name__ == "__main__":
    main()
