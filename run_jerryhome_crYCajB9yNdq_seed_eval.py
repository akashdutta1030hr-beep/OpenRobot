#!/usr/bin/env python3
"""Local-eval JerryHome/pi05-crYCajB9yNdq on its official validator seed.

Commit block 8923274 → seed 1645489512.
Model: JerryHome/pi05-crYCajB9yNdq@80372d982e300f65bccd7835851202ae44cae89e
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/root/OpenRobot")
sys.path.insert(0, str(ROOT / "openrobot-local-tester"))

TESTER = "http://127.0.0.1:5678"
HF_REPO = "JerryHome/pi05-crYCajB9yNdq"
HF_REV = "80372d982e300f65bccd7835851202ae44cae89e"
MODEL_ID = "peer-JerryHome__pi05-crYCajB9yNdq@80372d982e30"
MODEL_DIR = ROOT / "soup/upload/interp075"
INIT_SEED = 1645489512  # commit block 8923274
COMMIT_BLOCK = 8923274
BLOCK_HASH = "0x21688177f543b402f8c5e07ea71aa9f2a3138da32e315f0603bad7288bda949f"
DRAND_ROUND = 6408168
DRAND_RANDOM = "7360e6bfd7f581b951d42e49fc52f95da2a6a54d23738e52ba49e1d407654605"
ROUND_NUM = 1
KING_SCORE = 0.8688
DETHRONE_BAR = 0.8788
STATE = ROOT / "tmp" / "eval_jerryhome_crYCajB9yNdq_seed_state.json"


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def derive_seed(block_hash: str, round_num: int, drand_random: str) -> int:
    seed_input = f"{block_hash}:{round_num}:{drand_random}".encode("utf-8")
    digest = hashlib.sha256(seed_input).digest()
    return int.from_bytes(digest[-4:], byteorder="big")


def http_json(method: str, path: str, body: dict | None = None, timeout: int = 30):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{TESTER}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json", "User-Agent": "jerryhome-crYCajB9yNdq-eval/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def wait_tester() -> None:
    for i in range(1, 61):
        try:
            payload = http_json("GET", "/api/harness", timeout=10)
            log(f"tester ready: {json.dumps(payload)}")
            return
        except Exception as exc:
            log(f"waiting for local tester on :5678 ({i}/60) {exc}")
            time.sleep(2)
    raise SystemExit("local tester not up")


def register_model() -> None:
    from king_sync import _load_peer_registry, _save_peer_registry, _model_dir_ready

    if not _model_dir_ready(str(MODEL_DIR)):
        raise SystemExit(f"checkpoint incomplete under {MODEL_DIR}")
    reg = _load_peer_registry()
    reg.setdefault("models", {})[MODEL_ID] = {
        "id": MODEL_ID,
        "name": "Peer — JerryHome-crYCajB9yNdq",
        "source": f"Hugging Face ({HF_REPO})",
        "path": str(MODEL_DIR),
        "local_dir": str(MODEL_DIR),
        "hf_repo": HF_REPO,
        "revision": HF_REV,
        "display_name": "JerryHome-crYCajB9yNdq",
        "role": "peer",
        "status": "ready",
        "local_ready": True,
        "hf_url": f"https://huggingface.co/{HF_REPO}/tree/{HF_REV}",
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_peer_registry(reg)
    log(f"registered {MODEL_ID} → {MODEL_DIR}")


def main() -> int:
    derived = derive_seed(BLOCK_HASH, ROUND_NUM, DRAND_RANDOM)
    if derived != INIT_SEED:
        raise SystemExit(f"seed mismatch: derived={derived} expected={INIT_SEED}")

    log("=" * 64)
    log("JerryHome crYCajB9yNdq local eval on official validator seed")
    log(f"  model  = {HF_REPO}@{HF_REV}")
    log(f"  local  = {MODEL_DIR}")
    log(f"  block  = {COMMIT_BLOCK}")
    log(f"  seed   = {INIT_SEED}")
    log(f"  hash   = {BLOCK_HASH}")
    log(f"  drand  = round {DRAND_ROUND} {DRAND_RANDOM}")
    log(f"  king   = {KING_SCORE}  bar={DETHRONE_BAR}")
    log("=" * 64)

    register_model()
    wait_tester()
    log("stop leftover evals + clear zombie pending jobs")
    for path in ("/api/runs/stop-all", "/api/runs/clear-pending"):
        try:
            http_json("POST", path, timeout=60)
        except Exception as exc:
            log(f"{path} ignored: {exc}")
    time.sleep(3)

    log(f"POST /api/run model_id={MODEL_ID} init_seed={INIT_SEED}")
    try:
        run = http_json("POST", "/api/run", {"model_id": MODEL_ID, "init_seed": INIT_SEED}, timeout=60)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        log(f"API error {exc.code}: {detail}")
        return 1

    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(run, indent=2) + "\n")
    run_id = run.get("id")
    if not run_id:
        log(f"API did not return a run id: {run}")
        return 1

    log(f"eval queued: {run_id}")
    log("dashboard: http://127.0.0.1:5678")
    last = ""
    while True:
        try:
            runs = http_json("GET", "/api/runs", timeout=60)
        except Exception as exc:
            log(f"poll failed: {exc}")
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
        if msg != last:
            log(msg)
            last = msg
        if status == "completed":
            delta = None if score is None else round(float(score) - KING_SCORE, 6)
            log(f"COMPLETED score={score} king={KING_SCORE} delta={delta} bar={DETHRONE_BAR}")
            return 0
        if status in {"failed", "stopped", "cancelled"}:
            log(f"{status.upper()}")
            return 1
        time.sleep(8)


if __name__ == "__main__":
    raise SystemExit(main())
