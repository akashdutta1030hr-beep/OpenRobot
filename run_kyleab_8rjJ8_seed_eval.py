#!/usr/bin/env python3
"""Local-eval kyleab/pi05-8rjJ8GpKygKD on its official validator seed.

Commit block 8851244 → seed 2021081105.
"""
from __future__ import annotations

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
HF_REPO = "kyleab/pi05-8rjJ8GpKygKD"
HF_REV = "04982702e25520da9c7cd76815d45795202f6b45"
MODEL_ID = "peer-kyleab__pi05-8rjJ8GpKygKD@04982702e255"
INIT_SEED = 2021081105  # commit block 8851244
COMMIT_BLOCK = 8851244
BLOCK_HASH = "0x87c63afbe367878f0bd58fc63cd5d15156f95b59b822122ebe435b554907eca5"
DRAND_ROUND = 6379355
DRAND_RANDOM = "c1b467fb100c90f44f573afdb80200230a89642e07507c59e72cb8588f73fa1c"
KING_SCORE = 0.8461
DETHRONE_BAR = 0.8661
STATE = ROOT / "tmp" / "eval_kyleab_8rjJ8_seed_state.json"


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def http_json(method: str, path: str, body: dict | None = None, timeout: int = 30):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{TESTER}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json", "User-Agent": "kyleab-8rjJ8-eval/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def wait_tester() -> None:
    for i in range(1, 31):
        try:
            payload = http_json("GET", "/api/harness", timeout=10)
            log(f"tester ready: {json.dumps(payload)}")
            return
        except Exception as exc:
            log(f"waiting for local tester on :5678 ({i}/30) {exc}")
            time.sleep(1)
    raise SystemExit("local tester not up")


def flatten_nested_pytorch(local_dir: Path) -> None:
    """Some miners upload PyTorch files under params/ (JAX-style folder name)."""
    nested_pt = local_dir / "params" / "model.safetensors"
    if nested_pt.exists() and not (local_dir / "model.safetensors").exists():
        nested_pt.rename(local_dir / "model.safetensors")
        log("moved params/model.safetensors → checkpoint root")
    nested_cfg = local_dir / "params" / "config.json"
    if nested_cfg.exists() and not (local_dir / "config.json").exists():
        nested_cfg.rename(local_dir / "config.json")
    nested_assets = local_dir / "params" / "assets"
    if nested_assets.is_dir() and not (local_dir / "assets").exists():
        nested_assets.rename(local_dir / "assets")
        log("moved params/assets → checkpoint root")


def register_model(local_dir: Path) -> None:
    from king_sync import _load_peer_registry, _save_peer_registry, _model_dir_ready

    if not _model_dir_ready(str(local_dir)):
        raise SystemExit(f"checkpoint incomplete under {local_dir}")
    reg = _load_peer_registry()
    reg.setdefault("models", {})[MODEL_ID] = {
        "id": MODEL_ID,
        "name": "Peer — kyleab-8rjJ8",
        "source": f"Hugging Face ({HF_REPO})",
        "path": str(local_dir),
        "local_dir": str(local_dir),
        "hf_repo": HF_REPO,
        "revision": HF_REV,
        "display_name": "kyleab-8rjJ8",
        "role": "peer",
        "status": "ready",
        "local_ready": True,
        "hf_url": f"https://huggingface.co/{HF_REPO}/tree/{HF_REV}",
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_peer_registry(reg)
    log(f"registered {MODEL_ID} → {local_dir}")


def download_model() -> Path:
    from king_sync import download_hf_model, _model_dir_ready, peer_local_dir

    local_dir = Path(peer_local_dir(HF_REPO, HF_REV))
    flatten_nested_pytorch(local_dir)
    if _model_dir_ready(str(local_dir)):
        log(f"already cached: {local_dir}")
        register_model(local_dir)
        return local_dir
    log(f"downloading {HF_REPO}@{HF_REV} → {local_dir}")
    try:
        meta = download_hf_model(HF_REPO, HF_REV, display_name="kyleab-8rjJ8", role="peer")
        log(f"download done id={meta.get('id')} ready={meta.get('local_ready')}")
    except RuntimeError as exc:
        log(f"download reported incomplete, trying flatten: {exc}")
    flatten_nested_pytorch(local_dir)
    register_model(local_dir)
    return local_dir


def main() -> int:
    log("=" * 64)
    log("kyleab 8rjJ8 local eval on official seed")
    log(f"  model  = {HF_REPO}@{HF_REV}")
    log(f"  block  = {COMMIT_BLOCK}")
    log(f"  seed   = {INIT_SEED}")
    log(f"  hash   = {BLOCK_HASH}")
    log(f"  drand  = round {DRAND_ROUND} {DRAND_RANDOM}")
    log(f"  king   = {KING_SCORE}  bar={DETHRONE_BAR}")
    log("=" * 64)

    local_dir = download_model()
    log(f"checkpoint: {local_dir}")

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
