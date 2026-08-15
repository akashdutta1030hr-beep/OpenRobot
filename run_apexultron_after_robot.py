#!/usr/bin/env python3
"""Wait for current robot eval, eval ApexUltron on its official seed, then
if that score does not clear the dethrone bar, selective-soup α=0.30/0.35/0.40
and eval each merge on the SAME ApexUltron seed (4133493754).

Never stops the running α=0.35 robot eval.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/root/OpenRobot")
sys.path.insert(0, str(ROOT / "openrobot-local-tester"))

TESTER = "http://127.0.0.1:5678"
WAIT_RUN_ID = "run-8db17b0c"
HF_REPO = "ApexUltron/pi05-wScabQo95iyA"
HF_REV = "36dd8df38443a2cda7035ee05674f9f9ef5a273d"
INIT_SEED = 4133493754
PEER_MODEL_ID = "peer-ApexUltron__pi05-wScabQo95iyA@36dd8df38443"
STATE = ROOT / "tmp" / "eval_apexultron_seed_state.json"
RESULTS = ROOT / "tmp" / "apexultron_pipeline_results.json"

KING_PT = ROOT / "cache" / "pi05_king_current_pytorch"
CHALL_RAW = ROOT / "cache" / "peer_models" / "ApexUltron__pi05-wScabQo95iyA@36dd8df38443"
CHALL_PT = ROOT / "tmp" / "ApexUltron__pi05-wScabQo95iyA-36dd8df38443-pytorch"
OPENPI_PY = ROOT / "openroboto-evaluation" / "third_party" / "openpi" / ".venv" / "bin" / "python"
CONVERT = ROOT / "openroboto-evaluation" / "third_party" / "openpi" / "examples" / "convert_jax_model_to_pytorch.py"
MERGE = ROOT / "merge_checkpoints_selective.py"
ALPHAS = [0.30, 0.35, 0.40]


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def http_json(method: str, path: str, body: dict | None = None, timeout: int = 30):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{TESTER}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json", "User-Agent": "apexultron-pipeline/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def king_bar() -> tuple[float, float]:
    try:
        king = http_json("GET", "/api/king", timeout=20)
        official = float(king.get("official_score") or 0.8298)
        required = float(king.get("required_to_dethrone") or (official + 0.02))
        return official, required
    except Exception as exc:
        log(f"king fetch failed ({exc}); using 0.8298 / 0.8498")
        return 0.8298, 0.8498


def download_model() -> dict:
    from king_sync import download_hf_model, _model_dir_ready, peer_local_dir

    local_dir = peer_local_dir(HF_REPO, HF_REV)
    if _model_dir_ready(local_dir):
        log(f"challenger already cached: {local_dir}")
        return {"local_dir": local_dir, "id": PEER_MODEL_ID, "cached": True}

    log(f"downloading {HF_REPO}@{HF_REV[:12]} → {local_dir} (disk only, no GPU)")
    meta = download_hf_model(HF_REPO, HF_REV, display_name="ApexUltron", role="peer")
    log(f"download done id={meta.get('id')} ready={meta.get('local_ready')}")
    return meta


def wait_for_run(run_id: str, label: str) -> dict:
    last = ""
    while True:
        try:
            runs = http_json("GET", "/api/runs", timeout=60)
        except Exception as exc:
            log(f"poll failed: {exc}")
            time.sleep(10)
            continue
        rec = next((r for r in runs if r.get("id") == run_id), None) or {}
        running = [r for r in runs if r.get("status") in {"pending", "running"}]
        status = rec.get("status") or "missing"
        prog = rec.get("progress")
        logs = rec.get("logs") or []
        tail = logs[-1] if logs else ""
        msg = f"{label} {run_id} status={status} progress={prog}% gpu_busy={len(running)} {tail}"
        if msg != last:
            log(msg)
            last = msg
        if status in {"completed", "failed", "stopped", "cancelled"} and not running:
            return rec
        time.sleep(12)


def wait_gpu_idle(extra_sec: int = 20) -> None:
    while True:
        try:
            runs = http_json("GET", "/api/runs", timeout=60)
            busy = [r for r in runs if r.get("status") in {"pending", "running"}]
        except Exception as exc:
            log(f"gpu idle poll failed: {exc}")
            time.sleep(8)
            continue
        if not busy:
            log(f"GPU idle; waiting {extra_sec}s for release")
            time.sleep(extra_sec)
            return
        log(f"GPU still busy ({busy[0].get('id')} {busy[0].get('status')})")
        time.sleep(12)


def queue_eval(model_id: str, seed: int) -> str:
    log(f"POST /api/run model_id={model_id} init_seed={seed}")
    for attempt in range(1, 31):
        try:
            run = http_json("POST", "/api/run", {"model_id": model_id, "init_seed": seed}, timeout=60)
            run_id = run.get("id")
            if not run_id:
                raise RuntimeError(f"no run id: {run}")
            log(f"eval queued: {run_id}")
            return run_id
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            log(f"API {exc.code} attempt {attempt}/30: {detail}")
            if exc.code in {409, 404} or attempt < 30:
                time.sleep(15)
                continue
            raise
        except Exception as exc:
            log(f"queue failed attempt {attempt}/30: {exc}")
            time.sleep(8)
    raise SystemExit(f"could not queue {model_id}")


def convert_challenger_pytorch() -> Path:
    if (CHALL_PT / "model.safetensors").exists():
        log(f"reuse ApexUltron pytorch: {CHALL_PT}")
        return CHALL_PT
    log(f"convert JAX→PyTorch ApexUltron → {CHALL_PT}")
    CHALL_PT.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(OPENPI_PY),
        str(CONVERT),
        "--checkpoint_dir", str(CHALL_RAW),
        "--config_name", "pi05_libero",
        "--output_path", str(CHALL_PT),
        "--precision", "bfloat16",
    ]
    rc = subprocess.call(cmd, cwd=str(CONVERT.parent.parent))
    if rc != 0 or not (CHALL_PT / "model.safetensors").exists():
        raise SystemExit(f"ApexUltron JAX→PyTorch convert failed rc={rc}")
    src_assets = CHALL_RAW / "assets"
    dst_assets = CHALL_PT / "assets"
    if src_assets.is_dir() and not dst_assets.exists():
        shutil.copytree(src_assets, dst_assets)
    log("convert done")
    return CHALL_PT


def write_clean_round_info(out_dir: Path) -> None:
    payload = {
        "model": "pi05",
        "config": "pi05_libero",
        "round_num": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "round_info.json").write_text(json.dumps(payload, indent=2) + "\n")


def merge_alpha(alpha: float) -> Path:
    tag = f"a{int(round(alpha * 100))}"
    out = ROOT / "tmp" / f"pi05-merge-apexultron-wScabQo95iyA-{tag}"
    log(f"selective merge alpha={alpha} → {out}")
    if out.exists():
        shutil.rmtree(out)
    cmd = [
        str(OPENPI_PY),
        str(MERGE),
        "--king", str(KING_PT),
        "--challenger", str(CHALL_PT),
        "--output", str(out),
        "--alpha", str(alpha),
    ]
    rc = subprocess.call(cmd)
    if rc != 0 or not (out / "model.safetensors").exists():
        raise SystemExit(f"merge alpha={alpha} failed rc={rc}")
    write_clean_round_info(out)
    return out


def register_peer(model_id: str, path: Path, name: str) -> None:
    from king_sync import _load_peer_registry, _save_peer_registry

    reg = _load_peer_registry()
    reg.setdefault("models", {})[model_id] = {
        "id": model_id,
        "name": name,
        "source": "Local selective soup (king ⊕ ApexUltron)",
        "path": str(path),
        "local_dir": str(path),
        "hf_repo": HF_REPO,
        "revision": HF_REV,
        "role": "challenger",
        "status": "ready",
        "local_ready": True,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_peer_registry(reg)
    log(f"registered {model_id} → {path}")


def run_one_eval(model_id: str, seed: int, label: str) -> dict:
    wait_gpu_idle(15)
    run_id = queue_eval(model_id, seed)
    rec = wait_for_run(run_id, label)
    score = rec.get("avg_score")
    log(f"{label} finished status={rec.get('status')} score={score}")
    return {
        "model_id": model_id,
        "label": label,
        "run_id": run_id,
        "status": rec.get("status"),
        "avg_score": score,
        "delta_vs_king": rec.get("delta_vs_king"),
        "beats_king": rec.get("beats_king"),
        "required_to_dethrone": rec.get("required_to_dethrone"),
    }


def save_results(payload: dict) -> None:
    RESULTS.write_text(json.dumps(payload, indent=2) + "\n")
    log(f"results → {RESULTS}")


def main() -> int:
    king_score, required = king_bar()
    log("=" * 64)
    log("ApexUltron eval + optional soup sweep")
    log(f"  wait_for     = {WAIT_RUN_ID} (do not stop)")
    log(f"  apex model   = {HF_REPO}@{HF_REV}")
    log(f"  apex seed    = {INIT_SEED}  (commit block 8847982)")
    log(f"  live king    = {king_score:.6f}  dethrone bar = {required:.6f}")
    log(f"  soup alphas  = {ALPHAS}  (only if ApexUltron < bar)")
    log("=" * 64)

    dl_err: list[BaseException] = []
    dl_result: dict = {}

    def _dl() -> None:
        try:
            dl_result.update(download_model())
        except BaseException as exc:
            dl_err.append(exc)

    t = threading.Thread(target=_dl, name="apex-download", daemon=True)
    t.start()

    robot = wait_for_run(WAIT_RUN_ID, "robot-a35")
    log(f"robot eval finished status={robot.get('status')} score={robot.get('avg_score')}")
    wait_gpu_idle(20)

    t.join()
    if dl_err:
        log(f"download failed: {dl_err[0]}")
        return 1
    log(f"challenger ready: {dl_result.get('local_dir') or dl_result}")

    apex = run_one_eval(PEER_MODEL_ID, INIT_SEED, "ApexUltron-raw")
    results: dict = {
        "seed": INIT_SEED,
        "commit_block": 8847982,
        "king_score": king_score,
        "required_to_dethrone": required,
        "robot_a35_on_own_seed": {
            "run_id": WAIT_RUN_ID,
            "avg_score": robot.get("avg_score"),
            "status": robot.get("status"),
        },
        "apexultron_raw": apex,
        "soups": {},
    }
    save_results(results)

    apex_score = apex.get("avg_score")
    if apex.get("status") != "completed" or apex_score is None:
        log("ApexUltron eval did not complete; skip soup sweep")
        return 1

    if float(apex_score) >= required:
        log(f"ApexUltron {apex_score:.6f} clears bar {required:.6f} — no soup needed")
        return 0

    log(f"ApexUltron {apex_score:.6f} < bar {required:.6f} — starting soup sweep on seed {INIT_SEED}")
    if not (KING_PT / "model.safetensors").exists():
        log(f"missing king pytorch {KING_PT}")
        return 1
    convert_challenger_pytorch()

    best = {"alpha": None, "score": float(apex_score), "model_id": PEER_MODEL_ID}
    for alpha in ALPHAS:
        tag = f"a{int(round(alpha * 100))}"
        out = merge_alpha(alpha)
        mid = f"peer-ApexUltron-soup-{tag}"
        register_peer(mid, out, f"Selective soup α={alpha:.2f} (king ⊕ ApexUltron)")
        rec = run_one_eval(mid, INIT_SEED, f"soup-{tag}")
        results["soups"][tag] = rec
        save_results(results)
        score = rec.get("avg_score")
        if score is not None and float(score) > best["score"]:
            best = {"alpha": alpha, "score": float(score), "model_id": mid}

    results["best"] = best
    save_results(results)
    log("=" * 64)
    log("SWEEP DONE")
    log(f"  ApexUltron raw : {apex_score:.6f}")
    for tag, rec in results["soups"].items():
        sc = rec.get("avg_score")
        log(f"  soup {tag}      : {sc if sc is None else f'{sc:.6f}'}")
    log(f"  best           : {best}")
    log(f"  dethrone bar   : {required:.6f}")
    log("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
