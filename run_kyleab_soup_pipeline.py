#!/usr/bin/env python3
"""kyleab soup pipeline on kyleab's official validator seed.

1. Download new king (0xjulius) + kyleab challenger
2. Local-eval kyleab raw under seed 900697089 (commit block 8849076)
3. Selective-soup king ⊕ kyleab at α=0.30, 0.35, 0.40
4. Local-eval each soup on the SAME seed 900697089
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/root/OpenRobot")
sys.path.insert(0, str(ROOT / "openrobot-local-tester"))

TESTER = "http://127.0.0.1:5678"
INIT_SEED = 900697089
KING_REPO = "0xjulius/pi05-afBJhgBJD6KZ"
KING_REV = "df2534f6eb2116312b112bab69b1a57b4d918a05"
CHALL_REPO = "kyleab/pi05-qXq38PRJ2tQp"
CHALL_REV = "34100b80a70f0579544acb389f323f0cda311c13"
CHALL_MODEL_ID = "peer-kyleab__pi05-qXq38PRJ2tQp@34100b80a70f"
KING_DIR = ROOT / "cache" / "pi05_king_current"
KING_PT = ROOT / "cache" / "pi05_king_current_pytorch"
OPENPI_PY = ROOT / "openroboto-evaluation" / "third_party" / "openpi" / ".venv" / "bin" / "python"
MERGE = ROOT / "merge_checkpoints_selective.py"
ALPHAS = [0.30, 0.35, 0.40]
RESULTS = ROOT / "tmp" / "kyleab_pipeline_results.json"
KING_SCORE = 0.8461
DETHRONE_BAR = 0.8661


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def http_json(method: str, path: str, body: dict | None = None, timeout: int = 30):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{TESTER}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json", "User-Agent": "kyleab-pipeline/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def save_results(payload: dict) -> None:
    RESULTS.write_text(json.dumps(payload, indent=2) + "\n")
    log(f"results → {RESULTS}")


def wait_gpu_idle(extra_sec: int = 15) -> None:
    while True:
        try:
            runs = http_json("GET", "/api/runs", timeout=60)
            busy = [r for r in runs if r.get("status") in {"pending", "running"}]
        except Exception as exc:
            log(f"gpu idle poll failed: {exc}")
            time.sleep(8)
            continue
        if not busy:
            log(f"GPU idle; waiting {extra_sec}s")
            time.sleep(extra_sec)
            return
        log(f"GPU busy ({busy[0].get('id')} {busy[0].get('status')})")
        time.sleep(10)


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
        logs = rec.get("logs") or []
        tail = logs[-1] if logs else ""
        msg = f"{label} {run_id} status={status} progress={rec.get('progress')}% gpu_busy={len(running)} {tail}"
        if msg != last:
            log(msg)
            last = msg
        if status in {"completed", "failed", "stopped", "cancelled"} and not running:
            return rec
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
            time.sleep(15)
        except Exception as exc:
            log(f"queue failed attempt {attempt}/30: {exc}")
            time.sleep(8)
    raise SystemExit(f"could not queue {model_id}")


def run_one_eval(model_id: str, seed: int, label: str) -> dict:
    wait_gpu_idle(12)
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


def king_already_new() -> bool:
    marker = KING_DIR / "round_info.json"
    st = KING_DIR / "model.safetensors"
    if not st.exists():
        return False
    if marker.exists():
        txt = marker.read_text(errors="replace")
        if "0xjulius" in txt or "afBJhgBJD6KZ" in txt:
            return True
    # size ~7.23GB for 0xjulius pytorch; old king pytorch was also ~6.8G so size is weak.
    # require a stamp file we write after download.
    return (KING_DIR / ".king_is_0xjulius").exists()


def download_king() -> None:
    from king_sync import download_hf_model, _model_dir_ready

    if king_already_new() and _model_dir_ready(str(KING_DIR)):
        log(f"new king already present: {KING_DIR}")
    else:
        log(f"downloading king {KING_REPO}@{KING_REV[:12]} → {KING_DIR}")
        if KING_DIR.exists():
            shutil.rmtree(KING_DIR)
        download_hf_model(
            KING_REPO,
            KING_REV,
            display_name="0xjulius-king",
            role="king",
            local_dir=str(KING_DIR),
        )
        (KING_DIR / ".king_is_0xjulius").write_text(KING_REV + "\n")
        log("king download done")

    if not (KING_DIR / "model.safetensors").exists():
        raise SystemExit(f"king missing model.safetensors in {KING_DIR}")

    log(f"sync king pytorch copy → {KING_PT}")
    if KING_PT.exists():
        shutil.rmtree(KING_PT)
    shutil.copytree(KING_DIR, KING_PT, ignore=shutil.ignore_patterns(".download_*", ".king_is_0xjulius"))
    if not (KING_PT / "model.safetensors").exists():
        raise SystemExit("king pytorch copy missing model.safetensors")


def download_kyleab() -> Path:
    from king_sync import download_hf_model, _model_dir_ready, peer_local_dir

    local_dir = Path(peer_local_dir(CHALL_REPO, CHALL_REV))
    if _model_dir_ready(str(local_dir)):
        log(f"kyleab already cached: {local_dir}")
        return local_dir
    log(f"downloading {CHALL_REPO}@{CHALL_REV[:12]} → {local_dir}")
    download_hf_model(CHALL_REPO, CHALL_REV, display_name="kyleab", role="peer")
    log("kyleab download done")
    return local_dir


def write_clean_round_info(out_dir: Path) -> None:
    payload = {
        "model": "pi05",
        "config": "pi05_libero",
        "round_num": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "round_info.json").write_text(json.dumps(payload, indent=2) + "\n")


def merge_alpha(alpha: float, chall_pt: Path) -> Path:
    tag = f"a{int(round(alpha * 100))}"
    out = ROOT / "tmp" / f"pi05-merge-kyleab-qXq38PRJ2tQp-{tag}"
    log(f"selective merge alpha={alpha} → {out}")
    if out.exists():
        shutil.rmtree(out)
    cmd = [
        str(OPENPI_PY),
        str(MERGE),
        "--king", str(KING_PT),
        "--challenger", str(chall_pt),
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
        "source": "Local selective soup (0xjulius king ⊕ kyleab)",
        "path": str(path),
        "local_dir": str(path),
        "hf_repo": CHALL_REPO,
        "revision": CHALL_REV,
        "role": "challenger",
        "status": "ready",
        "local_ready": True,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_peer_registry(reg)
    log(f"registered {model_id} → {path}")


def main() -> int:
    log("=" * 64)
    log("kyleab soup pipeline")
    log(f"  king     = {KING_REPO}@{KING_REV}  official={KING_SCORE}  bar={DETHRONE_BAR}")
    log(f"  chall    = {CHALL_REPO}@{CHALL_REV}")
    log(f"  seed     = {INIT_SEED}  (commit block 8849076)")
    log(f"  alphas   = {ALPHAS}")
    log("=" * 64)

    download_king()
    chall_dir = download_kyleab()
    if not (chall_dir / "model.safetensors").exists():
        raise SystemExit(f"kyleab missing model.safetensors in {chall_dir}")

    results: dict = {
        "seed": INIT_SEED,
        "commit_block": 8849076,
        "king_score": KING_SCORE,
        "required_to_dethrone": DETHRONE_BAR,
        "kyleab_raw": None,
        "soups": {},
    }

    raw = run_one_eval(CHALL_MODEL_ID, INIT_SEED, "kyleab-raw")
    results["kyleab_raw"] = raw
    save_results(results)

    best = {"alpha": None, "score": raw.get("avg_score") or -1, "model_id": CHALL_MODEL_ID}
    for alpha in ALPHAS:
        tag = f"a{int(round(alpha * 100))}"
        out = merge_alpha(alpha, chall_dir)
        mid = f"peer-kyleab-soup-{tag}"
        register_peer(mid, out, f"Selective soup α={alpha:.2f} (0xjulius ⊕ kyleab)")
        rec = run_one_eval(mid, INIT_SEED, f"soup-{tag}")
        results["soups"][tag] = rec
        save_results(results)
        score = rec.get("avg_score")
        if score is not None and float(score) > float(best["score"] or -1):
            best = {"alpha": alpha, "score": float(score), "model_id": mid}

    results["best"] = best
    save_results(results)
    log("=" * 64)
    log("PIPELINE DONE")
    raw_sc = raw.get("avg_score")
    log(f"  kyleab raw : {raw_sc}")
    for tag, rec in results["soups"].items():
        log(f"  soup {tag}  : {rec.get('avg_score')}")
    log(f"  best       : {best}")
    log(f"  dethrone   : {DETHRONE_BAR}")
    log("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
