#!/usr/bin/env python3
"""
main.py — Standalone Local Testing System Web Server (Port 5678)

Features:
1. Live king fetch from api.openroboto.ai leaderboard
2. Download current king HF checkpoint into local cache
3. Discover last trained challenger build + base model
4. Run offline eval and compare your score vs live king bar
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import uuid
from datetime import datetime, timezone

try:
    import uvicorn
    from fastapi import BackgroundTasks, FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "fastapi", "uvicorn", "pydantic"], check=True)
    import uvicorn
    from fastapi import BackgroundTasks, FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel

from king_sync import (
    CHALLENGER_DIR,
    adopt_peer_as_challenger,
    discover_models,
    download_hf_model,
    download_king_model,
    ensure_challenger_metrics,
    fetch_dashboard_miners,
    fetch_leaderboard,
    fetch_live_king,
    load_cached_king,
    parse_hf_ref,
)
from real_eval_runner import harness_ready as real_harness_ready
from recommendation import build_recommendation

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("local-tester")

app = FastAPI(title="OpenRobot Standalone Local Testing System")

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "tester_runs.json")
UI_PATH = os.path.join(HERE, "ui.html")
EVAL_LOCK_PATH = os.path.join(HERE, ".eval.lock")
# Prefer the real MuJoCo harness when installed. Set USE_REAL_EVAL=0 to force mimic.
USE_REAL_EVAL = os.environ.get("USE_REAL_EVAL", "auto").strip().lower()
REAL_EVAL_TRIALS = int(os.environ.get("REAL_EVAL_TRIALS", "10"))
REAL_EVAL_BENCHMARK = os.environ.get("REAL_EVAL_BENCHMARK", "libero_pro_custom_1")
REAL_EVAL_GPUS = os.environ.get("REAL_EVAL_GPUS", "0")
# Fast local defaults (1 GPU). PyTorch forces max_batch=1 under torch.compile;
# more workers overlap MuJoCo while the GPU serves serial compiled infers.
REAL_EVAL_WORKERS_PER_GPU = int(os.environ.get("REAL_EVAL_WORKERS_PER_GPU", "10"))
REAL_EVAL_SERVER_IMPL = os.environ.get("REAL_EVAL_SERVER_IMPL", "batched").strip() or "batched"
REAL_EVAL_MAX_BATCH = int(os.environ.get("REAL_EVAL_MAX_BATCH", "1"))
REAL_EVAL_SAVE_VIDEOS = int(os.environ.get("REAL_EVAL_SAVE_VIDEOS", "0"))
PYTHON = "/usr/bin/python3"

# Only one real MuJoCo eval at a time (GPU lock inside run_eval.py).
_EVAL_GATE = asyncio.Lock()

# Live eval process registry: run_id -> {proc, cancel, pid, started_at}
_ACTIVE_EVALS: dict[str, dict] = {}
_CANCELLED_RUNS: set[str] = set()


def _kill_process_tree(pid: int | None) -> None:
    """Kill a process group (and common MuJoCo child leftovers) firmly."""
    if not pid:
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        # Best-effort sweep of known eval children that may detach.
        subprocess.run(
            ["pkill", "-TERM", "-f", "real_eval_runner.py|libero_eval/run_eval.py|libero_eval/eval_task.py|serve_policy"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def _register_eval(run_id: str, proc: asyncio.subprocess.Process) -> None:
    entry = _ACTIVE_EVALS.setdefault(run_id, {"cancel": asyncio.Event(), "proc": None, "pid": None})
    entry["proc"] = proc
    entry["pid"] = proc.pid
    entry["started_at"] = datetime.now(timezone.utc).isoformat()


def _unregister_eval(run_id: str) -> None:
    _ACTIVE_EVALS.pop(run_id, None)
    _CANCELLED_RUNS.discard(run_id)


def _is_cancelled(run_id: str) -> bool:
    if run_id in _CANCELLED_RUNS:
        return True
    entry = _ACTIVE_EVALS.get(run_id)
    return bool(entry and entry.get("cancel") and entry["cancel"].is_set())


async def _stop_eval_run(run_id: str, reason: str = "Stopped by user") -> dict:
    """Mark run stopped and kill its process tree."""
    db = _load_db()
    target = next((r for r in db.get("runs", []) if r.get("id") == run_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Run not found")
    if target.get("status") not in ("pending", "running"):
        return {"status": "noop", "run_id": run_id, "message": f"Run already {target.get('status')}"}

    _CANCELLED_RUNS.add(run_id)
    entry = _ACTIVE_EVALS.get(run_id)
    if entry and entry.get("cancel"):
        entry["cancel"].set()
    pid = (entry or {}).get("pid")
    proc = (entry or {}).get("proc")
    if proc and proc.returncode is None:
        try:
            _kill_process_tree(proc.pid)
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        except Exception:
            _kill_process_tree(pid)
    else:
        _kill_process_tree(pid)

    logs = list(target.get("logs") or [])
    logs.append(f"⏹ {reason}")
    target["status"] = "stopped"
    target["progress"] = 100
    target["failure_reason"] = reason
    target["completed_at"] = datetime.now(timezone.utc).isoformat()
    target["logs"] = logs
    target["recommendation"] = build_recommendation(target, _king_for_rec())
    _save_db(db)
    return {"status": "stopped", "run_id": run_id, "pid": pid, "message": reason}


def _fail_stale_runs(reason: str = "Interrupted — server restarted or superseded") -> int:
    """Mark zombie pending/running rows failed so the UI is not stuck at 0%."""
    db = _load_db()
    n = 0
    for r in db.get("runs", []):
        if r.get("status") in ("pending", "running"):
            # Keep a live child process run if real_eval is actually alive for this model.
            r["status"] = "failed"
            r["progress"] = 100
            r["failure_reason"] = reason
            logs = list(r.get("logs") or [])
            logs.append(f"❌ {reason}")
            r["logs"] = logs
            r["recommendation"] = build_recommendation(r, _king_for_rec())
            n += 1
    if n:
        _save_db(db)
    return n


def _acquire_eval_file_lock() -> int | None:
    """Non-blocking flock so concurrent /api/run cannot start two MuJoCo jobs."""
    os.makedirs(HERE, exist_ok=True)
    fd = os.open(EVAL_LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.write(fd, f"pid={os.getpid()}\n".encode())
        return fd
    except BlockingIOError:
        os.close(fd)
        return None


def _release_eval_file_lock(fd: int | None) -> None:
    if fd is None:
        return
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        os.close(fd)
    except Exception:
        pass


def _progress_from_line(line: str, progress: int) -> int:
    """Parse run_eval progress like [12/160] into a %."""
    import re

    m = re.search(r"\[(\d+)/(\d+)\]", line)
    if m:
        cur, total = int(m.group(1)), int(m.group(2))
        if total > 0:
            return max(progress, min(95, 15 + int(80 * cur / total)))
    return min(progress + 1, 95)


if not os.path.exists(PYTHON):
    PYTHON = sys.executable


def _load_db() -> dict:
    if not os.path.exists(DB_PATH):
        data = {"runs": []}
        _save_db(data)
        return data
    try:
        with open(DB_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Drop outdated seed stubs that claimed jackKiKi @ 81%
        data["runs"] = [
            r for r in data.get("runs", [])
            if r.get("id") not in {"run-baseline-001", "run-king-001"}
        ]
        return data
    except Exception as e:
        logger.error("Error loading tester db: %s", e)
        return {"runs": []}


def _save_db(data: dict) -> None:
    """Atomic replace so concurrent live_score_watch writers cannot corrupt JSON."""
    try:
        tmp = DB_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, DB_PATH)
    except Exception as e:
        logger.error("Error saving tester db: %s", e)


class RunPayload(BaseModel):
    model_id: str
    init_seed: int | None = None


class ComparePayload(BaseModel):
    challenger_id: str = "pi05-challenger-build"
    # Official king score is enough for the dethrone bar. Local king eval
    # competes for the same GPU and creates zombie pending jobs.
    include_king_local_eval: bool = False


class PeerDownloadPayload(BaseModel):
    hf_repo: str = ""
    revision: str | None = None
    display_name: str | None = None
    official_score: float | None = None
    role: str = "peer"
    # Accept full HF URL or user/repo[@rev] in either field
    hf_url: str | None = None


class AdoptPayload(BaseModel):
    model_id: str | None = None
    hf_repo: str | None = None
    path: str | None = None
    note: str | None = None


@app.get("/api/king")
async def get_king(background_tasks: BackgroundTasks, refresh: bool = False):
    """Serve cached king instantly; refresh from API in background (or force with ?refresh=1)."""
    cached = load_cached_king()
    if cached and not refresh:
        # Soft-refresh in background so UI polls never block on network.
        background_tasks.add_task(asyncio.to_thread, fetch_live_king)
        return cached
    try:
        return await asyncio.wait_for(asyncio.to_thread(fetch_live_king), timeout=3.0)
    except Exception as e:
        if cached:
            cached = dict(cached)
            cached["warning"] = f"live fetch failed: {e}"
            return cached
        raise HTTPException(status_code=502, detail=f"Could not fetch king: {e}")


@app.get("/api/harness")
async def get_harness():
    ready, reason = real_harness_ready()
    use_real, mode_reason = _should_use_real_eval()
    return {
        "real_harness_ready": ready,
        "reason": reason,
        "will_use_real_eval": use_real,
        "mode_reason": mode_reason,
        "use_real_eval_env": USE_REAL_EVAL,
        "benchmark": REAL_EVAL_BENCHMARK,
        "num_trials": REAL_EVAL_TRIALS,
        "gpus": REAL_EVAL_GPUS,
        "workers_per_gpu": REAL_EVAL_WORKERS_PER_GPU,
        "server_impl": REAL_EVAL_SERVER_IMPL,
        "max_batch": REAL_EVAL_MAX_BATCH,
        "save_videos": REAL_EVAL_SAVE_VIDEOS,
        "eval_root": "/root/OpenRobot/openroboto-evaluation",
        "note": (
            "When ready, /api/run uses MuJoCo libero_pro_custom_1 scoring like the "
            "production worker. Mimic scores are not official."
        ),
    }


@app.post("/api/king/fetch")
async def refresh_king(background_tasks: BackgroundTasks):
    return await get_king(background_tasks, refresh=True)


@app.post("/api/king/download")
async def download_king(background_tasks: BackgroundTasks):
    meta = load_cached_king() or fetch_live_king()
    if meta.get("local_ready"):
        return {"status": "ready", "king": meta}

    job_id = f"dl-{uuid.uuid4().hex[:8]}"

    # IMPORTANT: use a sync background task so Starlette runs the multi-GB
    # Hugging Face download in a worker thread (not on the asyncio event loop).
    def _job():
        try:
            logger.info("Downloading king model %s@%s", meta.get("hf_repo"), meta.get("revision"))
            download_king_model(meta)
            logger.info("King download complete")
        except Exception as e:
            logger.exception("King download failed: %s", e)

    background_tasks.add_task(_job)
    return {
        "status": "downloading",
        "job_id": job_id,
        "hf_repo": meta.get("hf_repo"),
        "revision": meta.get("revision"),
        "local_dir": meta.get("local_dir"),
        "message": "King download started in background (multi-GB). Poll GET /api/king until local_ready=true.",
    }


@app.get("/api/models")
async def list_models():
    ensure_challenger_metrics()
    return discover_models()


@app.get("/api/leaderboard")
async def get_leaderboard():
    """Dashboard miners (all HF links from :5297) for the eval picker."""
    try:
        return fetch_dashboard_miners()
    except Exception as e:
        try:
            data = fetch_leaderboard()
            data["warning"] = f"dashboard fetch failed, using leaderboard only: {e}"
            return data
        except Exception as e2:
            raise HTTPException(status_code=502, detail=f"Could not fetch miners: {e2}")


@app.post("/api/miners/download")
async def download_miner(payload: PeerDownloadPayload, background_tasks: BackgroundTasks):
    """Fetch another miner's HF checkpoint into local cache for real eval."""
    ref = (payload.hf_url or payload.hf_repo or "").strip()
    try:
        hf_repo, parsed_rev = parse_hf_ref(ref) if ref else ("", None)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    revision = (payload.revision or "").strip() or parsed_rev
    if not hf_repo or "/" not in hf_repo:
        raise HTTPException(
            status_code=400,
            detail="hf_repo or hf_url required (user/pi05-xxxx or https://huggingface.co/...)",
        )

    from king_sync import peer_local_dir, _model_dir_ready, list_downloaded_peers

    king = load_cached_king() or {}
    try:
        king = fetch_live_king()
    except Exception:
        pass
    is_king = bool(king.get("hf_repo") and king["hf_repo"] == hf_repo)

    if is_king and king.get("local_ready"):
        return {"status": "ready", "model": {**king, "id": "pi05-king", "role": "king"}}

    local_dir = peer_local_dir(hf_repo, revision) if not is_king else king.get("local_dir")
    if local_dir and _model_dir_ready(local_dir):
        for peer in list_downloaded_peers():
            if peer.get("hf_repo") == hf_repo and peer.get("local_ready"):
                return {"status": "ready", "model": peer}
        if is_king:
            return {"status": "ready", "model": {**king, "id": "pi05-king", "role": "king"}}

    job_id = f"peer-dl-{uuid.uuid4().hex[:8]}"

    def _job():
        try:
            if is_king:
                logger.info("Downloading king via miners/download %s", hf_repo)
                download_king_model(king)
                return
            logger.info("Downloading peer model %s@%s", hf_repo, revision or "main")
            meta = download_hf_model(
                hf_repo,
                revision,
                display_name=payload.display_name,
                official_score=payload.official_score,
                role=payload.role or "peer",
            )
            logger.info("Peer download complete: %s ready=%s", meta.get("id"), meta.get("local_ready"))
        except Exception as e:
            logger.exception("Peer download failed: %s", e)

    background_tasks.add_task(_job)
    return {
        "status": "downloading",
        "job_id": job_id,
        "hf_repo": hf_repo,
        "revision": revision if not is_king else king.get("revision"),
        "message": (
            f"Downloading {hf_repo} in background (multi-GB). "
            "Poll GET /api/models or /api/leaderboard until local_ready=true."
        ),
    }


@app.post("/api/miners/adopt")
async def adopt_miner_as_mine(payload: AdoptPayload):
    """Copy a downloaded peer/king checkpoint into My Challenger (your new base)."""
    source = (payload.path or "").strip()
    models = discover_models()
    if not source and payload.model_id:
        target = next((m for m in models if m["id"] == payload.model_id), None)
        if not target or target.get("status") != "ready":
            raise HTTPException(status_code=404, detail="model_id not ready locally — download first")
        source = target.get("path") or ""
    if not source and payload.hf_repo:
        try:
            repo, _rev = parse_hf_ref(payload.hf_repo)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        peers = [m for m in models if m.get("hf_repo") == repo and m.get("status") == "ready"]
        if not peers and repo == (load_cached_king() or {}).get("hf_repo"):
            king = next((m for m in models if m["id"] == "pi05-king" and m.get("status") == "ready"), None)
            if king:
                peers = [king]
        if not peers:
            raise HTTPException(status_code=404, detail=f"No local cache for {repo} — download first")
        source = peers[0].get("path") or ""

    if not source:
        raise HTTPException(status_code=400, detail="Provide model_id, hf_repo, or path of a ready checkpoint")

    lock = "/root/OpenRobot/tmp/fine_tune_and_push.lock"
    if os.path.exists(lock):
        try:
            import fcntl

            fd = os.open(lock, os.O_RDWR)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
                busy = False
            except BlockingIOError:
                busy = True
            finally:
                os.close(fd)
            if busy:
                raise HTTPException(
                    status_code=409,
                    detail="Fine-tune is running and owns pi05-challenger-build. Stop training before adopt.",
                )
        except HTTPException:
            raise
        except Exception:
            pass

    try:
        meta = adopt_peer_as_challenger(
            source,
            note=payload.note or f"Adopted from {payload.hf_repo or payload.model_id or source}",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {
        "status": "adopted",
        "challenger_dir": CHALLENGER_DIR,
        "meta": meta,
        "message": (
            "Peer/king weights copied into My Challenger. "
            "Fine-tune from this base or evaluate as 'My model'."
        ),
    }


@app.get("/api/live-score")
async def live_score(run_dir: str | None = None):
    """Partial real-eval score from task logs / finished result JSONs.

    Prefer the cache written by live_score_watch (every ~5s). Recomputing
    collect_live under 20 MuJoCo workers saturates the event loop and freezes
    the dashboard, so we only rebuild when the cache is missing/very stale.
    """
    try:
        from pathlib import Path

        from live_eval_score import build_payload, read_cache, write_cache

        # Fast path: read cache in-process (no thread pool) so UI never stalls.
        if not run_dir:
            cached = read_cache(max_age_s=20.0)
            if cached is not None:
                return cached
            stale = read_cache(max_age_s=120.0)
            if stale is not None:
                return stale

        def _compute():
            if run_dir:
                return write_cache(build_payload(Path(run_dir)))
            return write_cache(build_payload())

        payload = await asyncio.wait_for(asyncio.to_thread(_compute), timeout=2.0)
        if not payload or not payload.get("run_dir"):
            raise HTTPException(status_code=404, detail="No live eval run directory found")
        return payload
    except asyncio.TimeoutError:
        raise HTTPException(status_code=503, detail="live-score busy; retry shortly")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/runs")
async def get_runs():
    runs = _load_db().get("runs", [])
    return [_enrich_run(r) for r in runs]


@app.delete("/api/runs/{run_id}")
async def delete_run(run_id: str):
    db = _load_db()
    db["runs"] = [r for r in db.get("runs", []) if r.get("id") != run_id]
    _save_db(db)
    return {"status": "deleted"}


@app.post("/api/runs/clear-pending")
async def clear_pending_runs():
    """Clear zombie pending jobs that never started (fixes UI stuck at 0%)."""
    db = _load_db()
    cleared = []
    for r in db.get("runs", []):
        if r.get("status") != "pending":
            continue
        r["status"] = "failed"
        r["progress"] = 100
        r["failure_reason"] = "Cleared zombie pending job (never started)"
        logs = list(r.get("logs") or [])
        logs.append("❌ Cleared zombie pending job.")
        r["logs"] = logs
        r["recommendation"] = build_recommendation(r, _king_for_rec())
        cleared.append(r.get("id"))
    _save_db(db)
    return {"cleared": cleared, "count": len(cleared)}


def _king_for_rec() -> dict:
    return load_cached_king() or {}


def _enrich_run(run: dict) -> dict:
    """Attach live submit/hold recommendation for API + UI consumers."""
    out = dict(run)
    out["recommendation"] = build_recommendation(out, _king_for_rec())
    return out


def _update_run(run_id: str, updates: dict) -> None:
    db = _load_db()
    for r in db.get("runs", []):
        if r.get("id") == run_id:
            r.update(updates)
            r["recommendation"] = build_recommendation(r, _king_for_rec())
            break
    _save_db(db)


def _should_use_real_eval() -> tuple[bool, str]:
    ready, reason = real_harness_ready()
    if USE_REAL_EVAL in ("0", "false", "no", "mimic"):
        return False, "forced mimic (USE_REAL_EVAL=0)"
    if USE_REAL_EVAL in ("1", "true", "yes", "real"):
        return (True, reason) if ready else (False, f"real requested but harness not ready: {reason}")
    # auto
    return (True, reason) if ready else (False, f"auto→mimic ({reason})")


async def _execute_evaluation_subprocess(
    run_id: str,
    model_id: str,
    model_name: str,
    path: str,
    role: str = "challenger",
    init_seed: int | None = None,
):
    logs = ["Initializing evaluation..."]
    _ACTIVE_EVALS[run_id] = {
        "cancel": asyncio.Event(),
        "proc": None,
        "pid": None,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    _update_run(run_id, {"status": "running", "progress": 5, "logs": logs})

    king = load_cached_king() or {}
    try:
        king = fetch_live_king()
    except Exception:
        pass
    king_score = king.get("official_score")
    king_margin = king.get("champion_margin", 0.02)
    use_real, mode_reason = _should_use_real_eval()
    lock_fd = None

    try:
        if _is_cancelled(run_id):
            logs.append("⏹ Stopped before start")
            _update_run(run_id, {"status": "stopped", "progress": 100, "logs": logs, "failure_reason": "Stopped by user"})
            return

        if not path or not os.path.isdir(path):
            logs.append(f"❌ Model path missing or not downloaded yet: {path}")
            _update_run(run_id, {"status": "failed", "progress": 100, "logs": logs})
            return

        if use_real:
            lock_fd = _acquire_eval_file_lock()
            if lock_fd is None:
                logs.append("❌ GPU/eval busy — another real MuJoCo job holds the lock.")
                logs.append("   Wait for the RUNNING job to finish, then re-run Challenge.")
                _update_run(run_id, {
                    "status": "failed",
                    "progress": 100,
                    "logs": logs,
                    "eval_mode": "real",
                    "failure_reason": "eval lock busy (concurrent job)",
                })
                return

            logs.append(f"🎯 Mode: REAL validator harness ({mode_reason})")
            logs.append(
                f"   benchmark={REAL_EVAL_BENCHMARK} trials={REAL_EVAL_TRIALS} "
                f"gpus={REAL_EVAL_GPUS} workers/gpu={REAL_EVAL_WORKERS_PER_GPU} "
                f"server={REAL_EVAL_SERVER_IMPL} max_batch={REAL_EVAL_MAX_BATCH} "
                f"save_videos={REAL_EVAL_SAVE_VIDEOS}"
            )
            if king_score is not None:
                logs.append(f"👑 Live king official score: {king_score:.4f} (need +{king_margin})")
            _update_run(run_id, {"logs": logs, "progress": 15, "eval_mode": "real"})

            results_path = os.path.join(path, "real_eval_results.json")
            env = os.environ.copy()
            env["PATH"] = f"{os.path.expanduser('~')}/.local/bin:" + env.get("PATH", "")
            env.setdefault("MUJOCO_GL", "egl")
            env.setdefault("PYOPENGL_PLATFORM", "egl")
            env.setdefault("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero"))
            # Avoid uv VIRTUAL_ENV mismatch warning confusing logs
            env.pop("VIRTUAL_ENV", None)

            cmd = [
                PYTHON, "real_eval_runner.py",
                "--model", path,
                "--benchmark", REAL_EVAL_BENCHMARK,
                "--num-trials", str(REAL_EVAL_TRIALS),
                "--gpus", REAL_EVAL_GPUS,
                "--workers-per-gpu", str(REAL_EVAL_WORKERS_PER_GPU),
                "--server-impl", REAL_EVAL_SERVER_IMPL,
                "--max-batch", str(REAL_EVAL_MAX_BATCH),
                "--save-videos", str(REAL_EVAL_SAVE_VIDEOS),
                "--results-json", results_path,
            ]
            if init_seed is not None:
                cmd.extend(["--init-seed", str(init_seed)])
            p_eval = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=HERE,
                env=env,
                start_new_session=True,
            )
            _register_eval(run_id, p_eval)
            progress = 20
            while True:
                if _is_cancelled(run_id):
                    _kill_process_tree(p_eval.pid)
                    try:
                        p_eval.kill()
                    except ProcessLookupError:
                        pass
                    logs.append("⏹ Stopped by user — killing MuJoCo / policy server tree")
                    _update_run(run_id, {
                        "status": "stopped",
                        "progress": 100,
                        "logs": logs,
                        "eval_mode": "real",
                        "failure_reason": "Stopped by user",
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                    })
                    return
                try:
                    line_bytes = await asyncio.wait_for(p_eval.stdout.readline(), timeout=0.5)
                except asyncio.TimeoutError:
                    if p_eval.returncode is not None:
                        break
                    continue
                if not line_bytes:
                    break
                line = line_bytes.decode().rstrip()
                if line:
                    logs.append(line)
                    progress = _progress_from_line(line, progress)
                    _update_run(run_id, {"logs": logs, "progress": progress})
            await p_eval.wait()
            if _is_cancelled(run_id):
                logs.append("⏹ Stopped by user")
                _update_run(run_id, {
                    "status": "stopped",
                    "progress": 100,
                    "logs": logs,
                    "eval_mode": "real",
                    "failure_reason": "Stopped by user",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                })
                return
            if p_eval.returncode != 0:
                reason = ""
                for line in reversed(logs):
                    if "FAILURE_REASON:" in line:
                        reason = line.split("FAILURE_REASON:", 1)[-1].strip()
                        break
                    if "GPU" in line and "locked" in line:
                        reason = "GPU locked by another run_eval.py"
                        break
                    if "libGL.so.1" in line:
                        reason = "Missing libGL.so.1 (OpenCV/MuJoCo). Install libgl1."
                        break
                if reason:
                    logs.append(f"❌ Root cause: {reason}")
                logs.append("❌ Real MuJoCo evaluation failed.")
                _update_run(run_id, {
                    "status": "failed",
                    "progress": 100,
                    "logs": logs,
                    "eval_mode": "real",
                    "failure_reason": reason or "run_eval.py failed",
                })
                return

            avg_score = 0.0
            suite_scores = {}
            beats_king = None
            delta_vs_king = None
            required = None
            if os.path.exists(results_path):
                with open(results_path, "r", encoding="utf-8") as f:
                    results = json.load(f)
                avg_score = float(results.get("total_score") or 0)
                beats_king = results.get("beats_king")
                delta_vs_king = results.get("delta_vs_king")
                required = results.get("required_to_dethrone")
                king_score = results.get("king_score", king_score)
                for env_row in results.get("env_scores") or []:
                    name = env_row.get("env_name") or "env"
                    suite_scores[name] = {
                        "success_rate": float(env_row.get("score") or 0),
                        "samples": env_row.get("samples"),
                    }
            _update_run(run_id, {
                "status": "completed",
                "progress": 100,
                "eval_mode": "real",
                "avg_score": avg_score,
                "avg_action_mse": None,
                "avg_smoothness": None,
                "suite_scores": suite_scores,
                "king_score": king_score,
                "required_to_dethrone": required,
                "delta_vs_king": delta_vs_king,
                "beats_king": beats_king,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "logs": logs,
            })
            return

        # ── Mimic fallback (NOT comparable to official king score) ──────────
        logs.append(f"⚠️  Mode: LOCAL MIMIC — {mode_reason}")
        logs.append("   Mimic scores are NOT the real validator score. Install openroboto-evaluation.")
        _update_run(run_id, {"logs": logs, "progress": 10, "eval_mode": "mimic"})

        p_check = await asyncio.create_subprocess_exec(
            PYTHON, "check_model.py", "--model", path,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=HERE,
            start_new_session=True,
        )
        _register_eval(run_id, p_check)
        stdout, stderr = await p_check.communicate()
        if _is_cancelled(run_id):
            logs.append("⏹ Stopped by user")
            _update_run(run_id, {"status": "stopped", "progress": 100, "logs": logs, "failure_reason": "Stopped by user"})
            return
        for line in (stdout.decode() + "\n" + stderr.decode()).splitlines():
            if line.strip():
                logs.append(line)
        _update_run(run_id, {"logs": logs, "progress": 25})
        if p_check.returncode != 0:
            logs.append("❌ Structural Pre-check FAILED. Halting evaluation loop.")
            _update_run(run_id, {"status": "failed", "progress": 100, "logs": logs})
            return

        logs.append("")
        logs.append("🚀 Pre-check passed! Starting mimic trajectory evaluation...")
        if king_score is not None:
            logs.append(f"👑 Live king official score: {king_score:.4f} (margin {king_margin})")
        _update_run(run_id, {"logs": logs, "progress": 30})

        cmd = [
            PYTHON, "evaluate_model.py",
            "--model", path,
            "--role", role,
            "--king-margin", str(king_margin),
        ]
        if king_score is not None:
            cmd.extend(["--king-score", str(king_score)])

        p_eval = await asyncio.create_subprocess_exec(
            *cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=HERE,
            start_new_session=True,
        )
        _register_eval(run_id, p_eval)

        progress = 30
        while True:
            if _is_cancelled(run_id):
                _kill_process_tree(p_eval.pid)
                try:
                    p_eval.kill()
                except ProcessLookupError:
                    pass
                logs.append("⏹ Stopped by user")
                _update_run(run_id, {
                    "status": "stopped",
                    "progress": 100,
                    "logs": logs,
                    "eval_mode": "mimic",
                    "failure_reason": "Stopped by user",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                })
                return
            try:
                line_bytes = await asyncio.wait_for(p_eval.stdout.readline(), timeout=0.5)
            except asyncio.TimeoutError:
                if p_eval.returncode is not None:
                    break
                continue
            if not line_bytes:
                break
            line = line_bytes.decode().strip()
            if not line:
                continue
            logs.append(line)
            progress = _progress_from_line(line, progress)
            _update_run(run_id, {"logs": logs, "progress": progress})

        err_bytes = await p_eval.stderr.read()
        if err_bytes:
            logs.append(f"[ERROR] {err_bytes.decode()}")
        await p_eval.wait()
        if _is_cancelled(run_id):
            logs.append("⏹ Stopped by user")
            _update_run(run_id, {"status": "stopped", "progress": 100, "logs": logs, "failure_reason": "Stopped by user"})
            return

        if p_eval.returncode != 0:
            logs.append("❌ Trajectory prediction loop encountered an execution error.")
            _update_run(run_id, {"status": "failed", "progress": 100, "logs": logs})
            return

        avg_score = 0.0
        avg_mse = 0.0
        avg_smoothness = 0.70
        suite_scores = {}
        beats_king = None
        delta_vs_king = None
        required = None

        results_path = os.path.join(path, "local_eval_results.json")
        if os.path.exists(results_path):
            try:
                with open(results_path, "r", encoding="utf-8") as f:
                    results = json.load(f)
                avg_score = float(results.get("avg_score") or 0)
                avg_mse = float(results.get("avg_action_mse") or 0)
                avg_smoothness = float(results.get("avg_smoothness") or 0)
                suite_scores = results.get("suite_scores") or {}
                beats_king = results.get("beats_king")
                delta_vs_king = results.get("delta_vs_king")
                required = results.get("required_to_dethrone")
                king_score = results.get("king_score", king_score)
            except Exception:
                pass

        _update_run(run_id, {
            "status": "completed",
            "progress": 100,
            "eval_mode": "mimic",
            "avg_score": avg_score,
            "avg_action_mse": avg_mse,
            "avg_smoothness": avg_smoothness,
            "suite_scores": suite_scores,
            "king_score": king_score,
            "required_to_dethrone": required,
            "delta_vs_king": delta_vs_king,
            "beats_king": beats_king,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "logs": logs,
        })
    except Exception as e:
        if _is_cancelled(run_id):
            logs.append("⏹ Stopped by user")
            _update_run(run_id, {"status": "stopped", "progress": 100, "logs": logs, "failure_reason": "Stopped by user"})
        else:
            logger.exception("eval failed")
            logs.append(f"[SYSTEM EXCEPTION] {e}")
            _update_run(run_id, {"status": "failed", "progress": 100, "logs": logs})
    finally:
        _unregister_eval(run_id)
        _release_eval_file_lock(lock_fd)


@app.post("/api/runs/{run_id}/stop")
async def stop_run(run_id: str):
    """Stop a pending/running evaluation and free the GPU."""
    return await _stop_eval_run(run_id, reason="Stopped by user")


@app.post("/api/runs/stop-all")
async def stop_all_runs():
    """Stop every pending/running eval and sweep leftover MuJoCo children."""
    db = _load_db()
    active_ids = [r.get("id") for r in db.get("runs", []) if r.get("status") in ("pending", "running")]
    # Also stop anything still registered in memory
    for rid in list(_ACTIVE_EVALS.keys()):
        if rid not in active_ids:
            active_ids.append(rid)
    results = []
    for rid in active_ids:
        try:
            results.append(await _stop_eval_run(rid, reason="Stopped by user (stop-all)"))
        except HTTPException as e:
            results.append({"run_id": rid, "status": "error", "message": str(e.detail)})
    # Final sweep in case orphaned children remain after server restart
    try:
        subprocess.run(
            ["pkill", "-9", "-f", "real_eval_runner.py|libero_eval/run_eval.py|libero_eval/eval_task.py|scripts/serve_policy"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass
    return {"stopped": results, "count": len(results)}


@app.post("/api/run")
async def start_run(payload: RunPayload, background_tasks: BackgroundTasks):
    # Refuse new jobs while another is actively running
    db_now = _load_db()
    busy = next((r for r in db_now.get("runs", []) if r.get("status") in ("pending", "running")), None)
    if busy or _ACTIVE_EVALS:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Eval already running ({(busy or {}).get('id') or 'active'}). "
                "Click Stop first, then start a new run."
            ),
        )
    models = await list_models()
    target = next((m for m in models if m["id"] == payload.model_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Model not found")
    if target.get("status") != "ready":
        raise HTTPException(
            status_code=400,
            detail=(
                "Model not ready locally. "
                "For king: POST /api/king/download. "
                "For other miners: pick them under Other miner and Download first."
            ),
        )

    run_id = f"run-{uuid.uuid4().hex[:8]}"
    new_run = {
        "id": run_id,
        "model_id": payload.model_id,
        "model_name": target["name"],
        "source": target["source"],
        "role": target.get("role"),
        "status": "pending",
        "eval_mode": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": None,
        "avg_score": None,
        "avg_action_mse": None,
        "avg_smoothness": None,
        "suite_scores": {},
        "king_score": None,
        "required_to_dethrone": None,
        "delta_vs_king": None,
        "beats_king": None,
        "progress": 0,
        "logs": ["Queuing local validator job (real MuJoCo if harness ready)..."],
    }
    new_run["recommendation"] = build_recommendation(new_run, _king_for_rec())
    db = _load_db()
    db["runs"].insert(0, new_run)
    _save_db(db)

    background_tasks.add_task(
        _execute_evaluation_subprocess,
        run_id=run_id,
        model_id=payload.model_id,
        model_name=target["name"],
        path=target["path"],
        role=target.get("role") or "challenger",
        init_seed=payload.init_seed,
    )
    return new_run


@app.post("/api/compare")
async def compare_vs_king(payload: ComparePayload, background_tasks: BackgroundTasks):
    """Evaluate your last trained model and optionally the downloaded king, then compare."""
    ensure_challenger_metrics()
    king = fetch_live_king()
    models = discover_models()

    challenger = next((m for m in models if m["id"] == payload.challenger_id), None)
    if not challenger or challenger.get("status") != "ready":
        # Prefer last trained build if present
        challenger = next((m for m in models if m.get("role") == "challenger" and m.get("status") == "ready"), None)
    if not challenger:
        raise HTTPException(
            status_code=404,
            detail=f"Challenger model not found. Expected ready dir at {CHALLENGER_DIR}",
        )

    created = []

    # Always queue challenger eval
    run_c = await start_run(RunPayload(model_id=challenger["id"]), background_tasks)
    created.append(run_c)

    king_model = next((m for m in models if m["id"] == "pi05-king"), None)
    if payload.include_king_local_eval:
        if king_model and king_model.get("status") == "ready":
            run_k = await start_run(RunPayload(model_id="pi05-king"), background_tasks)
            created.append(run_k)
        else:
            # Kick off download so next compare can include local king eval
            background_tasks.add_task(download_king_model, king)

    return {
        "king": king,
        "challenger": challenger,
        "queued_runs": created,
        "note": (
            "Compare queued. Watch History Log. Official king score is used for the dethrone bar; "
            "local king eval runs only after weights are downloaded."
            if not (king_model and king_model.get("status") == "ready")
            else "Compare queued for challenger + local king."
        ),
    }


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    try:
        with open(UI_PATH, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail=f"UI missing at {UI_PATH}")


if __name__ == "__main__":
    ensure_challenger_metrics()
    uvicorn.run(app, host="127.0.0.1", port=5678)
