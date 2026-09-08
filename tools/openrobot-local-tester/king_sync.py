#!/usr/bin/env python3
"""
king_sync.py — Fetch live OpenRoboto champion + download HF weights locally.
"""

from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timezone
from typing import Any

LEADERBOARD_URL = "https://api.openroboto.ai/api/v1/leaderboard"
# Live sim season = LingBot-VLA 2.0. Override with OPENROBOT_COMPETITION=3|4 for real tracks.
COMPETITION_ID = int(os.environ.get("OPENROBOT_COMPETITION", "2"))
DASHBOARD_URL = os.environ.get(
    "OPENROBOT_DASHBOARD_API",
    "http://127.0.0.1:8897/api/dashboard",
)
CACHE_ROOT = "/root/OpenRobot/cache"
KING_META_PATH = os.path.join(CACHE_ROOT, "current_king.json")
KING_OVERRIDE_PATH = os.path.join(CACHE_ROOT, "king_override.json")
PEER_REGISTRY_PATH = os.path.join(CACHE_ROOT, "peer_models.json")
PEER_CACHE_ROOT = os.path.join(CACHE_ROOT, "peer_models")
# Competition-2 king cache (LingBot-VLA 2.0 sharded HF checkpoint)
KING_LOCAL_DIR = os.path.join(CACHE_ROOT, "lingbot_king_current")
# Legacy π0.5 path kept for discover_models compatibility
LEGACY_KING_DIR = os.path.join(CACHE_ROOT, "pi05_king_current")
CHALLENGER_DIR = "/root/OpenRobot/tmp/lingbot-challenger-build"
BASE_DIR = "/root/OpenRobot/cache/lingbot_base"
CHAMPION_MARGIN = 0.01
MY_HOTKEY_TAIL = "BRVeJ37DuryX"


def _http_json(url: str, timeout: int = 30) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "OpenRobot-LocalTester/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _apply_king_override(payload: dict[str, Any]) -> dict[str, Any]:
    """If cache/king_override.json exists, pin local king to that checkpoint."""
    if not os.path.exists(KING_OVERRIDE_PATH):
        return payload
    try:
        with open(KING_OVERRIDE_PATH, "r", encoding="utf-8") as f:
            override = json.load(f)
    except Exception:
        return payload
    if not isinstance(override, dict) or not override.get("hf_repo"):
        return payload
    merged = dict(payload)
    for key in (
        "hf_repo", "revision", "model_name", "display_name", "hotkey", "miner_uid",
        "submission_id", "official_score", "champion_margin", "required_to_dethrone",
        "tasks_passed", "local_dir", "hf_url", "source", "note",
    ):
        if key in override and override[key] is not None:
            merged[key] = override[key]
    local_dir = merged.get("local_dir") or KING_LOCAL_DIR
    merged["local_dir"] = local_dir
    merged["local_ready"] = _model_dir_ready(local_dir)
    if merged.get("official_score") is not None and merged.get("champion_margin") is not None:
        try:
            merged["required_to_dethrone"] = round(
                float(merged["official_score"]) + float(merged["champion_margin"]), 6
            )
        except Exception:
            pass
    merged["override_active"] = True
    return merged


def _unwrap_v1(payload: dict[str, Any]) -> dict[str, Any]:
    if isinstance(payload, dict) and "data" in payload and "meta" in payload:
        inner = payload.get("data")
        return inner if isinstance(inner, dict) else payload
    return payload


def _leaderboard_url() -> str:
    return f"{LEADERBOARD_URL}?competition={COMPETITION_ID}&limit=100"


def fetch_live_king() -> dict[str, Any]:
    """Return current champion row + baseline from public leaderboard."""
    data = _unwrap_v1(_http_json(_leaderboard_url()))
    rows = data.get("rows") or []
    king = None
    for row in rows:
        if row.get("status") == "champion" or row.get("rank") == 1:
            king = row
            break
    if king is None and rows:
        king = rows[0]

    baseline = data.get("baseline") or {}
    model = (king or {}).get("model") or {}
    score = (king or {}).get("score") or {}
    miner = (king or {}).get("miner") or {}

    mean = score.get("mean")
    king_score = float(mean) if isinstance(mean, (int, float)) else None
    hf_repo = model.get("hf_repo") or ""
    revision = model.get("revision") or ""
    local_dir = KING_LOCAL_DIR

    required = (
        round(king_score + CHAMPION_MARGIN, 6) if king_score is not None else None
    )
    payload = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "competition_id": data.get("competition") or COMPETITION_ID,
        "round_id": data.get("round_id") or data.get("competition") or COMPETITION_ID,
        "base_model_family": "lingbot-vla-2.0",
        "hf_repo": hf_repo,
        "revision": revision,
        "model_name": model.get("name") or (hf_repo.split("/")[-1] if hf_repo else None),
        "display_name": miner.get("display_name") or miner.get("hotkey") or "unknown",
        "hotkey": miner.get("hotkey"),
        "miner_uid": (king or {}).get("miner_uid"),
        "submission_id": (king or {}).get("submission_id"),
        "official_score": king_score,
        "champion_margin": CHAMPION_MARGIN,
        "required_to_dethrone": required,
        "tasks_passed": (king or {}).get("tasks_passed"),
        "baseline_score": (baseline.get("score") or {}).get("mean")
        if isinstance(baseline.get("score"), dict)
        else baseline.get("score"),
        "baseline_hf_repo": baseline.get("hf_repo"),
        "local_dir": local_dir,
        "local_ready": _model_dir_ready(local_dir),
        "hf_url": f"https://huggingface.co/{hf_repo}/tree/{revision}" if hf_repo and revision else (
            f"https://huggingface.co/{hf_repo}" if hf_repo else None
        ),
    }

    payload = _apply_king_override(payload)
    os.makedirs(CACHE_ROOT, exist_ok=True)
    with open(KING_META_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def load_cached_king() -> dict[str, Any] | None:
    if not os.path.exists(KING_META_PATH):
        return None
    try:
        with open(KING_META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta = _apply_king_override(meta)
        meta["local_ready"] = _model_dir_ready(meta.get("local_dir") or "")
        return meta
    except Exception:
        return None


def fetch_leaderboard() -> dict[str, Any]:
    """Full public leaderboard + normalized miner rows for local eval picker."""
    data = _unwrap_v1(_http_json(_leaderboard_url()))
    rows = data.get("rows") or []
    miners: list[dict[str, Any]] = []
    for row in rows:
        model = row.get("model") or {}
        miner = row.get("miner") or {}
        score = row.get("score") or {}
        hf_repo = model.get("hf_repo") or ""
        revision = model.get("revision") or ""
        if not hf_repo:
            continue
        local_dir = peer_local_dir(hf_repo, revision)
        miners.append({
            "rank": row.get("rank"),
            "status": row.get("status"),
            "miner_uid": row.get("miner_uid"),
            "display_name": miner.get("display_name") or miner.get("hotkey") or "unknown",
            "hotkey": miner.get("hotkey"),
            "hotkey_tail": (miner.get("hotkey") or "")[-12:],
            "model_name": model.get("name") or hf_repo.split("/")[-1],
            "hf_repo": hf_repo,
            "revision": revision,
            "official_score": score.get("mean"),
            "tasks_passed": row.get("tasks_passed"),
            "submission_id": row.get("submission_id"),
            "local_dir": local_dir,
            "local_ready": _model_dir_ready(local_dir),
            "hf_url": (
                f"https://huggingface.co/{hf_repo}/tree/{revision}"
                if revision else f"https://huggingface.co/{hf_repo}"
            ),
            "is_king": row.get("status") == "champion" or row.get("rank") == 1,
            "is_mine": (miner.get("hotkey") or "").endswith(MY_HOTKEY_TAIL),
            "source": "leaderboard",
        })
    baseline = data.get("baseline") or {}
    baseline_score = (
        (baseline.get("score") or {}).get("mean")
        if isinstance(baseline.get("score"), dict)
        else baseline.get("score")
    )
    return {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "competition_id": data.get("competition") or COMPETITION_ID,
        "round_id": data.get("round_id") or data.get("competition") or COMPETITION_ID,
        "generated_at": data.get("generated_at"),
        "total": data.get("total") or len(miners),
        "baseline_score": baseline_score,
        "baseline_hf_repo": baseline.get("hf_repo"),
        "champion_margin": CHAMPION_MARGIN,
        "miners": miners,
    }


def fetch_dashboard_miners() -> dict[str, Any]:
    """Prefer local dashboard miner table (same HF links you see on :5297)."""
    try:
        data = _http_json(DASHBOARD_URL + ("&force=true" if "?" in DASHBOARD_URL else "?force=true"), timeout=60)
    except Exception:
        # Fall back to ranked leaderboard only
        lb = fetch_leaderboard()
        lb["source"] = "leaderboard_fallback"
        return lb

    miners_out: list[dict[str, Any]] = []
    for row in data.get("miners") or []:
        hf_repo = (row.get("hf_repo") or "").strip()
        if not hf_repo or "/" not in hf_repo:
            continue
        revision = (row.get("hf_commit") or row.get("revision") or "").strip() or None
        hotkey = row.get("hotkey") or ""
        local_dir = peer_local_dir(hf_repo, revision)
        # King weights may already live in lingbot_king_current (or legacy path)
        king_dir = KING_LOCAL_DIR if _model_dir_ready(KING_LOCAL_DIR) else LEGACY_KING_DIR
        is_king = row.get("board_status") == "champion" or row.get("rank") == 1
        is_mine = hotkey.endswith(MY_HOTKEY_TAIL) or row.get("status") == "local"
        ready = _model_dir_ready(local_dir) or (is_king and _model_dir_ready(king_dir))
        miners_out.append({
            "rank": row.get("rank"),
            "status": row.get("status"),
            "board_status": row.get("board_status"),
            "miner_uid": row.get("uid"),
            "display_name": row.get("display_name") or hotkey[:12] or "unknown",
            "hotkey": hotkey,
            "hotkey_tail": hotkey[-12:] if hotkey else "",
            "model_name": row.get("model_name") or hf_repo.split("/")[-1],
            "hf_repo": hf_repo,
            "revision": revision,
            "official_score": row.get("avg_score"),
            "weight": row.get("weight"),
            "tasks_passed": row.get("tasks_passed"),
            "submission_id": row.get("task_id"),
            "local_dir": king_dir if is_king else local_dir,
            "local_ready": ready,
            "hf_url": row.get("hf_url") or (
                f"https://huggingface.co/{hf_repo}/tree/{revision}"
                if revision else f"https://huggingface.co/{hf_repo}"
            ),
            "is_king": bool(is_king),
            "is_mine": bool(is_mine),
            "source": "dashboard",
        })

    # Sort: king, then scored desc, then others
    def _sort_key(m: dict[str, Any]):
        score = m.get("official_score")
        return (
            0 if m.get("is_king") else 1,
            0 if m.get("is_mine") else 1,
            -(float(score) if score is not None else -1.0),
            m.get("display_name") or "",
        )

    miners_out.sort(key=_sort_key)
    king = next((m for m in miners_out if m.get("is_king")), None)
    margin = float((data.get("challenge") or {}).get("margin") or CHAMPION_MARGIN)
    king_score = king.get("official_score") if king else (data.get("challenge") or {}).get("king_score")
    return {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "round_id": (data.get("control") or {}).get("round") or data.get("round_id"),
        "generated_at": data.get("generated_at"),
        "total": len(miners_out),
        "baseline_score": ((data.get("leaderboard") or {}).get("baseline") or {}).get("score", {}).get("mean")
            if isinstance(((data.get("leaderboard") or {}).get("baseline") or {}).get("score"), dict)
            else None,
        "champion_margin": margin,
        "required_to_dethrone": (
            round(float(king_score) + margin, 6) if king_score is not None else None
        ),
        "king_score": king_score,
        "miners": miners_out,
        "source": "dashboard",
        "dashboard_url": DASHBOARD_URL,
    }


def parse_hf_ref(text: str) -> tuple[str, str | None]:
    """Parse 'user/repo', HF URL, or URL/tree/commit into (repo_id, revision)."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("empty HF reference")
    revision = None
    # https://huggingface.co/user/repo/tree/<rev>
    if "huggingface.co/" in raw:
        part = raw.split("huggingface.co/", 1)[1]
        part = part.split("?", 1)[0].strip("/")
        bits = part.split("/")
        if len(bits) >= 2:
            repo = f"{bits[0]}/{bits[1]}"
            if len(bits) >= 4 and bits[2] in ("tree", "blob", "resolve", "commit"):
                revision = bits[3]
            return repo, revision
        raise ValueError(f"cannot parse HF URL: {raw}")
    if "@" in raw and "/" in raw.split("@", 1)[0]:
        repo, revision = raw.split("@", 1)
        return repo.strip(), revision.strip() or None
    if raw.count("/") != 1:
        raise ValueError("hf_repo must look like user/pi05-xxxx or a huggingface.co URL")
    return raw, None


def adopt_peer_as_challenger(source_dir: str, *, note: str = "") -> dict[str, Any]:
    """Copy a downloaded peer/king checkpoint into My Challenger build dir."""
    import shutil

    if not _model_dir_ready(source_dir):
        raise RuntimeError(f"Source checkpoint not ready: {source_dir}")
    os.makedirs(os.path.dirname(CHALLENGER_DIR), exist_ok=True)
    # Replace destination cleanly
    if os.path.isdir(CHALLENGER_DIR):
        shutil.rmtree(CHALLENGER_DIR)
    shutil.copytree(source_dir, CHALLENGER_DIR)
    meta = {
        "adopted_at": datetime.now(timezone.utc).isoformat(),
        "source_dir": source_dir,
        "challenger_dir": CHALLENGER_DIR,
        "note": note or "Adopted peer/king weights as my challenger base",
        "local_ready": _model_dir_ready(CHALLENGER_DIR),
    }
    with open(os.path.join(CHALLENGER_DIR, "adopted_from.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    ensure_challenger_metrics()
    return meta


def peer_local_dir(hf_repo: str, revision: str | None = None) -> str:
    """Stable cache path for a peer HF checkpoint."""
    safe = (hf_repo or "unknown").replace("/", "__")
    rev = (revision or "main")[:12]
    return os.path.join(PEER_CACHE_ROOT, f"{safe}@{rev}")


def _load_peer_registry() -> dict[str, Any]:
    if not os.path.exists(PEER_REGISTRY_PATH):
        return {"models": {}}
    try:
        with open(PEER_REGISTRY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data.get("models"), dict):
            data["models"] = {}
        return data
    except Exception:
        return {"models": {}}


def _save_peer_registry(data: dict[str, Any]) -> None:
    os.makedirs(CACHE_ROOT, exist_ok=True)
    with open(PEER_REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def list_downloaded_peers() -> list[dict[str, Any]]:
    """Return peer models that have been downloaded into cache."""
    reg = _load_peer_registry()
    out: list[dict[str, Any]] = []
    for mid, meta in reg.get("models", {}).items():
        local_dir = meta.get("local_dir") or ""
        ready = _model_dir_ready(local_dir)
        row = dict(meta)
        row["id"] = mid
        row["local_ready"] = ready
        row["status"] = "ready" if ready else "needs_download"
        out.append(row)
    # Also discover any peer dirs on disk not yet registered
    if os.path.isdir(PEER_CACHE_ROOT):
        known_dirs = {m.get("local_dir") for m in out}
        for name in sorted(os.listdir(PEER_CACHE_ROOT)):
            path = os.path.join(PEER_CACHE_ROOT, name)
            if path in known_dirs or not os.path.isdir(path):
                continue
            if not _model_dir_ready(path):
                continue
            # name like user__repo@rev12
            hf_guess = name.split("@", 1)[0].replace("__", "/", 1)
            mid = f"peer-{name}"
            out.append({
                "id": mid,
                "name": f"Peer — {hf_guess}",
                "source": f"Hugging Face ({hf_guess})",
                "path": path,
                "local_dir": path,
                "hf_repo": hf_guess,
                "status": "ready",
                "local_ready": True,
                "role": "peer",
            })
    return out


_DOWNLOAD_LOCK = ".download_in_progress"
_DOWNLOAD_DONE = ".download_complete"


def _mark_download_started(local_dir: str) -> None:
    os.makedirs(local_dir, exist_ok=True)
    done = os.path.join(local_dir, _DOWNLOAD_DONE)
    if os.path.exists(done):
        os.remove(done)
    with open(os.path.join(local_dir, _DOWNLOAD_LOCK), "w") as f:
        f.write(datetime.now(timezone.utc).isoformat())


def _mark_download_finished(local_dir: str, *, ok: bool) -> None:
    lock = os.path.join(local_dir, _DOWNLOAD_LOCK)
    if os.path.exists(lock):
        os.remove(lock)
    if ok:
        with open(os.path.join(local_dir, _DOWNLOAD_DONE), "w") as f:
            f.write(datetime.now(timezone.utc).isoformat())


def download_hf_model(
    hf_repo: str,
    revision: str | None = None,
    *,
    display_name: str | None = None,
    official_score: float | None = None,
    role: str = "peer",
    local_dir: str | None = None,
) -> dict[str, Any]:
    """Download any miner HF checkpoint for local MuJoCo eval."""
    hf_repo = (hf_repo or "").strip()
    if not hf_repo or "/" not in hf_repo:
        raise ValueError("hf_repo must look like user/pi05-xxxxxxxxxxxx")

    revision = (revision or "").strip() or None
    local_dir = local_dir or peer_local_dir(hf_repo, revision)
    os.makedirs(local_dir, exist_ok=True)

    from huggingface_hub import snapshot_download

    _mark_download_started(local_dir)
    try:
        snapshot_download(
            repo_id=hf_repo,
            revision=revision,
            local_dir=local_dir,
            local_dir_use_symlinks=False,
        )
    except Exception:
        _mark_download_finished(local_dir, ok=False)
        raise
    _mark_download_finished(local_dir, ok=True)

    model_name = hf_repo.split("/")[-1]
    mid = f"peer-{(hf_repo.replace('/', '__'))}@{(revision or 'main')[:12]}"
    meta = {
        "id": mid,
        "name": f"{'King' if role == 'king' else 'Peer'} — {display_name or model_name}",
        "source": f"Hugging Face ({hf_repo})",
        "path": local_dir,
        "local_dir": local_dir,
        "hf_repo": hf_repo,
        "revision": revision,
        "display_name": display_name,
        "official_score": official_score,
        "role": role,
        "status": "ready" if _model_dir_ready(local_dir) else "incomplete",
        "local_ready": _model_dir_ready(local_dir),
        "hf_url": (
            f"https://huggingface.co/{hf_repo}/tree/{revision}"
            if revision else f"https://huggingface.co/{hf_repo}"
        ),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    if not meta["local_ready"]:
        raise RuntimeError(
            f"Download finished but checkpoint incomplete under {local_dir} "
            "(need LingBot shards+index, or π0.5 model.safetensors/params + norm_stats)."
        )

    reg = _load_peer_registry()
    reg["models"][mid] = meta
    _save_peer_registry(reg)
    return meta


def _model_dir_ready(path: str) -> bool:
    if not path or not os.path.isdir(path):
        return False
    # Never treat an in-flight HF download as ready — eval racing download
    # yields Truncated Zstd / broken orbax restores (seen on Roboterr peer).
    if os.path.exists(os.path.join(path, _DOWNLOAD_LOCK)):
        return False

    # LingBot-VLA 2.0 (competition 2): sharded HF export, no norm_stats.
    has_lingbot_index = os.path.exists(os.path.join(path, "model.safetensors.index.json"))
    has_lingbot_config = False
    cfg_path = os.path.join(path, "config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            mt = str(cfg.get("model_type") or "").lower()
            arch = " ".join(str(x) for x in (cfg.get("architectures") or [])).lower()
            has_lingbot_config = "lingbot" in mt or "lingbot" in arch
        except Exception:
            has_lingbot_config = False
    if has_lingbot_index and (has_lingbot_config or os.path.exists(os.path.join(path, "model-00001-of-00006.safetensors"))):
        # Require index + at least one weight shard present
        try:
            with open(os.path.join(path, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
                index = json.load(f)
            shards = sorted(set((index.get("weight_map") or {}).values()))
            if shards and all(os.path.exists(os.path.join(path, s)) for s in shards):
                return True
            # Partial download: not ready
            if shards:
                return False
        except Exception:
            return False

    # Legacy π0.5 / openpi
    has_pt = os.path.exists(os.path.join(path, "model.safetensors"))
    has_jax = os.path.isdir(os.path.join(path, "params"))
    has_stats = (
        os.path.exists(os.path.join(path, "norm_stats.json"))
        or os.path.exists(os.path.join(path, "assets", "physical-intelligence", "libero", "norm_stats.json"))
    )
    return (has_pt or has_jax) and has_stats


def download_king_model(meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Download current king checkpoint into cache/lingbot_king_current."""
    meta = meta or fetch_live_king()
    hf_repo = meta.get("hf_repo")
    if not hf_repo:
        raise RuntimeError("No king hf_repo available from leaderboard")

    revision = meta.get("revision") or None
    local_dir = meta.get("local_dir") or KING_LOCAL_DIR
    os.makedirs(local_dir, exist_ok=True)

    from huggingface_hub import snapshot_download

    _mark_download_started(local_dir)
    try:
        snapshot_download(
            repo_id=hf_repo,
            revision=revision,
            local_dir=local_dir,
            local_dir_use_symlinks=False,
        )
    except Exception:
        _mark_download_finished(local_dir, ok=False)
        raise
    _mark_download_finished(local_dir, ok=True)

    meta["local_dir"] = local_dir
    meta["local_ready"] = _model_dir_ready(local_dir)
    meta["base_model_family"] = meta.get("base_model_family") or "lingbot-vla-2.0"
    meta["downloaded_at"] = datetime.now(timezone.utc).isoformat()
    with open(KING_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def ensure_challenger_metrics() -> None:
    """Mirror round_info metrics into metrics.json for evaluate_model.py."""
    round_path = os.path.join(CHALLENGER_DIR, "round_info.json")
    metrics_path = os.path.join(CHALLENGER_DIR, "metrics.json")
    if not os.path.exists(round_path):
        return
    try:
        with open(round_path, "r", encoding="utf-8") as f:
            info = json.load(f)
        metrics = info.get("metrics") or {}
        payload = {
            "final_loss": metrics.get("final_loss", 0.5),
            "action_mse": metrics.get("action_mse"),
            "training_steps": metrics.get("training_steps"),
            "source": "round_info.json",
        }
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    except Exception:
        pass


def discover_models() -> list[dict[str, Any]]:
    ensure_challenger_metrics()
    # Use cached king only — a live network fetch here blocks /api/models for
    # tens of seconds and freezes the Local Challenger dropdown. /api/king
    # already refreshes the live king on its own poll.
    king = load_cached_king()

    models: list[dict[str, Any]] = []

    if os.path.isdir(BASE_DIR) and _model_dir_ready(BASE_DIR):
        models.append({
            "id": "pi05-base",
            "name": "π₀.₅ Base Model",
            "source": "Physical Intelligence (Base Checkpoint)",
            "path": BASE_DIR,
            "status": "ready",
            "role": "baseline",
            "group": "baseline",
            "official_score": (king or {}).get("baseline_score"),
        })

    if king and king.get("hf_repo"):
        ready = bool(king.get("local_ready"))
        models.append({
            "id": "pi05-king",
            "name": f"Current King — {king.get('display_name')} ({king.get('model_name')})",
            "source": f"Hugging Face ({king.get('hf_repo')})",
            "path": king.get("local_dir") if ready else "",
            "status": "ready" if ready else "needs_download",
            "role": "king",
            "group": "king",
            "hf_repo": king.get("hf_repo"),
            "official_score": king.get("official_score"),
            "revision": king.get("revision"),
            "hf_url": king.get("hf_url"),
            "required_to_dethrone": king.get("required_to_dethrone"),
            "local_ready": ready,
        })

    if os.path.isdir(CHALLENGER_DIR) and _model_dir_ready(CHALLENGER_DIR):
        my_meta = {}
        my_path = "/root/OpenRobot/my_miner.json"
        if os.path.exists(my_path):
            try:
                with open(my_path, "r", encoding="utf-8") as f:
                    my_meta = json.load(f)
            except Exception:
                my_meta = {}
        hf_repo = my_meta.get("hf_repo_id") or "joseneto023dev/pi05-aAxJBYQz5qqu"
        model_name = my_meta.get("model_name") or hf_repo.split("/")[-1]
        models.append({
            "id": "pi05-challenger-build",
            "name": f"My Challenger — {model_name}",
            "source": f"Hugging Face target · {hf_repo}",
            "path": CHALLENGER_DIR,
            "status": "ready",
            "role": "challenger",
            "group": "mine",
            "hf_repo": hf_repo,
            "hf_url": my_meta.get("hf_repo_url") or f"https://huggingface.co/{hf_repo}",
            "hotkey_tail": my_meta.get("hotkey_tail") or "aAxJBYQz5qqu",
            "local_ready": True,
        })

    # Leaderboard / manually downloaded peer miners
    king_repo = (king or {}).get("hf_repo") or ""
    for peer in list_downloaded_peers():
        if peer.get("hf_repo") == king_repo:
            continue  # already listed as king
        if peer.get("status") != "ready":
            continue
        models.append({
            "id": peer["id"],
            "name": peer.get("name") or f"Peer — {peer.get('hf_repo')}",
            "source": peer.get("source") or f"Hugging Face ({peer.get('hf_repo')})",
            "path": peer.get("path") or peer.get("local_dir"),
            "status": "ready",
            "role": "peer",
            "group": "peer",
            "hf_repo": peer.get("hf_repo"),
            "revision": peer.get("revision"),
            "hf_url": peer.get("hf_url"),
            "official_score": peer.get("official_score"),
            "display_name": peer.get("display_name"),
            "local_ready": True,
        })

    # Extra fine-tune dirs (old hand-rolled trainer, its v4 continuation, and
    # the real-pipeline trainer). Display names must match what the user sees
    # in the Local Challenger dropdown.
    for output_dir, label in (
        ("/root/OpenRobot/tmp/robot_train_vla_miner", "My Fine-tune"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v2", "My Fine-tune v2"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v4", "Fine_Tune_v4"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v6", "Fine_Tune_v6"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v7", "Fine_Tune_v7"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v8", "Fine_Tune_v8"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v10", "Fine_Tune_v10"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v11", "Fine_Tune_v11"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v12", "Fine_Tune_v12"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v13_a", "Fine_Tune_v13a"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v13_b", "Fine_Tune_v13b"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v13_c", "Fine_Tune_v13c"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v14", "Fine_Tune_v14"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v15", "Fine_Tune_v15"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v16", "Fine_Tune_v16"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v17", "Fine_Tune_v17"),
        ("/root/OpenRobot/tmp/robot_train_vla_miner_v18", "Fine_Tune_v18"),
        ("/root/OpenRobot/tmp/robot_train_real_v1", "Real-pipeline FT"),
        ("/root/OpenRobot/tmp/robot_train_real_v2", "Real_FT_v2 (weak-suite)"),
        ("/root/OpenRobot/tmp/robot_train_real_v3", "Fine_Tune_real_v3"),
        ("/root/OpenRobot/tmp/robot_train_real_v4", "Fine_Tune_real_v4"),
    ):
        if not os.path.isdir(output_dir):
            continue
        for item in sorted(os.listdir(output_dir)):
            item_path = os.path.join(output_dir, item)
            if os.path.isdir(item_path) and _model_dir_ready(item_path):
                models.append({
                    "id": f"my-model-{os.path.basename(output_dir)}-{item}",
                    "name": f"{label} ({item})",
                    "source": "Local Output Directory",
                    "path": item_path,
                    "status": "ready",
                    "role": "challenger",
                    "group": "mine",
                    "local_ready": True,
                })

    # Named challenger builds (v2 hand-rolled, v3 real-pipeline, v4 weak-suite)
    for build_id, build_name in (
        ("pi05-merge-edward56-CqAkpFWmxR1X-a30", "Selective soup α=0.30 (king ⊕ edward56)"),
        ("pi05-merge-edward56-CqAkpFWmxR1X-a35", "Selective soup α=0.35 (king ⊕ edward56)"),
        ("pi05-merge-edward56-CqAkpFWmxR1X-a40", "Selective soup α=0.40 (king ⊕ edward56)"),
        ("pi05-merge-edward56-CqAkpFWmxR1X-a45", "Selective soup α=0.45 (king ⊕ edward56)"),
        ("pi05-challenger-v2", "My Challenger v2 (hand-rolled)"),
        ("pi05-challenger-v3", "My Challenger v3 (real-pipeline)"),
        ("pi05-challenger-v4", "Fine_Tune_v4"),
        ("pi05-challenger-v5", "Real_FT_v2 (weak-suite)"),
        ("pi05-challenger-v6", "Fine_Tune_v6"),
        ("pi05-challenger-v7", "Fine_Tune_v7"),
        ("pi05-challenger-v8", "Fine_Tune_v8"),
        ("pi05-challenger-v9", "Fine_Tune_real_v3"),
        ("pi05-challenger-v10", "Fine_Tune_v10"),
        ("pi05-challenger-v11", "Fine_Tune_v11"),
        ("pi05-challenger-v12", "Fine_Tune_v12"),
        ("pi05-challenger-v13_a", "Fine_Tune_v13a"),
        ("pi05-challenger-v13_b", "Fine_Tune_v13b"),
        ("pi05-challenger-v13_c", "Fine_Tune_v13c"),
        ("pi05-challenger-v14", "Fine_Tune_v14"),
        ("pi05-challenger-v15", "Fine_Tune_v15"),
        ("pi05-challenger-v16", "Fine_Tune_v16"),
        ("pi05-challenger-v17", "Fine_Tune_v17"),
        ("pi05-challenger-v18", "Fine_Tune_v18"),
        ("pi05-challenger-real-v4", "Fine_Tune_real_v4"),
    ):
        build_dir = f"/root/OpenRobot/tmp/{build_id}"
        if os.path.isdir(build_dir) and _model_dir_ready(build_dir):
            models.append({
                "id": build_id,
                "name": build_name,
                "source": "Local Output Directory",
                "path": build_dir,
                "status": "ready",
                "role": "challenger",
                "group": "mine",
                "local_ready": True,
            })

    # GRPO real-v2 phase checkpoints
    for grpo_path, grpo_name, grpo_id in (
        ("/root/OpenRobot/tmp/pi05-challenger-grpo-real-v2/phase_b", "GRPO_real_v2 (phase_b)", "pi05-challenger-grpo-real-v2-b"),
        ("/root/OpenRobot/tmp/pi05-challenger-grpo-real-v2/final", "GRPO_real_v2 (final)", "pi05-challenger-grpo-real-v2-final"),
        ("/root/OpenRobot/tmp/pi05-challenger-grpo-real-v2/phase_a", "GRPO_real_v2 (phase_a)", "pi05-challenger-grpo-real-v2-a"),
    ):
        if os.path.isdir(grpo_path) and _model_dir_ready(grpo_path):
            models.append({
                "id": grpo_id,
                "name": grpo_name,
                "source": "Local Output Directory",
                "path": grpo_path,
                "status": "ready",
                "role": "challenger",
                "group": "mine",
                "local_ready": True,
            })

    return models


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Also download king weights")
    args = parser.parse_args()
    info = fetch_live_king()
    print(json.dumps(info, indent=2))
    if args.download:
        info = download_king_model(info)
        print("downloaded:", info.get("local_ready"), info.get("local_dir"))
