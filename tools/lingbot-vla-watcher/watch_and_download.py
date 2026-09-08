#!/usr/bin/env python3
"""Poll Hugging Face for lingbot-vla models and sync them into temps/.

Runs forever under PM2. Downloads a repo the first time it is seen, and again
whenever its latest commit SHA changes.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path("/root/OpenRobot")
TEMPS = Path(os.environ.get("LINGBOT_TEMPS_DIR", str(ROOT / "temps")))
STATE_PATH = TEMPS / ".lingbot_vla_watcher_state.json"
PYTHON = os.environ.get(
    "LINGBOT_PYTHON",
    str(ROOT / "local-venv" / "bin" / "python"),
)

SEARCH = os.environ.get("HF_SEARCH", "lingbot-vla").strip()
NAME_CONTAINS = os.environ.get("HF_NAME_CONTAINS", "lingbot-vla").strip().lower()
# Comma-separated authors. Empty = any author matching SEARCH.
AUTHORS = [
    a.strip()
    for a in os.environ.get("HF_AUTHORS", "").split(",")
    if a.strip()
]
POLL_SECONDS = max(5, int(os.environ.get("LINGBOT_POLL_SECONDS", "30")))
LIST_LIMIT = max(1, int(os.environ.get("HF_LIST_LIMIT", "100")))
# Default 1: do not bulk-download every historical lingbot-vla repo.
# Still downloads: (a) brand-new repos after start, (b) SHA updates, and
# (c) models lastModified within RECENT_HOURS of first sight (covers the
# currently updating competition uploads).
FROM_NOW_ONLY = os.environ.get("LINGBOT_FROM_NOW_ONLY", "1").strip() in (
    "1",
    "true",
    "True",
    "yes",
)
RECENT_HOURS = max(0, float(os.environ.get("LINGBOT_RECENT_HOURS", "48")))


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{ts}] {msg}", flush=True)


def _load_state() -> dict[str, Any]:
    if not STATE_PATH.exists():
        return {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "models": {},
        }
    try:
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        log(f"WARN: corrupt state ({e}); starting fresh")
        data = {}
    data.setdefault("started_at", datetime.now(timezone.utc).isoformat())
    data.setdefault("models", {})
    return data


def _save_state(state: dict[str, Any]) -> None:
    TEMPS.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
        f.write("\n")
    tmp.replace(STATE_PATH)


def _repo_local_dir(repo_id: str) -> Path:
    # Keep filesystem-safe names: author__repo
    safe = repo_id.replace("/", "__")
    safe = re.sub(r"[^A-Za-z0-9._+-]+", "_", safe)
    return TEMPS / safe


def _normalize_ts(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat()
    return str(value)


def _matches_filters(repo_id: str) -> bool:
    rid = (repo_id or "").strip()
    if not rid or "/" not in rid:
        return False
    author, name = rid.split("/", 1)
    if NAME_CONTAINS and NAME_CONTAINS not in rid.lower():
        return False
    if AUTHORS and author not in AUTHORS:
        return False
    return True


def discover_models(api: Any) -> list[dict[str, Any]]:
    """Return unique matching model stubs sorted by lastModified desc."""
    seen: dict[str, dict[str, Any]] = {}

    def ingest(items: Any) -> None:
        for m in items:
            repo_id = getattr(m, "id", None) or ""
            if not _matches_filters(repo_id):
                continue
            last_mod = _normalize_ts(getattr(m, "last_modified", None))
            prev = seen.get(repo_id)
            if prev is None or (last_mod or "") > (prev.get("last_modified") or ""):
                seen[repo_id] = {
                    "repo_id": repo_id,
                    "last_modified": last_mod,
                }

    if AUTHORS:
        for author in AUTHORS:
            ingest(
                api.list_models(
                    author=author,
                    search=SEARCH or None,
                    sort="last_modified",
                    limit=LIST_LIMIT,
                )
            )
    else:
        ingest(
            api.list_models(
                search=SEARCH or None,
                sort="last_modified",
                limit=LIST_LIMIT,
            )
        )

    models = list(seen.values())
    models.sort(key=lambda x: x.get("last_modified") or "", reverse=True)
    return models


def fetch_sha(api: Any, repo_id: str) -> tuple[str | None, str | None]:
    info = api.model_info(repo_id)
    sha = getattr(info, "sha", None)
    last_mod = _normalize_ts(
        getattr(info, "lastModified", None) or getattr(info, "last_modified", None)
    )
    return sha, last_mod


def download_repo(repo_id: str, revision: str | None, local_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    log(f"DOWNLOAD start {repo_id} → {local_dir}" + (f" @{revision[:12]}" if revision else ""))
    t0 = time.time()
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(local_dir),
    )
    elapsed = time.time() - t0
    log(f"DOWNLOAD done  {repo_id} in {elapsed:.1f}s")


def _is_recent(last_modified: str | None) -> bool:
    if RECENT_HOURS <= 0 or not last_modified:
        return False
    try:
        ts = datetime.fromisoformat(last_modified.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        age_h = (datetime.now(timezone.utc) - ts.astimezone(timezone.utc)).total_seconds() / 3600.0
        return age_h <= RECENT_HOURS
    except Exception:
        return False


def _local_looks_complete(local_dir: Path) -> bool:
    """Heuristic: LingBot shards+index, or at least one large weight file."""
    if not local_dir.is_dir():
        return False
    index = local_dir / "model.safetensors.index.json"
    if index.exists():
        try:
            with open(index, "r", encoding="utf-8") as f:
                data = json.load(f)
            shards = sorted(set((data.get("weight_map") or {}).values()))
            if shards and all((local_dir / s).exists() for s in shards):
                return True
            return False
        except Exception:
            return False
    # Non-sharded export
    if (local_dir / "model.safetensors").exists():
        return True
    if (local_dir / "params").is_dir():
        return True
    return False


def needs_download(
    state: dict[str, Any],
    repo_id: str,
    sha: str | None,
    last_modified: str | None,
    *,
    bootstrapping: bool,
) -> tuple[bool, str]:
    # Prefer the real models dict; never use `state.get("models") or {}` for
    # mutation — empty {} is falsy in Python and creates a throwaway dict.
    models_state = state["models"] if isinstance(state.get("models"), dict) else {}
    entry = models_state.get(repo_id) or {}
    prev_sha = entry.get("sha")
    downloaded_sha = entry.get("downloaded_sha")
    local_dir = Path(entry.get("local_dir") or _repo_local_dir(repo_id))
    has_files = local_dir.is_dir() and any(local_dir.iterdir())
    complete = _local_looks_complete(local_dir)
    baseline_only = bool(entry.get("baseline_only"))

    # Already synced to this SHA.
    if sha and downloaded_sha == sha and complete:
        return False, "up-to-date"

    # Known repo whose remote SHA moved → always re-download.
    if prev_sha and sha and sha != prev_sha:
        return True, f"updated ({prev_sha[:8]}→{sha[:8]})"

    # Incomplete / wrong local copy for a SHA we think we downloaded.
    if downloaded_sha and sha and downloaded_sha == sha and not complete:
        return True, "incomplete-local"
    if downloaded_sha and sha and downloaded_sha != sha:
        return True, "sha-not-on-disk"
    if downloaded_sha and not has_files:
        return True, "missing-local"

    # Tracked as baseline (historical) and still same SHA → leave alone.
    if baseline_only and prev_sha and (not sha or sha == prev_sha):
        return False, "baseline-skip"

    # First time we see this repo_id.
    if prev_sha is None and downloaded_sha is None:
        if complete and sha:
            return False, "adopt-local"
        if has_files and not complete:
            # Resume / finish a partial download.
            if not FROM_NOW_ONLY or _is_recent(last_modified) or not bootstrapping:
                return True, "resume-partial"
        if not FROM_NOW_ONLY:
            return True, "new"
        if _is_recent(last_modified):
            return True, f"recent(<={RECENT_HOURS:g}h)"
        if not bootstrapping:
            return True, "new-after-start"
        return False, "baseline-only (FROM_NOW_ONLY)"

    if downloaded_sha and complete:
        return False, "up-to-date"
    if not complete and not baseline_only:
        return True, "incomplete-local"
    return False, "up-to-date"


def sync_once(api: Any, state: dict[str, Any], *, bootstrapping: bool) -> dict[str, Any]:
    models = discover_models(api)
    log(
        f"POLL found {len(models)} matching model(s) "
        f"(search={SEARCH!r} name_contains={NAME_CONTAINS!r} authors={AUTHORS or 'ANY'})"
    )

    for stub in models:
        repo_id = stub["repo_id"]
        try:
            sha, last_mod = fetch_sha(api, repo_id)
        except Exception as e:
            log(f"ERROR model_info {repo_id}: {e}")
            continue

        local_dir = _repo_local_dir(repo_id)
        do_dl, reason = needs_download(
            state,
            repo_id,
            sha,
            last_mod or stub.get("last_modified"),
            bootstrapping=bootstrapping,
        )
        models_state = state.setdefault("models", {})
        entry = models_state.setdefault(repo_id, {})
        entry["repo_id"] = repo_id
        entry["local_dir"] = str(local_dir)
        entry["last_modified"] = last_mod or stub.get("last_modified")
        entry["sha"] = sha
        entry["last_seen_at"] = datetime.now(timezone.utc).isoformat()
        entry["hf_url"] = f"https://huggingface.co/{repo_id}"

        if not do_dl:
            if reason.startswith("baseline-only"):
                entry["baseline_only"] = True
                entry["status"] = "tracked"
                log(f"TRACK {repo_id} sha={(sha or 'unknown')[:12]} ({reason})")
            elif reason == "adopt-local":
                entry["downloaded_sha"] = sha
                entry["status"] = "ready"
                entry["baseline_only"] = False
                log(f"ADOPT {repo_id} existing {local_dir}")
            else:
                entry["status"] = "ready"
            _save_state(state)
            continue

        log(f"SYNC {repo_id} reason={reason}")
        entry["status"] = "downloading"
        entry["baseline_only"] = False
        _save_state(state)
        try:
            download_repo(repo_id, sha, local_dir)
            entry["downloaded_sha"] = sha
            entry["downloaded_at"] = datetime.now(timezone.utc).isoformat()
            entry["status"] = "ready"
            entry["last_error"] = None
        except Exception as e:
            entry["status"] = "error"
            entry["last_error"] = str(e)
            log(f"ERROR download {repo_id}: {e}")
            traceback.print_exc()
        _save_state(state)

    state["last_poll_at"] = datetime.now(timezone.utc).isoformat()
    _save_state(state)
    return state


def main() -> int:
    # Prefer project venv if this process was started with system python.
    if Path(PYTHON).exists() and Path(sys.executable).resolve() != Path(PYTHON).resolve():
        # Re-exec under local-venv so huggingface_hub is available.
        os.execv(PYTHON, [PYTHON, str(Path(__file__).resolve()), *sys.argv[1:]])

    try:
        from huggingface_hub import HfApi
    except ImportError:
        log("ERROR: huggingface_hub missing. Install into local-venv.")
        return 1

    TEMPS.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token) if token else HfApi()

    state = _load_state()
    first = True
    log(
        f"START watcher temps={TEMPS} poll={POLL_SECONDS}s "
        f"from_now_only={FROM_NOW_ONLY} search={SEARCH!r}"
    )
    if token:
        log("HF auth: token from env")
    else:
        log("HF auth: anonymous (public models only)")

    while True:
        try:
            state = sync_once(api, state, bootstrapping=first)
        except Exception as e:
            log(f"ERROR poll loop: {e}")
            traceback.print_exc()
        first = False
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    raise SystemExit(main())
