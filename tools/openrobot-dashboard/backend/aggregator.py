"""Upstream OpenRoboto API client + dashboard aggregation."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from config import settings

_cache: dict[str, tuple[float, Any]] = {}
_public_key: str | None = None
MY_MINER_PATH = Path("/root/OpenRobot/my_miner.json")


def load_my_miner() -> dict[str, Any]:
    try:
        if MY_MINER_PATH.is_file():
            return json.loads(MY_MINER_PATH.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def synthesize_my_miner_row(meta: dict[str, Any], challenge: dict[str, Any] | None = None) -> dict[str, Any]:
    """Local identity row when the miner has not announced on-chain yet."""
    hf_repo = meta.get("hf_repo_id") or ""
    hotkey = meta.get("hotkey_ss58") or ""
    model_name = meta.get("model_name") or (hf_repo.split("/")[-1] if hf_repo else "pi05-local")
    return {
        "task_id": f"local-mine-{meta.get('hotkey_tail') or 'me'}",
        "uid": None,
        "hotkey": hotkey,
        "coldkey": None,
        "coldkey_short": None,
        "display_name": f"me · {meta.get('hotkey_tail') or hotkey[-12:]}",
        "model_name": model_name,
        "hf_repo": hf_repo,
        "hf_commit": "",
        "hf_url": meta.get("hf_repo_url") or (f"https://huggingface.co/{hf_repo}" if hf_repo else None),
        "hf_repo_url": meta.get("hf_repo_url") or (f"https://huggingface.co/{hf_repo}" if hf_repo else None),
        "round_num": 1,
        "status": "local",
        "eval_status": "local",
        "burn_status": None,
        "board_status": "local",
        "success": False,
        "rank": None,
        "avg_score": None,
        "weight": None,
        "delta_vs_base": None,
        "tasks_passed": None,
        "env_list": [],
        "env_scores": [],
        "eval_duration_sec": None,
        "eval_started_at": None,
        "eval_finished_at": None,
        "eval_error": "",
        "seed": None,
        "block_hash": None,
        "drand_round": None,
        "drand_random": None,
        "model_hash": None,
        "commit_block": None,
        "burn_block": None,
        "burn_tx_hash": None,
        "commit_block_timestamp": None,
        "reject_reason": None,
        "submitted_at": None,
        "updated_at": None,
        "created_at": None,
        "scored_at": None,
        "audit": {},
        "logs": [
            {
                "level": "info",
                "source": "local",
                "message": "Pinned local miner identity — protocol HF repo not yet announced on-chain.",
            }
        ],
        "sim": None,
        "is_local_identity": True,
        "challenge_required": (challenge or {}).get("required_score"),
    }


def _cache_get(key: str) -> Any | None:
    hit = _cache.get(key)
    if not hit:
        return None
    ts, value = hit
    if time.time() - ts > settings.cache_ttl_seconds:
        return None
    return value


def _cache_set(key: str, value: Any) -> Any:
    _cache[key] = (time.time(), value)
    return value


async def _get(
    client: httpx.AsyncClient,
    path: str,
    *,
    api_key: str | None = None,
    params: dict | None = None,
    optional: bool = False,
) -> Any:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    url = path if path.startswith("http") else f"{settings.upstream_base}{path}"
    try:
        resp = await client.get(url, headers=headers, params=params)
    except Exception:
        if optional:
            return None
        raise
    # 410 = retired season endpoints (e.g. /api/v1/rounds/current)
    if resp.status_code in {401, 403, 404, 410, 502, 503, 504}:
        if optional or resp.status_code in {404, 410}:
            return None
    if optional and resp.status_code >= 400:
        return None
    resp.raise_for_status()
    ctype = resp.headers.get("content-type", "")
    if "json" in ctype or resp.text[:1] in "{[":
        return resp.json()
    return {"raw": resp.text, "content_type": ctype, "bytes": len(resp.content)}


def _unwrap_v1_payload(payload: Any) -> Any:
    """OpenRoboto v1 APIs wrap payloads as {data, meta}. Legacy endpoints are flat."""
    if not isinstance(payload, dict):
        return payload
    if "data" in payload and "meta" in payload:
        return payload.get("data")
    return payload


def _normalize_rejections(payload: Any) -> dict[str, Any]:
    inner = _unwrap_v1_payload(payload)
    if isinstance(inner, list):
        return {"rejections": inner, "total": len(inner)}
    if isinstance(inner, dict):
        inner.setdefault("rejections", [])
        if "total" not in inner:
            inner["total"] = len(inner.get("rejections") or [])
        return inner
    return {"rejections": [], "total": 0}


def _resolve_champion_margin(
    control: dict | None,
    round_obj: dict | None,
    leaderboard: dict | None,
) -> float:
    """Published champion win margin (matches openroboto.ai queue / round policy)."""
    for raw in (
        (round_obj or {}).get("champion_margin"),
        (round_obj or {}).get("win_margin"),
        (control or {}).get("champion_margin"),
        (control or {}).get("win_margin"),
        ((control or {}).get("scoring") or {}).get("champion_margin"),
        ((control or {}).get("scoring") or {}).get("win_margin"),
        (leaderboard or {}).get("champion_margin"),
        (leaderboard or {}).get("win_margin"),
    ):
        if raw is None or raw == "":
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value >= 0:
            return value
    return float(settings.champion_margin_default)


async def refresh_public_key(client: httpx.AsyncClient) -> str:
    global _public_key
    control = await _get(client, "/control.json")
    key = (control or {}).get("public_key") or ""
    _public_key = key
    return key


async def ensure_key(client: httpx.AsyncClient) -> str:
    if _public_key:
        return _public_key
    return await refresh_public_key(client)


def _parse_env_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            return [raw]
    return []


def _hf_url(repo: str | None, revision: str | None = None) -> str | None:
    if not repo:
        return None
    base = f"https://huggingface.co/{repo}"
    if revision:
        return f"{base}/tree/{revision}"
    return base


def _parse_ts(value: Any) -> datetime | None:
    """Parse ISO-ish timestamps from upstream (some omit `T`)."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        # unix seconds or ms
        ts = float(value)
        if ts > 1e12:
            ts /= 1000.0
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if not isinstance(value, str):
        return None
    s = value.strip().replace(" ", "T", 1)
    # Normalize trailing +00 / Z
    if s.endswith("+00"):
        s = s + ":00"
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _derive_eval_window(
    *,
    status: str,
    scored_at: Any,
    updated_at: Any,
    duration_sec: Any,
) -> tuple[str | None, str | None, str | None]:
    """Best-effort official eval start/finish.

    Upstream rarely publishes scored_at. For finished rows we treat scored_at
    (else updated_at) as finish, and finish − duration_sec as start.
    """
    scored = _parse_ts(scored_at)
    updated = _parse_ts(updated_at)
    try:
        dur = float(duration_sec) if duration_sec is not None else None
    except (TypeError, ValueError):
        dur = None
    if dur is not None and dur < 0:
        dur = None

    finished_statuses = {"done", "scored", "champion", "failed", "rejected"}
    finish_dt = scored
    if finish_dt is None and status in finished_statuses:
        finish_dt = updated

    start_dt = None
    if finish_dt is not None and dur is not None and dur > 0:
        start_dt = finish_dt - timedelta(seconds=dur)

    return _iso(start_dt), _iso(finish_dt), _iso(scored)


def _short(hotkey: str | None, n: int = 12) -> str:
    if not hotkey:
        return "—"
    return hotkey[:n]


# Official queue (post Aug 2026 pipeline upgrade) publishes eval_status +
# burn_status. Legacy endpoints still use done/failed. Normalize to the
# validator website vocabulary so the local dashboard matches openroboto.ai.
_STATUS_ALIASES = {
    "done": "evaluated",
    "scored": "evaluated",
    "failed": "eval_failed",
    "evaluation_failed": "eval_failed",
}


def _normalize_eval_status(raw: Any) -> str | None:
    if raw is None or raw == "":
        return None
    s = str(raw).strip().lower()
    return _STATUS_ALIASES.get(s, s)


def _queue_eval_status(queue_task: dict | None) -> str | None:
    queue_task = queue_task or {}
    return _normalize_eval_status(
        queue_task.get("eval_status") or queue_task.get("status")
    )


def _queue_burn_status(queue_task: dict | None, rejection: dict | None = None) -> str | None:
    queue_task = queue_task or {}
    rejection = rejection or {}
    raw = queue_task.get("burn_status") or rejection.get("burn_status")
    if raw is None or raw == "":
        return None
    return str(raw).strip().lower()


_dataset_cache: dict[str, Any] = {"ts": 0.0, "value": None}


async def get_dataset_meta(client: httpx.AsyncClient, control: dict) -> dict:
    if _dataset_cache["value"] is not None and time.time() - _dataset_cache["ts"] < 300:
        return _dataset_cache["value"]

    dataset = (control or {}).get("dataset") or {}
    train_url = dataset.get("train_url") or f"{settings.upstream_base}/train.json"
    val_url = dataset.get("val_url") or f"{settings.upstream_base}/val.json"
    train_sum, val_sum = await asyncio.gather(
        _summarize_dataset(client, train_url, "train"),
        _summarize_dataset(client, val_url, "val"),
    )
    meta = {"version": dataset.get("version"), "train": train_sum, "val": val_sum}
    _dataset_cache["ts"] = time.time()
    _dataset_cache["value"] = meta
    return meta


async def _summarize_dataset(client: httpx.AsyncClient, url: str, label: str) -> dict:
    last_err = ""
    for attempt in range(3):
        try:
            async with client.stream(
                "GET",
                url,
                headers={"Accept": "application/json"},
                timeout=httpx.Timeout(180.0, connect=30.0),
            ) as resp:
                resp.raise_for_status()
                chunks: list[bytes] = []
                async for chunk in resp.aiter_bytes():
                    chunks.append(chunk)
                raw = b"".join(chunks)
            return _dataset_from_bytes(url, label, raw)
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc) or exc.__class__.__name__
            await asyncio.sleep(0.8 * (attempt + 1))

    # Fallback: curl is more reliable for large Cloudflare responses in some environments
    try:
        proc = await asyncio.create_subprocess_exec(
            "curl",
            "-fsSL",
            url,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=180)
        if proc.returncode == 0 and stdout:
            return _dataset_from_bytes(url, label, stdout)
        last_err = stderr.decode("utf-8", errors="replace") or last_err or f"curl exit {proc.returncode}"
    except Exception as exc:  # noqa: BLE001
        last_err = str(exc) or last_err
    return {"label": label, "url": url, "ok": False, "error": last_err}


def _dataset_from_bytes(url: str, label: str, raw: bytes) -> dict:
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, list):
        return {"label": label, "url": url, "ok": False, "error": "unexpected payload"}
    sample = data[0] if data else {}
    instructions = {
        (ep.get("language_instruction") or "")
        for ep in data
        if isinstance(ep, dict) and ep.get("language_instruction")
    }
    suites = sorted(
        {
            ((ep.get("meta") or {}).get("suite") or "")
            for ep in data
            if isinstance(ep, dict) and (ep.get("meta") or {}).get("suite")
        }
    )
    return {
        "label": label,
        "url": url,
        "ok": True,
        "episode_count": len(data),
        "unique_instructions": len(instructions),
        "suites": suites,
        "sample_instruction": next(iter(instructions), None),
        "license": sample.get("license") if isinstance(sample, dict) else None,
        "bytes": len(raw),
    }


async def fetch_submission_detail(
    client: httpx.AsyncClient, task_id: str, api_key: str
) -> dict:
    v1, legacy, score = await asyncio.gather(
        _get(client, f"/api/v1/submissions/{task_id}", api_key=api_key),
        _get(client, f"/api/submission/{task_id}", api_key=api_key),
        _get(client, f"/api/v1/submissions/{task_id}/score.json", api_key=api_key),
    )
    return {
        "task_id": task_id,
        "v1": _unwrap_v1_payload(v1),
        "legacy": legacy,
        "score_json": _unwrap_v1_payload(score),
    }


async def _fetch_submission_history(
    client: httpx.AsyncClient,
    api_key: str,
    *,
    competition_id: int | None = None,
) -> list[dict[str, Any]]:
    """Full submission history (matches openroboto.ai queue table)."""
    params: dict[str, Any] = {"limit": 200}
    if competition_id is not None:
        params["competition"] = competition_id
    payload = await _get(
        client,
        "/api/v1/submissions/history",
        api_key=api_key,
        params=params,
        optional=True,
    )
    inner = _unwrap_v1_payload(payload)
    if isinstance(inner, list):
        return [x for x in inner if isinstance(x, dict)]
    if isinstance(inner, dict):
        rows = inner.get("items") or inner.get("rows") or inner.get("submissions") or []
        return [x for x in rows if isinstance(x, dict)]
    return []


def _history_as_legacy(hist: dict[str, Any]) -> dict[str, Any]:
    """Map v1 history row into legacy submission shape for merge_miner_row."""
    return {
        "task_id": hist.get("task_id"),
        "hotkey": hist.get("hotkey"),
        "uid": hist.get("uid"),
        "hf_repo_id": hist.get("hf_repo_id"),
        "hf_commit": hist.get("hf_commit"),
        "status": hist.get("eval_status") or hist.get("status"),
        "result": hist.get("result") or {},
        "submitted_at": hist.get("submitted_at"),
        "created_at": hist.get("created_at"),
        "updated_at": hist.get("updated_at"),
        "reject_reason": hist.get("reject_reason"),
        "burn_block": hist.get("burn_block"),
        "commit_block": hist.get("commit_block"),
        "commit_block_timestamp": hist.get("commit_block_timestamp"),
        "env_list": hist.get("env_list"),
        "seed": hist.get("seed"),
        "block_hash": hist.get("block_hash"),
        "drand_round": hist.get("drand_round"),
        "drand_random": hist.get("drand_random"),
        "model_hash": hist.get("model_hash"),
        "round_num": hist.get("round_num") or hist.get("round_id") or 1,
    }


def merge_miner_row(
    *,
    task_id: str,
    queue_task: dict | None = None,
    legacy: dict | None = None,
    v1: dict | None = None,
    leaderboard_row: dict | None = None,
    rejection: dict | None = None,
    weight: float | None = None,
    score_map: float | None = None,
) -> dict:
    legacy = legacy or {}
    v1 = v1 or {}
    queue_task = queue_task or {}
    leaderboard_row = leaderboard_row or {}
    rejection = rejection or {}

    hotkey = (
        legacy.get("hotkey")
        or (v1.get("miner") or {}).get("hotkey")
        or queue_task.get("hotkey")
        or (leaderboard_row.get("miner") or {}).get("hotkey")
        or rejection.get("hotkey")
        or ""
    )
    hf_repo = (
        legacy.get("hf_repo_id")
        or queue_task.get("hf_repo_id")
        or (v1.get("model") or {}).get("hf_repo")
        or (leaderboard_row.get("model") or {}).get("hf_repo")
        or rejection.get("hf_repo_id")
        or ""
    )
    revision = (
        legacy.get("hf_commit")
        or queue_task.get("hf_commit")
        or (v1.get("model") or {}).get("revision")
        or (leaderboard_row.get("model") or {}).get("revision")
        or rejection.get("hf_commit")
        or ""
    )
    model_name = (
        (leaderboard_row.get("model") or {}).get("name")
        or (v1.get("model") or {}).get("name")
        or (hf_repo.split("/")[-1] if hf_repo else "")
    )

    result = legacy.get("result") or {}
    env_scores = result.get("env_scores") or []
    # Official queue eval_status is authoritative (matches www.openroboto.ai/#/queue).
    queue_eval = _queue_eval_status(queue_task)
    burn_status = _queue_burn_status(queue_task, rejection)
    if queue_eval:
        status = queue_eval
    else:
        status = (
            _normalize_eval_status(legacy.get("status"))
            or _normalize_eval_status(v1.get("status"))
            or _normalize_eval_status(v1.get("eval_status"))
            or _normalize_eval_status(leaderboard_row.get("status"))
            or ("rejected" if rejection.get("reject_reason") else None)
            or _normalize_eval_status(rejection.get("status"))
            or "unknown"
        )
    # Scanner rejection is only applied when the official queue did not already
    # decide (legacy "pending" used to hide real eval_status=rejected).
    _ok_statuses = {
        "done",
        "scored",
        "champion",
        "evaluated",
        "evaluating",
    }
    if not queue_eval:
        if rejection.get("reject_reason") and status not in _ok_statuses:
            status = "rejected"
        elif rejection.get("reject_reason") and not legacy and not queue_task:
            status = "rejected"
    if queue_eval == "rejected" or (
        burn_status == "rejected" and status not in _ok_statuses
    ):
        status = "rejected"

    avg_score = None
    if result.get("total_score") is not None:
        avg_score = result.get("total_score")
    elif (v1.get("score") or {}).get("mean") is not None:
        avg_score = (v1.get("score") or {}).get("mean")
    elif (leaderboard_row.get("score") or {}).get("mean") is not None:
        avg_score = (leaderboard_row.get("score") or {}).get("mean")
    elif score_map is not None:
        avg_score = score_map

    rank = leaderboard_row.get("rank")
    board_status = leaderboard_row.get("status")

    audit = (leaderboard_row.get("audit") or {}) | {
        "score_json_url": ((v1.get("artifacts") or {}).get("score_json_url")
                           or (leaderboard_row.get("audit") or {}).get("score_json_url")
                           or ""),
        "logs_url": ((v1.get("artifacts") or {}).get("logs_url")
                     or (leaderboard_row.get("audit") or {}).get("logs_url")
                     or ""),
        "env_hash": ((v1.get("environment") or {}).get("env_hash")
                     or (leaderboard_row.get("audit") or {}).get("env_hash")
                     or ""),
    }

    logs: list[dict[str, Any]] = []
    if result.get("error"):
        logs.append({"level": "error", "source": "eval", "message": result["error"]})
    if rejection.get("reject_reason"):
        logs.append({"level": "error", "source": "scanner", "message": rejection["reject_reason"]})
    for env in env_scores:
        if env.get("error"):
            logs.append(
                {
                    "level": "warn",
                    "source": env.get("env_name", "env"),
                    "message": env["error"],
                }
            )
    if audit.get("logs_url"):
        logs.append({"level": "info", "source": "audit", "message": f"Remote logs: {audit['logs_url']}"})
    if not logs:
        logs.append(
            {
                "level": "info",
                "source": "system",
                "message": f"No remote log URL published for {task_id}. Eval error fields are empty.",
            }
        )

    success = bool(result.get("success")) if "success" in result else status in {
        "done",
        "scored",
        "champion",
        "evaluated",
    }
    if status in {"failed", "eval_failed", "rejected"}:
        success = False

    if not queue_eval and leaderboard_row.get("status") in {"champion", "scored"}:
        status = _normalize_eval_status(leaderboard_row.get("status")) or str(
            leaderboard_row.get("status")
        )

    duration_sec = (
        result.get("duration_sec")
        or (v1.get("result") or {}).get("duration_sec")
        or v1.get("eval_duration_sec")
        or queue_task.get("evaltime")
    )
    scored_at = v1.get("scored_at") or legacy.get("scored_at") or result.get("scored_at")
    submitted_at = (
        legacy.get("submitted_at")
        or v1.get("submitted_at")
        or queue_task.get("submitted_at")
        or leaderboard_row.get("submitted_at")
        or rejection.get("created_at")
    )
    updated_at = (
        legacy.get("updated_at")
        or v1.get("updated_at")
        or queue_task.get("updated_at")
        or leaderboard_row.get("updated_at")
    )
    eval_started_at, eval_finished_at, scored_at_iso = _derive_eval_window(
        status=str(status),
        scored_at=scored_at,
        updated_at=updated_at,
        duration_sec=duration_sec,
    )

    return {
        "task_id": task_id,
        "uid": legacy.get("uid") or queue_task.get("uid") or leaderboard_row.get("miner_uid") or rejection.get("uid"),
        "hotkey": hotkey,
        "coldkey": None,
        "coldkey_short": None,
        "display_name": (v1.get("miner") or {}).get("display_name")
        or (leaderboard_row.get("miner") or {}).get("display_name")
        or _short(hotkey),
        "model_name": model_name,
        "hf_repo": hf_repo,
        "hf_commit": revision,
        "hf_url": _hf_url(hf_repo, revision),
        "hf_repo_url": _hf_url(hf_repo),
        "round_num": legacy.get("round_num") or v1.get("round_id") or rejection.get("round_num") or 1,
        "status": status,
        "eval_status": queue_eval or status,
        "burn_status": burn_status,
        "board_status": board_status,
        "success": success,
        "rank": rank,
        "avg_score": avg_score,
        "weight": weight,
        "delta_vs_base": leaderboard_row.get("delta_vs_base"),
        "tasks_passed": leaderboard_row.get("tasks_passed"),
        "env_list": _parse_env_list(legacy.get("env_list")),
        "env_scores": env_scores,
        "eval_duration_sec": duration_sec,
        "eval_started_at": eval_started_at,
        "eval_finished_at": eval_finished_at,
        "eval_error": result.get("error") or rejection.get("reject_reason") or "",
        "seed": legacy.get("seed") or (v1.get("environment") or {}).get("seed"),
        "block_hash": legacy.get("block_hash"),
        "drand_round": legacy.get("drand_round"),
        "drand_random": legacy.get("drand_random"),
        "model_hash": legacy.get("model_hash"),
        "commit_block": legacy.get("commit_block") or queue_task.get("commit_block") or rejection.get("commit_block"),
        "burn_block": legacy.get("burn_block") or queue_task.get("burn_block") or rejection.get("burn_block"),
        "burn_tx_hash": rejection.get("burn_tx_hash"),
        "commit_block_timestamp": rejection.get("commit_block_timestamp"),
        "reject_reason": rejection.get("reject_reason"),
        "submitted_at": submitted_at,
        "updated_at": updated_at,
        "created_at": legacy.get("created_at") or rejection.get("created_at") or queue_task.get("created_at"),
        "scored_at": scored_at_iso or (_iso(_parse_ts(scored_at)) if scored_at else None),
        "queue_position": queue_task.get("queue_position"),
        "evaltime_min": queue_task.get("evaltime"),
        "audit": audit,
        "logs": logs,
        "sim": (v1.get("environment") or {}).get("sim"),
    }


async def build_dashboard(force: bool = False) -> dict:
    cache_key = "dashboard"
    if not force:
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

    timeout = httpx.Timeout(settings.request_timeout)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        # Bootstrap key + control without auth
        control = await _get(client, "/control.json") or {}
        api_key = control.get("public_key") or await ensure_key(client)
        global _public_key
        _public_key = api_key

        competition_id = int(settings.competition_id)
        comp_params = {"competition": competition_id}

        (
            health,
            competitions,
            competition_detail,
            leaderboard,
            queue,
            weights,
            scores,
            rank,
            export,
            rejections,
            meta,
            bench_queue,
            history_list,
        ) = await asyncio.gather(
            _get(client, "/health", optional=True),
            _get(client, "/api/v1/competitions", api_key=api_key, optional=True),
            _get(client, f"/api/v1/competitions/{competition_id}", api_key=api_key, optional=True),
            _get(client, "/api/v1/leaderboard", api_key=api_key, params={**comp_params, "limit": 100}),
            _get(client, "/api/v1/queue/status", api_key=api_key, params=comp_params, optional=True),
            # Legacy endpoints may 401/502; never fail the whole dashboard on them.
            _get(client, "/api/weights", api_key=api_key, optional=True),
            _get(client, "/api/scores", api_key=api_key, optional=True),
            _get(client, "/api/rank", api_key=api_key, optional=True),
            _get(client, "/api/export", api_key=api_key, optional=True),
            _get(client, "/api/v1/scan-rejections", optional=True),
            _get(client, "/api/v1/benchmark/meta", api_key=api_key, optional=True),
            _get(client, "/api/v1/benchmark/queue", api_key=api_key, optional=True),
            _fetch_submission_history(client, api_key, competition_id=competition_id),
        )

        weights = weights or {}
        scores = scores or {}
        competitions_payload = _unwrap_v1_payload(competitions)
        competition_obj = _unwrap_v1_payload(competition_detail) or {}
        if not competition_obj and isinstance(competitions_payload, list):
            competition_obj = next(
                (c for c in competitions_payload if isinstance(c, dict) and c.get("id") == competition_id),
                {},
            ) or {}
        leaderboard = _unwrap_v1_payload(leaderboard) or {}
        queue = _unwrap_v1_payload(queue) or {}
        rejections = _normalize_rejections(rejections)

        # Compatibility shim: UI still expects a "round" object. Map competition + champion.
        lb_rows_preview = (leaderboard or {}).get("rows") or []
        champion_row = next(
            (r for r in lb_rows_preview if isinstance(r, dict) and (r.get("status") == "champion" or r.get("rank") == 1)),
            lb_rows_preview[0] if lb_rows_preview else None,
        )
        champ_score = ((champion_row or {}).get("score") or {}).get("mean")
        champ_model = (champion_row or {}).get("model") or {}
        fee = ((competition_obj or {}).get("params") or {}).get("fee") or {}
        current = {
            "round": {
                "id": competition_id,
                "competition_id": competition_id,
                "label": (competition_obj or {}).get("label"),
                "track": (competition_obj or {}).get("track"),
                "base_model_family": (competition_obj or {}).get("base_model_family"),
                "status": (competition_obj or {}).get("status") or control.get("status"),
                "submission_count": ((queue or {}).get("summary") or {}).get("total"),
                "champion_margin": settings.champion_margin_default,
                "payment": {"burn_rate_tao": fee.get("amount_tao"), "kind": fee.get("kind")},
                "champion": {
                    "score": champ_score,
                    "hf_repo": champ_model.get("hf_repo"),
                    "revision": champ_model.get("revision"),
                    "model_name": champ_model.get("name"),
                    "hotkey": ((champion_row or {}).get("miner") or {}).get("hotkey"),
                    "submission_id": (champion_row or {}).get("submission_id"),
                },
            }
        }
        rounds = {
            "competitions": competitions_payload if isinstance(competitions_payload, list) else [],
            "active_competition_id": competition_id,
        }

        queue_tasks = (queue or {}).get("tasks") or []
        lb_rows = (leaderboard or {}).get("rows") or []
        rejection_list = (rejections or {}).get("rejections") or []
        export_subs = (export or {}).get("submissions") or []

        by_id: dict[str, dict] = {}

        def ensure(tid: str) -> dict:
            return by_id.setdefault(tid, {"task_id": tid})

        for t in queue_tasks:
            tid = t.get("task_id")
            if tid:
                ensure(tid)["queue"] = t
        for row in lb_rows:
            tid = row.get("submission_id")
            if tid:
                ensure(tid)["leaderboard"] = row
        for sub in export_subs:
            tid = sub.get("task_id")
            if tid:
                ensure(tid)["export"] = sub
        for hist in history_list or []:
            tid = hist.get("task_id")
            if tid:
                ensure(tid)["history"] = hist
        for rej in rejection_list:
            tid = rej.get("task_id")
            if not tid or tid not in by_id:
                continue
            bag = by_id[tid]
            bag.setdefault("rejection_history", []).append(rej)
            qstatus = (
                (bag.get("queue") or {}).get("eval_status")
                or (bag.get("queue") or {}).get("status")
                or (bag.get("legacy") or {}).get("status")
                or (bag.get("history") or {}).get("eval_status")
            )
            if qstatus in {None, "failed", "eval_failed", "rejected", "unknown", "pending"}:
                bag["rejection"] = rej

        # Enrich leaderboard + active queue only (history already has scores).
        task_ids = list(by_id.keys())

        async def enrich(tid: str) -> None:
            bag = by_id.get(tid) or {}
            if not (bag.get("leaderboard") or bag.get("queue")):
                return
            if tid.startswith("rejected_") and not tid.startswith("task_"):
                return
            try:
                detail = await fetch_submission_detail(client, tid, api_key)
                by_id[tid]["v1"] = detail.get("v1")
                by_id[tid]["legacy"] = detail.get("legacy")
                by_id[tid]["score_json"] = detail.get("score_json")
            except Exception as exc:  # noqa: BLE001
                by_id[tid]["detail_error"] = str(exc)

        await asyncio.gather(*(enrich(tid) for tid in task_ids))

        miners: list[dict] = []
        for tid, bag in by_id.items():
            legacy = bag.get("legacy")
            if not legacy and bag.get("history"):
                legacy = _history_as_legacy(bag["history"])
            hotkey = (
                (legacy or {}).get("hotkey")
                or ((bag.get("v1") or {}).get("miner") or {}).get("hotkey")
                or (bag.get("queue") or {}).get("hotkey")
                or ((bag.get("leaderboard") or {}).get("miner") or {}).get("hotkey")
                or (bag.get("rejection") or {}).get("hotkey")
                or (bag.get("history") or {}).get("hotkey")
                or ""
            )
            # Prefer active rejection; else latest history entry for timestamps only
            rejection_payload = bag.get("rejection")
            if not rejection_payload:
                hist = bag.get("rejection_history") or []
                if hist:
                    rejection_payload = hist[-1]

            row = merge_miner_row(
                task_id=tid,
                queue_task=bag.get("queue"),
                legacy=legacy,
                v1=bag.get("v1"),
                leaderboard_row=bag.get("leaderboard"),
                rejection=rejection_payload,
                weight=weights.get(hotkey),
                score_map=scores.get(hotkey),
            )
            # If this rejection was history-only, don't force rejected status again
            if bag.get("rejection") is None and rejection_payload and row.get("status") == "rejected":
                qstatus = (
                    (bag.get("queue") or {}).get("eval_status")
                    or (bag.get("queue") or {}).get("status")
                    or (bag.get("legacy") or {}).get("status")
                )
                if qstatus in {"done", "scored", "champion", "evaluated", "evaluating"}:
                    row["status"] = _normalize_eval_status(qstatus) or qstatus
                    row["reject_reason"] = None
                    # keep timestamp fields from history
            miners.append(row)

        def sort_key(m: dict) -> tuple:
            status_rank = {
                "champion": 0,
                "evaluated": 1,
                "done": 1,
                "scored": 1,
                "superseded": 2,
                "evaluating": 3,
                "pending": 4,
                "local": 5,
                "failed": 6,
                "eval_failed": 6,
                "rejected": 7,
                "unknown": 8,
            }.get(str(m.get("status")), 9)
            # Pending queue: sort by queue_position ascending when present
            qpos = m.get("queue_position")
            qpos_v = int(qpos) if isinstance(qpos, (int, float)) else 10_000
            score = m.get("avg_score")
            score_v = -float(score) if isinstance(score, (int, float)) else 1.0
            return (status_rank, qpos_v, score_v, m.get("submitted_at") or "")

        miners.sort(key=sort_key)

        status_counts: dict[str, int] = {}
        for m in miners:
            status_counts[m["status"]] = status_counts.get(m["status"], 0) + 1

        dataset = await get_dataset_meta(client, control)

        round_obj = (current or {}).get("round") or {}
        king_score = (round_obj.get("champion") or {}) if isinstance(round_obj, dict) else {}
        king_score_v = king_score.get("score")
        margin = _resolve_champion_margin(control, round_obj, leaderboard)
        challenge_bar = (king_score_v + margin) if isinstance(king_score_v, (int, float)) else None
        challenge = {
            "margin": margin,
            "king_score": king_score_v,
            "required_score": challenge_bar,
        }

        my_miner = load_my_miner()
        if my_miner.get("hotkey_ss58"):
            hk = my_miner["hotkey_ss58"]
            if not any(m.get("hotkey") == hk for m in miners):
                miners.insert(0, synthesize_my_miner_row(my_miner, challenge))
                status_counts["local"] = status_counts.get("local", 0) + 1

        # Match each miner hotkey → on-chain coldkey (same uid as model/HF row)
        try:
            from coldkey_map import attach_coldkeys

            await asyncio.to_thread(attach_coldkeys, miners)
        except Exception as e:
            # Dashboard must still load if chain sync is down
            for m in miners:
                m.setdefault("coldkey", None)
                m.setdefault("coldkey_short", None)
            print(f"[aggregator] coldkey attach skipped: {e}", flush=True)

        payload = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "upstream": settings.upstream_base,
            "health": health,
            "control": {
                "round": control.get("round"),
                "status": control.get("status"),
                "payment": control.get("payment"),
                "dataset": control.get("dataset"),
                "training": control.get("training"),
            },
            "competition_id": competition_id,
            "competition": competition_obj or None,
            "round": (current or {}).get("round"),
            "rounds": rounds,
            "benchmark_meta": meta,
            "queue_summary": (queue or {}).get("summary"),
            "benchmark_queue": bench_queue,
            "leaderboard": leaderboard,
            "rank": rank,
            "weights": weights,
            "scores": scores,
            "export": export,
            "rejections": rejections,
            "dataset": dataset,
            "challenge": challenge,
            "my_miner": my_miner or None,
            "stats": {
                "miner_rows": len(miners),
                "unique_hotkeys": len({m["hotkey"] for m in miners if m.get("hotkey")}),
                "submission_count_reported": ((current or {}).get("round") or {}).get("submission_count"),
                "status_counts": status_counts,
                "weights_assigned": len(weights),
                "rejection_total": (rejections or {}).get("total", len(rejection_list)),
            },
            "miners": miners,
        }
        return _cache_set(cache_key, payload)


async def get_miner_detail(task_id: str) -> dict:
    timeout = httpx.Timeout(settings.request_timeout)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        control = await _get(client, "/control.json") or {}
        api_key = control.get("public_key") or ""
        detail = await fetch_submission_detail(client, task_id, api_key)
        weights = await _get(client, "/api/weights", api_key=api_key) or {}
        hotkey = (detail.get("legacy") or {}).get("hotkey") or (
            (detail.get("v1") or {}).get("miner") or {}
        ).get("hotkey")
        history = None
        if hotkey:
            round_num = (detail.get("legacy") or {}).get("round_num") or 1
            history = await _get(
                client,
                f"/api/submission/history/{hotkey}/{round_num}",
                api_key=api_key,
            )
            miner = await _get(client, f"/api/miner/{hotkey}", api_key=api_key)
        else:
            miner = None
        row = merge_miner_row(
            task_id=task_id,
            legacy=detail.get("legacy"),
            v1=detail.get("v1"),
            weight=weights.get(hotkey) if hotkey else None,
        )
        try:
            from coldkey_map import attach_coldkeys

            await asyncio.to_thread(attach_coldkeys, [row])
        except Exception:
            row.setdefault("coldkey", None)
            row.setdefault("coldkey_short", None)
        return {
            "miner": row,
            "raw": detail,
            "history": history,
            "miner_endpoint": miner,
            "logs": row.get("logs") or [],
        }
