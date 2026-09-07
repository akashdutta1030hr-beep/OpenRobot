"""Resolve miner hotkey → coldkey SS58 via Bittensor metagraph (netuid 80).

Dashboard backend has no bittensor dep; we call openroboto-subnet's venv once
and cache the map on disk so /api/dashboard stays fast.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CACHE_PATH = Path("/root/OpenRobot/tools/openrobot-dashboard/backend/.cache/hotkey_coldkey.json")
SUBNET_PY = Path("/root/OpenRobot/openroboto-subnet/.venv/bin/python")
TTL_SECONDS = 900  # 15 minutes
SYNC_TIMEOUT_SECONDS = 90

_FETCH_SCRIPT = r"""
import json
import bittensor as bt

netuid = 80
network = "finney"
sub = bt.Subtensor(network=network)
meta = bt.Metagraph(netuid=netuid, network=network, sync=False)
meta.sync(subtensor=sub)
n = int(meta.n.item()) if hasattr(meta.n, "item") else int(meta.n)
out = {}
for i in range(n):
    hk = str(meta.hotkeys[i])
    ck = str(meta.coldkeys[i])
    if hk and ck:
        out[hk] = ck
print(json.dumps({"n": n, "map": out}))
"""


def _read_cache() -> dict[str, Any] | None:
    try:
        if not CACHE_PATH.is_file():
            return None
        data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("map"), dict):
            return None
        return data
    except Exception:
        return None


def _write_cache(mapping: dict[str, str], n: int) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fetched_at": time.time(),
        "netuid": 80,
        "network": "finney",
        "n": n,
        "map": mapping,
    }
    CACHE_PATH.write_text(json.dumps(payload), encoding="utf-8")


def _fetch_from_chain() -> dict[str, str]:
    if not SUBNET_PY.is_file():
        logger.warning("subnet python missing: %s", SUBNET_PY)
        return {}
    try:
        proc = subprocess.run(
            [str(SUBNET_PY), "-c", _FETCH_SCRIPT],
            capture_output=True,
            text=True,
            timeout=SYNC_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        logger.warning("metagraph coldkey sync timed out after %ss", SYNC_TIMEOUT_SECONDS)
        return {}
    except Exception as e:
        logger.warning("metagraph coldkey sync failed: %s", e)
        return {}
    if proc.returncode != 0:
        logger.warning("metagraph coldkey sync rc=%s stderr=%s", proc.returncode, (proc.stderr or "")[-400:])
        return {}
    line = (proc.stdout or "").strip().splitlines()
    if not line:
        return {}
    try:
        payload = json.loads(line[-1])
        mapping = {str(k): str(v) for k, v in (payload.get("map") or {}).items()}
        _write_cache(mapping, int(payload.get("n") or len(mapping)))
        logger.info("coldkey map refreshed: %s hotkeys", len(mapping))
        return mapping
    except Exception as e:
        logger.warning("bad coldkey map payload: %s", e)
        return {}


def load_hotkey_coldkey_map(*, force: bool = False) -> dict[str, str]:
    """Return hotkey_ss58 → coldkey_ss58. Uses disk cache within TTL."""
    cached = _read_cache()
    if cached and not force:
        age = time.time() - float(cached.get("fetched_at") or 0)
        if age < TTL_SECONDS and cached.get("map"):
            return {str(k): str(v) for k, v in cached["map"].items()}

    fresh = _fetch_from_chain()
    if fresh:
        return fresh
    # Fall back to stale cache if chain sync failed
    if cached and cached.get("map"):
        logger.warning("using stale coldkey cache (age may exceed TTL)")
        return {str(k): str(v) for k, v in cached["map"].items()}
    return {}


def attach_coldkeys(miners: list[dict[str, Any]], *, force: bool = False) -> dict[str, str]:
    """Mutate miner rows in-place with coldkey / coldkey_short. Returns the map used."""
    mapping = load_hotkey_coldkey_map(force=force)
    for m in miners:
        hk = (m.get("hotkey") or "").strip()
        ck = mapping.get(hk) if hk else None
        m["coldkey"] = ck
        m["coldkey_short"] = (ck[:12] + "…") if ck and len(ck) > 12 else ck
    return mapping
