from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from aggregator import build_dashboard, get_miner_detail
from config import settings

app = FastAPI(
    title="OpenRobot Dashboard API",
    version="1.0.0",
    description="Local mining dashboard aggregating public OpenRoboto subnet APIs.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "OpenRobot Dashboard", "ports": {"api": 8897, "ui": 5297}}


@app.get("/api/dashboard")
async def dashboard(force: bool = Query(False, description="Bypass short cache")):
    try:
        return await build_dashboard(force=force)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Upstream aggregation failed: {exc}") from exc


@app.get("/api/miners/{task_id}")
async def miner_detail(task_id: str):
    try:
        return await get_miner_detail(task_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/api/proxy/score/{task_id}")
async def proxy_score(task_id: str):
    data = await get_miner_detail(task_id)
    return {
        "env_scores": data["miner"].get("env_scores"),
        "avg_score": data["miner"].get("avg_score"),
        "logs": data.get("logs"),
        "audit": data["miner"].get("audit"),
        "raw_result": (data.get("raw") or {}).get("legacy", {}).get("result"),
    }
