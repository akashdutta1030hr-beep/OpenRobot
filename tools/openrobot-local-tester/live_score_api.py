#!/usr/bin/env python3
from __future__ import annotations

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from live_eval_score import build_payload, read_cache, write_cache

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/live-score")
def live():
    cached = read_cache(max_age_s=20.0)
    if cached is not None:
        return cached
    stale = read_cache(max_age_s=120.0)
    if stale is not None:
        return stale
    return write_cache(build_payload())


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "live-score"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=5679, log_level="warning")
