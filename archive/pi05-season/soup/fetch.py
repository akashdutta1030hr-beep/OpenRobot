#!/usr/bin/env python3
"""
fetch.py — download candidate checkpoints at pinned revisions into soup/models/<tag>.

Revisions matter here: soup/candidates.json pins the exact commit each score was
measured against, and 0xjulius/pi05-3cYofFKyNaP2 carries six distinct model
uploads under one repo. Resolving to `main` would silently collapse them.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path("/root/OpenRobot/soup")
MODELS = ROOT / "models"


def load_plan(phases: set[int]) -> list[dict]:
    plan = json.loads((ROOT / "candidates.json").read_text())
    return [c for c in plan["candidates"] if c.get("phase", 99) in phases]


def fetch_one(cand: dict, *, retries: int = 4) -> dict:
    from huggingface_hub import snapshot_download

    tag = cand["tag"]
    dest = MODELS / tag
    marker = dest / ".fetch_complete"
    if marker.exists():
        print(f"[skip] {tag} already complete", flush=True)
        return {"tag": tag, "status": "cached", "dir": str(dest)}

    dest.mkdir(parents=True, exist_ok=True)
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            snapshot_download(
                repo_id=cand["hf_repo"],
                revision=cand["revision"],
                local_dir=str(dest),
                # The eval harness rejects git-lfs pointer files, so we need real
                # blobs on disk rather than symlinks into a shared blob cache.
                max_workers=8,
            )
            dt = time.time() - t0
            size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
            marker.write_text(json.dumps({"revision": cand["revision"], "seconds": round(dt, 1)}))
            print(f"[ok]   {tag}  {size / 1e9:.2f} GB in {dt / 60:.1f} min", flush=True)
            return {"tag": tag, "status": "ok", "dir": str(dest), "bytes": size}
        except Exception as exc:  # noqa: BLE001 - report and retry any transport error
            last = exc
            print(f"[warn] {tag} attempt {attempt}/{retries}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(min(30 * attempt, 120))
    print(f"[FAIL] {tag}: {last}", flush=True)
    return {"tag": tag, "status": "failed", "error": str(last)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="1", help="comma-separated phases from candidates.json")
    args = ap.parse_args()
    phases = {int(x) for x in args.phases.split(",") if x.strip()}

    plan = load_plan(phases)
    print(f"fetching {len(plan)} checkpoint(s): {', '.join(c['tag'] for c in plan)}", flush=True)
    results = [fetch_one(c) for c in plan]
    (ROOT / f"fetch_results_p{'-'.join(map(str, sorted(phases)))}.json").write_text(
        json.dumps(results, indent=2)
    )
    return 0 if all(r["status"] != "failed" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
