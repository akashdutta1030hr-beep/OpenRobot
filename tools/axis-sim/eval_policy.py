#!/usr/bin/env python3
"""
Closed-loop AXIS eval of an openpi policy server, following the evaluator protocol
(axis_historical_expansion_osmesa_120steps_replan10_v1): up to 120 control steps,
re-query the policy every 10 steps, one policy sample, success = checker passes
at any control step (the episode stops there).

Start a server first (openpi venv):
    cd /data/openpi-axis && .venv/bin/python scripts/serve_policy.py --port 8000 \
        policy:checkpoint --policy.config=pi05_axis_joint --policy.dir=<ckpt>

Then (sim venv):
    /data/axis-sim/.venv/bin/python tools/axis-sim/eval_policy.py --trials 5 --out /data/axis/evals/base.json

`--camera '{"pos":[...],"xyaxes":[...],"fovy":..}'` overrides camera0 for calibration;
`--pos-jitter 0.03` adds our own object-placement randomization (robustness probe).
Each task runs in its own process: OSMesa garbles renders when renderers coexist.
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

import os as _os

_os.environ.setdefault("MUJOCO_GL", "osmesa")
_os.environ.setdefault("LP_NUM_THREADS", "1")  # see axis_sim/env.py

sys.path.insert(0, str(Path(__file__).parent))

KITCHEN = [22, 31, 33, 34, 35, 37, 40, 41, 42, 43, 44, 46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57]
BASELINE_REF = {22: .45, 31: 0, 33: .95, 34: 0, 35: .95, 37: 0, 40: .2, 41: .85, 42: .2, 43: .45, 44: .7,
                46: .45, 48: .6, 49: .45, 50: .05, 51: 1, 52: 0, 53: .7, 54: .8, 55: 0, 56: .05, 57: .7}


def _connect(host: str, port: int, attempts: int = 30):
    """The openpi server runs inference on its event loop, so a handshake can time out
    while another worker's request (or the first JIT compile) is in flight."""
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    for i in range(attempts):
        try:
            return WebsocketClientPolicy(host=host, port=port)
        except TimeoutError:
            time.sleep(2 + i)
    raise TimeoutError(f"policy server {host}:{port} never completed a handshake")


def warm_up(host: str, port: int) -> None:
    client = _connect(host, port)
    client.infer({"observation/image": np.zeros((256, 256, 3), np.uint8),
                  "observation/state": np.zeros(9, np.float32), "prompt": "warm up"})


def run_task(task_id: int, args: dict) -> dict:
    from axis_sim.env import MAX_STEPS, AxisEnv, Camera

    cam = Camera(**args["camera"]) if args["camera"] else Camera()
    env = AxisEnv(task_id, camera=cam)
    client = _connect(args["host"], args["port"])
    rng = np.random.default_rng(args["seed"] + task_id)
    successes, steps_used, frames = [], [], []
    for trial in range(args["trials"]):
        obs = env.reset(rng=rng, pos_jitter=args["pos_jitter"])
        ok, t = False, 0
        limit = args.get("max_steps") or MAX_STEPS
        while t < limit and not ok:
            out = client.infer({"observation/image": obs["image"], "observation/state": obs["state"],
                                "prompt": obs["prompt"]})
            chunk = np.asarray(out["actions"])[: args["replan"]]
            for a in chunk:
                env.step(a)
                t += 1
                if trial == 0 and args["video_dir"]:
                    frames.append(env.image())
                if env.success()["passed"]:
                    ok = True
                    break
                if t >= limit:
                    break
            obs = env.obs()
        successes.append(ok)
        steps_used.append(t)
    if frames:
        try:
            import imageio

            Path(args["video_dir"]).mkdir(parents=True, exist_ok=True)
            imageio.mimsave(Path(args["video_dir"]) / f"task{task_id}_trial0.mp4", frames, fps=5)
        except Exception as e:  # noqa: BLE001 — a missing codec must not cost the scores
            print(f"task {task_id}: video not saved ({e})", flush=True)
    env.renderer.close()
    return {"task_id": task_id, "instruction": env.instruction, "success_rate": float(np.mean(successes)),
            "trials": len(successes), "mean_steps": float(np.mean(steps_used)),
            "success_steps": [st for st, ok in zip(steps_used, successes) if ok]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, nargs="*", default=KITCHEN)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--replan", type=int, default=10)
    ap.add_argument("--camera", type=json.loads, default=None)
    ap.add_argument("--pos-jitter", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None, help="diagnostic only: override the evaluator's 120-step limit")
    ap.add_argument("--workers", type=int, default=4, help="tasks evaluated concurrently (one server handles all)")
    ap.add_argument("--video-dir", default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    args = vars(a) | {"out": None}

    t0 = time.time()
    warm_up(a.host, a.port)
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        results = pool.starmap(run_task, [(t, args) for t in a.tasks])
    results.sort(key=lambda r: r["task_id"])
    for r in results:
        ref = BASELINE_REF.get(r["task_id"])
        print(f"task {r['task_id']:>3} {r['instruction'][:38]:<38} {r['success_rate']:.2f}"
              + (f"  (baseline ref {ref:.2f})" if ref is not None else ""), flush=True)
    mean = float(np.mean([r["success_rate"] for r in results]))
    ref_mean = np.mean([BASELINE_REF[r["task_id"]] for r in results if r["task_id"] in BASELINE_REF])
    print(f"MEAN {mean:.4f} over {len(results)} tasks (baseline ref mean on same tasks {ref_mean:.4f}); "
          f"{time.time() - t0:.0f}s")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"args": {k: v for k, v in args.items()}, "mean": mean, "results": results}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
