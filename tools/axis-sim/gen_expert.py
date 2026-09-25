#!/usr/bin/env python3
"""
Scripted-expert demonstrations for the long drawer tasks, rendered from camera0.

Each episode runs axis_sim.expert.run_drawer_place with DART noise on the executed arm targets (labels
stay the expert's clean targets) and a few mm of jitter on the hook/grasp/place points, records
(image, state, label) before every control step, and keeps the episode only if the task checker passes
— stopping at the first success, like the evaluator. Same .npz layout as gen_replays.py / gen_selfplay.py.

    /data/axis-sim/.venv/bin/python tools/axis-sim/gen_expert.py --tasks 34 52 55 --episodes 60 \
        --camera "$(cat cam.json)" --out /var/lib/k0s/axis/gen/expert_v1
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("LP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).parent))

SPECS = {  # task -> (object or None for open-only, cabinet, drawer level)
    31: (None, "wooden_cabinet", "bottom"),
    34: ("akita_black_bowl", "wooden_cabinet", "top"),
    37: ("akita_black_bowl", "wooden_cabinet", "top"),
    52: ("akita_black_bowl", "wooden_cabinet", "top"),
    55: ("ketchup", "white_cabinet", "top"),
}


class Stop(Exception):
    pass


def gen_task(task_id: int, worker: int, args: dict) -> dict:
    from axis_sim.env import MAX_STEPS, AxisEnv, Camera
    from axis_sim.expert import run_drawer_open, run_drawer_place

    obj, cab, lvl = SPECS[task_id]
    env = AxisEnv(task_id, camera=Camera(**args["camera"]))
    rng = np.random.default_rng(args["seed"] * 10007 + task_id * 101 + worker)
    out = Path(args["out"]) / f"task{task_id}"
    out.mkdir(parents=True, exist_ok=True)
    kept = 0
    for k in range(args["episodes"]):
        env.reset()
        imgs, states, labels = [], [], []

        def record(t):
            if env.success()["passed"]:
                raise Stop
            if len(labels) >= MAX_STEPS:
                raise Stop
            o = env.obs()
            imgs.append(o["image"])
            states.append(o["state"])
            labels.append(np.asarray(t, dtype=np.float32))

        noise = float(rng.choice(args["noise"]))
        try:
            if obj is None:
                run_drawer_open(env, cab, lvl, record=record, noise_std=noise, jitter=args["jitter"], rng=rng)
            else:
                run_drawer_place(env, obj, cab, lvl, record=record, noise_std=noise, jitter=args["jitter"], rng=rng)
        except Stop:
            pass
        except Exception as e:  # noqa: BLE001 — a failed IK/plan is just a failed episode
            print(f"task {task_id} ep {k}: {type(e).__name__}: {e}", flush=True)
            continue
        if env.success()["passed"] and len(labels) <= MAX_STEPS:
            np.savez_compressed(out / f"w{worker}_k{k:03d}_n{noise:.3f}.npz", image=np.stack(imgs),
                                state=np.stack(states).astype(np.float32), actions=np.stack(labels),
                                prompt=env.instruction)
            kept += 1
    env.renderer.close()
    return {"task_id": task_id, "worker": worker, "kept": kept, "tried": args["episodes"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, nargs="+", default=[34, 52, 55])
    ap.add_argument("--episodes", type=int, default=40, help="attempts per worker per task")
    ap.add_argument("--workers-per-task", type=int, default=3)
    ap.add_argument("--noise", type=float, nargs="*", default=[0.0, 0.003, 0.006])
    ap.add_argument("--jitter", type=float, default=0.004)
    ap.add_argument("--camera", type=json.loads, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    args = vars(a) | {"out": str(a.out)}
    jobs = [(t, w, args) for t in a.tasks for w in range(a.workers_per_task)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        res = pool.starmap(gen_task, jobs)
    for t in a.tasks:
        kept = sum(r["kept"] for r in res if r["task_id"] == t)
        tried = sum(r["tried"] for r in res if r["task_id"] == t)
        print(f"task {t:>3}: kept {kept}/{tried}", flush=True)
    print(f"TOTAL kept {sum(r['kept'] for r in res)}/{sum(r['tried'] for r in res)} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
