#!/usr/bin/env python3
"""
DAgger-style handover data: the current policy plays the first k control steps (not recorded), then the
state-aware scripted expert finishes from wherever the policy left the scene; the expert segment
(image, state, expert label) is recorded and kept only if the checker passes within the evaluator's
120-step budget (prefix included). This teaches recovery from the policy's own typical states, which
clean from-reset expert demos cannot.

Needs a policy server (openpi, port --port). Same .npz layout as the other generators.

    /data/axis-sim/.venv/bin/python tools/axis-sim/gen_dagger.py --port 8300 --tasks 34 55 31 \
        --episodes 30 --camera "$(cat cam.json)" --out /var/lib/k0s/axis/gen/dagger_v1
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

from gen_expert import SPECS  # noqa: E402


class Stop(Exception):
    pass


def gen_task(task_id: int, worker: int, args: dict) -> dict:
    from axis_sim.env import MAX_STEPS, AxisEnv, Camera
    from axis_sim.expert import run_drawer_open, run_drawer_place
    from eval_policy import _connect

    obj, cab, lvl = SPECS[task_id]
    env = AxisEnv(task_id, camera=Camera(**args["camera"]))
    client = _connect(args["host"], args["port"])
    rng = np.random.default_rng(args["seed"] * 7919 + task_id * 131 + worker)
    out = Path(args["out"]) / f"task{task_id}"
    out.mkdir(parents=True, exist_ok=True)
    kept = tried = 0
    for ep in range(args["episodes"]):
        k = int(rng.choice(args["handover"]))
        obs = env.reset()
        t, done = 0, False
        while t < k and not done:  # policy prefix, evaluator protocol (replan every 10)
            chunk = np.asarray(client.infer({"observation/image": obs["image"], "observation/state": obs["state"],
                                             "prompt": obs["prompt"]})["actions"])[:10]
            for a in chunk:
                env.step(a)
                t += 1
                if env.success()["passed"]:
                    done = True
                    break
                if t >= k:
                    break
            obs = env.obs()
        if done:
            continue  # the policy already solved it: nothing for the expert to teach here
        tried += 1
        imgs, states, labels = [], [], []
        budget = MAX_STEPS - t

        def record(tgt):
            if env.success()["passed"] or len(labels) >= budget:
                raise Stop
            o = env.obs()
            imgs.append(o["image"])
            states.append(o["state"])
            labels.append(np.asarray(tgt, dtype=np.float32))

        try:
            if obj is None:
                run_drawer_open(env, cab, lvl, record=record, noise_std=0.002, rng=rng)
            else:
                run_drawer_place(env, obj, cab, lvl, record=record, noise_std=0.002, rng=rng)
        except Stop:
            pass
        except Exception as e:  # noqa: BLE001
            print(f"task {task_id} ep {ep}: {type(e).__name__}: {e}", flush=True)
            continue
        if env.success()["passed"] and labels:
            np.savez_compressed(out / f"w{worker}_e{ep:03d}_k{k}.npz", image=np.stack(imgs),
                                state=np.stack(states).astype(np.float32), actions=np.stack(labels),
                                prompt=env.instruction)
            kept += 1
    env.renderer.close()
    return {"task_id": task_id, "kept": kept, "tried": tried}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, nargs="+", default=[34, 55, 31])
    ap.add_argument("--episodes", type=int, default=30, help="per worker per task")
    ap.add_argument("--workers-per-task", type=int, default=2)
    ap.add_argument("--handover", type=int, nargs="*", default=[10, 20, 30, 40, 50, 60])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8300)
    ap.add_argument("--camera", type=json.loads, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    args = vars(a) | {"out": str(a.out)}
    from eval_policy import warm_up

    warm_up(a.host, a.port)
    jobs = [(t, w, args) for t in a.tasks for w in range(a.workers_per_task)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        res = pool.starmap(gen_task, jobs)
    for t in a.tasks:
        print(f"task {t:>3}: kept {sum(r['kept'] for r in res if r['task_id'] == t)}/"
              f"{sum(r['tried'] for r in res if r['task_id'] == t)} handovers", flush=True)
    print(f"TOTAL kept {sum(r['kept'] for r in res)} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
