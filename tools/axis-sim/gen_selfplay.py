#!/usr/bin/env python3
"""
Success-filtered self-play: roll a policy server out in the calibrated sim under
the evaluator protocol and keep the episodes the checker accepts.

Labels are the policy's own executed actions, so training on a model's successes
anchors it to behaviour that already works (anti-forgetting), and a stronger
checkpoint's successes on weak tasks teach them to the next round (expert iteration).
Same .npz layout as gen_replays.py: image, state, actions, prompt.

    /data/axis-sim/.venv/bin/python tools/axis-sim/gen_selfplay.py --port 8010 --attempts 12 \
        --camera "$(cat cam.json)" --out /data/axis/gen/sp_base --tag base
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

SIM_TASKS = [22, 31, 33, 34, 35, 37, 40, 41, 42, 43, 46, 48, 49, 50, 51, 52, 53, 54, 55, 56]


def run_task(task_id: int, args: dict) -> dict:
    from axis_sim.env import MAX_STEPS, AxisEnv, Camera
    from eval_policy import _connect

    env = AxisEnv(task_id, camera=Camera(**args["camera"]))
    client = _connect(args["host"], args["port"])
    out = Path(args["out"]) / f"task{task_id}"
    out.mkdir(parents=True, exist_ok=True)
    kept = 0
    for k in range(args["attempts"]):
        obs = env.reset()
        imgs, states, acts = [], [], []
        ok, t = False, 0
        limit = args.get("max_steps") or MAX_STEPS
        while t < limit and not ok:
            chunk = np.asarray(client.infer({"observation/image": obs["image"], "observation/state": obs["state"],
                                             "prompt": obs["prompt"]})["actions"])[: args["replan"]]
            for a in chunk:
                imgs.append(obs["image"])
                states.append(obs["state"])
                acts.append(a)
                env.step(a)
                t += 1
                obs = env.obs()
                if env.success()["passed"]:
                    ok = True
                    break
                if t >= limit:
                    break
        if ok or args.get("keep_all"):
            np.savez_compressed(out / f"{args['tag']}_k{k:02d}.npz", image=np.stack(imgs),
                                state=np.stack(states).astype(np.float32), actions=np.stack(acts).astype(np.float32),
                                prompt=env.instruction)
            kept += 1
    env.renderer.close()
    return {"task_id": task_id, "instruction": env.instruction, "kept": kept, "tried": args["attempts"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, nargs="*", default=SIM_TASKS)
    ap.add_argument("--attempts", type=int, default=12)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--replan", type=int, default=10)
    ap.add_argument("--camera", type=json.loads, required=True)
    ap.add_argument("--tag", default="sp")
    ap.add_argument("--keep-all", action="store_true",
                    help="save every episode, not only successes — anchors/distillation for tasks whose success our "
                         "sim cannot judge (stove 44/57, prod-only task-46 behaviour)")
    ap.add_argument("--max-steps", type=int, default=None, help="cap recorded steps per episode")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    args = vars(a) | {"out": str(a.out)}
    from eval_policy import warm_up

    warm_up(a.host, a.port)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.starmap(run_task, [(t, args) for t in a.tasks])
    for r in sorted(res, key=lambda r: r["task_id"]):
        print(f"task {r['task_id']:>3} {r['instruction'][:40]:<40} kept {r['kept']}/{r['tried']}", flush=True)
    print(f"TOTAL kept {sum(r['kept'] for r in res)}/{sum(r['tried'] for r in res)} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
