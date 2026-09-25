#!/usr/bin/env python3
"""
Generate success-filtered AXIS demos in the local sim, rendered from camera0.

Seeds are the evaluator's own recorded successes (baseline axis_vla_metadata.json,
32 replays per task). Each generated episode:

  * resamples a seed replay in time by `speed` (>1 = faster, via linear
    interpolation of the 9D targets) — the long drawer tasks' demos use 106-115 of
    the 120 allowed control steps, so a policy imitating them has no slack;
  * executes the targets with Gaussian arm noise (fingers untouched), while the
    *label* stays the clean target (DART-style: observations visit off-demo states,
    supervision says how to get back);
  * is kept only if the task checker passes; recording stops at the first success,
    like the evaluator.

Writes one .npz per kept episode: image (T,256,256,3) uint8, state (T,9), actions (T,9), prompt.

    /data/axis-sim/.venv/bin/python tools/axis-sim/gen_replays.py --per-seed 4 --out /data/axis/gen/v1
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

META = Path("/data/axis/pi05-axis-v0.2-all30-40p50/axis_vla_metadata.json")
KITCHEN = [22, 31, 33, 34, 35, 37, 40, 41, 42, 43, 44, 46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57]


def resample(targets: np.ndarray, speed: float) -> np.ndarray:
    if speed == 1.0:
        return targets
    n = max(2, int(round(len(targets) / speed)))
    src = np.linspace(0, len(targets) - 1, n)
    out = np.empty((n, targets.shape[1]))
    for j in range(targets.shape[1]):
        out[:, j] = np.interp(src, np.arange(len(targets)), targets[:, j])
    # Fingers are binary-ish commands; interpolating them would half-close the gripper.
    idx = np.clip(np.round(src).astype(int), 0, len(targets) - 1)
    out[:, :2] = targets[idx, :2]
    return out


def gen_task(task_id: int, seeds: list, args: dict) -> dict:
    from axis_sim.env import MAX_STEPS, AxisEnv, Camera

    env = AxisEnv(task_id, camera=Camera(**args["camera"]) if args["camera"] else Camera())
    rng = np.random.default_rng(args["seed"] * 1000 + task_id)
    out = Path(args["out"]) / f"task{task_id}"
    out.mkdir(parents=True, exist_ok=True)
    kept = tried = 0
    for si, rep in enumerate(seeds):
        base = np.asarray(rep["executed_targets"], dtype=np.float64)
        for k in range(args["per_seed"]):
            speed = float(rng.choice(args["speeds"]))
            noise = float(rng.choice(args["noise"]))
            clean = resample(base, speed)
            if len(clean) > MAX_STEPS:
                continue
            tried += 1
            obs = env.reset()
            imgs, states, labels = [], [], []
            ok = False
            for tgt in clean:
                imgs.append(obs["image"])
                states.append(obs["state"])
                labels.append(tgt)
                executed = tgt.copy()
                executed[2:] += rng.normal(0.0, noise, size=7)
                env.step(executed)
                obs = env.obs()
                if env.success()["passed"]:
                    ok = True
                    break
            if ok:
                np.savez_compressed(out / f"s{si:02d}_k{k}_sp{speed:.2f}_n{noise:.3f}.npz",
                                    image=np.stack(imgs), state=np.stack(states).astype(np.float32),
                                    actions=np.stack(labels).astype(np.float32), prompt=env.instruction)
                kept += 1
    env.renderer.close()
    return {"task_id": task_id, "instruction": env.instruction, "kept": kept, "tried": tried}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, nargs="*", default=KITCHEN)
    ap.add_argument("--per-seed", type=int, default=4, help="perturbed attempts per recorded seed replay")
    ap.add_argument("--speeds", type=float, nargs="*", default=[1.0, 1.15, 1.3])
    ap.add_argument("--noise", type=float, nargs="*", default=[0.0, 0.002, 0.005])
    ap.add_argument("--camera", type=json.loads, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed-npz", type=Path, nargs="*", default=None,
                    help="use successful episodes (.npz from gen_selfplay/gen_replays, dirs containing task<id>/) "
                         "as seeds instead of the evaluator's recorded replays — e.g. to speed up the policy's own style")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    args = vars(a) | {"out": str(a.out)}

    if a.seed_npz:
        seeds = {}
        for t in a.tasks:
            files = sorted(f for d in a.seed_npz for f in (d / f"task{t}").glob("*.npz"))
            seeds[t] = [{"executed_targets": np.load(f)["actions"].tolist()} for f in files]
            print(f"task {t}: {len(files)} seed episodes", flush=True)
    else:
        meta = json.loads(META.read_text())
        seeds = {s["metadata"]["task_id"]: s["metadata"]["replays"] for s in meta["sources"]}
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.starmap(gen_task, [(t, seeds[t], args) for t in a.tasks])
    for r in sorted(res, key=lambda r: r["task_id"]):
        print(f"task {r['task_id']:>3} {r['instruction'][:40]:<40} kept {r['kept']}/{r['tried']}", flush=True)
    print(f"TOTAL kept {sum(r['kept'] for r in res)}/{sum(r['tried'] for r in res)} in {time.time() - t0:.0f}s")
    (a.out / "gen_summary.json").write_text(json.dumps({"args": args, "results": res}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
