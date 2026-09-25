#!/usr/bin/env python3
"""
Render camera0 candidates along the evaluator's recorded replays (sim venv).

The baseline checkpoint was trained on exactly these replays, rendered from the
evaluator's (private) camera0. So the candidate under which the baseline best
predicts the recorded next targets is our estimate of camera0; `camera_score.py`
(openpi venv) does the scoring. One physics rollout per replay renders every
candidate, so the cost is dominated by rendering.

    /data/axis-sim/.venv/bin/python tools/axis-sim/camera_probe.py --grid coarse --out /data/axis/camprobe/coarse
"""

import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

import os as _os

_os.environ.setdefault("MUJOCO_GL", "osmesa")
_os.environ.setdefault("LP_NUM_THREADS", "1")  # see axis_sim/env.py

os.environ.setdefault("MUJOCO_GL", "osmesa")  # before any mujoco import, incl. spawned workers
sys.path.insert(0, str(Path(__file__).parent))

META = Path("/data/axis/pi05-axis-v0.2-all30-40p50/axis_vla_metadata.json")
# Tasks the baseline solves often on prod (>= 0.45): the policy "knows" these views best.
PROBE_TASKS = [22, 33, 35, 41, 44, 48, 51, 53, 54, 57]
CHUNK = 5  # compare the first CHUNK predicted actions with the recorded targets


def look_at_camera(pos, target, fovy):
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return {"pos": tuple(pos.round(5)), "xyaxes": tuple(np.concatenate([right, up]).round(6)), "fovy": float(fovy)}


def spherical(target, dist, az_deg, el_deg, fovy):
    az, el = np.radians(az_deg), np.radians(el_deg)
    t = np.asarray(target, float)
    pos = t + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    cam = look_at_camera(pos, t, fovy)
    cam["param"] = {"target": list(target), "dist": dist, "az": az_deg, "el": el_deg, "fovy": fovy}
    return cam


def grid(name: str, around: dict | None = None) -> list[dict]:
    if name == "coarse":
        targets = [(0.0, 0.0, 0.0), (0.45, 0.0, 0.1), (0.7, 0.0, 0.2)]
        return [spherical(t, d, az, el, 45.0) for t, d, az, el in itertools.product(
            targets, (1.2, 1.8, 2.6), (0, 30, -30, 60, -60, 90, -90, 180), (15, 35, 55, 75))]
    if name == "fine" and around:
        p = around
        return [spherical((p["target"][0] + dx, p["target"][1] + dy, p["target"][2]), p["dist"] * dm, p["az"] + da,
                          p["el"] + de, p["fovy"] + df)
                for dx, dy, dm, da, de, df in itertools.product((-0.15, 0, 0.15), (-0.15, 0, 0.15), (0.85, 1, 1.15),
                                                                (-10, 0, 10), (-8, 0, 8), (-8, 0, 8))]
    if name.endswith(".json"):
        return [spherical(c["target"], c["dist"], c["az"], c["el"], c["fovy"]) for c in json.loads(Path(name).read_text())]
    raise ValueError(name)


def probe_task(task_id: int, replays: list, cams: list, args: dict) -> str:
    import mujoco

    from axis_sim.env import AxisEnv, Camera

    env = AxisEnv(task_id, camera=Camera())  # compiled with one camera0 slot, repositioned per candidate
    m, d = env.model, env.data
    cid = env.cam_id
    samples = {"image": [], "state": [], "target": [], "prompt": env.instruction}
    for rep in replays[: args["replays"]]:
        tg = np.asarray(rep["executed_targets"], dtype=np.float64)
        env.reset()
        for t in range(len(tg)):
            if t % args["every"] == 0 and t + CHUNK <= len(tg):
                imgs = []
                for c in cams:
                    m.cam_pos[cid] = c["pos"]
                    xy = np.asarray(c["xyaxes"]).reshape(2, 3)
                    z = np.cross(xy[0], xy[1])
                    mat = np.stack([xy[0], xy[1], z], axis=1)  # columns = camera x, y, z in world
                    q = np.zeros(4)
                    mujoco.mju_mat2Quat(q, mat.flatten())
                    m.cam_quat[cid] = q
                    m.cam_fovy[cid] = c["fovy"]
                    mujoco.mj_camlight(m, d)  # cam_xpos/xmat are derived; without this every view is the last one
                    imgs.append(env.image())
                samples["image"].append(np.stack(imgs))
                samples["state"].append(env.state().astype(np.float32))
                samples["target"].append(tg[t:t + CHUNK].astype(np.float32))
            env.step(tg[t])
    env.renderer.close()
    out = Path(args["out"]) / f"task{task_id}.npz"
    np.savez_compressed(out, image=np.stack(samples["image"]), state=np.stack(samples["state"]),
                        target=np.stack(samples["target"]), prompt=samples["prompt"])
    return str(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="coarse")
    ap.add_argument("--around", type=json.loads, default=None, help="param dict of the best coarse candidate")
    ap.add_argument("--tasks", type=int, nargs="*", default=PROBE_TASKS)
    ap.add_argument("--replays", type=int, default=2)
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cams = grid(a.grid, a.around)
    if not a.grid.endswith(".json"):
        cams.insert(0, {"pos": (1.5, -1.5, 1.5), "xyaxes": (0.70710678, 0.70710678, 0.0, -0.40824829, 0.40824829, 0.81649658),
                        "fovy": 47.168554, "param": {"name": "task22_camera0_custom"}})
    (a.out / "cameras.json").write_text(json.dumps(cams, indent=1))
    meta = json.loads(META.read_text())
    reps = {s["metadata"]["task_id"]: s["metadata"]["replays"] for s in meta["sources"]}
    args = vars(a) | {"out": str(a.out)}
    with mp.get_context("spawn").Pool(a.workers) as pool:
        outs = pool.starmap(probe_task, [(t, reps[t], cams, args) for t in a.tasks])
    print(f"{len(cams)} cameras × {len(outs)} tasks → {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
