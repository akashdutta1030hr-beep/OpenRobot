#!/usr/bin/env python3
"""
Pack gen_replays.py episodes (.npz) into a LeRobot dataset for the `pi05_axis_joint`
config (keys image / state / actions, task string -> prompt, 5 Hz = the evaluator's
control rate, so action_horizon=10 covers exactly one replan window).

Runs in the openpi venv (it has lerobot):
    HF_LEROBOT_HOME=/data/axis/lerobot /data/openpi-axis/.venv/bin/python \
        tools/axis-train/npz_to_lerobot.py --src /data/axis/gen/v1 --repo-id local/axis_c6_v1

`--balance` caps episodes per task so no task dominates (equal-task weighting was
the baseline's sampling rule).
"""

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

FPS = 5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, nargs="+", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--balance", type=int, default=0, help="max episodes per task (0 = keep all)")
    ap.add_argument("--oversample", default="", help="repeat a task's episodes, e.g. 34:3,55:2 (after --balance)")
    ap.add_argument("--frames-per-task", type=int, default=0,
                    help="equal-frame weighting (the baseline's rule): draw episodes per task, repeating if needed, "
                         "until each task has ~this many frames. Overrides --balance/--oversample. "
                         "Task weights can still be tilted with --frame-weight 34:1.5,...")
    ap.add_argument("--frame-weight", default="", help="multiply a task's frame budget, e.g. 34:1.5,55:1.5")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    by_task = defaultdict(list)
    for src in a.src:
        for f in sorted(src.glob("task*/*.npz")):
            by_task[f.parent.name].append(f)
    rng = random.Random(a.seed)
    repeat = {f"task{k}": int(v) for k, v in (kv.split(":") for kv in a.oversample.split(",") if kv)}
    fweight = {f"task{k}": float(v) for k, v in (kv.split(":") for kv in a.frame_weight.split(",") if kv)}
    files = []
    for task, fs in sorted(by_task.items()):
        rng.shuffle(fs)
        if a.frames_per_task:
            budget = a.frames_per_task * fweight.get(task, 1.0)
            lens = {f: len(np.load(f)["actions"]) for f in fs}
            picked, frames, i = [], 0, 0
            while frames < budget and fs:
                f = fs[i % len(fs)]
                picked.append(f)
                frames += lens[f]
                i += 1
            files += picked
            print(f"{task}: {len(picked)} episodes ({len(fs)} unique), {frames} frames")
            continue
        kept = fs[: a.balance] if a.balance else fs
        files += kept * repeat.get(task, 1)
        print(f"{task}: {len(kept)} episodes" + (f" x{repeat[task]}" if task in repeat else ""))
    rng.shuffle(files)

    out = HF_LEROBOT_HOME / a.repo_id
    if out.exists():
        shutil.rmtree(out)
    ds = LeRobotDataset.create(
        repo_id=a.repo_id,
        robot_type="franka",
        fps=FPS,
        features={
            "image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": (9,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (9,), "names": ["actions"]},
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )
    frames = 0
    for f in files:
        ep = np.load(f)
        prompt = str(ep["prompt"])
        for img, st, act in zip(ep["image"], ep["state"], ep["actions"]):
            ds.add_frame({"image": img, "state": st, "actions": act, "task": prompt})
            frames += 1
        ds.save_episode()
    print(f"wrote {len(files)} episodes / {frames} frames to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
