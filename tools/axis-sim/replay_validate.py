#!/usr/bin/env python3
"""
Validate the local AXIS sim against the evaluator's own recorded replays.

The baseline checkpoint's axis_vla_metadata.json holds, per task, 32 replays that
the *evaluator* judged successful: the executed 9D joint targets (one per 0.2 s
control step) and the checker's output at the end. Replaying the targets here
must (a) succeed and (b) reproduce the checker's numbers. Any gap points at the
scene, the initial state, control timing, or a checker's semantics.

    /data/axis-sim/.venv/bin/python tools/axis-sim/replay_validate.py [--tasks 22 40] [--replays 4]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from axis_sim.env import AxisEnv  # noqa: E402

META = Path("/data/axis/pi05-axis-v0.2-all30-40p50/axis_vla_metadata.json")
NUMERIC = ("local_position", "position", "dz", "xy_distance", "value")


def leaves(res: dict):
    yield res
    for s in res.get("sub_results", []):
        yield from leaves(s)


def numeric_gap(ours: dict, ref: dict) -> float | None:
    gaps = []
    for a, b in zip(leaves(ours), leaves(ref)):
        for k in NUMERIC:
            if k in a and k in b:
                gaps.append(float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k])))))
    return max(gaps) if gaps else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, nargs="*")
    ap.add_argument("--replays", type=int, default=4)
    args = ap.parse_args()

    meta = json.loads(META.read_text())
    by_task = {s["metadata"]["task_id"]: s["metadata"]["replays"] for s in meta["sources"]}
    tasks = args.tasks or sorted(t for t in by_task if t < 500)
    total_ok = total = 0
    for tid in tasks:
        env = AxisEnv(tid, camera=None, render=False)
        ok_end = ok_any = 0
        gaps = []
        for rep in by_task[tid][: args.replays]:
            env.reset()
            hit = False
            for tgt in rep["executed_targets"]:
                env.step(np.asarray(tgt))
                hit |= env.success()["passed"]
            res = env.success()
            ok_end += res["passed"]
            ok_any += hit
            g = numeric_gap(res, rep["checker"])
            if g is not None:
                gaps.append(g)
        n = min(args.replays, len(by_task[tid]))
        total_ok += ok_end
        total += n
        gap = f"max |Δchecker| {max(gaps):.4f}" if gaps else ""
        print(f"task {tid:>3} {env.instruction[:40]:<40} end {ok_end}/{n}  any {ok_any}/{n}  {gap}", flush=True)
    print(f"TOTAL end-success {total_ok}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
