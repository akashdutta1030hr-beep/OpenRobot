#!/usr/bin/env python3
"""
oracle_hybrid_demos.py — king grasps, oracle places. Correct demos on the swap layouts.

Why hybrid
----------
LIBERO-Pro's swap perturbation moves plate_1, the PLACEMENT TARGET. For
libero_spatial_swap task 3 the BDDL init goes from

    (On plate_1 main_table_plate_region)      plate at y = +0.20
to  (On plate_1 main_table_cabinet_region)    plate at y = -0.27

while `(On akita_black_bowl_1 cookies_1)` is byte-identical. The pick is untouched.
The king grasps the bowl at the same 93-96% it manages on the unperturbed suite, then
places it where the plate used to be -- which the swap filled with a wooden cabinet.

So the defect is entirely in the placement, and only the placement needs repairing.
That matters because scripting the GRASP is the hard part: the akita bowl's rim is a
9.4 cm-diameter ring (geoms g17-g23 at radius 0.047) and the Panda gripper opens to
8 cm, so it cannot straddle the bowl -- it has to clamp a 2.6 mm rim wall. Letting the
king do what it already does well removes that problem entirely.

The placement motion is verified reachable: free-space, the arm tracks to the plate to
within 2.4 mm and holds.

Two controller facts this depends on (both measured, see oracle_repair_demos.py):
  * OSC_POSE moves ~0.025 m/step, not the 0.05 m the delta cap implies -- the arm's
    inertia sets the pace inside a 50 ms control cycle.
  * It settles ~2.5 cm short of target and stops, because the commanded delta shrinks
    with the error. Phases therefore end on a stall detector, not a tight tolerance.

Output matches grpo_collect_groups.py (ep_*.npz + groups_*.jsonl with reward 1.0), so
grpo_build_dataset.py ingests oracle and frontier episodes together unchanged.

Example:
  PYTHONPATH=<LIBERO-PRO> LIBERO_CONFIG_PATH=<cfg> MUJOCO_GL=egl \\
  <libero venv>/bin/python oracle_hybrid_demos.py \\
      --host 127.0.0.1 --port 9000 \\
      --suites libero_spatial_swap --task-ids 3,6 --episodes 20 --init-offset 10
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path("/root/OpenRobot")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "openroboto-evaluation" / "libero_eval"))

from openpi_client import websocket_client_policy as _wcp  # noqa: E402

from oracle_repair_demos import (  # noqa: E402
    DUMMY_ACTION,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    LIBERO_ENV_RESOLUTION,
    body_pos,
    get_env,
    make_frame,
    move_action,
)

from libero.libero import benchmark  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--suites", default="libero_spatial_swap")
    p.add_argument("--task-ids", default="", help="Comma-separated task ids (default: all)")
    p.add_argument("--episodes", type=int, default=20, help="Init states per task")
    p.add_argument("--init-offset", type=int, default=10, help="First init-state index (keeps the gate held out)")
    p.add_argument("--out-dir", default=str(ROOT / "tmp" / "oracle_demos"))
    p.add_argument("--shard-tag", default="")
    p.add_argument("--advantage", type=float, default=2.0, help="Drives copy count in grpo_build_dataset.py")
    p.add_argument("--resize-size", type=int, default=224)
    p.add_argument("--replan-steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--settle-steps", type=int, default=15)

    g = p.add_argument_group("handover")
    g.add_argument("--king-steps", type=int, default=200, help="Steps the king gets to achieve a grasp")
    g.add_argument("--grasp-lift", type=float, default=0.045, help="Object rise that counts as a confirmed grasp")
    g.add_argument("--max-demo-steps", type=int, default=210,
                   help="Discard longer demos: libero_spatial eval allows 220 steps")

    g2 = p.add_argument_group("scripted placement")
    g2.add_argument("--place-dz", type=float, default=0.06, help="Release height above the target body origin")
    g2.add_argument("--carry-h", type=float, default=0.18, help="Clearance height while traversing")
    g2.add_argument("--pos-tol", type=float, default=0.022)
    g2.add_argument("--xy-tol", type=float, default=0.028)
    g2.add_argument("--stall-steps", type=int, default=10)
    g2.add_argument("--stall-eps", type=float, default=0.0015)
    g2.add_argument("--grip-steps", type=int, default=12)
    g2.add_argument("--speed", type=float, default=1.0)
    g2.add_argument("--debug", action="store_true")
    return p.parse_args()


def king_until_grasp(env, client, obs, prompt, pick_obj, z0, args):
    """Let the policy drive until it has lifted the object. Returns (grasped, frames, obs)."""
    frames = []
    plan = collections.deque()
    for _ in range(args.king_steps):
        if not plan:
            element = {
                "observation/image": None,
                "observation/wrist_image": None,
                "observation/state": None,
                "prompt": prompt,
            }
            f = make_frame(obs, [0.0] * 7, prompt, args.resize_size)
            element["observation/image"] = f["image"]
            element["observation/wrist_image"] = f["wrist_image"]
            element["observation/state"] = f["state"]
            chunk = client.infer(element)["actions"]
            plan.extend(chunk[: args.replan_steps])
        action = np.asarray(plan.popleft(), dtype=np.float32)
        frames.append(make_frame(obs, action, prompt, args.resize_size))
        obs, _, done, _ = env.step(action.tolist())
        if done:
            # The king solved it unaided; nothing for the oracle to repair.
            return True, frames, obs
        if body_pos(env, pick_obj)[2] > z0 + args.grasp_lift:
            return True, frames, obs
    return False, frames, obs


def scripted_place(env, obs, frames, prompt, place_obj, offset_xy, args):
    """Carry to the target's ACTUAL pose and release. Returns (success, frames, obs)."""
    phase, phase_steps, grip_hold = "TRANSPORT", 0, 0
    best_err, stalled = float("inf"), 0
    budget = {"TRANSPORT": 110, "PLACE": 70, "RELEASE": args.grip_steps, "RETREAT": 20}

    def advance(nxt):
        nonlocal phase, phase_steps, grip_hold, best_err, stalled
        phase, phase_steps, grip_hold, best_err, stalled = nxt, 0, 0, float("inf"), 0

    while len(frames) < args.max_demo_steps + 40:
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        tgt = body_pos(env, place_obj)
        err = None

        if phase == "TRANSPORT":
            # Stay above release height so the carried object clears whatever the swap
            # moved into the path (for spatial t3, a wooden cabinet).
            target = np.array([tgt[0] + offset_xy[0], tgt[1] + offset_xy[1], max(eef[2], tgt[2] + args.place_dz + args.carry_h)])
            grip = GRIPPER_CLOSE
            err = np.linalg.norm(eef[:2] - target[:2]) - args.xy_tol
            if err <= 0:
                advance("PLACE")
        elif phase == "PLACE":
            target = np.array([tgt[0] + offset_xy[0], tgt[1] + offset_xy[1], tgt[2] + args.place_dz])
            grip = GRIPPER_CLOSE
            err = abs(eef[2] - target[2]) - args.pos_tol
            if err <= 0:
                advance("RELEASE")
        elif phase == "RELEASE":
            target = eef
            grip = GRIPPER_OPEN
            grip_hold += 1
            if grip_hold >= args.grip_steps:
                advance("RETREAT")
        else:  # RETREAT
            target = np.array([eef[0], eef[1], eef[2] + 0.10])
            grip = GRIPPER_OPEN

        action = move_action(eef, target, args.speed, grip)
        frames.append(make_frame(obs, action, prompt, args.resize_size))
        obs, _, done, _ = env.step(action)

        if err is not None:
            if err < best_err - args.stall_eps:
                best_err, stalled = err, 0
            else:
                stalled += 1
            if stalled >= args.stall_steps:
                nxt = {"TRANSPORT": "PLACE", "PLACE": "RELEASE"}[phase]
                if args.debug:
                    logging.info("    %s stalled at err=%.4f -> %s", phase, err, nxt)
                advance(nxt)

        phase_steps += 1
        if phase in budget and phase_steps > budget[phase]:
            if args.debug:
                logging.info("    phase %s exceeded budget", phase)
            return bool(env.check_success()), frames, obs
        if done or env.check_success():
            return True, frames, obs

    return bool(env.check_success()), frames, obs


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.shard_tag.strip()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    want = {int(t) for t in args.task_ids.split(",") if t.strip()} or None

    client = _wcp.WebsocketClientPolicy(args.host, args.port)
    groups_path = out_dir / (f"groups_oracle_{tag}.jsonl" if tag else "groups_oracle.jsonl")
    bench = benchmark.get_benchmark_dict()
    ep_idx = n_try = n_grasp = n_ok = 0
    per_task = {}

    with groups_path.open("w") as gf:
        for suite_name in suites:
            suite = bench[suite_name]()
            for task_id in range(suite.n_tasks):
                if want is not None and task_id not in want:
                    continue
                task = suite.get_task(task_id)
                inits = suite.get_task_init_states(task_id)
                env = get_env(task, LIBERO_ENV_RESOLUTION, args.seed)
                prompt = str(env.language_instruction)
                interest = list(env.obj_of_interest)
                if len(interest) < 2:
                    logging.warning("[%s/t%02d] need 2 objects of interest, got %s", suite_name, task_id, interest)
                    env.close()
                    continue
                pick_obj, place_obj = interest[0], interest[1]
                offset = min(args.init_offset, max(0, len(inits) - 1))
                n = min(args.episodes, len(inits) - offset)
                logging.info("[%s/t%02d] %r pick=%s place=%s init %d..%d",
                             suite_name, task_id, prompt[:55], pick_obj, place_obj, offset, offset + n - 1)

                ok_here = grasp_here = 0
                for i in range(n):
                    n_try += 1
                    env.reset()
                    obs = env.set_init_state(inits[offset + i])
                    for _ in range(args.settle_steps):
                        obs, _, _, _ = env.step(DUMMY_ACTION)
                    p0 = body_pos(env, pick_obj)
                    if p0[2] < 0.5 or abs(p0[1]) > 0.8:
                        logging.info("  init%02d -> object never settled", offset + i)
                        continue

                    grasped, frames, obs = king_until_grasp(env, client, obs, prompt, pick_obj, p0[2], args)
                    if not grasped:
                        logging.info("  init%02d -> no grasp in %d steps", offset + i, args.king_steps)
                        continue
                    grasp_here += 1
                    n_grasp += 1

                    # Compute relative horizontal offset between gripper and picked object at grasp time
                    grasp_eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                    grasp_bowl_pos = body_pos(env, pick_obj)
                    offset_xy = grasp_eef_pos[:2] - grasp_bowl_pos[:2]

                    ok, frames, obs = scripted_place(env, obs, frames, prompt, place_obj, offset_xy, args)
                    if not ok:
                        # Where the object actually ended up vs where it had to go: a
                        # near-miss means tune --place-dz, a wild miss means the grasp
                        # was on the wrong object.
                        pf, tf = body_pos(env, pick_obj), body_pos(env, place_obj)
                        logging.info("  init%02d -> grasped but place failed (%d steps) "
                                     "obj=%s target=%s dxy=%.3f dz=%+.3f",
                                     offset + i, len(frames), np.round(pf, 3), np.round(tf, 3),
                                     float(np.linalg.norm(pf[:2] - tf[:2])), float(pf[2] - tf[2]))
                        continue
                    if len(frames) > args.max_demo_steps:
                        logging.info("  init%02d -> solved but %d steps > --max-demo-steps", offset + i, len(frames))
                        continue

                    suffix = f"_{tag}" if tag else ""
                    path = out_dir / f"ep_{ep_idx:05d}{suffix}_hybrid_{suite_name}_t{task_id:02d}_i{offset+i:02d}.npz"
                    np.savez_compressed(
                        path,
                        image=np.stack([f["image"] for f in frames]),
                        wrist_image=np.stack([f["wrist_image"] for f in frames]),
                        state=np.stack([f["state"] for f in frames]),
                        actions=np.stack([f["actions"] for f in frames]),
                        task=np.array(prompt), suite=np.array(suite_name),
                        task_id=np.array(task_id), trial=np.array(offset + i), member=np.array(0),
                    )
                    gf.write(json.dumps({
                        "suite": suite_name, "task_id": task_id, "trial": offset + i,
                        "init_state": offset + i, "shard_tag": tag, "prompt": prompt,
                        "source": "hybrid_oracle", "rewards": [1.0], "advantages": [args.advantage],
                        "mean_reward": 1.0, "episodes": [str(path)], "group_id": ep_idx,
                    }) + "\n")
                    gf.flush()
                    ep_idx += 1
                    ok_here += 1
                    n_ok += 1
                    logging.info("  init%02d -> SUCCESS (%d steps)", offset + i, len(frames))

                per_task[f"{suite_name}/t{task_id:02d}"] = {
                    "tried": n, "grasped": grasp_here, "solved": ok_here,
                    "rate": round(ok_here / n, 3) if n else 0.0,
                }
                logging.info("[%s/t%02d] grasped %d/%d, solved %d/%d", suite_name, task_id, grasp_here, n, ok_here, n)
                env.close()

    summary = {"episodes": ep_idx, "attempted": n_try, "grasped": n_grasp, "solved": n_ok,
               "rate": round(n_ok / n_try, 3) if n_try else 0.0,
               "per_task": per_task, "shard_tag": tag, "out_dir": str(out_dir)}
    (out_dir / (f"summary_oracle_{tag}.json" if tag else "summary_oracle.json")).write_text(json.dumps(summary, indent=2))
    logging.info("DONE grasped=%d/%d solved=%d/%d", n_grasp, n_try, n_ok, n_try)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
