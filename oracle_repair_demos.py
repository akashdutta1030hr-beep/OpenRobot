#!/usr/bin/env python3
"""
oracle_repair_demos.py — generate CORRECT demonstrations on the frozen swap layouts.

The problem this solves
-----------------------
Every method tried so far recycles competence the king already has. Behaviour
cloning on its own successes has no ascent direction; advantage filtering at least
trains on the frontier, but it still cannot touch a task the king never solves --
there is nothing to imitate. Seven LIBERO-Pro tasks sit at exactly 0.00 and hold
about +0.020 of total score that no self-improvement method can reach.

An oracle can, because it sees what the policy cannot: ground-truth object poses
from MuJoCo. It solves the task from privileged state, the simulator confirms
success, and the resulting trajectory is a correct demonstration on a layout the
king fails. That is new competence, not recycled competence.

Why this is tractable here
--------------------------
LIBERO-Pro's swap perturbation (perturbation.py:110-119) rewrites BDDL init
statements to exchange two objects' placement regions -- and random.choice runs at
BDDL GENERATION time, so the perturbed layouts are FROZEN in the benchmark files.
Each swap task has exactly one layout; only within-region jitter varies per init
state. This is not a generalisation problem, it is relearning ten fixed scenes.

For libero_spatial the swap always moves plate_1, the PLACEMENT TARGET, not the
bowl. Concretely, for task 3:

    original:  (On plate_1 main_table_plate_region)          plate at y = +0.20
               (On wooden_cabinet_1 main_table_cabinet_region)
    swapped:   (On plate_1 main_table_cabinet_region)        plate at y = -0.27
               (On wooden_cabinet_1 main_table_plate_region)

The pick is untouched. The king grasps correctly and then places the bowl where the
plate used to be -- which is now occupied by a wooden cabinet. All ten libero_spatial
tasks are the same skill on the same objects (pick a black bowl, place it on a
plate), so one controller covers the whole 20.8%-weighted cell.

Output format is deliberately identical to grpo_collect_groups.py: ep_*.npz plus a
groups_*.jsonl whose records carry reward 1.0 and a configurable advantage, so
grpo_build_dataset.py converts oracle and frontier episodes together with no changes.

Example:
  PYTHONPATH=<LIBERO-PRO> LIBERO_CONFIG_PATH=<cfg> MUJOCO_GL=egl \\
  <libero venv>/bin/python oracle_repair_demos.py \\
      --suites libero_spatial_swap --task-ids 3,6 \\
      --episodes 20 --init-offset 10 --out-dir /root/OpenRobot/tmp/oracle_demos
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path("/root/OpenRobot")
sys.path.insert(0, str(ROOT / "openroboto-evaluation" / "libero_eval"))

from libero.libero import benchmark  # noqa: E402
from libero.libero import get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
from openpi_client import image_tools  # noqa: E402

LIBERO_ENV_RESOLUTION = 256
DUMMY_ACTION = [0.0] * 6 + [-1.0]

# OSC_POSE (robosuite controllers/config/osc_pose.json): actions are deltas in
# [-1, 1] mapping to +/-0.05 m of position and +/-0.5 rad of rotation per control
# step at 20 Hz. control_delta is true, so a zero rotation command holds orientation.
MAX_DELTA_POS = 0.05
GRIPPER_OPEN = -1.0
GRIPPER_CLOSE = 1.0


def quat2axisangle(quat):
    """robosuite xyzw quaternion -> axis-angle, matching the eval client's state."""
    quat = np.asarray(quat, dtype=np.float64).copy()
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = math.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suites", default="libero_spatial_swap")
    p.add_argument("--task-ids", default="", help="Comma-separated task ids (default: all)")
    p.add_argument("--episodes", type=int, default=20, help="Init states to solve per task")
    p.add_argument(
        "--init-offset",
        type=int,
        default=10,
        help="First init-state index. Local eval scores 0..num_trials-1, so collecting "
        "from 10 keeps the gate a held-out measurement.",
    )
    p.add_argument("--out-dir", default=str(ROOT / "tmp" / "oracle_demos"))
    p.add_argument("--shard-tag", default="", help="Unique suffix; parallel shards share --out-dir")
    p.add_argument("--advantage", type=float, default=2.0, help="Written into groups.jsonl; drives copies in the builder")
    p.add_argument("--max-steps", type=int, default=400, help="Hard cap per episode")
    p.add_argument(
        "--max-demo-steps",
        type=int,
        default=210,
        help="Discard successful episodes longer than this. The eval gives libero_spatial "
        "220 steps, so a demo that needs more teaches a policy that runs out of clock.",
    )
    p.add_argument("--resize-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=7)

    g = p.add_argument_group("controller tuning")
    g.add_argument("--hover-h", type=float, default=0.12, help="Height above the object to approach from")
    # The akita bowl's rim is a 9.4 cm-diameter ring (geoms g17-g23 at radius 0.047,
    # z = body + 0.034) and the Panda gripper opens to 8 cm, so it CANNOT straddle the
    # bowl. The grasp has to clamp the 2.6 mm rim wall: offset the grip site radially
    # along the gripper's closing axis so one finger drops inside the bowl and the
    # other stays outside.
    g.add_argument("--grasp-dz", type=float, default=0.030, help="Grasp height above the object body origin")
    g.add_argument("--grasp-radius", type=float, default=0.047, help="Radial offset to the rim (0 = grasp at centre)")
    g.add_argument("--grasp-sign", type=float, default=1.0, help="Which side of the rim to approach (+1/-1)")
    g.add_argument("--lift-h", type=float, default=0.18, help="Height to lift to after grasping")
    g.add_argument("--place-dz", type=float, default=0.06, help="Release height above the target body origin")
    # An OSC delta controller settles with a steady-state error near 2.5 cm: as the
    # error shrinks the commanded delta shrinks with it, and the arm stops against
    # gravity and contact. Tolerances tighter than that are never satisfied, which is
    # why the first version timed out in REACH with the target 2.4 cm away.
    g.add_argument("--pos-tol", type=float, default=0.022, help="Position tolerance for a phase to complete")
    g.add_argument("--xy-tol", type=float, default=0.028, help="Planar tolerance before descending")
    g.add_argument(
        "--stall-steps",
        type=int,
        default=10,
        help="Advance the phase when the error stops improving for this many steps. The "
        "arm has converged as far as this controller can; waiting longer only burns clock.",
    )
    g.add_argument("--stall-eps", type=float, default=0.0015, help="Improvement below this counts as no progress")
    g.add_argument("--grip-steps", type=int, default=12, help="Steps to hold the gripper command")
    g.add_argument("--speed", type=float, default=1.0, help="Scales commanded deltas (1.0 = full OSC range)")
    g.add_argument("--budget-scale", type=float, default=1.0, help="Multiplies every phase step budget")
    g.add_argument("--settle-steps", type=int, default=15, help="Idle steps after set_init_state before reading poses")
    g.add_argument("--debug", action="store_true", help="Log every phase transition")
    return p.parse_args()


def get_env(task, resolution, seed):
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)
    return env


def body_pos(env, name):
    """World position of an object body, straight from MuJoCo -- the privileged bit."""
    inner = env.env
    
    # Try exact match first
    if name in inner.obj_body_id:
        return np.array(inner.sim.data.body_xpos[inner.obj_body_id[name]], dtype=np.float64)
        
    # Manual mappings for known region/non-body targets
    mappings = {
        "flat_stove_1_cook_region": "flat_stove_1",
        "wooden_cabinet_1_top_side": "wooden_cabinet_1",
        "wooden_cabinet_1_top_region": "wooden_cabinet_1",
        "wooden_cabinet_1_middle_region": "wooden_cabinet_1",
        "wooden_cabinet_1_bottom_region": "wooden_cabinet_1",
        "main_table_stove_front_region": "flat_stove_1",
        "wine_rack_1_top_region": "wine_rack_1",
    }
    if name in mappings and mappings[name] in inner.obj_body_id:
        mapped_name = mappings[name]
        return np.array(inner.sim.data.body_xpos[inner.obj_body_id[mapped_name]], dtype=np.float64)
        
    # Fuzzy match: is any key in obj_body_id a substring of the target name?
    for key in inner.obj_body_id.keys():
        if key in name:
            return np.array(inner.sim.data.body_xpos[inner.obj_body_id[key]], dtype=np.float64)
            
    # Reverse fuzzy match: is the target name a substring of any key in obj_body_id?
    for key in inner.obj_body_id.keys():
        if name in key:
            return np.array(inner.sim.data.body_xpos[inner.obj_body_id[key]], dtype=np.float64)
            
    # Raise the original KeyError if absolutely nothing matches
    raise KeyError(f"Could not resolve body name for '{name}'. Available bodies: {list(inner.obj_body_id.keys())}")


def make_frame(obs, action, prompt, resize):
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    return {
        "image": image_tools.convert_to_uint8(image_tools.resize_with_pad(img, resize, resize)),
        "wrist_image": image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, resize, resize)),
        "state": np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ).astype(np.float32),
        "actions": np.asarray(action, dtype=np.float32),
        "task": prompt,
    }


def closing_axis(quat_xyzw):
    """World-frame direction the gripper fingers close along (its local y axis).

    The rim grasp must clamp ACROSS the bowl wall, not along its tangent, so the
    radial offset has to follow this axis rather than a fixed world direction.
    """
    x, y, z, w = quat_xyzw
    # Second column of the rotation matrix built from the xyzw quaternion.
    axis = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], dtype=np.float64)
    axis[2] = 0.0  # project to the table plane: the approach stays top-down
    n = np.linalg.norm(axis)
    return axis / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])


def grasp_point(env, obj, obs, args):
    """Where the grip site must be to clamp the rim, in world coordinates."""
    c = body_pos(env, obj)
    off = closing_axis(obs["robot0_eef_quat"]) * (args.grasp_radius * args.grasp_sign)
    return np.array([c[0] + off[0], c[1] + off[1], c[2] + args.grasp_dz])


def move_action(cur_pos, target, speed, grip):
    """Proportional position command, saturating at the controller's per-step limit."""
    delta = (np.asarray(target) - np.asarray(cur_pos)) / MAX_DELTA_POS
    delta = np.clip(delta * speed, -1.0, 1.0)
    return [float(delta[0]), float(delta[1]), float(delta[2]), 0.0, 0.0, 0.0, float(grip)]


def run_oracle_episode(env, init_state, pick_obj, place_obj, prompt, args):
    """Pick-and-place from privileged poses. Returns (success, frames)."""
    env.reset()
    obs = env.set_init_state(init_state)

    # Settle before reading poses: objects are dropped into their regions at reset and
    # a pose sampled mid-fall is meaningless (one run read the bowl at y = -0.99).
    for _ in range(args.settle_steps):
        obs, _, _, _ = env.step(DUMMY_ACTION)

    pick0 = body_pos(env, pick_obj)
    place0 = body_pos(env, place_obj)
    if pick0[2] < 0.5 or abs(pick0[1]) > 0.8:
        if args.debug:
            logging.info("  pick object never settled (%s) -- skipping", np.round(pick0, 3))
        return False, []
    if args.debug:
        logging.info("  pick %s @ %s", pick_obj, np.round(pick0, 3))
        logging.info("  place %s @ %s", place_obj, np.round(place0, 3))

    frames = []
    phase = "REACH"
    phase_steps = 0
    grip_hold = 0
    # Measured free-space tracking is ~0.025 m/step, NOT the 0.05 m the delta cap
    # implies: OSC with kp=150 cannot traverse 5 cm inside one 50 ms control cycle,
    # so the arm's inertia sets the pace. Budgets are sized from that measured speed
    # over each phase's actual distance, times --budget-scale for contact stalls.
    b = args.budget_scale
    budget = {"REACH": int(80 * b), "DESCEND": int(60 * b), "GRASP": args.grip_steps,
              "LIFT": int(50 * b), "TRANSPORT": int(100 * b), "PLACE": int(60 * b),
              "RELEASE": args.grip_steps, "RETREAT": int(20 * b)}

    best_err = float("inf")
    stalled = 0

    def advance(nxt):
        nonlocal phase, phase_steps, grip_hold, best_err, stalled
        phase, phase_steps, grip_hold, best_err, stalled = nxt, 0, 0, float("inf"), 0

    for _ in range(args.max_steps):
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        # Track the object live while reaching; freeze the grasp target once held.
        pick_now = body_pos(env, pick_obj) if phase in ("REACH", "DESCEND") else pick0
        place_now = body_pos(env, place_obj)

        err = None  # tracked for the stall detector; gripper phases use a step count
        if phase == "REACH":
            gp = grasp_point(env, pick_obj, obs, args)
            target = np.array([gp[0], gp[1], pick_now[2] + args.hover_h])
            grip = GRIPPER_OPEN
            err = max(np.linalg.norm(eef[:2] - target[:2]) - args.xy_tol, abs(eef[2] - target[2]) - args.pos_tol * 2)
            if err <= 0:
                advance("DESCEND")
        elif phase == "DESCEND":
            target = grasp_point(env, pick_obj, obs, args)
            grip = GRIPPER_OPEN
            err = abs(eef[2] - target[2]) - args.pos_tol
            if err <= 0:
                pick0 = body_pos(env, pick_obj)
                advance("GRASP")
        elif phase == "GRASP":
            target = eef
            grip = GRIPPER_CLOSE
            grip_hold += 1
            if grip_hold >= args.grip_steps:
                advance("LIFT")
        elif phase == "LIFT":
            target = np.array([pick0[0], pick0[1], pick0[2] + args.lift_h])
            grip = GRIPPER_CLOSE
            err = abs(eef[2] - target[2]) - args.pos_tol * 2
            if err <= 0:
                advance("TRANSPORT")
        elif phase == "TRANSPORT":
            # Keep the transport height above the release height so the bowl clears
            # whatever the swap moved into the way (for spatial t3, a wooden cabinet).
            safe_z = max(eef[2], place_now[2] + args.place_dz + args.lift_h)
            target = np.array([place_now[0], place_now[1], safe_z])
            grip = GRIPPER_CLOSE
            err = np.linalg.norm(eef[:2] - target[:2]) - args.xy_tol
            if err <= 0:
                advance("PLACE")
        elif phase == "PLACE":
            target = np.array([place_now[0], place_now[1], place_now[2] + args.place_dz])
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

        # Stall detection: this controller settles ~2.5 cm short and then holds still.
        # Once the error stops improving, the phase is as done as it will ever be.
        if err is not None:
            if err < best_err - args.stall_eps:
                best_err, stalled = err, 0
            else:
                stalled += 1
            if stalled >= args.stall_steps:
                nxt = {"REACH": "DESCEND", "DESCEND": "GRASP", "LIFT": "TRANSPORT",
                       "PLACE": "RELEASE", "TRANSPORT": "PLACE"}[phase]
                if args.debug:
                    logging.info("  %s stalled at err=%.4f -> %s", phase, err, nxt)
                if phase == "DESCEND":
                    pick0 = body_pos(env, pick_obj)
                advance(nxt)

        phase_steps += 1
        if phase in budget and phase_steps > budget[phase]:
            if args.debug:
                logging.info("  phase %s exceeded its budget", phase)
            return False, frames

        if done or env.check_success():
            return True, frames

    return bool(env.check_success()), frames


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.shard_tag.strip()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    want_ids = {int(t) for t in args.task_ids.split(",") if t.strip()} or None

    groups_path = out_dir / (f"groups_oracle_{tag}.jsonl" if tag else "groups_oracle.jsonl")
    bench = benchmark.get_benchmark_dict()
    ep_idx = n_ok = n_try = 0
    per_task = {}

    with groups_path.open("w") as gf:
        for suite_name in suites:
            suite = bench[suite_name]()
            for task_id in range(suite.n_tasks):
                if want_ids is not None and task_id not in want_ids:
                    continue
                task = suite.get_task(task_id)
                inits = suite.get_task_init_states(task_id)
                env = get_env(task, LIBERO_ENV_RESOLUTION, args.seed)
                prompt = str(env.language_instruction)

                # obj_of_interest is (moved object, target) -- the BDDL goal is
                # (On <first> <second>), so the first is picked and the second is
                # where it must end up.
                interest = list(env.obj_of_interest)
                if len(interest) < 2:
                    logging.warning("[%s/task%02d] needs 2 objects of interest, got %s -- skipping",
                                    suite_name, task_id, interest)
                    env.close()
                    continue
                pick_obj, place_obj = interest[0], interest[1]

                offset = min(args.init_offset, max(0, len(inits) - 1))
                n = min(args.episodes, len(inits) - offset)
                logging.info("[%s/task%02d] %r  pick=%s place=%s  init %d..%d",
                             suite_name, task_id, prompt[:60], pick_obj, place_obj, offset, offset + n - 1)

                ok_here = 0
                for i in range(n):
                    n_try += 1
                    ok, frames = run_oracle_episode(env, inits[offset + i], pick_obj, place_obj, prompt, args)
                    if not ok or not frames:
                        logging.info("  init%02d -> FAIL (%d steps)", offset + i, len(frames))
                        continue
                    suffix = f"_{tag}" if tag else ""
                    path = out_dir / f"ep_{ep_idx:05d}{suffix}_oracle_{suite_name}_t{task_id:02d}_i{offset+i:02d}.npz"
                    np.savez_compressed(
                        path,
                        image=np.stack([f["image"] for f in frames]),
                        wrist_image=np.stack([f["wrist_image"] for f in frames]),
                        state=np.stack([f["state"] for f in frames]),
                        actions=np.stack([f["actions"] for f in frames]),
                        task=np.array(prompt),
                        suite=np.array(suite_name),
                        task_id=np.array(task_id),
                        trial=np.array(offset + i),
                        member=np.array(0),
                    )
                    # One record per episode, shaped like a GRPO group so
                    # grpo_build_dataset.py ingests oracle and frontier data together.
                    gf.write(json.dumps({
                        "suite": suite_name, "task_id": task_id, "trial": offset + i,
                        "init_state": offset + i, "shard_tag": tag, "prompt": prompt,
                        "source": "oracle", "rewards": [1.0], "advantages": [args.advantage],
                        "mean_reward": 1.0, "episodes": [str(path)], "group_id": ep_idx,
                    }) + "\n")
                    gf.flush()
                    ep_idx += 1
                    ok_here += 1
                    n_ok += 1
                    logging.info("  init%02d -> SUCCESS (%d steps)", offset + i, len(frames))
                per_task[f"{suite_name}/t{task_id:02d}"] = {"tried": n, "solved": ok_here,
                                                            "rate": round(ok_here / n, 3) if n else 0.0}
                logging.info("[%s/task%02d] oracle solved %d/%d", suite_name, task_id, ok_here, n)
                env.close()

    summary = {"episodes": ep_idx, "attempted": n_try, "solved": n_ok,
               "rate": round(n_ok / n_try, 3) if n_try else 0.0,
               "per_task": per_task, "shard_tag": tag, "out_dir": str(out_dir)}
    (out_dir / (f"summary_oracle_{tag}.json" if tag else "summary_oracle.json")).write_text(
        json.dumps(summary, indent=2))
    logging.info("DONE %s", json.dumps(summary["per_task"], indent=2))
    logging.info("oracle solve rate: %d/%d = %.2f", n_ok, n_try, summary["rate"])
    return 0 if n_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
