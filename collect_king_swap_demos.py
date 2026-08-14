#!/usr/bin/env python3
"""
collect_king_swap_demos.py — Collect successful king rollouts on weak Pro swap suites.

Runs a policy server against libero_*_swap tasks and writes successful episodes as
npz files (image, wrist_image, state, actions, task, suite). Convert with
convert_swap_demos_to_lerobot.py, then LoRA-train from the king on that mix.

Must run with the LIBERO client env (same as eval_task.py), while a policy server
serves the king checkpoint.

Example (two terminals / orchestrated by run_king_strategy.sh):
  # terminal A — serve king
  .../serve_policy_batched.py --port 9000 --config pi05_libero \\
      --dir /root/OpenRobot/tmp/kyleab-scmGbsBoEmiQ-pytorch --max-batch 1

  # terminal B — collect
  .../libero/.venv/bin/python collect_king_swap_demos.py \\
      --host localhost --port 9000 \\
      --suites libero_10_swap,libero_goal_swap,libero_spatial_swap \\
      --trials 15 --out-dir /root/OpenRobot/tmp/swap_demos_raw
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import math
import pathlib
import sys
import time

import numpy as np
import torch

# Reuse eval_task helpers by putting libero_eval on path
ROOT = pathlib.Path("/root/OpenRobot")
EVAL = ROOT / "openroboto-evaluation" / "libero_eval"
sys.path.insert(0, str(EVAL))

from libero.libero import benchmark  # noqa: E402
from libero.libero import get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
from openpi_client import image_tools  # noqa: E402
from openpi_client import websocket_client_policy as _websocket_client_policy  # noqa: E402

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256
BASE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


def _resolve_max_steps(suite: str) -> int:
    if suite in BASE_MAX_STEPS:
        return BASE_MAX_STEPS[suite]
    for base in sorted(BASE_MAX_STEPS, key=len, reverse=True):
        if suite.startswith(base + "_"):
            return BASE_MAX_STEPS[base]
    return 520


def _quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = math.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _get_env(task, resolution, seed):
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": str(task_bddl_file),
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env


def parse_args():
    p = argparse.ArgumentParser(description="Collect successful king swap demos")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument(
        "--suites",
        default="libero_10_swap,libero_goal_swap,libero_spatial_swap",
        help="Comma-separated Pro suites to farm",
    )
    p.add_argument("--trials", type=int, default=15, help="Trials per task")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--replan-steps", type=int, default=5)
    p.add_argument("--num-steps-wait", type=int, default=10)
    p.add_argument("--resize-size", type=int, default=224)
    p.add_argument("--out-dir", default="/root/OpenRobot/tmp/swap_demos_raw")
    p.add_argument("--target-successes", type=int, default=80, help="Stop early when total successes hit this")
    p.add_argument(
        "--task-ids",
        default="",
        help="Comma-separated task ids to farm (default: all). Used to shard one suite across workers.",
    )
    p.add_argument(
        "--init-offset",
        type=int,
        default=0,
        help=(
            "Skip the first N init states per task. Local eval scores trials 0..num_trials-1, "
            "so an offset >= that keeps training demos disjoint from the eval states."
        ),
    )
    p.add_argument("--shard-tag", default="", help="Suffix for episode filenames so parallel workers never collide")
    return p.parse_args()


def run_episode(env, client, prompt, init_state, max_steps, args):
    """Returns (success, frames) where frames is list of dicts for LeRobot."""
    env.reset()
    action_plan = collections.deque()
    obs = env.set_init_state(init_state)
    frames = []
    t = 0
    done = False

    while t < max_steps + args.num_steps_wait:
        if t < args.num_steps_wait:
            obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
            t += 1
            continue

        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img_p = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
        wrist_p = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
        )
        state = np.concatenate(
            (
                obs["robot0_eef_pos"],
                _quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            )
        ).astype(np.float32)

        if not action_plan:
            element = {
                "observation/image": img_p,
                "observation/wrist_image": wrist_p,
                "observation/state": state,
                "prompt": prompt,
            }
            infer_result = client.infer(element)
            action_chunk = infer_result["actions"]
            action_plan.extend(action_chunk[: args.replan_steps])

        action = np.asarray(action_plan.popleft(), dtype=np.float32)
        frames.append(
            {
                "image": img_p,
                "wrist_image": wrist_p,
                "state": state,
                "actions": action,
                "task": prompt,
            }
        )
        obs, reward, done, info = env.step(action.tolist())
        if done:
            return True, frames
        t += 1

    return False, frames


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    task_ids = [int(t) for t in args.task_ids.split(",") if t.strip()]
    tag = f"{args.shard_tag}-" if args.shard_tag else ""

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    manifest = {
        "suites": suites,
        "trials": args.trials,
        "task_ids": task_ids or "all",
        "init_offset": args.init_offset,
        "shard_tag": args.shard_tag,
        "episodes": [],
        "created_at": time.time(),
    }
    total_success = 0
    ep_idx = 0

    benchmark_dict = benchmark.get_benchmark_dict()
    for suite_name in suites:
        if args.target_successes and total_success >= args.target_successes:
            break
        task_suite = benchmark_dict[suite_name]()
        max_steps = _resolve_max_steps(suite_name)
        logging.info("=== suite %s  n_tasks=%d max_steps=%d ===", suite_name, task_suite.n_tasks, max_steps)

        for task_id in task_ids or range(task_suite.n_tasks):
            if args.target_successes and total_success >= args.target_successes:
                break
            task = task_suite.get_task(task_id)
            initial_states = task_suite.get_task_init_states(task_id)
            # Train on states the local eval never scores, so the local number stays honest.
            usable = initial_states[args.init_offset :]
            n_trials = min(args.trials, len(usable))
            if n_trials <= 0:
                logging.warning(
                    "[%s/task%02d] init-offset %d leaves no states (have %d) — skipping",
                    suite_name, task_id, args.init_offset, len(initial_states),
                )
                continue
            env = _get_env(task, LIBERO_ENV_RESOLUTION, args.seed)
            prompt = str(env.language_instruction)
            logging.info("[%s/task%02d] prompt=%r trials=%d", suite_name, task_id, prompt[:80], n_trials)

            for trial in range(n_trials):
                if args.target_successes and total_success >= args.target_successes:
                    break
                ok, frames = run_episode(env, client, prompt, usable[trial], max_steps, args)
                if not ok or not frames:
                    logging.info("  trial %d FAIL (%d frames)", trial, len(frames))
                    continue
                abs_trial = args.init_offset + trial
                # Keep the "ep_" prefix — convert_swap_demos_to_lerobot.py globs ep_*.npz.
                path = out_dir / f"ep_{tag}{ep_idx:05d}_{suite_name}_t{task_id:02d}_tr{abs_trial:02d}.npz"
                np.savez_compressed(
                    path,
                    image=np.stack([f["image"] for f in frames]),
                    wrist_image=np.stack([f["wrist_image"] for f in frames]),
                    state=np.stack([f["state"] for f in frames]),
                    actions=np.stack([f["actions"] for f in frames]),
                    task=np.array(prompt),
                    suite=np.array(suite_name),
                    task_id=np.array(task_id),
                )
                total_success += 1
                ep_idx += 1
                manifest["episodes"].append(
                    {
                        "file": path.name,
                        "suite": suite_name,
                        "task_id": task_id,
                        "trial": abs_trial,
                        "frames": len(frames),
                        "prompt": prompt,
                    }
                )
                logging.info(
                    "  trial %d SUCCESS -> %s (%d frames) total_success=%d",
                    trial,
                    path.name,
                    len(frames),
                    total_success,
                )

            env.close()

    manifest["total_successes"] = total_success
    # Per-shard filename: parallel workers share out-dir and would clobber one manifest.
    name = f"manifest_{args.shard_tag}.json" if args.shard_tag else "manifest.json"
    (out_dir / name).write_text(json.dumps(manifest, indent=2))
    logging.info("DONE successes=%d out=%s", total_success, out_dir)


if __name__ == "__main__":
    main()
