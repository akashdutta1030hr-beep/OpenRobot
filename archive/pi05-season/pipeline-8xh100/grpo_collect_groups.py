#!/usr/bin/env python3
"""
grpo_collect_groups.py — Collect MuJoCo rollout groups for GRPO on swap suites.

For each (suite, task_id, init_trial) samples --group-size trajectories from the
policy server, records SUCCESS/failure rewards, and writes:
  out_dir/groups.jsonl   — one JSON line per group (rewards + episode paths)
  out_dir/ep_XXXXX_*.npz — every rollout (success AND failure)

Reward is MuJoCo goal completion (done=True), not expert action labels.

Must run with the LIBERO client env while a policy server serves the trainable
checkpoint (usually the king or the latest GRPO challenger).

Example:
  .../libero/.venv/bin/python grpo_collect_groups.py \\
      --host localhost --port 9000 \\
      --suites libero_10_swap,libero_goal_swap \\
      --group-size 4 --trials-per-task 4 \\
      --out-dir /root/OpenRobot/tmp/grpo_rollouts_r0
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
    p = argparse.ArgumentParser(description="Collect GRPO rollout groups on LIBERO-Pro swap suites")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--suites", default="libero_10_swap,libero_goal_swap")
    p.add_argument("--group-size", type=int, default=8, help="Rollouts per (task, init) group (larger → more mixed)")
    p.add_argument("--trials-per-task", type=int, default=4, help="Distinct init states per task")
    p.add_argument(
        "--init-offset",
        type=int,
        default=0,
        help="First init-state index to roll out from. Local eval scores states 0..num_trials-1, "
        "so collecting from >=10 keeps the local score an honest held-out measurement.",
    )
    p.add_argument(
        "--shard-tag",
        default="",
        help="Unique suffix for this shard's output files. Parallel shards share --out-dir and "
        "restart ep_idx at 0, so without a distinct tag they overwrite each other.",
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--replan-steps", type=int, default=5)
    p.add_argument("--num-steps-wait", type=int, default=10)
    p.add_argument("--resize-size", type=int, default=224)
    p.add_argument("--out-dir", default="/root/OpenRobot/tmp/grpo_rollouts_r0")
    p.add_argument("--max-groups", type=int, default=0, help="Stop after N groups (0=all)")
    p.add_argument(
        "--skip-all-fail",
        action="store_true",
        help="After one all-fail group on a task, skip remaining trials for that task (save budget)",
    )
    p.add_argument(
        "--task-ids",
        type=str,
        default="",
        help="Optional comma-separated task ids to run (applies per suite). Empty = all tasks.",
    )
    p.add_argument(
        "--max-mixed-groups",
        type=int,
        default=0,
        help="Stop early once this many mixed (0<mean<1) groups are collected (0=disabled)",
    )
    p.add_argument(
        "--keep-all-episodes",
        action="store_true",
        help="Keep every rollout on disk. Off by default: an episode is ~22 MB, and only "
        "positive-advantage episodes are ever trained on, so the rest are deleted as soon "
        "as the group closes and its advantages are known.",
    )
    return p.parse_args()


def run_episode(env, client, prompt, init_state, max_steps, args):
    """Returns (success: bool, frames: list[dict])."""
    env.reset()
    action_plan = collections.deque()
    obs = env.set_init_state(init_state)
    frames = []
    t = 0

    while t < max_steps + args.num_steps_wait:
        if t < args.num_steps_wait:
            obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
            t += 1
            continue

        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img_p = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
        )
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


def _save_episode(
    out_dir: pathlib.Path, ep_idx: int, suite: str, task_id: int, trial: int, member: int, frames, tag: str = ""
):
    suffix = f"_{tag}" if tag else ""
    path = out_dir / f"ep_{ep_idx:05d}{suffix}_{suite}_t{task_id:02d}_tr{trial:02d}_g{member:02d}.npz"
    np.savez_compressed(
        path,
        image=np.stack([f["image"] for f in frames]),
        wrist_image=np.stack([f["wrist_image"] for f in frames]),
        state=np.stack([f["state"] for f in frames]),
        actions=np.stack([f["actions"] for f in frames]),
        task=np.array(frames[0]["task"] if frames else ""),
        suite=np.array(suite),
        task_id=np.array(task_id),
        trial=np.array(trial),
        member=np.array(member),
    )
    return path


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    want_task_ids = {int(t) for t in args.task_ids.split(",") if t.strip()} or None
    tag = args.shard_tag.strip()

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    # Shard-scoped filenames: grpo_build_dataset.py globs groups*.jsonl, so parallel
    # shards each write their own file instead of truncating a shared one.
    groups_path = out_dir / (f"groups_{tag}.jsonl" if tag else "groups.jsonl")
    manifest = {
        "suites": suites,
        "task_ids": sorted(want_task_ids) if want_task_ids else "all",
        "group_size": args.group_size,
        "trials_per_task": args.trials_per_task,
        "init_offset": args.init_offset,
        "shard_tag": tag,
        "created_at": time.time(),
        "reward": "mujoco_done_success",
    }
    (out_dir / (f"manifest_{tag}.json" if tag else "manifest.json")).write_text(json.dumps(manifest, indent=2))

    ep_idx = 0
    n_groups = 0
    n_success = 0
    n_rollouts = 0
    n_mixed = 0
    n_pruned = 0

    benchmark_dict = benchmark.get_benchmark_dict()
    with groups_path.open("w") as gf:
        for suite_name in suites:
            task_suite = benchmark_dict[suite_name]()
            max_steps = _resolve_max_steps(suite_name)
            logging.info(
                "=== suite %s  n_tasks=%d max_steps=%d group_size=%d skip_all_fail=%s ===",
                suite_name,
                task_suite.n_tasks,
                max_steps,
                args.group_size,
                args.skip_all_fail,
            )

            for task_id in range(task_suite.n_tasks):
                if want_task_ids is not None and task_id not in want_task_ids:
                    continue
                if args.max_groups and n_groups >= args.max_groups:
                    break
                if args.max_mixed_groups and n_mixed >= args.max_mixed_groups:
                    break
                task = task_suite.get_task(task_id)
                initial_states = task_suite.get_task_init_states(task_id)
                offset = min(args.init_offset, max(0, len(initial_states) - 1))
                if offset != args.init_offset:
                    logging.warning(
                        "[%s/task%02d] only %d init states; clamping --init-offset %d -> %d",
                        suite_name,
                        task_id,
                        len(initial_states),
                        args.init_offset,
                        offset,
                    )
                n_trials = min(args.trials_per_task, len(initial_states) - offset)
                env = _get_env(task, LIBERO_ENV_RESOLUTION, args.seed)
                prompt = str(env.language_instruction)
                logging.info(
                    "[%s/task%02d] prompt=%r trials=%d init_states=%d..%d",
                    suite_name,
                    task_id,
                    prompt[:80],
                    n_trials,
                    offset,
                    offset + n_trials - 1,
                )

                skip_rest_of_task = False
                for trial in range(n_trials):
                    if skip_rest_of_task:
                        break
                    if args.max_groups and n_groups >= args.max_groups:
                        break
                    if args.max_mixed_groups and n_mixed >= args.max_mixed_groups:
                        break
                    rewards = []
                    paths = []
                    for member in range(args.group_size):
                        ok, frames = run_episode(
                            env, client, prompt, initial_states[offset + trial], max_steps, args
                        )
                        n_rollouts += 1
                        if not frames:
                            reward = 0.0
                            path = None
                            logging.info(
                                "  group task%02d trial%02d member%02d EMPTY -> fail",
                                task_id,
                                trial,
                                member,
                            )
                        else:
                            reward = 1.0 if ok else 0.0
                            path = _save_episode(
                                out_dir, ep_idx, suite_name, task_id, trial, member, frames, tag
                            )
                            ep_idx += 1
                            logging.info(
                                "  group task%02d trial%02d member%02d -> %s (%d frames)",
                                task_id,
                                trial,
                                member,
                                "SUCCESS" if ok else "failure",
                                len(frames),
                            )
                        rewards.append(reward)
                        paths.append(str(path) if path else None)
                        if ok:
                            n_success += 1

                    mean_r = float(np.mean(rewards))
                    std_r = float(np.std(rewards))
                    # Classic GRPO group-relative advantage
                    if std_r < 1e-6:
                        advantages = [0.0 for _ in rewards]
                    else:
                        advantages = [(r - mean_r) / (std_r + 1e-6) for r in rewards]

                    if 0.0 < mean_r < 1.0:
                        n_mixed += 1

                    # Only positive-advantage episodes reach the dataset (see
                    # grpo_build_dataset.py), so everything else is dead weight on a
                    # disk that also has to hold two 7 GB checkpoints. Drop it now and
                    # null the path so the builder skips it.
                    if not args.keep_all_episodes:
                        for idx, (adv, path_str) in enumerate(zip(advantages, paths)):
                            if path_str and adv <= 0.0:
                                try:
                                    pathlib.Path(path_str).unlink()
                                    n_pruned += 1
                                except OSError as exc:
                                    logging.warning("could not prune %s: %s", path_str, exc)
                                paths[idx] = None

                    rec = {
                        "suite": suite_name,
                        "task_id": task_id,
                        "trial": trial,
                        "init_state": offset + trial,
                        "shard_tag": tag,
                        "prompt": prompt,
                        "rewards": rewards,
                        "advantages": advantages,
                        "mean_reward": mean_r,
                        "episodes": paths,
                        "group_id": n_groups,
                    }
                    gf.write(json.dumps(rec) + "\n")
                    gf.flush()
                    n_groups += 1
                    logging.info(
                        "  => group#%d mean_reward=%.2f successes=%d/%d mixed_so_far=%d kept=%d",
                        n_groups,
                        mean_r,
                        int(sum(rewards)),
                        len(rewards),
                        n_mixed,
                        sum(1 for p in paths if p),
                    )

                    if args.skip_all_fail and mean_r <= 0.0:
                        logging.info(
                            "  skip remaining trials for %s/task%02d (all-fail group)",
                            suite_name,
                            task_id,
                        )
                        skip_rest_of_task = True

                env.close()

            if args.max_groups and n_groups >= args.max_groups:
                break
            if args.max_mixed_groups and n_mixed >= args.max_mixed_groups:
                break

    summary = {
        "groups": n_groups,
        "rollouts": n_rollouts,
        "successes": n_success,
        "mixed_groups": n_mixed,
        "success_rate": (n_success / n_rollouts) if n_rollouts else 0.0,
        "pruned_episodes": n_pruned,
        "shard_tag": tag,
        "out_dir": str(out_dir),
    }
    (out_dir / (f"summary_{tag}.json" if tag else "summary.json")).write_text(json.dumps(summary, indent=2))
    logging.info("DONE %s", summary)


if __name__ == "__main__":
    main()
