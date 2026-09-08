"""Collect successful policy rollouts on LIBERO tasks as training data.

Runs inside the LIBERO client venv (Python 3.8, MuJoCo/robosuite) — same env
as openroboto-evaluation/libero_eval/eval_task.py, which this is based on.

Records, for every executed env step, exactly what the LingBot training
pipeline expects (see cache/lingbot_king_current/training/libero.yaml):
  - observation.images.image   -> rotated 256x256 agentview render (top cam)
  - observation.images.image2  -> rotated 256x256 wrist render
  - observation.state (8-dim)  -> eef_pos(3) + axis-angle(3) + gripper_qpos(2)
  - action (7-dim)             -> executed env action (end 6 + effector 1)

Only successful episodes are saved (expert iteration / filtered BC):
  <out>/<suite>/task<NN>/ep_<stamp>/{top.mp4, wrist.mp4, data.npz, meta.json}
"""

import argparse
import collections
import json
import logging
import math
import pathlib
import time

import imageio
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import websocket_client_policy as _websocket_client_policy

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256

BASE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def resolve_max_steps(suite):
    if suite in BASE_MAX_STEPS:
        return BASE_MAX_STEPS[suite]
    for base in sorted(BASE_MAX_STEPS, key=len, reverse=True):
        if suite.startswith(base + "_"):
            return BASE_MAX_STEPS[base]
    raise ValueError("Cannot derive max steps for suite %r" % suite)


def get_libero_env(task, resolution, seed):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": str(task_bddl_file),
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description


def quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def obs_to_policy_inputs(obs):
    """Rotated renders + 8-dim state, exactly as the validator sends them."""
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    state = np.concatenate(
        (
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)
    return img, wrist, state


def save_episode(out_dir, frames_top, frames_wrist, states, actions, meta):
    out_dir.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(out_dir / "top.mp4"), frames_top, fps=20, codec="libx264", quality=8)
    imageio.mimwrite(str(out_dir / "wrist.mp4"), frames_wrist, fps=20, codec="libx264", quality=8)
    np.savez_compressed(
        str(out_dir / "data.npz"),
        state=np.asarray(states, dtype=np.float32),
        action=np.asarray(actions, dtype=np.float32),
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def count_existing_successes(task_dir):
    if not task_dir.is_dir():
        return 0
    return sum(1 for p in task_dir.iterdir() if p.is_dir() and (p / "meta.json").exists())


def collect_task(args):
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.suite]()
    task = task_suite.get_task(args.task_id)
    max_steps = args.max_steps or resolve_max_steps(args.suite)
    official_inits = task_suite.get_task_init_states(args.task_id)

    task_dir = pathlib.Path(args.out) / args.suite / ("task%02d" % args.task_id)
    have = count_existing_successes(task_dir)
    if have >= args.target_successes:
        logging.info("[%s/task%d] already have %d successes — skipping", args.suite, args.task_id, have)
        return

    env, task_description = get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
    if args.prompt_source == "env":
        # LIBERO-Pro: the bddl (:language) block carries lan/task paraphrases;
        # task.language keeps the original wording. Matches the validator.
        prompt = str(env.language_instruction)
    else:
        prompt = str(task_description)
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    logging.info(
        "[%s/task%d] '%s' | target=%d have=%d max_attempts=%d max_steps=%d",
        args.suite, args.task_id, prompt, args.target_successes, have, args.max_attempts, max_steps,
    )

    rng = np.random.RandomState(args.seed + args.task_id * 1000)
    successes = have
    attempts = 0

    while successes < args.target_successes and attempts < args.max_attempts:
        # Early abort: task looks hopeless for this policy (no training signal
        # to be had), stop burning ~2min failures on it.
        if args.abort_after > 0 and successes == 0 and attempts >= args.abort_after:
            logging.info(
                "[%s/task%d] ABORT: 0 successes after %d attempts",
                args.suite, args.task_id, attempts,
            )
            break
        attempts += 1
        # Init diversity: alternate official frozen inits and random resets
        # (env.reset() samples fresh object placements from the bddl initializer).
        use_official = (attempts % 2 == 1) and len(official_inits) > 0
        env.seed(int(rng.randint(0, 2 ** 31 - 1)))
        env.reset()
        if use_official:
            init_idx = int(rng.randint(0, len(official_inits)))
            obs = env.set_init_state(official_inits[init_idx])
            init_source = "official:%d" % init_idx
        else:
            # settle after reset; grab obs via a dummy step below
            obs = None
            init_source = "random_reset"

        action_plan = collections.deque()
        frames_top, frames_wrist, states, actions = [], [], [], []
        t = 0
        done = False
        error = None
        t0 = time.time()

        while t < max_steps + args.num_steps_wait:
            try:
                if t < args.num_steps_wait:
                    obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

                img, wrist, state = obs_to_policy_inputs(obs)

                if not action_plan:
                    element = {
                        "observation/image": img,
                        "observation/wrist_image": wrist,
                        "observation/state": state,
                        "prompt": prompt,
                        "task_suite": args.suite,
                    }
                    chunk = client.infer(element)["actions"]
                    assert len(chunk) >= args.replan_steps
                    action_plan.extend(chunk[: args.replan_steps])

                action = np.asarray(action_plan.popleft(), dtype=np.float32)

                # Record the (obs, action) pair actually executed
                frames_top.append(img)
                frames_wrist.append(wrist)
                states.append(state)
                actions.append(action)

                obs, _, done, _ = env.step(action.tolist())
                if done:
                    break
                t += 1
            except Exception as e:  # noqa: BLE001
                logging.exception("episode error")
                error = str(e)
                break

        dur = time.time() - t0
        if done and error is None and len(actions) > 0:
            successes += 1
            stamp = time.strftime("%Y%m%dT%H%M%S") + ("_%03d" % (attempts,))
            ep_dir = task_dir / ("ep_%s" % stamp)
            save_episode(
                ep_dir, frames_top, frames_wrist, states, actions,
                {
                    "suite": args.suite,
                    "task_id": args.task_id,
                    "task_name": task.name,
                    "prompt": prompt,
                    "init_source": init_source,
                    "steps": len(actions),
                    "duration_s": round(dur, 2),
                    "policy": args.policy_tag,
                    "replan_steps": args.replan_steps,
                    "collected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            logging.info(
                "[%s/task%d] attempt %d SUCCESS (%d/%d) steps=%d %.0fs -> %s",
                args.suite, args.task_id, attempts, successes, args.target_successes,
                len(actions), dur, ep_dir.name,
            )
        else:
            logging.info(
                "[%s/task%d] attempt %d failure (%d/%d) steps=%d %.0fs init=%s",
                args.suite, args.task_id, attempts, successes, args.target_successes,
                len(actions), dur, init_source,
            )

    logging.info(
        "[%s/task%d] DONE successes=%d attempts=%d rate=%.1f%%",
        args.suite, args.task_id, successes, attempts,
        100.0 * (successes - have) / max(1, attempts),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--out", default="/root/OpenRobot/data/king_selfplay_v1/staging")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=9100)
    p.add_argument("--target-successes", type=int, default=40)
    p.add_argument("--max-attempts", type=int, default=120)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--replan-steps", type=int, default=5)
    p.add_argument("--num-steps-wait", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--prompt-source", choices=("task", "env"), default="task")
    p.add_argument("--abort-after", type=int, default=0,
                   help="abort task if still 0 successes after this many attempts (0=off)")
    p.add_argument("--policy-tag", default="king_ApexUltron_4ac5fea")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    collect_task(args)


if __name__ == "__main__":
    main()
