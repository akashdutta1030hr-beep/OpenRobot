#!/usr/bin/env python3
"""
grpo_build_dataset.py — Turn GRPO rollout groups into a weighted LeRobot dataset.

Reads groups.jsonl from grpo_collect_groups.py and keeps trajectories with
positive group-relative advantage (optionally soft-weights all members).

Only positive-advantage episodes are written by default (GRPO-style: reinforce
better-than-group-mean rollouts). Failures in all-fail groups contribute nothing
(advantage≈0).

Usage:
  .../openpi/.venv/bin/python grpo_build_dataset.py \\
      --rollout-dir /root/OpenRobot/tmp/grpo_rollouts_r0 \\
      --repo-id local/libero_pro_grpo_swap
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rollout-dir", default="/root/OpenRobot/tmp/grpo_rollouts_r0")
    p.add_argument("--repo-id", default="local/libero_pro_grpo_swap")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument(
        "--min-advantage",
        type=float,
        default=1e-6,
        help="Keep episodes with advantage > this (default: any positive)",
    )
    p.add_argument(
        "--also-keep-successes",
        action="store_true",
        help="Also keep raw SUCCESS episodes even if advantage==0 (all-success groups)",
    )
    p.add_argument(
        "--success-copies",
        type=int,
        default=2,
        help="BC upweight for SUCCESS episodes (recipe 5)",
    )
    p.add_argument(
        "--grpo-bonus-copies",
        type=int,
        default=2,
        help="Extra copies for positive-advantage (mixed-group) SUCCESS episodes",
    )
    return p.parse_args()


def main():
    args = parse_args()
    rollout_dir = Path(args.rollout_dir)
    groups_path = rollout_dir / "groups.jsonl"
    if not groups_path.exists():
        raise SystemExit(f"Missing {groups_path}")

    groups = []
    with groups_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                groups.append(json.loads(line))

    selected = []
    for g in groups:
        rewards = g.get("rewards") or []
        advantages = g.get("advantages") or []
        episodes = g.get("episodes") or []
        for reward, adv, ep in zip(rewards, advantages, episodes):
            if not ep:
                continue
            keep = adv > args.min_advantage
            if args.also_keep_successes and reward >= 1.0:
                keep = True
            if keep:
                selected.append(
                    {
                        "path": ep,
                        "reward": reward,
                        "advantage": adv,
                        "suite": g.get("suite"),
                        "task_id": g.get("task_id"),
                        "prompt": g.get("prompt"),
                        "group_id": g.get("group_id"),
                    }
                )

    print(f"groups={len(groups)} selected_episodes={len(selected)}")
    if not selected:
        raise SystemExit(
            "No positive-advantage episodes. Need mixed SUCCESS/failure within groups "
            "for GRPO signal (or pass --also-keep-successes)."
        )

    out_path = HF_LEROBOT_HOME / args.repo_id
    if out_path.exists():
        shutil.rmtree(out_path)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        robot_type="panda",
        fps=args.fps,
        features={
            "image": {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
            "wrist_image": {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
        },
        image_writer_threads=4,
        image_writer_processes=1,
    )

    # Recipe 5+4: SUCCESS-BC base + extra weight for positive GRPO advantage.
    for item in selected:
        fp = Path(item["path"])
        data = np.load(fp, allow_pickle=True)
        task = str(data["task"]) if "task" in data else (item.get("prompt") or "")
        n = len(data["actions"])
        adv = float(item["advantage"])
        reward = float(item["reward"])
        copies = 0
        if reward >= 1.0:
            copies = max(1, int(args.success_copies))
        if adv > args.min_advantage:
            copies += max(1, int(args.grpo_bonus_copies) + int(min(2, max(0.0, adv))))
        copies = max(1, copies)
        for _ in range(copies):
            for i in range(n):
                dataset.add_frame(
                    {
                        "image": data["image"][i],
                        "wrist_image": data["wrist_image"][i],
                        "state": data["state"][i].astype(np.float32),
                        "actions": data["actions"][i].astype(np.float32),
                        "task": task,
                    }
                )
            dataset.save_episode()
        print(
            f"  + {fp.name} frames={n} copies={copies} "
            f"R={item['reward']:.0f} A={item['advantage']:.3f} task={task[:50]!r}"
        )

    meta = {
        "source": str(rollout_dir),
        "groups": len(groups),
        "selected_episodes": len(selected),
        "repo_id": args.repo_id,
        "method": "grpo_positive_advantage_weighted",
        "suites": sorted({g.get("suite") for g in groups}),
    }
    (out_path / "grpo_convert_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote LeRobot dataset → {out_path}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
