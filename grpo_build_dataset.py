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
    p.add_argument(
        "--max-episodes",
        type=int,
        default=0,
        help="Cap the dataset at N source episodes, highest score-leverage first (0 = no cap). "
        "LeRobot conversion runs at ~1.2 episodes/min single-threaded -- 400 episodes is a "
        "12-hour build -- so on a fixed budget this decides what actually gets converted.",
    )
    p.add_argument(
        "--max-copies",
        type=int,
        default=4,
        help="Ceiling on advantage-proportional duplication. Every copy costs another "
        "~50 s of build time, so cap it at 1 when the budget is tight and let the "
        "trainer's --extra-weight carry the emphasis instead.",
    )
    p.add_argument(
        "--prune-converted",
        action="store_true",
        help="Delete each raw .npz once its frames are in the dataset. Without this, raw "
        "(~31 MB/episode) and the dataset both sit on disk at once and peak usage is their "
        "sum. With it, peak is roughly the larger of the two. Trade-off: a crashed build "
        "cannot be re-run from the same raw episodes.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    rollout_dir = Path(args.rollout_dir)
    # Parallel collector shards each write groups_<tag>.jsonl; a single-shard run
    # writes plain groups.jsonl. Recursive so --rollout-dir can be the run's parent
    # and pick up every round at once — later rounds explore from a better policy,
    # but earlier frontier episodes stay just as valid to train on.
    group_files = sorted(rollout_dir.rglob("groups*.jsonl"))
    if not group_files:
        raise SystemExit(f"No groups*.jsonl under {rollout_dir}")

    groups = []
    for groups_path in group_files:
        with groups_path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    groups.append(json.loads(line))
    print(f"read {len(group_files)} group file(s): {', '.join(p.name for p in group_files)}")

    selected = []
    for g in groups:
        rewards = g.get("rewards") or []
        advantages = g.get("advantages") or []
        episodes = g.get("episodes") or []
        for reward, adv, ep in zip(rewards, advantages, episodes):
            # Null path = pruned at collection time (advantage <= 0). A path that no
            # longer resolves = an older round's raw episodes were reclaimed; skip it
            # rather than dying halfway through a multi-hour build.
            if not ep or not Path(ep).exists():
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

    # Leverage ordering. libero_{object,spatial}_swap are scored twice by
    # benchmark_worker/scoring.py -- once inside their base env, once standalone --
    # so a point there is worth 5x a point anywhere else. Within a cell, prefer
    # episodes with the largest advantage: those are successes on init states where
    # sibling rollouts failed, i.e. the actual decision boundary.
    DOUBLE = ("libero_object_swap", "libero_spatial_swap")

    if args.max_episodes and len(selected) > args.max_episodes:
        # Stratify by task, then round-robin. Sorting the whole pool by advantage lets
        # one task swallow the cap: a first attempt gave spatial_swap t3 57 episodes and
        # t6 exactly 1, even though t6 (king 0.20) and t3 (king 0.30) are the two tasks
        # that hold nearly the entire +2%. Coverage of every target task beats depth on
        # whichever one happened to produce the largest advantages.
        by_task: dict[tuple, list] = {}
        for item in selected:
            by_task.setdefault((item["suite"], item["task_id"]), []).append(item)
        for lst in by_task.values():
            lst.sort(key=lambda i: float(i.get("advantage") or 0.0), reverse=True)

        # Cell weight first, then the scarcer task: a task with few frontier episodes
        # is the one the policy rarely solves, which is exactly where the points are.
        ranked = sorted(by_task, key=lambda k: (5.0 if k[0] in DOUBLE else 1.0, -len(by_task[k])), reverse=True)
        # Weighted round-robin: a doubled-cell task takes 3 slots per cycle to 1 for
        # the rest. Plain round-robin split the cap ~50/50 between spatial_swap and the
        # 4.2% cells, which under-serves the cell that is worth 5x per point.
        order = []
        for key in ranked:
            order.extend([key] * (3 if key[0] in DOUBLE else 1))

        kept, total = [], len(selected)
        while len(kept) < args.max_episodes:
            progressed = False
            for key in order:
                if not by_task[key]:
                    continue
                kept.append(by_task[key].pop(0))
                progressed = True
                if len(kept) >= args.max_episodes:
                    break
            if not progressed:
                break
        selected = kept
        # Never let a cap be silent: a truncated dataset that reads as "everything"
        # is how a run gets misdiagnosed later.
        print(f"CAP: keeping {len(selected)} of {total} episodes, round-robin across "
              f"{len(by_task)} tasks by cell weight (dropped {total - len(selected)})")

    print(f"groups={len(groups)} selected_episodes={len(selected)}")

    # Where the frontier data actually landed. A task that contributes nothing is a
    # task whose groups were all-fail or all-success — it needs a different group
    # size or should be dropped from the plan, not silently carried.
    by_task: dict[str, dict] = {}
    for g in groups:
        key = f"{g.get('suite')}/t{int(g.get('task_id') or 0):02d}"
        slot = by_task.setdefault(key, {"groups": 0, "rollouts": 0, "successes": 0, "kept": 0})
        rewards = g.get("rewards") or []
        slot["groups"] += 1
        slot["rollouts"] += len(rewards)
        slot["successes"] += int(sum(rewards))
    for item in selected:
        key = f"{item['suite']}/t{int(item['task_id'] or 0):02d}"
        by_task.setdefault(key, {"groups": 0, "rollouts": 0, "successes": 0, "kept": 0})["kept"] += 1
    print(f"{'task':28}{'groups':>8}{'rollouts':>10}{'succ':>7}{'rate':>8}{'kept':>7}")
    for key in sorted(by_task):
        s = by_task[key]
        rate = s["successes"] / s["rollouts"] if s["rollouts"] else 0.0
        flag = "  <-- no signal" if s["kept"] == 0 else ""
        print(f"{key:28}{s['groups']:8}{s['rollouts']:10}{s['successes']:7}{rate:8.2f}{s['kept']:7}{flag}")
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
        image_writer_threads=8,
        image_writer_processes=2,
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
        copies = max(1, min(copies, args.max_copies))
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
        pruned = ""
        if args.prune_converted:
            del data  # release the mmap before unlinking
            try:
                fp.unlink()
                pruned = " [raw pruned]"
            except OSError as exc:
                pruned = f" [prune failed: {exc}]"
        print(
            f"  + {fp.name} frames={n} copies={copies} "
            f"R={item['reward']:.0f} A={item['advantage']:.3f} task={task[:50]!r}{pruned}"
        )

    meta = {
        "source": str(rollout_dir),
        "group_files": [p.name for p in group_files],
        "groups": len(groups),
        "selected_episodes": len(selected),
        "repo_id": args.repo_id,
        "method": "grpo_positive_advantage_weighted",
        "suites": sorted({g.get("suite") for g in groups}),
        "per_task": by_task,
    }
    (out_path / "grpo_convert_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote LeRobot dataset → {out_path}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
