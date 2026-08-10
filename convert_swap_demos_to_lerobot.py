#!/usr/bin/env python3
"""
convert_swap_demos_to_lerobot.py — Convert collected swap npz demos → LeRobot dataset.

Usage:
  /root/OpenRobot/openroboto-evaluation/third_party/openpi/.venv/bin/python \\
    convert_swap_demos_to_lerobot.py \\
    --raw-dir /root/OpenRobot/tmp/swap_demos_raw \\
    --repo-id local/libero_pro_swap_success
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
    p.add_argument("--raw-dir", default="/root/OpenRobot/tmp/swap_demos_raw")
    p.add_argument("--repo-id", default="local/libero_pro_swap_success")
    p.add_argument("--fps", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    files = sorted(raw_dir.glob("ep_*.npz"))
    if not files:
        raise SystemExit(f"No ep_*.npz under {raw_dir}")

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
        image_writer_processes=4,
    )

    for fp in files:
        data = np.load(fp, allow_pickle=True)
        task = str(data["task"])
        n = len(data["actions"])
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
        print(f"  + {fp.name} frames={n} task={task[:60]!r}")

    meta = {
        "source": str(raw_dir),
        "episodes": len(files),
        "repo_id": args.repo_id,
        "note": "Successful king rollouts on LIBERO-Pro swap suites",
    }
    (out_path / "swap_convert_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"DONE → {out_path} ({len(files)} episodes)")


if __name__ == "__main__":
    main()
