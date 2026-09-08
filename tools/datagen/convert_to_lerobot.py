"""Convert staged rollout episodes into a LeRobot v3.0 dataset.

Runs in the lingbot-vla-v2 venv (python 3.12, lerobot 0.4.2).

Produces a dataset with the exact same feature schema as the owner-team
dataset HuggingFaceVLA/libero (fps=10, image dtype, 8-dim state, 7-dim
action), so it can be mixed with (or appended to) the original data and fed
to LingBot fine-tuning via training/libero.yaml unchanged.

Usage:
  python convert_to_lerobot.py \
      --staging /root/OpenRobot/data/king_selfplay_v1/staging \
      --root    /root/OpenRobot/data/king_selfplay_v1/lerobot/king_selfplay_v1 \
      --repo-id king_selfplay_v1
Re-runnable: already-converted episodes are tracked in <root>/.converted.json.
"""

import argparse
import json
import os
import pathlib

import cv2
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # local-only; never query the hub

FEATURES = {
    "observation.images.image": {
        "dtype": "image",
        "shape": (256, 256, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.images.image2": {
        "dtype": "image",
        "shape": (256, 256, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
    "action": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
}


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def iter_episodes(staging: pathlib.Path):
    for meta_path in sorted(staging.glob("*/task*/ep_*/meta.json")):
        yield meta_path.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--staging", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--repo-id", default="king_selfplay_v1")
    p.add_argument("--fps", type=int, default=10)
    args = p.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = pathlib.Path(args.root)
    ledger_path = root.parent / (root.name + ".converted.json")
    done = set(json.loads(ledger_path.read_text())) if ledger_path.exists() else set()

    if (root / "meta" / "info.json").exists():
        ds = LeRobotDataset(args.repo_id, root=str(root), revision="v3.0")
        print(f"appending to existing dataset: {ds.meta.total_episodes} episodes")
    else:
        ds = LeRobotDataset.create(
            args.repo_id,
            fps=args.fps,
            features=FEATURES,
            root=str(root),
            robot_type="panda",
            use_videos=False,
        )
        print("created new dataset at", root)

    staging = pathlib.Path(args.staging)
    n_new = 0
    for ep_dir in iter_episodes(staging):
        key = str(ep_dir.relative_to(staging))
        if key in done:
            continue
        meta = json.loads((ep_dir / "meta.json").read_text())
        data = np.load(ep_dir / "data.npz")
        top = read_video(ep_dir / "top.mp4")
        wrist = read_video(ep_dir / "wrist.mp4")
        T = data["action"].shape[0]
        if not (len(top) == len(wrist) == T == data["state"].shape[0]):
            print(f"SKIP {key}: length mismatch top={len(top)} wrist={len(wrist)} T={T}")
            continue
        for t in range(T):
            ds.add_frame(
                {
                    "observation.images.image": np.asarray(top[t], dtype=np.uint8),
                    "observation.images.image2": np.asarray(wrist[t], dtype=np.uint8),
                    "observation.state": data["state"][t].astype(np.float32),
                    "action": data["action"][t].astype(np.float32),
                    "task": meta["prompt"],
                }
            )
        ds.save_episode()
        done.add(key)
        n_new += 1
        if n_new % 10 == 0:
            ledger_path.write_text(json.dumps(sorted(done)))
        print(f"converted {key} ({T} frames)")

    ledger_path.write_text(json.dumps(sorted(done)))
    print(f"done: +{n_new} episodes, total {ds.meta.total_episodes} episodes, "
          f"{ds.meta.total_frames} frames")


if __name__ == "__main__":
    main()
