#!/usr/bin/env python3
"""
Score camera0 candidates rendered by tools/axis-sim/camera_probe.py (openpi venv).

For every (replay state, candidate camera) the baseline predicts an action chunk;
the error against the evaluator-recorded targets (arm joints, first CHUNK steps)
is averaged per camera. The same flow-matching noise is used for every camera at
a given state, so differences come from the image alone. A mid-gray image is
scored too, as the "image carries no information" floor.

    /data/openpi-axis/.venv/bin/python tools/axis-train/camera_score.py --probe /data/axis/camprobe/coarse
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as _model
from openpi.policies import policy_config
from openpi.training import config as _config

CKPT = "/data/axis/pi05-axis-v0.2-all30-40p50"


def batched_infer(policy, obs_list: list[dict], noise: np.ndarray) -> np.ndarray:
    inputs = [policy._input_transform(jax.tree.map(lambda x: x, o)) for o in obs_list]
    batch = jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs)), *inputs)
    observation = _model.Observation.from_dict(batch)
    actions = policy._sample_actions(jax.random.key(0), observation, noise=jnp.asarray(noise))
    actions = np.asarray(actions)
    out = []
    for i in range(len(obs_list)):
        o = policy._output_transform({"state": np.asarray(batch["state"][i]), "actions": actions[i]})
        out.append(o["actions"])
    return np.stack(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()

    cams = json.loads((a.probe / "cameras.json").read_text())
    cfg = _config.get_config("pi05_axis_joint")
    policy = policy_config.create_trained_policy(cfg, a.ckpt)
    H, D = cfg.model.action_horizon, cfg.model.action_dim
    rng = np.random.default_rng(0)

    err = np.zeros(len(cams) + 1)  # last slot = gray image
    n = 0
    per_task = {}
    for f in sorted(a.probe.glob("task*.npz")):
        d = np.load(f)
        imgs, states, targets, prompt = d["image"], d["state"], d["target"], str(d["prompt"])
        chunk = targets.shape[1]
        task_err = np.zeros(len(cams) + 1)
        for s in range(len(states)):
            noise = np.repeat(rng.standard_normal((1, H, D)).astype(np.float32), a.batch, axis=0)
            views = list(imgs[s]) + [np.full_like(imgs[s][0], 128)]
            for i in range(0, len(views), a.batch):
                group = views[i:i + a.batch]
                obs = [{"observation/image": v, "observation/state": states[s], "prompt": prompt} for v in group]
                pred = batched_infer(policy, obs, noise[: len(group)])
                e = np.abs(pred[:, :chunk, 2:] - targets[s][None, :, 2:]).mean(axis=(1, 2))
                task_err[i:i + len(group)] += e
            n += 1
        per_task[f.stem] = task_err / len(states)
        err += task_err
        print(f"{f.stem}: best cam {int(np.argmin(task_err[:-1]))} err {task_err[:-1].min() / len(states):.4f} "
              f"| gray {task_err[-1] / len(states):.4f} | task22-cam {task_err[0] / len(states):.4f}", flush=True)
    err /= n
    order = np.argsort(err[:-1])
    print(f"\ngray-image floor: {err[-1]:.4f}   task22 camera0_custom: {err[0]:.4f}")
    for r, i in enumerate(order[: a.top]):
        print(f"#{r + 1} cam {i} err {err[i]:.4f} {json.dumps(cams[i].get('param'))}")
    (a.probe / "scores.json").write_text(json.dumps({
        "err": err.tolist(), "order": order.tolist(), "gray": float(err[-1]),
        "best": cams[int(order[0])], "per_task": {k: v.tolist() for k, v in per_task.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
