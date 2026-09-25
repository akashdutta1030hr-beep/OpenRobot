#!/usr/bin/env python3
"""
Behaviour drift on tasks our sim cannot score (stove 44/57, the prod-only task-46 behaviour).

Replays recorded reference episodes (image, state, actions — e.g. the base or the champion rolled out
in the calibrated sim with gen_selfplay --keep-all) through each candidate checkpoint and reports the
mean |predicted - recorded| over the first CHUNK actions (arm joints), per task. Same flow-matching noise
for every model at a given frame, so differences come from the weights alone. A fine-tune that
collapsed on a task in prod (round 9 on task 44: 1.0 → 0.05) calibrates what "too much drift" means.

    /data/openpi-axis/.venv/bin/python tools/axis-train/drift_score.py \
        --ref /var/lib/k0s/axis/gen/anchor_base74 --tasks 44 57 46 \
        --ckpt base=/data/axis/copy-74p67 --ckpt v9s800=/path/to/ckpt ...
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as _model
from openpi.policies import policy_config
from openpi.training import config as _config

CHUNK = 5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--tasks", type=int, nargs="+", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="name=path")
    ap.add_argument("--every", type=int, default=4, help="use every Nth frame")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    frames = {}
    for t in a.tasks:
        obs = []
        for f in sorted((a.ref / f"task{t}").glob("*.npz")):
            ep = np.load(f)
            n = len(ep["actions"])
            for i in range(0, n - CHUNK, a.every):
                obs.append((ep["image"][i], ep["state"][i], str(ep["prompt"]), ep["actions"][i:i + CHUNK]))
        frames[t] = obs
        print(f"task {t}: {len(obs)} reference frames", flush=True)

    cfg = _config.get_config("pi05_axis_joint")
    H, D = cfg.model.action_horizon, cfg.model.action_dim
    rng = np.random.default_rng(0)
    noise_bank = {t: rng.standard_normal((len(frames[t]), H, D)).astype(np.float32) for t in a.tasks}
    results = {}
    for spec in a.ckpt:
        name, path = spec.split("=", 1)
        policy = policy_config.create_trained_policy(cfg, path)
        row = {}
        for t in a.tasks:
            errs = []
            for i in range(0, len(frames[t]), a.batch):
                group = frames[t][i:i + a.batch]
                inputs = [policy._input_transform({"observation/image": img, "observation/state": st, "prompt": pr})
                          for img, st, pr, _ in group]
                batch = jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs)), *inputs)
                acts = np.asarray(policy._sample_actions(jax.random.key(0), _model.Observation.from_dict(batch),
                                                         noise=jnp.asarray(noise_bank[t][i:i + len(group)])))
                for j, (_, _, _, ref) in enumerate(group):
                    out = policy._output_transform({"state": np.asarray(batch["state"][j]), "actions": acts[j]})["actions"]
                    errs.append(np.abs(out[:CHUNK, 2:] - ref[:, 2:]).mean())
            row[t] = float(np.mean(errs))
        results[name] = row
        print(f"{name:<14} " + "  ".join(f"task{t}={row[t]:.4f}" for t in a.tasks), flush=True)
        del policy
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
