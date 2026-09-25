#!/usr/bin/env python3
"""
Weight interpolation between openpi checkpoints (WiSE-FT / model soup), written as a
submission-ready AXIS checkpoint root.

    theta = sum_i w_i * theta_i        (weights normalized to 1)

Typical use: pull a kitchen fine-tune part of the way back toward the base, so
skills the fine-tune data did not cover (the tabletop tasks) are not forgotten:

    /data/openpi-axis/.venv/bin/python tools/axis-train/soup.py \
        --ckpt /data/axis/copy-74p67 --ckpt /data/axis/runs/ft74_v1/1500 --weights 0.4 0.6 \
        --out /data/axis/soups/ft74_v1_a0.6

Output layout = the baseline's: params/ (orbax OCDBT, fp32 like the source),
assets/axis-v0.1-task501-runtime-v1/norm_stats.json (copied from the FIRST ckpt),
plus a soup_meta.json recording the recipe. `openroboto check <out>` must pass.
"""

import argparse
import json
import shutil
from pathlib import Path

import jax
import numpy as np
import orbax.checkpoint as ocp
from flax import traverse_util
from openpi.models import model as _model

ASSET_ID = "axis-v0.1-task501-runtime-v1"


def params_dir(ckpt: Path) -> Path:
    return ckpt / "params" if (ckpt / "params").is_dir() else ckpt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, action="append", required=True)
    ap.add_argument("--weights", type=float, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-normalize", action="store_true",
                    help="use the weights as given (task arithmetic), e.g. ours:1 champion:1 base:-1 "
                         "= ours + (champion - base); assets are still taken from the FIRST --ckpt")
    a = ap.parse_args()
    assert len(a.ckpt) == len(a.weights), "one weight per --ckpt"
    w = np.asarray(a.weights, dtype=np.float64)
    if not a.no_normalize:
        w = w / w.sum()

    acc = None
    ref_dtypes = None
    for ck, wi in zip(a.ckpt, w):
        p = _model.restore_params(params_dir(ck), restore_type=np.ndarray)
        flat = traverse_util.flatten_dict(p)
        if acc is None:
            acc = {k: wi * v.astype(np.float64) for k, v in flat.items()}
            ref_dtypes = {k: v.dtype for k, v in flat.items()}
        else:
            assert flat.keys() == acc.keys(), f"param tree mismatch in {ck}"
            for k, v in flat.items():
                acc[k] += wi * v.astype(np.float64)
        print(f"added {ck} (w={wi:.3f})", flush=True)

    out_params = traverse_util.unflatten_dict({k: v.astype(ref_dtypes[k]) for k, v in acc.items()})
    if a.out.exists():
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True)
    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save((a.out / "params").resolve(), {"params": out_params})

    src_assets = a.ckpt[0] / "assets" / ASSET_ID
    (a.out / "assets" / ASSET_ID).mkdir(parents=True)
    shutil.copy(src_assets / "norm_stats.json", a.out / "assets" / ASSET_ID / "norm_stats.json")
    (a.out / "soup_meta.json").write_text(json.dumps(
        {"ingredients": [str(c) for c in a.ckpt], "weights": w.tolist(), "asset_id": ASSET_ID}, indent=1))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    jax.config.update("jax_platforms", "cpu")  # interpolation is elementwise; keep the GPU free for training
    raise SystemExit(main())
