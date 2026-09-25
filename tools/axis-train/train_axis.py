#!/usr/bin/env python3
"""
openpi training entry point with *params-only* checkpoints.

A stock openpi checkpoint holds EMA params + raw params + AdamW moments (~52 GB for
pi0.5 in fp32); on a small disk that does not fit even once. This saves only what
inference and submission need — the (EMA) params and the norm-stats assets, ~12 GB —
at the cost of not being resumable. Runs are short, so that trade is fine.

    cd /data/openpi-axis && .venv/bin/python /root/workspace/OpenRobot/tools/axis-train/train_axis.py \
        pi05_axis_joint_ft74 --exp-name ft74_v1 --overwrite --data.repo-id local/axis_c6_v1

Checkpoints land in <checkpoint_base_dir>/<config>/<exp>/<step>/{params,assets}; each is a
valid submission root once `openroboto check` passes.
"""

import sys
from pathlib import Path

OPENPI = Path("/data/openpi-axis")
sys.path.insert(0, str(OPENPI / "scripts"))

import openpi.shared.array_typing as at  # noqa: E402
import openpi.shared.normalize as _normalize  # noqa: E402
import openpi.training.checkpoints as _checkpoints  # noqa: E402
import openpi.training.config as _config  # noqa: E402
import train  # noqa: E402


def save_params_only(checkpoint_manager, state, data_loader, step: int) -> None:
    def save_assets(directory):
        data_config = data_loader.data_config()
        if data_config.norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(directory / data_config.asset_id, data_config.norm_stats)

    with at.disable_typechecking():
        _, params = _checkpoints._split_params(state)
    checkpoint_manager.save(step, {"assets": save_assets, "params": {"params": params}})


_checkpoints.save_state = save_params_only
train._checkpoints.save_state = save_params_only

if __name__ == "__main__":
    train.main(_config.cli())
