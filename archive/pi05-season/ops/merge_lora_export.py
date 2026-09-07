#!/usr/bin/env python3
"""
merge_lora_export.py — Merge archived LoRA adapters into a full openpi checkpoint.

Use after fine_tune_lora_v1 mid-run adapter saves (step_N_adapters/) or final_adapters/:

  /root/OpenRobot/openroboto-evaluation/third_party/openpi/.venv/bin/python \\
    merge_lora_export.py \\
    --base-dir /root/OpenRobot/tmp/kyleab-scmGbsBoEmiQ-pytorch \\
    --adapter-dir /root/OpenRobot/tmp/robot_train_lora-v1/step_500_adapters \\
    --output /root/OpenRobot/tmp/pi05-challenger-lora-v1-step500
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

OPENPI_ROOT = "/root/OpenRobot/openroboto-evaluation/third_party/openpi"
sys.path.insert(0, f"{OPENPI_ROOT}/src")
sys.path.insert(0, "/root/OpenRobot")


def parse_args():
    p = argparse.ArgumentParser(description="Merge LoRA adapters into openpi checkpoint")
    p.add_argument("--base-dir", required=True, help="King / base PyTorch dir with model.safetensors")
    p.add_argument("--adapter-dir", required=True, help="Dir with adapter_model.safetensors (+ adapter_config.json)")
    p.add_argument("--output", required=True, help="Output merged checkpoint directory")
    p.add_argument("--lora-r", type=int, default=0)
    p.add_argument("--lora-alpha", type=int, default=0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    return p.parse_args()


def main():
    import dataclasses

    import safetensors.torch as st
    import torch

    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch
    import openpi.training.config as _config

    from fine_tune_lora_v1 import apply_lora, save_merged_checkpoint

    args = parse_args()
    base_dir = Path(args.base_dir)
    adapter_dir = Path(args.adapter_dir)
    output = Path(args.output)

    adapter_weights = adapter_dir / "adapter_model.safetensors"
    adapter_cfg_path = adapter_dir / "adapter_config.json"
    if not (base_dir / "model.safetensors").exists():
        raise SystemExit(f"Missing {base_dir}/model.safetensors")
    if not adapter_weights.exists():
        raise SystemExit(f"Missing {adapter_weights}")

    r, alpha, dropout = args.lora_r, args.lora_alpha, args.lora_dropout
    if adapter_cfg_path.exists():
        meta = json.loads(adapter_cfg_path.read_text())
        r = r or int(meta.get("r") or 16)
        alpha = alpha or int(meta.get("lora_alpha") or (2 * r))
        dropout = float(meta.get("lora_dropout", dropout))
    if not r:
        r = 16
    if not alpha:
        alpha = 2 * r

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading base on {device} …")
    train_cfg = _config.get_config("pi05_libero")
    model_cfg = train_cfg.model
    if getattr(model_cfg, "pytorch_compile_mode", None) is not None:
        model_cfg = dataclasses.replace(model_cfg, pytorch_compile_mode=None)

    model = pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    st.load_model(model, str(base_dir / "model.safetensors"))
    model = apply_lora(model, r=r, alpha=alpha, dropout=dropout)
    model = model.to(device)

    adapter_sd = st.load_file(str(adapter_weights), device="cpu")
    missing, unexpected = model.load_state_dict(adapter_sd, strict=False)
    print(f"Loaded adapters: {len(adapter_sd)} tensors (missing={len(missing)} unexpected={len(unexpected)})")
    if unexpected:
        print(f"  unexpected sample: {unexpected[:5]}")

    round_info = {
        "model": "pi05",
        "config": "pi05_libero_lora_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "continued_from_base_dir": str(base_dir),
        "adapter_dir": str(adapter_dir),
        "lora": {"r": r, "alpha": alpha, "dropout": dropout, "merged": True},
        "method": "peft_lora_merged_export",
    }
    save_merged_checkpoint(model, str(base_dir), str(output), round_info)

    base_keys = set(st.load_file(str(base_dir / "model.safetensors"), device="cpu").keys())
    out_keys = set(st.load_file(str(output / "model.safetensors"), device="cpu").keys())
    print(
        f"base keys={len(base_keys)} out keys={len(out_keys)} "
        f"only_out={len(out_keys - base_keys)} only_base={len(base_keys - out_keys)}"
    )
    print(f"DONE → {output}")


if __name__ == "__main__":
    main()
