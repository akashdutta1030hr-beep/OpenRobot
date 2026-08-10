#!/usr/bin/env python3
"""
merge_checkpoints_selective.py — Selective Weight Interpolation for OpenRoboto netuid 80.

Protects critical self-attention projections (Q, K, V, O) from destructive interference
by keeping them 100% from the King, while interpolating MLP layers, layer norms, multimodal
projectors, and action input/output heads using alpha.

Formula:
  For attention keys:
    W_merged = W_king
  For all other keys:
    W_merged = alpha * W_challenger + (1 - alpha) * W_king

Usage:
  python3 merge_checkpoints_selective.py --king /root/OpenRobot/cache/pi05_king_current_pytorch \
                                          --challenger /root/OpenRobot/tmp/pi05-challenger-v19 \
                                          --output /root/OpenRobot/tmp/pi05-merged-soup-selective-35 \
                                          --alpha 0.35
"""

import os
import sys
import json
import shutil
import argparse
from datetime import datetime, timezone

try:
    import torch
    import safetensors.torch as st
    HAS_DEPS = True
except ImportError as e:
    HAS_DEPS = False
    IMPORT_ERROR = e


def parse_args():
    parser = argparse.ArgumentParser(description="Selective VLA Model Weight Interpolation")
    parser.add_argument(
        "--king",
        type=str,
        default="/root/OpenRobot/cache/pi05_king_current_pytorch",
        help="Path to the current king's model directory"
    )
    parser.add_argument(
        "--challenger",
        type=str,
        default="/root/OpenRobot/tmp/pi05-challenger-v19",
        help="Path to our fine-tuned challenger's model directory"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/root/OpenRobot/tmp/pi05-merged-soup-selective-35",
        help="Path to output directory for merged checkpoint"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.35,
        help="Mixing ratio for non-attention layers (alpha * challenger + (1 - alpha) * king). Default=0.35"
    )
    return parser.parse_args()


def main():
    if not HAS_DEPS:
        print(f"❌ Missing required dependencies: {IMPORT_ERROR}")
        sys.exit(1)

    args = parse_args()

    king_dir = args.king
    challenger_dir = args.challenger
    output_dir = args.output
    alpha = args.alpha

    print("=" * 80)
    print("🥣 [SELECTIVE MODEL SOUP] — PROTECTING SELF-ATTENTION CHANNELS")
    print("=" * 80)
    print(f"   King base directory:       {king_dir}")
    print(f"   Challenger directory:      {challenger_dir}")
    print(f"   Target soup output:        {output_dir}")
    print(f"   Mixing ratio (alpha):      {alpha:.2f} (challenger) / {1.0 - alpha:.2f} (king)")
    print("=" * 80)

    # 1. Verification of inputs
    king_weights = os.path.join(king_dir, "model.safetensors")
    chall_weights = os.path.join(challenger_dir, "model.safetensors")

    if not os.path.exists(king_weights):
        print(f"❌ Error: Current king's weight file not found at {king_weights}")
        sys.exit(1)
    if not os.path.exists(chall_weights):
        print(f"❌ Error: Challenger's weight file not found at {chall_weights}")
        sys.exit(1)

    # 2. Load Safetensors
    print("\n📦 Loading current king weights...")
    king_sd = st.load_file(king_weights, device="cpu")
    print(f"   -> Loaded {len(king_sd)} weight tensors from King.")

    print("📦 Loading challenger weights...")
    chall_sd = st.load_file(chall_weights, device="cpu")
    print(f"   -> Loaded {len(chall_sd)} weight tensors from Challenger.")

    # 3. Key Matching
    king_keys = set(king_sd.keys())
    chall_keys = set(chall_sd.keys())

    common_keys = king_keys & chall_keys
    print(f"   -> Found {len(common_keys)} matching keys for selective interpolation.")

    if len(common_keys) == 0:
        print("❌ Error: Zero matching keys! Check model structures.")
        sys.exit(1)

    # 4. Perform Selective Interpolation
    print("\n🚀 Filtering and interpolating tensors...")
    merged_sd = {}
    
    # Pre-copy non-interpolated keys
    for k in king_keys - chall_keys:
        merged_sd[k] = king_sd[k]
    for k in chall_keys - king_keys:
        merged_sd[k] = chall_sd[k]

    step_count = 0
    interpolated_count = 0
    protected_count = 0
    total_keys = len(common_keys)
    
    for k in common_keys:
        t_king = king_sd[k]
        t_chall = chall_sd[k]
        dtype = t_king.dtype

        # Identify self-attention projection weights
        # Usually containing "self_attn", "self_attention", or "attn"
        is_attention = "self_attn" in k or "self_attention" in k or ".attn." in k

        if is_attention:
            # Protect attention: keep 100% King weights to prevent representation map blurring
            merged_sd[k] = t_king
            protected_count += 1
        else:
            # Interpolate feed-forward, projector, layer norms, and action heads
            t_merged = alpha * t_chall.to(torch.float32) + (1.0 - alpha) * t_king.to(torch.float32)
            merged_sd[k] = t_merged.to(dtype)
            interpolated_count += 1

        step_count += 1
        if step_count % 100 == 0 or step_count == total_keys:
            print(f"   -> Processed {step_count}/{total_keys} keys (interpolated: {interpolated_count}, protected: {protected_count})...")

    # 5. Export Output safetensors
    os.makedirs(output_dir, exist_ok=True)
    out_weights = os.path.join(output_dir, "model.safetensors")
    print(f"\n💾 Saving selective soup model weights to: {out_weights} ...")
    st.save_file(merged_sd, out_weights)
    print("   -> model.safetensors saved successfully.")

    # 6. Copy surrounding files and metadata (prioritize King configuration files)
    print("\n📁 Packaging structural assets and configuration files...")
    
    # Copy config.json
    config_src = os.path.join(king_dir, "config.json")
    if os.path.exists(config_src):
        shutil.copy(config_src, os.path.join(output_dir, "config.json"))
        print("   -> config.json copied from King.")
    else:
        config_src = os.path.join(challenger_dir, "config.json")
        if os.path.exists(config_src):
            shutil.copy(config_src, os.path.join(output_dir, "config.json"))
            print("   -> config.json copied from Challenger.")

    # Copy assets/ directory (Normalization stats)
    assets_src = os.path.join(king_dir, "assets")
    assets_dst = os.path.join(output_dir, "assets")
    if os.path.exists(assets_src):
        if os.path.exists(assets_dst):
            shutil.rmtree(assets_dst)
        shutil.copytree(assets_src, assets_dst)
        print("   -> assets/ folder (normalization statistics) copied from King.")

    # Create custom round_info.json
    round_info = {
        "model": "pi05",
        "config": "pi05_libero_soup_selective",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "soup_components": {
            "king": king_dir,
            "challenger": challenger_dir,
            "alpha": alpha,
            "protected_attn_keys": protected_count,
            "interpolated_keys": interpolated_count
        },
        "description": f"Selective Model Soup (alpha={alpha}) protecting attention mappings while merging language-action capabilities."
    }
    with open(os.path.join(output_dir, "round_info.json"), "w") as f:
        json.dump(round_info, f, indent=2)
    print("   -> round_info.json packaged successfully.")

    print("\n🎉 SELECTIVE MODEL SOUP ASSEMBLY COMPLETE!")
    print(f"   Output saved at: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
