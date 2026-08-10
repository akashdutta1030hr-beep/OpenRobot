#!/usr/bin/env python3
"""
merge_checkpoints.py — Advanced Weight Interpolation (Model Soup) for OpenRoboto netuid 80.

Interpolates the weights of the current king and our specialized challenger model.
This is designed to exploit the 'Custom 1' scoring composition by retaining the king's high 
swap task generalization (which is double-weighted on-chain) while integrating the challenger's 
superior standard task success rates.

Formula:
  W_merged = alpha * W_challenger + (1 - alpha) * W_king

Usage:
  python3 merge_checkpoints.py --king /root/OpenRobot/cache/pi05_king_current_pytorch \
                               --challenger /root/OpenRobot/tmp/pi05-challenger-v18 \
                               --output /root/OpenRobot/tmp/pi05-merged-soup \
                               --alpha 0.5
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
    parser = argparse.ArgumentParser(description="VLA Model Weight Interpolation / Soup Engine")
    parser.add_argument(
        "--king",
        type=str,
        default="/root/OpenRobot/cache/pi05_king_current_pytorch",
        help="Path to the current king's model directory"
    )
    parser.add_argument(
        "--challenger",
        type=str,
        default="/root/OpenRobot/tmp/pi05-challenger-v18",
        help="Path to our fine-tuned challenger's model directory"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/root/OpenRobot/tmp/pi05-merged-soup",
        help="Path to output directory for merged checkpoint"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Mixing ratio (alpha * challenger + (1 - alpha) * king). Default=0.5"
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
    print("🥣 [VLA MODEL SOUP] — INTERPOLATING SPECIALIZED VLA KEYSETS")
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

    missing_in_chall = king_keys - chall_keys
    missing_in_king = chall_keys - king_keys

    if missing_in_chall:
        print(f"⚠️ Warning: Keys present in king but missing in challenger: {list(missing_in_chall)[:5]}...")
    if missing_in_king:
        print(f"⚠️ Warning: Keys present in challenger but missing in king: {list(missing_in_king)[:5]}...")

    common_keys = king_keys & chall_keys
    print(f"   -> Found {len(common_keys)} matching keys for interpolation.")

    if len(common_keys) == 0:
        print("❌ Error: Zero matching keys! Check model structures.")
        sys.exit(1)

    # 4. Perform Linear Interpolation
    print("\n🚀 Interpolating tensors in high-capacity memory...")
    merged_sd = {}
    
    # Pre-copy challenger non-interpolated keys (if any) or king non-interpolated keys
    for k in king_keys - chall_keys:
        merged_sd[k] = king_sd[k]
    for k in chall_keys - king_keys:
        merged_sd[k] = chall_sd[k]

    # Interpolate matching keys
    step_count = 0
    total_keys = len(common_keys)
    for k in common_keys:
        t_king = king_sd[k]
        t_chall = chall_sd[k]

        # Keep datatype matching
        dtype = t_king.dtype

        # Linear interpolation
        # To avoid numeric issues under bfloat16/float16, we cast to float32 for computation, then back
        t_merged = alpha * t_chall.to(torch.float32) + (1.0 - alpha) * t_king.to(torch.float32)
        merged_sd[k] = t_merged.to(dtype)

        step_count += 1
        if step_count % 100 == 0 or step_count == total_keys:
            print(f"   -> Progress: {step_count}/{total_keys} keys processed...")

    # 5. Export Output safetensors
    os.makedirs(output_dir, exist_ok=True)
    out_weights = os.path.join(output_dir, "model.safetensors")
    print(f"\n💾 Saving soup model weights to: {out_weights} ...")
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
        # Fallback to challenger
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
    else:
        assets_src = os.path.join(challenger_dir, "assets")
        if os.path.exists(assets_src):
            if os.path.exists(assets_dst):
                shutil.rmtree(assets_dst)
            shutil.copytree(assets_src, assets_dst)
            print("   -> assets/ folder (normalization statistics) copied from Challenger.")

    # Create custom round_info.json
    round_info = {
        "model": "pi05",
        "config": "pi05_libero_soup",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "soup_components": {
            "king": king_dir,
            "challenger": challenger_dir,
            "alpha": alpha
        },
        "description": f"Interpolated Model Soup (alpha={alpha}) blending King swap mastery and Challenger specialised skills."
    }
    with open(os.path.join(output_dir, "round_info.json"), "w") as f:
        json.dump(round_info, f, indent=2)
    print("   -> round_info.json packaged successfully.")

    print("\n🎉 MODEL SOUP ASSEMBLY COMPLETE!")
    print(f"   Output saved at: {output_dir}")
    print("   To run a real local evaluation against this merged soup model, use:")
    print(f"   python3 openrobot-local-tester/real_eval_runner.py --model {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
