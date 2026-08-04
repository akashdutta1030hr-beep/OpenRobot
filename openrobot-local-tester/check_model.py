#!/usr/bin/env python3
"""
check_model.py — Standalone Validator Model Structure Pre-check

Replicates the exact CPU-only check conducted by the real validator before GPU time is spent.
Ensures the repository is compatible and will not be marked as 'failed' or 'rejected'.
"""

import os
import sys
import argparse
import json

def parse_args():
    parser = argparse.ArgumentParser(description="Standalone Validator Pre-check")
    parser.add_argument("--model", type=str, required=True, help="Path to local model directory")
    return parser.parse_args()

def main():
    args = parse_args()
    model_dir = args.model

    print("=" * 60)
    print(f"🔍 [Validator Pre-check] Analyzing: {model_dir}")
    print("=" * 60)

    if not os.path.isdir(model_dir):
        print(f"❌ Error: Directory '{model_dir}' does not exist.")
        sys.exit(1)

    # 1. Check for complete checkpoints (either params/ folder or model.safetensors)
    has_jax = os.path.exists(os.path.join(model_dir, "params"))
    has_pytorch = os.path.exists(os.path.join(model_dir, "model.safetensors"))

    if not (has_jax or has_pytorch):
        print("❌ Error: Missing complete model weights.")
        print("   The validator only accepts complete model checkpoints.")
        print("   -> Missing 'params/' (JAX Orbax folder) OR 'model.safetensors' (PyTorch).")
        print("   ⚠️  A bare LoRA adapter (adapter_config.json + adapter_model.safetensors) is NOT allowed.")
        sys.exit(1)

    if has_jax:
        print("✅ Found complete JAX checkpoint ('params/' directory).")
    if has_pytorch:
        print("✅ Found complete PyTorch checkpoint ('model.safetensors').")

    # 2. Check for normalization statistics (norm_stats.json)
    stats_relative_path = os.path.join("assets", "physical-intelligence", "libero", "norm_stats.json")
    stats_path = os.path.join(model_dir, stats_relative_path)

    if not os.path.exists(stats_path):
        print(f"❌ Error: Missing normalization statistics.")
        print(f"   Expected file path: {stats_relative_path}")
        print("   Without this file, the validator cannot map VLA action dimensions and will reject the model.")
        sys.exit(1)

    print("✅ Found normalization statistics ('assets/physical-intelligence/libero/norm_stats.json').")

    # 3. Verify format of norm_stats.json
    try:
        with open(stats_path, "r") as f:
            stats = json.load(f)
        
        # Support both wrapped {"norm_stats": {"state": ..., "actions": ...}} and flat structures
        if "norm_stats" in stats and isinstance(stats["norm_stats"], dict):
            stats = stats["norm_stats"]
        
        if "state" not in stats or "actions" not in stats:
            print("❌ Error: 'norm_stats.json' must contain 'state' and 'actions' root or nested keys.")
            sys.exit(1)

        state_keys = ["mean", "std", "q01", "q99"]
        for k in state_keys:
            if k not in stats["state"]:
                print(f"❌ Error: 'state' inside 'norm_stats.json' is missing '{k}' key.")
                sys.exit(1)
            if k not in stats["actions"]:
                print(f"❌ Error: 'actions' inside 'norm_stats.json' is missing '{k}' key.")
                sys.exit(1)

        print("✅ Normalization statistics file format is VALID.")
    except Exception as e:
        print(f"❌ Error parsing 'norm_stats.json': {e}")
        sys.exit(1)

    # 4. Success summary
    print("\n" + "=" * 60)
    print("🎉 SUCCESS: Model structure is 100% VALID for submission!")
    print("   This model will successfully pass the validator pre-check gate.")
    print("=" * 60)

if __name__ == "__main__":
    main()
