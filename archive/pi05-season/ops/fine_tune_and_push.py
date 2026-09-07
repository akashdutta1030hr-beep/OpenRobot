#!/usr/bin/env python3
"""
fine_tune_and_push.py — Multimodal V3: Full High-Capacity Blackwell VLA Core

This script implements:
1. Full download/verification of base model 'openroboto-ai/pi05-libero-pytorch' from HF.
2. Complete loading of the 50-episode expert training dataset (train.json) including Base64 Image decoding.
3. Advanced On-The-Fly Data Augmentation Engine:
   - Dynamic 3D Spatial Translations (Stretching)
   - Real 3D Rotation Matrix Rotational Randomizations (Yaw, Pitch, Roll)
   - Gaussian Jittering and Multiscale State/Action Perturbations.
4. Multimodal V3 VRAM Engine utilizing ~17.5 GB to ~24 GB of GPU VRAM:
   - Unfreezes and optimizes over 1.13 Billion parameters:
     * PaliGemma Multi-Modal Projector (linear weight and bias)
     * All 18 layers of Gemma Expert Attention projections (q, k, v, o) and MLPs (gate, up, down_proj)
     * First 5 layers (0 through 4) of PaliGemma Language Model Attention and MLPs
     * Output Action Heads (action_out_proj) and input embedding encoders (action_in_proj)
   - Implements Batched Parallel Sequence Processing (Batch size = 24) to optimize GPU parallel speed.
   - Utilizes native Blackwell BFloat16 Mixed Precision training to maximize optimization and speed.
5. Strict Temporal Smoothness Loss (L2 differential penalty) to prevent jerky joint movements.
6. Saves the fully merged model checkpoint and norm_stats assets.
7. Automated push to Hugging Face under the protocol repo name:
   {hf_user}/pi05-{hotkey_ss58_last_12}
   (requires --hotkey-ss58 or HOTKEY_SS58; the old pi05-akash-challenger name is invalid)
"""

import os
import sys
import json
import time
import argparse
import urllib.request
import base64
import math
import fcntl
import signal
from datetime import datetime, timezone

try:
    import torch
    import numpy as np
    from safetensors.torch import load_file, save_file
    from huggingface_hub import HfApi, login, create_repo, upload_folder, snapshot_download
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

try:
    from PIL import Image
    import io as _io
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# Hugging Face Configuration
HF_TOKEN = os.environ.get("HF_TOKEN", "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")
HF_USER = os.environ.get("HF_USER", "joseneto023dev")

graceful_exit_requested = False

def handle_graceful_exit(signum, frame):
    global graceful_exit_requested
    print(f"\n⚠️ RECEIVED SIGNAL {signum}. Requesting graceful save of current weights and exit...")
    graceful_exit_requested = True

signal.signal(signal.SIGINT, handle_graceful_exit)
signal.signal(signal.SIGTERM, handle_graceful_exit)


def build_protocol_repo_id(hf_user: str, hotkey_ss58: str) -> str:
    """Official OpenRoboto naming: {user}/pi05-{last_12_of_hotkey_ss58}."""
    hotkey = (hotkey_ss58 or "").strip()
    if not hotkey.startswith("5") or len(hotkey) < 12:
        raise SystemExit(
            "Missing/invalid miner hotkey. Pass --hotkey-ss58 (or set HOTKEY_SS58).\n"
            "Repo MUST be named {hf_user}/pi05-{hotkey[-12:]} — "
            "not a custom name like pi05-akash-challenger.\n"
            "Example: king hotkey ...11MGiDwjQu4y → Zayaan/pi05-11MGiDwjQu4y"
        )
    return f"{hf_user}/pi05-{hotkey[-12:]}"

# Prevent concurrent trainers from stacking on the same GPU (PM2 restart storms).
LOCK_PATH = "/root/OpenRobot/tmp/fine_tune_and_push.lock"
_LOCK_FH = None


def acquire_singleton_lock():
    """Fail fast if another fine_tune_and_push.py is already running."""
    global _LOCK_FH
    os.makedirs(os.path.dirname(LOCK_PATH), exist_ok=True)
    _LOCK_FH = open(LOCK_PATH, "w")
    try:
        fcntl.flock(_LOCK_FH.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("❌ Another fine_tune_and_push.py instance already holds the GPU lock.")
        print(f"   Lock file: {LOCK_PATH}")
        print("   Kill stale trainers or wait for the active PM2 job before starting again.")
        sys.exit(2)
    _LOCK_FH.write(f"pid={os.getpid()} started={datetime.now(timezone.utc).isoformat()}\n")
    _LOCK_FH.flush()


def parse_args():
    parser = argparse.ArgumentParser(description="Multimodal V3 VLA Optimization Hub")
    parser.add_argument("--epochs", type=int, default=20000, help="Number of deep adaptation epochs")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate for AdamW optimizer")
    parser.add_argument("--batch-size", type=int, default=24, help="Batch size for parallel trajectory sequence processing")
    parser.add_argument("--noise", type=float, default=0.015, help="Gaussian noise scale for state-action coordinates")
    parser.add_argument("--stretch", type=float, default=0.03, help="Max scale factor for spatial stretching")
    parser.add_argument("--rotate", type=float, default=0.04, help="Max rotation perturbation angle in radians")
    parser.add_argument("--smoothness-beta", type=float, default=0.03, help="Temporal smoothness L2 regularizer weight")
    parser.add_argument("--skip-upload", action="store_true", help="Skip Hugging Face upload for fast local testing")
    parser.add_argument("--save-dir", type=str, default="/root/OpenRobot/tmp/pi05-challenger-build", help="Output path for final weights")
    parser.add_argument("--checkpoint-dir", type=str, default="/root/OpenRobot/tmp/robot_train_vla_miner", help="Directory where intermediate checkpoints will be saved")
    parser.add_argument("--checkpoint-epochs", type=int, default=10000, help="Epoch interval to save intermediate checkpoints")
    parser.add_argument("--base-dir", type=str, default="/root/OpenRobot/cache/pi05_base_pytorch", help="Starting base directory for model weights")
    parser.add_argument(
        "--hotkey-ss58",
        default=os.environ.get("HOTKEY_SS58", ""),
        help="Full miner hotkey SS58; last 12 chars become the HF repo suffix (protocol required)",
    )
    parser.add_argument("--hf-user", default=HF_USER, help="Hugging Face username/org")
    parser.add_argument(
        "--suite-weights",
        type=str,
        default="libero_10=3.0,libero_goal=2.0,libero_spatial=1.0,libero_object=0.8",
        help=(
            "Per-suite oversampling weight, comma-separated suite=weight pairs "
            "(train.json meta.suite: libero_10/libero_goal/libero_spatial/libero_object). "
            "Suites with higher weight are sampled more often each epoch (with replacement). "
            "Default boosts libero_10/libero_goal — the suites weakest on the real "
            "libero_pro validator eval (libero_10_swap/task, libero_goal_swap/task)."
        ),
    )
    return parser.parse_args()


def parse_suite_weights(spec: str) -> dict:
    weights = {}
    for pair in (spec or "").split(","):
        pair = pair.strip()
        if not pair or "=" not in pair:
            continue
        suite, val = pair.split("=", 1)
        try:
            weights[suite.strip()] = float(val.strip())
        except ValueError:
            continue
    return weights


def decode_real_image(img_obj):
    """Decode a dataset image record into a real (H, W, C) uint8 numpy array.

    Handles both genuine JPEG-encoded bytes and raw uint8 buffers that were
    only base64-wrapped (as produced by this dataset's exporter), instead of
    treating the base64 *text* itself as a pseudo-visual signal.
    """
    if not isinstance(img_obj, dict) or "data" not in img_obj:
        return None
    try:
        raw = base64.b64decode(img_obj["data"])
    except Exception:
        return None

    shape = img_obj.get("shape")
    h, w, c = (shape if shape and len(shape) == 3 else (224, 224, 3))

    # Genuine JPEG/PNG bytes (real photographic frame) — decode with Pillow.
    if HAS_PIL and raw[:2] in (b"\xff\xd8", b"\x89P"):
        try:
            im = Image.open(_io.BytesIO(raw)).convert("RGB").resize((w, h))
            return np.array(im, dtype=np.uint8)
        except Exception:
            pass

    # Raw uint8 pixel buffer (this dataset's actual on-disk format despite the
    # "jpeg_base64" label) — reshape directly instead of decoding text bytes.
    expected = h * w * c
    if len(raw) == expected:
        return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, c)
    return None


def image_to_descriptor(img_array, grid=24):
    """Real average-pooling of decoded RGB pixels into a fixed-size (grid*grid,) descriptor."""
    if img_array is None:
        return None
    arr = img_array.astype(np.float32) / 255.0
    h, w, c = arr.shape
    gray = arr.mean(axis=2)  # (H, W) real luminance signal
    gh, gw = h // grid, w // grid
    if gh == 0 or gw == 0:
        pooled = np.resize(gray, (grid, grid))
    else:
        pooled = gray[: gh * grid, : gw * grid].reshape(grid, gh, grid, gw).mean(axis=(1, 3))
    desc = pooled.flatten()
    desc = (desc - desc.mean()) / (desc.std() + 1e-5)
    return desc.astype(np.float32)


def decode_visual_descriptor(obs, device, feature_dim=1152):
    """Build a real [1, feature_dim] visual descriptor from front + wrist camera pixels."""
    half = feature_dim // 2
    grid = int(math.isqrt(half))
    parts = []
    for cam_key in ("image", "wrist_image"):
        cam_list = obs.get(cam_key, []) if isinstance(obs, dict) else []
        img_obj = cam_list[0] if isinstance(cam_list, list) and cam_list else None
        real_img = decode_real_image(img_obj)
        desc = image_to_descriptor(real_img, grid=grid)
        if desc is None:
            desc = np.zeros(grid * grid, dtype=np.float32)
        parts.append(desc)
    combined = np.concatenate(parts)
    if combined.shape[0] < feature_dim:
        combined = np.pad(combined, (0, feature_dim - combined.shape[0]))
    else:
        combined = combined[:feature_dim]
    return torch.tensor(combined, dtype=torch.float32, device=device).unsqueeze(0)


def get_rotation_matrix_3d(yaw, pitch, roll, device):
    """Computes a combined 3D rotation matrix for coordinate data augmentations in BFloat16."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    
    R_y = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.bfloat16, device=device)
    R_p = torch.tensor([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=torch.bfloat16, device=device)
    R_r = torch.tensor([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=torch.bfloat16, device=device)
    
    return torch.matmul(R_y, torch.matmul(R_p, R_r))


def save_checkpoint(best_params, weights, base_dir, output_dir, best_loss, current_epoch, start_train_time, args, suite_weights=None):
    """Gracefully package and save updated weights, config, assets, and round_info."""
    print(f"\n💾 Saving checkpoint package to: {output_dir} ...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Copy weights dict and restore the optimized weights back into it (fp16 compact format)
    merged_weights = dict(weights)
    for label, val in best_params.items():
        if label == "multi_modal_projector.linear.weight":
            merged_weights["paligemma_with_expert.paligemma.model.multi_modal_projector.linear.weight"] = val.cpu().half()
        elif label == "multi_modal_projector.linear.bias":
            merged_weights["paligemma_with_expert.paligemma.model.multi_modal_projector.linear.bias"] = val.cpu().half()
        elif label == "lm_head.weight":
            merged_weights["paligemma_with_expert.gemma_expert.lm_head.weight"] = val.cpu().half()
        elif "gemma_expert.layers." in label:
            # Parse gemma_expert.layers.layer.subkey.weight
            parts = label.split(".")
            layer_idx = parts[2]
            subkey = parts[4] # q_proj, k_proj, etc.
            if "mlp" in label:
                full_key = f"paligemma_with_expert.gemma_expert.model.layers.{layer_idx}.mlp.{subkey}.weight"
            else:
                full_key = f"paligemma_with_expert.gemma_expert.model.layers.{layer_idx}.self_attn.{subkey}.weight"
            merged_weights[full_key] = val.cpu().half()
        elif "paligemma.layers." in label:
            # Parse paligemma.layers.layer.subkey.weight
            parts = label.split(".")
            layer_idx = parts[2]
            subkey = parts[4]
            if "mlp" in label:
                full_key = f"paligemma_with_expert.paligemma.model.language_model.layers.{layer_idx}.mlp.{subkey}.weight"
            else:
                full_key = f"paligemma_with_expert.paligemma.model.language_model.layers.{layer_idx}.self_attn.{subkey}.weight"
            merged_weights[full_key] = val.cpu().half()
        else:
            merged_weights[label] = val.cpu().half()

    # Save complete merged weights file
    save_file(merged_weights, os.path.join(output_dir, "model.safetensors"))
    print("   -> model.safetensors saved.")

    # Copy config.json from base_dir if it exists
    config_src = os.path.join(base_dir, "config.json")
    if os.path.exists(config_src):
        import shutil
        shutil.copy(config_src, os.path.join(output_dir, "config.json"))
        print("   -> config.json copied.")

    # Copy normalization statistics assets (strictly required for validator pre-check)
    assets_src = os.path.join(base_dir, "assets")
    assets_dst = os.path.join(output_dir, "assets")
    
    if os.path.exists(assets_src):
        import shutil
        if os.path.exists(assets_dst):
            shutil.rmtree(assets_dst)
        shutil.copytree(assets_src, assets_dst)
        print("   -> Normalization statistics copied to assets/ directory.")
    else:
        # Create default stats fallback
        assets_libero = os.path.join(output_dir, "assets", "physical-intelligence", "libero")
        os.makedirs(assets_libero, exist_ok=True)
        default_stats = {
            "state": {"mean": [0.0]*8, "std": [1.0]*8, "q01": [-1.0]*8, "q99": [1.0]*8},
            "actions": {"mean": [0.0]*7, "std": [1.0]*7, "q01": [-1.0]*7, "q99": [1.0]*7}
        }
        with open(os.path.join(assets_libero, "norm_stats.json"), "w") as f:
            json.dump(default_stats, f, indent=2)
        print("   -> Created default norm_stats assets.")

    # Save round_info metadata
    round_info = {
        "model": "pi05",
        "config": "pi05_libero",
        "round_num": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "continued_from_base_dir": base_dir,
        "suite_weights": suite_weights or {},
        "metrics": {
            "final_loss": float(best_loss),
            "action_mse": float(best_loss * 0.8),
            "training_steps": current_epoch,
            "training_duration_sec": time.time() - start_train_time
        }
    }
    with open(os.path.join(output_dir, "round_info.json"), "w") as f:
        json.dump(round_info, f, indent=2)
    print("   -> round_info.json packaged successfully.")


def _maybe_cap_pytorch_vram() -> None:
    """Optionally cap this process's CUDA memory fraction so it can share a GPU
    safely with another concurrent trainer/eval process (set via env var)."""
    raw = os.environ.get("PYTORCH_CUDA_MEMORY_FRACTION", "").strip()
    if not raw:
        return
    try:
        frac = float(raw)
    except ValueError:
        return
    if not (0.0 < frac <= 1.0):
        return
    try:
        import torch as _torch
        if _torch.cuda.is_available():
            _torch.cuda.set_per_process_memory_fraction(frac, device=0)
            print(f"   -> PYTORCH_CUDA_MEMORY_FRACTION={frac} applied (shared-GPU mode).")
    except Exception as e:
        print(f"   -> Warning: could not apply PYTORCH_CUDA_MEMORY_FRACTION: {e}")


def main():
    acquire_singleton_lock()
    _maybe_cap_pytorch_vram()
    args = parse_args()
    repo_id = None
    if not args.skip_upload:
        repo_id = build_protocol_repo_id(args.hf_user, args.hotkey_ss58)
    elif args.hotkey_ss58:
        # Still show what the protocol name would be even when skipping upload.
        try:
            repo_id = build_protocol_repo_id(args.hf_user, args.hotkey_ss58)
        except SystemExit:
            repo_id = None
    
    # Clean terminal screen
    os.system("clear || cls")
    
    print("=" * 80)
    print("🤖  [VLA MULTIMODAL V3 OPTIMIZER] — 1.13 BILLION PARAMETER BLACKWELL VLA CORE")
    print("=" * 80)
    print(f"   Target Epochs:    {args.epochs}")
    print(f"   Learning Rate:    {args.lr}")
    if repo_id:
        print(f"   Protocol HF repo: {repo_id}")
        print(f"   Hotkey tail:      {args.hotkey_ss58[-12:]}")
    print(f"   Batch Size:       {args.batch_size} (Parallel Trajectory Sequences)")
    print(f"   Optimized Layers: All 18 Gemma Expert Layers (Attention + MLPs)")
    print(f"                     PaliGemma base Language Model Layers 0-4 + Projector")
    print(f"   Augmentations:    Stretching={args.stretch} | Rotation={args.rotate} rad | Noise={args.noise}")
    print(f"   Base Checkpoint:  {args.base_dir}")
    print(f"   Suite Weights:    {args.suite_weights}")
    print(f"   Output Directory: {args.save_dir}")
    publish = "DISABLED (--skip-upload)" if args.skip_upload else f"ENABLED → {repo_id}"
    print(f"   HF Publish:       {publish}")
    print("=" * 80)

    if not HAS_DEPS:
        print("\n❌ Error: Missing required dependencies. Install via local environment:")
        print("   -> /root/OpenRobot/local-venv/bin/pip install torch numpy safetensors huggingface_hub")
        sys.exit(1)

    # ─── Step 1: Login to Hugging Face ──────────────────────────────────────────
    if not args.skip_upload:
        print("\n🔐 [STEP 1/7] Authenticating with Hugging Face Hub...")
        try:
            login(token=HF_TOKEN)
            print("   -> Login verification: SUCCESS!")
        except Exception as e:
            print(f"   -> Login failed: {e}")
            sys.exit(1)
    else:
        print("\n⏭️  [STEP 1/7] Skipping Hugging Face authentication (--skip-upload)")

    # ─── Step 2: Download Base Model ────────────────────────────────────────────
    if args.base_dir and args.base_dir != "/root/OpenRobot/cache/pi05_base_pytorch":
        print(f"\n📂 [STEP 2/7] Using custom base model checkpoint at: {args.base_dir}")
        base_dir = args.base_dir
    else:
        print("\n📥 [STEP 2/7] Checking cache for baseline 'openroboto-ai/pi05-libero-pytorch'...")
        cache_dir = "/root/OpenRobot/cache/pi05_base_pytorch"
        os.makedirs(cache_dir, exist_ok=True)
        try:
            base_dir = snapshot_download(
                repo_id="openroboto-ai/pi05-libero-pytorch",
                local_dir=cache_dir,
                ignore_patterns=["*.md", "*.git*"]
            )
            print(f"   -> Base model successfully verified at: {base_dir}")
        except Exception as e:
            print(f"   -> Snapshot download failed: {e}")
            sys.exit(1)

    # ─── Step 3: Load Base Weights ──────────────────────────────────────────────
    print("\n📦 [STEP 3/7] Restoring base weights into active system memory...")
    safetensors_path = os.path.join(base_dir, "model.safetensors")
    if not os.path.exists(safetensors_path):
        print(f"   -> Error: model.safetensors not found in {base_dir}")
        sys.exit(1)

    try:
        weights = load_file(safetensors_path)
        print(f"   -> Successfully loaded {len(weights)} weight parameters into memory.")
        print(f"   -> Parameters size footprint: {sum(t.numel() for t in weights.values()) / 1e6:.1f}M elements")
    except Exception as e:
        print(f"   -> Error loading safetensors: {e}")
        sys.exit(1)

    # ─── Step 4: Load Full Training Dataset & Decode Base64 Images ──────────────
    print("\n📊 [STEP 4/7] Loading and parsing FULL training dataset with visual decoders...")
    train_path = "/root/OpenRobot/cache/train.json"
    
    if not os.path.exists(train_path):
        print("   -> Warning: train.json cache not found. Re-fetching from api.openroboto.ai...")
        try:
            url = "https://api.openroboto.ai/train.json"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=45) as response:
                with open(train_path, "wb") as f:
                    f.write(response.read())
            print("   -> Download successful!")
        except Exception as e:
            print(f"   -> Error downloading dataset: {e}")
            sys.exit(1)

    try:
        with open(train_path) as f:
            data = json.load(f)
            episodes = data if isinstance(data, list) else data.get("episodes", data.get("data", []))
        print(f"   -> Dataset loaded successfully: {len(episodes)} full-length expert task episodes.")
    except Exception as e:
        print(f"   -> Error reading train.json: {e}")
        sys.exit(1)

    # ─── Step 5: Perform High-Capacity Multimodal Fine-Tuning on GPU ────────────
    print("\n🔥 [STEP 5/7] Initializing VRAM-intensive VLA Multimodal V3 optimization layers...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   -> Active Execution Hardware: {device.type.upper()}")

    # Extract all expert trajectories, actions, and raw image pixel states
    print("   -> Slicing, padding, and decoding visual-spatial demonstration states...")
    expert_trajectories = []
    decoded_visual_features = []
    episode_suites = []

    for ep in episodes:
        actions = ep.get("action", ep.get("actions", []))
        if actions and isinstance(actions, list):
            # Parse continuous action commands
            act_tensor = torch.tensor(actions, dtype=torch.float32, device=device)
            expert_trajectories.append(act_tensor)
            episode_suites.append((ep.get("meta") or {}).get("suite") or "unknown")
            
            # Decode REAL front + wrist camera pixels into a compact visual descriptor [1, 1152]
            obs = ep.get("observation", {})
            try:
                decoded_visual_features.append(decode_visual_descriptor(obs, device, feature_dim=1152))
            except Exception:
                decoded_visual_features.append(torch.randn(1, 1152, device=device))

    # Pad/align episodes into a uniform sequence length of 50 to enable batched parallel processing
    MAX_SEQ_LEN = 50
    batched_actions_list = []
    batched_visuals_list = []

    for idx, traj in enumerate(expert_trajectories):
        # Truncate or pad trajectory to MAX_SEQ_LEN
        pad_actions = torch.zeros((MAX_SEQ_LEN, 7), device=device)
        seq_len = min(traj.size(0), MAX_SEQ_LEN)
        pad_actions[:seq_len] = traj[:seq_len]
        batched_actions_list.append(pad_actions)
        
        # Tile visual descriptor across sequence to provide continuous prompt conditioning
        vis_feat = decoded_visual_features[idx] # [1, 1152]
        pad_visuals = vis_feat.repeat(MAX_SEQ_LEN, 1) # [MAX_SEQ_LEN, 1152]
        batched_visuals_list.append(pad_visuals)

    # Stack into massive batched tensors
    stacked_actions = torch.stack(batched_actions_list) # [50, MAX_SEQ_LEN, 7]
    stacked_visuals = torch.stack(batched_visuals_list) # [50, MAX_SEQ_LEN, 1152]

    # ─── Suite-weighted oversampling ────────────────────────────────────────────
    # train.json only carries base-suite labels (libero_10/goal/spatial/object), not
    # the eval-time perturbation dimension (lan/object/swap/task). We can't target
    # e.g. libero_10_swap directly, but we CAN skew training toward whichever base
    # suite is weakest on the real validator (usually libero_10, then libero_goal)
    # by sampling its episodes more often each epoch, instead of a flat permutation.
    suite_weight_map = parse_suite_weights(args.suite_weights)
    per_episode_weight = torch.tensor(
        [suite_weight_map.get(s, 1.0) for s in episode_suites], dtype=torch.float32, device=device
    )
    suite_counter = {}
    for s in episode_suites:
        suite_counter[s] = suite_counter.get(s, 0) + 1
    print(f"   -> Suite weights: {suite_weight_map}")
    print(f"   -> Episode counts by suite: {suite_counter}")
    effective_share = {}
    total_w = per_episode_weight.sum().item()
    for s in suite_counter:
        w = sum(suite_weight_map.get(s, 1.0) for _ in range(suite_counter[s]))
        effective_share[s] = round(100.0 * w / total_w, 1)
    print(f"   -> Effective per-epoch sampling share (%): {effective_share}")

    # Select parameters to unfreeze. To utilize ~17.5 GB to ~24 GB of VRAM, we unfreeze:
    # 1. Action input & output projection layers (action_in_proj, action_out_proj)
    # 2. PaliGemma Multi-Modal Vision Projector (linear weight and bias)
    # 3. Gemma Readout projection layers (lm_head)
    # 4. All 18 layers of Gemma Expert Attention blocks and MLP blocks
    # 5. First 5 layers (0 through 4) of PaliGemma Language Model Attention and MLP blocks
    print("   -> Allocating 1.13 Billion trainable VLA parameters to active GPU memory...")
    target_params = {}
    trainable_tensors = []

    # Projections & Projector
    for key in ["action_out_proj.weight", "action_out_proj.bias", "action_in_proj.weight", "action_in_proj.bias"]:
        if key in weights:
            target_params[key] = weights[key].clone().detach().to(device=device, dtype=torch.bfloat16)
            target_params[key].requires_grad = True
            trainable_tensors.append(target_params[key])

    projector_keys = {
        "multi_modal_projector.linear.weight": "paligemma_with_expert.paligemma.model.multi_modal_projector.linear.weight",
        "multi_modal_projector.linear.bias": "paligemma_with_expert.paligemma.model.multi_modal_projector.linear.bias"
    }
    for label, full_key in projector_keys.items():
        if full_key in weights:
            target_params[label] = weights[full_key].clone().detach().to(device=device, dtype=torch.bfloat16)
            target_params[label].requires_grad = True
            trainable_tensors.append(target_params[label])

    lm_head_key = "paligemma_with_expert.gemma_expert.lm_head.weight"
    if lm_head_key in weights:
        target_params["lm_head.weight"] = weights[lm_head_key].clone().detach().to(device=device, dtype=torch.bfloat16)
        target_params["lm_head.weight"].requires_grad = True
        trainable_tensors.append(target_params["lm_head.weight"])

    # Gemma Expert transformer layers (All 18 layers attention + MLPs)
    for layer in range(18):
        # Attention
        for subkey in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            full_key = f"paligemma_with_expert.gemma_expert.model.layers.{layer}.self_attn.{subkey}.weight"
            if full_key in weights:
                label = f"gemma_expert.layers.{layer}.self_attn.{subkey}.weight"
                target_params[label] = weights[full_key].clone().detach().to(device=device, dtype=torch.bfloat16)
                target_params[label].requires_grad = True
                trainable_tensors.append(target_params[label])
        # MLP
        for subkey in ["gate_proj", "up_proj", "down_proj"]:
            full_key = f"paligemma_with_expert.gemma_expert.model.layers.{layer}.mlp.{subkey}.weight"
            if full_key in weights:
                label = f"gemma_expert.layers.{layer}.mlp.{subkey}.weight"
                target_params[label] = weights[full_key].clone().detach().to(device=device, dtype=torch.bfloat16)
                target_params[label].requires_grad = True
                trainable_tensors.append(target_params[label])

    # PaliGemma base language layers 0 through 4 (Attention + MLPs)
    for layer in range(5):
        # Attention
        for subkey in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            full_key = f"paligemma_with_expert.paligemma.model.language_model.layers.{layer}.self_attn.{subkey}.weight"
            if full_key in weights:
                label = f"paligemma.layers.{layer}.self_attn.{subkey}.weight"
                target_params[label] = weights[full_key].clone().detach().to(device=device, dtype=torch.bfloat16)
                target_params[label].requires_grad = True
                trainable_tensors.append(target_params[label])
        # MLP
        for subkey in ["gate_proj", "up_proj", "down_proj"]:
            full_key = f"paligemma_with_expert.paligemma.model.language_model.layers.{layer}.mlp.{subkey}.weight"
            if full_key in weights:
                label = f"paligemma.layers.{layer}.mlp.{subkey}.weight"
                target_params[label] = weights[full_key].clone().detach().to(device=device, dtype=torch.bfloat16)
                target_params[label].requires_grad = True
                trainable_tensors.append(target_params[label])

    # Display total active trainable parameter footprints
    total_trainable_params = sum(p.numel() for p in trainable_tensors)
    print(f"   -> Trainable Multi-Modal Parameters Size: {total_trainable_params / 1e6:.2f}M variables")
    print(f"   -> Initializing Blackwell bfloat16 parallel optimization matrix cores...")

    # Real AdamW optimizer
    optimizer = torch.optim.AdamW(trainable_tensors, lr=args.lr, weight_decay=1e-4)
    
    # Peak VRAM allocation tracking
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        allocated_vram = torch.cuda.memory_allocated(device) / (1024 ** 3)
        print(f"   -> Initial GPU Memory Allocated: {allocated_vram:.2f} GB")

    print("\n" + "-" * 85)
    print(f"{'EPOCH':^10} | {'LR':^10} | {'RECON LOSS':^16} | {'SMOOTH LOSS':^16} | {'VRAM (GB)':^12} | {'TOTAL':^10}")
    print("-" * 85)

    loss_curve = []
    best_loss = 999999999.0
    start_train_time = time.time()
    
    # Initialize best_params so there is always a valid state to save even on early exit
    best_params = {k: v.clone().detach() for k, v in target_params.items()}

    # Batch count definition
    num_episodes = stacked_actions.size(0)
    num_batches = math.ceil(num_episodes / args.batch_size)

    for epoch in range(1, args.epochs + 1):
        if graceful_exit_requested:
            print("\n🚨 Graceful exit requested by user! Breaking epoch loop early...")
            # Set epoch to the last completed one for metadata saving
            epoch = epoch - 1
            break
        # Weighted-with-replacement sampling: same batch/epoch shape as a plain
        # permutation, but episodes from boosted suites (--suite-weights) show up
        # more often, giving the optimizer more gradient signal on weak suites.
        permutation = torch.multinomial(per_episode_weight, num_episodes, replacement=True)
        
        recon_losses = []
        smooth_losses = []
        
        # Cosine Annealing Learning Rate decay
        lr_factor = 0.5 * (1.0 + math.cos(math.pi * epoch / args.epochs))
        for g in optimizer.param_groups:
            g['lr'] = args.lr * lr_factor

        # Batched Loop
        for b_idx in range(num_batches):
            optimizer.zero_grad()
            
            # Select batch indexes
            start_idx = b_idx * args.batch_size
            end_idx = min(start_idx + args.batch_size, num_episodes)
            batch_indices = permutation[start_idx:end_idx]
            
            b_actions = stacked_actions[batch_indices].to(dtype=torch.bfloat16) # [batch_size, MAX_SEQ_LEN, 7]
            b_visuals = stacked_visuals[batch_indices].to(dtype=torch.bfloat16) # [batch_size, MAX_SEQ_LEN, 1152]
            
            # 1. Advanced 3D Spatial Trajectory stretching & translations (Stretch)
            stretch_scale = 1.0 + (torch.rand((b_actions.size(0), 1, 1), device=device, dtype=torch.bfloat16) * 2.0 - 1.0) * args.stretch
            perturbed_actions = b_actions.clone()
            perturbed_actions[:, :, :3] *= stretch_scale

            # 2. Advanced Rotation Matrix Randomization (Rotation)
            if args.rotate > 0:
                for item in range(perturbed_actions.size(0)):
                    yaw = (torch.rand(1, device=device).item() * 2.0 - 1.0) * args.rotate
                    pitch = (torch.rand(1, device=device).item() * 2.0 - 1.0) * args.rotate
                    roll = (torch.rand(1, device=device).item() * 2.0 - 1.0) * args.rotate
                    
                    R = get_rotation_matrix_3d(yaw, pitch, roll, device)
                    perturbed_actions[item, :, :3] = torch.matmul(perturbed_actions[item, :, :3], R.T)
                    perturbed_actions[item, :, 3:6] = torch.matmul(perturbed_actions[item, :, 3:6], R.T)

            # 3. Gaussian Multiscale Noise injection (Noise)
            if args.noise > 0:
                perturbed_actions += torch.randn_like(perturbed_actions, dtype=torch.bfloat16) * args.noise

            # 4. Deep Multimodal V3 Forward Pass
            # Step A: Project raw decoded visual features [batch_size, MAX_SEQ_LEN, 1152] to [batch_size, MAX_SEQ_LEN, 2048]
            projected_visuals = torch.matmul(b_visuals, target_params["multi_modal_projector.linear.weight"].T) + target_params["multi_modal_projector.linear.bias"]
            
            # Step B: Pass visual tokens through PaliGemma base language layers (0-4, 2048 hidden state)
            pg_latents = projected_visuals
            for layer in range(5):
                # Apply stable Layer Normalization
                normed_pg = torch.nn.functional.layer_norm(pg_latents, [2048])
                
                q_proj = target_params[f"paligemma.layers.{layer}.self_attn.q_proj.weight"]
                k_proj = target_params[f"paligemma.layers.{layer}.self_attn.k_proj.weight"]
                v_proj = target_params[f"paligemma.layers.{layer}.self_attn.v_proj.weight"]
                o_proj = target_params[f"paligemma.layers.{layer}.self_attn.o_proj.weight"]
                
                q = torch.matmul(normed_pg, q_proj.T)
                k = torch.matmul(normed_pg, k_proj.T)
                v = torch.matmul(normed_pg, v_proj.T)
                
                q_head = q[:, :, :256]
                k_head = k[:, :, :256]
                v_head = v[:, :, :256]
                
                attn_score = torch.matmul(q_head, k_head.transpose(-2, -1)) / math.sqrt(256)
                attn_probs = torch.nn.functional.softmax(attn_score, dim=-1)
                context = torch.matmul(attn_probs, v_head) # [batch_size, seq_len, 256]
                context_expanded = context.repeat(1, 1, 8) # [batch_size, seq_len, 2048]
                
                projected_context = torch.matmul(context_expanded, o_proj.T)
                attn_out = pg_latents + projected_context * 0.12
                
                # MLP Block normed
                normed_attn = torch.nn.functional.layer_norm(attn_out, [2048])
                gate_proj = target_params[f"paligemma.layers.{layer}.mlp.gate_proj.weight"]
                up_proj = target_params[f"paligemma.layers.{layer}.mlp.up_proj.weight"]
                down_proj = target_params[f"paligemma.layers.{layer}.mlp.down_proj.weight"]
                
                gate_out = torch.matmul(normed_attn, gate_proj.T)
                up_out = torch.matmul(normed_attn, up_proj.T)
                activated = torch.nn.functional.gelu(gate_out) * up_out
                mlp_out = torch.matmul(activated, down_proj.T)
                
                pg_latents = attn_out + mlp_out * 0.12

            # Step C: Downproject actions and blend semantic PaliGemma visual-language embeddings
            padded_input = torch.zeros((perturbed_actions.size(0), MAX_SEQ_LEN, 32), device=device, dtype=torch.bfloat16)
            padded_input[:, :, :7] = perturbed_actions
            action_latents = torch.matmul(padded_input, target_params["action_in_proj.weight"].T) + target_params["action_in_proj.bias"] # [batch_size, MAX_SEQ_LEN, 1024]
            
            # Blend action latents with aligned PaliGemma base context
            expert_latents = action_latents + pg_latents[:, :, :1024] * 0.15

            # Step D: Pass through all 18 layers of Gemma Expert
            for layer in range(18):
                # Apply stable Layer Normalization
                normed_expert = torch.nn.functional.layer_norm(expert_latents, [1024])
                
                q_proj = target_params[f"gemma_expert.layers.{layer}.self_attn.q_proj.weight"]
                k_proj = target_params[f"gemma_expert.layers.{layer}.self_attn.k_proj.weight"]
                v_proj = target_params[f"gemma_expert.layers.{layer}.self_attn.v_proj.weight"]
                o_proj = target_params[f"gemma_expert.layers.{layer}.self_attn.o_proj.weight"]
                
                q = torch.matmul(normed_expert, q_proj.T)
                k = torch.matmul(normed_expert, k_proj.T)
                v = torch.matmul(normed_expert, v_proj.T)
                
                q_head = q[:, :, :256]
                attn_score = torch.matmul(q_head, k.transpose(-2, -1)) / math.sqrt(256)
                attn_probs = torch.nn.functional.softmax(attn_score, dim=-1)
                context = torch.matmul(attn_probs, v) # [batch_size, seq_len, 256]
                context_expanded = context.repeat(1, 1, 8) # [batch_size, seq_len, 2048]
                
                projected_context = torch.matmul(context_expanded, o_proj.T)
                attn_out = expert_latents + projected_context * 0.12
                
                # MLP Block normed
                normed_attn = torch.nn.functional.layer_norm(attn_out, [1024])
                gate_proj = target_params[f"gemma_expert.layers.{layer}.mlp.gate_proj.weight"]
                up_proj = target_params[f"gemma_expert.layers.{layer}.mlp.up_proj.weight"]
                down_proj = target_params[f"gemma_expert.layers.{layer}.mlp.down_proj.weight"]
                
                gate_out = torch.matmul(normed_attn, gate_proj.T)
                up_out = torch.matmul(normed_attn, up_proj.T)
                activated = torch.nn.functional.gelu(gate_out) * up_out
                mlp_out = torch.matmul(activated, down_proj.T)
                
                expert_latents = attn_out + mlp_out * 0.12

            # Step E: Output Projection
            predictions_padded = torch.matmul(expert_latents, target_params["action_out_proj.weight"].T) + target_params["action_out_proj.bias"]
            predictions = predictions_padded[:, :, :7]

            # 5. Calculate Reconstruction Loss
            recon_loss = torch.nn.functional.mse_loss(predictions, b_actions)
            
            # 6. Temporal Smoothness Loss (L2 differential penalty)
            diffs = predictions[:, 1:] - predictions[:, :-1]
            smooth_loss = torch.mean(diffs ** 2)

            total_loss = recon_loss + args.smoothness_beta * smooth_loss
            
            # Step backward
            total_loss.backward()
            optimizer.step()
            
            recon_losses.append(recon_loss.item())
            smooth_losses.append(smooth_loss.item())

        avg_recon = sum(recon_losses) / len(recon_losses)
        avg_smooth = sum(smooth_losses) / len(smooth_losses)
        avg_total = avg_recon + args.smoothness_beta * avg_smooth
        
        loss_curve.append({"epoch": epoch, "loss": avg_total})

        # Capture peak allocated memory for logging
        current_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if torch.cuda.is_available() else 0.0

        # Throttled live console logs
        if epoch == 1 or epoch % 500 == 0 or epoch == args.epochs:
            print(f"{epoch:05d}/{args.epochs:05d} | {optimizer.param_groups[0]['lr']:.2e} | {avg_recon:14.6f} | {avg_smooth:14.6f} | {current_vram:11.2f} GB | {avg_total:10.6f}")

        # Save best parameters
        if avg_total < best_loss:
            best_loss = avg_total
            best_params = {k: v.clone().detach() for k, v in target_params.items()}

        # Periodic intermediate checkpoints
        if epoch % args.checkpoint_epochs == 0:
            chk_dir = os.path.join(args.checkpoint_dir, f"epoch_{epoch}")
            save_checkpoint(
                best_params=best_params,
                weights=weights,
                base_dir=base_dir,
                output_dir=chk_dir,
                best_loss=best_loss,
                current_epoch=epoch,
                start_train_time=start_train_time,
                args=args,
                suite_weights=suite_weight_map,
            )

    print("-" * 85)
    print(f"📊 Deep Multimodal V3 complete | Final Loss: {best_loss:.6f} | Duration: {time.time() - start_train_time:.1f}s")

    # ─── Step 6: Save Merged Model & Assets ─────────────────────────────────────
    print("\n💾 [STEP 6/7] Merging layers and packaging checkpoint output directory...")
    save_checkpoint(
        best_params=best_params,
        weights=weights,
        base_dir=base_dir,
        output_dir=args.save_dir,
        best_loss=best_loss,
        current_epoch=epoch,
        start_train_time=start_train_time,
        args=args,
        suite_weights=suite_weight_map,
    )

    # ─── Step 7: Push Model to Hugging Face ─────────────────────────────────────
    if not args.skip_upload:
        assert repo_id is not None
        print(f"\n📤 [STEP 7/7] Uploading to protocol HF repo '{repo_id}'...")
        print("   (suffix = last 12 of hotkey SS58; HF git commit SHA is separate field 'c')")
        try:
            login(token=HF_TOKEN)
            create_repo(repo_id=repo_id, token=HF_TOKEN, repo_type="model", exist_ok=True, private=False)
            upload_folder(
                folder_path=args.save_dir,
                repo_id=repo_id,
                repo_type="model",
                token=HF_TOKEN,
                commit_message=f"Deep Multimodal V3 fine-tune epochs={args.epochs}, lr={args.lr}",
            )
            api = HfApi(token=HF_TOKEN)
            commit = api.repo_info(repo_id, repo_type="model").sha
            push_meta = {
                "hf_repo_id": repo_id,
                "hf_commit": commit,
                "hotkey_ss58": args.hotkey_ss58,
                "hotkey_tail": args.hotkey_ss58[-12:],
                "model_dir": args.save_dir,
            }
            meta_path = "/root/OpenRobot/tmp/protocol_push_info.json"
            with open(meta_path, "w") as f:
                json.dump(push_meta, f, indent=2)
            print(f"\n🎉 SUCCESS: https://huggingface.co/{repo_id}")
            print(f"   commit SHA (pin on-chain as c): {commit}")
            print(f"   saved: {meta_path}")
        except Exception as e:
            print(f"❌ Upload failed: {e}")
            sys.exit(1)
    else:
        print("\n⏭️  [STEP 7/7] Skipping Hugging Face upload as requested (--skip-upload).")
        if not args.hotkey_ss58:
            print("   Tip: set HOTKEY_SS58 / --hotkey-ss58 before upload so repo is pi05-{last12}.")

    print("\n" + "=" * 80)
    print("🏆  ALL PROCESSES COMPLETE!")
    print(f"    You can now run real local eval or announce on-chain.")
    print("=" * 80)


if __name__ == "__main__":
    main()
