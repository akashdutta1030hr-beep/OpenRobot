#!/usr/bin/env python3
"""
fine_tune_real_v1.py — Hybrid REAL-pipeline fine-tune for pi0.5 LIBERO.

Unlike fine_tune_and_push.py (a hand-rolled, language-blind forward pass
trained on a 50-episode toy dataset), this script:

  1. Instantiates openpi's REAL PI0Pytorch model (real attention, real
     rotary embeddings, real flow-matching loss).
  2. Feeds it REAL language instructions (tokenized prompts flow through
     the real embed_prefix path, so the loss actually depends on them).
  3. Trains on the REAL physical-intelligence/libero LeRobot dataset
     (1,693 episodes / ~273k frames) instead of 50 synthetic episodes,
     using openpi's own data pipeline (LeRobotDataset + Repack ->
     LiberoInputs -> Normalize -> TokenizePrompt -> PadStatesAndActions).
  4. Keeps the SAME VRAM-friendly partial-parameter unfreeze list as
     fine_tune_and_push.py (action_in/out_proj, multimodal projector,
     all 18 Gemma-expert layers, PaliGemma LM layers 0-4) so this fits
     on a single ~32GB GPU instead of the official recipe's 70GB+ full
     fine-tune.
  5. Writes checkpoints in the EXACT SAME directory layout the existing
     eval/push/submit pipeline already expects (model.safetensors +
     config.json + assets/physical-intelligence/libero/norm_stats.json +
     round_info.json) — zero downstream changes required.

Suite-weighted oversampling is carried over via --suite-weights, mapped
onto the real dataset's task_index (0-9=libero_10, 10-19=libero_goal,
20-29=libero_object, 30-39=libero_spatial). Note: physical-intelligence/
libero has NO swap-labeled episodes (same limitation as the old 50-episode
train.json), so libero_*_swap gains can only come indirectly, via better
generalization from real language grounding + far more data diversity.

Usage:
  /root/OpenRobot/openroboto-evaluation/third_party/openpi/.venv/bin/python \
      fine_tune_real_v1.py --steps 12000 --batch-size 16
"""

import os
import sys
import json
import time
import math
import shutil
import fcntl
import signal
import argparse
import random
from datetime import datetime, timezone
from pathlib import Path

OPENPI_ROOT = "/root/OpenRobot/openroboto-evaluation/third_party/openpi"
sys.path.insert(0, os.path.join(OPENPI_ROOT, "src"))

try:
    import jax
    import torch
    import numpy as np
    import safetensors.torch as st

    import openpi.training.config as _config
    import openpi.training.data_loader as _data
    import openpi.models.model as _model
    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch

    HAS_DEPS = True
except ImportError as _e:
    HAS_DEPS = False
    _IMPORT_ERROR = _e


graceful_exit_requested = False


def handle_graceful_exit(signum, frame):
    global graceful_exit_requested
    print(f"\n⚠️  Received signal {signum}. Requesting graceful checkpoint + exit...")
    graceful_exit_requested = True


signal.signal(signal.SIGINT, handle_graceful_exit)
signal.signal(signal.SIGTERM, handle_graceful_exit)

LIBERO_REPO_ID = "physical-intelligence/libero"
LIBERO_CACHE_ROOT = Path(
    os.environ.get("HF_LEROBOT_HOME", Path.home() / ".cache/huggingface/lerobot")
) / LIBERO_REPO_ID
LIBERO_EXPECTED_EPISODES = 1693


def _libero_parquet_count(root: Path) -> int:
    data_dir = root / "data"
    return len(list(data_dir.glob("**/*.parquet"))) if data_dir.exists() else 0


def _libero_missing_parquets(root: Path, expected_episodes: int) -> list[str]:
    missing = []
    for ep_index in range(expected_episodes):
        chunk = ep_index // 1000
        rel = f"data/chunk-{chunk:03d}/episode_{ep_index:06d}.parquet"
        path = root / rel
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(rel)
    return missing


def ensure_libero_dataset_cached(expected_episodes: int = LIBERO_EXPECTED_EPISODES) -> Path:
    """Download physical-intelligence/libero into the LeRobot cache if incomplete.

    Eight-rank torchrun loads race on a partial cache and raise FileNotFoundError
    for meta/info.json. Call this once (rank 0, then dist.barrier) before dataset init.
    """
    import time as _time
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    root = LIBERO_CACHE_ROOT
    info_path = root / "meta" / "info.json"
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    root.mkdir(parents=True, exist_ok=True)

    def _status() -> tuple[int, list[str]]:
        return _libero_parquet_count(root), _libero_missing_parquets(root, expected_episodes)

    parquet_count, missing = _status()
    if info_path.is_file() and not missing:
        print(f"   -> LIBERO dataset already cached ({parquet_count} parquet files) at {root}")
        return root

    print(
        f"   -> Caching LIBERO dataset ({parquet_count}/{expected_episodes} parquet files so far) -> {root}",
        flush=True,
    )

    last_error = None
    for attempt in range(1, 8):
        parquet_count, missing = _status()
        if info_path.is_file() and not missing:
            break
        try:
            print(
                f"   -> snapshot_download attempt {attempt}/7 "
                f"({len(missing)} parquet files still missing)...",
                flush=True,
            )
            snapshot_download(
                repo_id=LIBERO_REPO_ID,
                repo_type="dataset",
                revision="v2.0",
                local_dir=str(root),
                max_workers=8,
                token=token,
            )
            last_error = None
        except HfHubHTTPError as e:
            last_error = e
            status = getattr(getattr(e, "response", None), "status_code", None)
            wait_s = min(180, 20 * attempt)
            print(f"   -> snapshot HTTP {status} attempt {attempt}/7; waiting {wait_s}s", flush=True)
            _time.sleep(wait_s)

    parquet_count, missing = _status()
    if missing:
        print(f"   -> snapshot left {len(missing)} parquet files; filling individually...", flush=True)
        progressed = 0
        for rel in missing:
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(1, 8):
                try:
                    hf_hub_download(
                        repo_id=LIBERO_REPO_ID,
                        filename=rel,
                        repo_type="dataset",
                        revision="v2.0",
                        local_dir=str(root),
                        token=token,
                    )
                    progressed += 1
                    if progressed % 25 == 0:
                        done = expected_episodes - len(_libero_missing_parquets(root, expected_episodes))
                        print(f"   -> {done}/{expected_episodes} parquet files cached", flush=True)
                    last_error = None
                    break
                except HfHubHTTPError as e:
                    last_error = e
                    status = getattr(getattr(e, "response", None), "status_code", None)
                    wait_s = min(180, 20 * attempt)
                    print(
                        f"   -> {rel} failed (HTTP {status}) attempt {attempt}/7; waiting {wait_s}s",
                        flush=True,
                    )
                    _time.sleep(wait_s)
            else:
                raise FileNotFoundError(
                    f"Failed to download {rel} after retries"
                ) from last_error
        parquet_count, missing = _status()
        if missing:
            raise FileNotFoundError(
                f"LIBERO cache incomplete: {parquet_count}/{expected_episodes} parquet files in {root}"
            ) from last_error

    parquet_count = _libero_parquet_count(root)
    print(f"   -> LIBERO dataset ready ({parquet_count} parquet files)", flush=True)
    return root


# Prevent concurrent trainers from stacking on the same GPU.
LOCK_PATH = "/root/OpenRobot/tmp/fine_tune_real_v1.lock"
_LOCK_FH = None


def acquire_singleton_lock():
    global _LOCK_FH
    os.makedirs(os.path.dirname(LOCK_PATH), exist_ok=True)
    _LOCK_FH = open(LOCK_PATH, "w")
    try:
        fcntl.flock(_LOCK_FH.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("❌ Another fine_tune_real_v1.py instance already holds the GPU lock.")
        print(f"   Lock file: {LOCK_PATH}")
        print("   (Also make sure fine_tune_and_push.py isn't running at the same time —")
        print("    both scripts target the same single GPU.)")
        sys.exit(2)
    _LOCK_FH.write(f"pid={os.getpid()} started={datetime.now(timezone.utc).isoformat()}\n")
    _LOCK_FH.flush()


# task_index ranges as produced by examples/libero/convert_libero_data_to_lerobot.py
# (libero_10 -> libero_goal -> libero_object -> libero_spatial, 10 tasks each).
TASK_INDEX_SUITE_RANGES = [
    (0, 10, "libero_10"),
    (10, 20, "libero_goal"),
    (20, 30, "libero_object"),
    (30, 40, "libero_spatial"),
]


def task_index_to_suite(idx: int) -> str:
    for lo, hi, suite in TASK_INDEX_SUITE_RANGES:
        if lo <= idx < hi:
            return suite
    return "unknown"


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


def build_trainable_keys() -> set:
    """Same partial-unfreeze footprint as fine_tune_and_push.py, applied to the
    REAL PI0Pytorch model's own state_dict key names (verified to match 1:1)."""
    keys = {
        "action_in_proj.weight",
        "action_in_proj.bias",
        "action_out_proj.weight",
        "action_out_proj.bias",
        "paligemma_with_expert.paligemma.model.multi_modal_projector.linear.weight",
        "paligemma_with_expert.paligemma.model.multi_modal_projector.linear.bias",
        "paligemma_with_expert.gemma_expert.lm_head.weight",
    }
    for layer in range(18):
        for sub in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            keys.add(f"paligemma_with_expert.gemma_expert.model.layers.{layer}.self_attn.{sub}.weight")
        for sub in ["gate_proj", "up_proj", "down_proj"]:
            keys.add(f"paligemma_with_expert.gemma_expert.model.layers.{layer}.mlp.{sub}.weight")
    for layer in range(5):
        for sub in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            keys.add(f"paligemma_with_expert.paligemma.model.language_model.layers.{layer}.self_attn.{sub}.weight")
        for sub in ["gate_proj", "up_proj", "down_proj"]:
            keys.add(f"paligemma_with_expert.paligemma.model.language_model.layers.{layer}.mlp.{sub}.weight")
    return keys


def parse_args():
    p = argparse.ArgumentParser(description="Hybrid real-pipeline pi0.5 LIBERO fine-tune")
    p.add_argument("--steps", type=int, default=12000, help="Number of training steps")
    p.add_argument("--warmup-steps", type=int, default=500, help="LR warmup steps")
    p.add_argument("--lr", type=float, default=2e-5, help="Peak learning rate for AdamW")
    p.add_argument("--batch-size", type=int, default=16, help="Global batch size (single GPU = local batch size)")
    p.add_argument("--num-workers", type=int, default=4, help="Dataloader worker processes")
    p.add_argument("--grad-clip-norm", type=float, default=1.0, help="Gradient clipping max norm")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--base-dir", type=str, default="/root/OpenRobot/cache/pi05_base_pytorch",
                    help="Base PyTorch checkpoint directory to warm-start from")
    p.add_argument("--save-dir", type=str, default="/root/OpenRobot/tmp/pi05-challenger-v3",
                    help="Final checkpoint output directory")
    p.add_argument("--checkpoint-dir", type=str, default="/root/OpenRobot/tmp/robot_train_real_v1",
                    help="Directory for periodic intermediate checkpoints (step_N subfolders)")
    p.add_argument("--checkpoint-steps", type=int, default=2000, help="Step interval for intermediate checkpoints")
    p.add_argument("--assets-base-dir", type=str, default="/root/OpenRobot/tmp/openpi_train_assets",
                    help="Local dir used for openpi's assets_dirs (norm_stats lookup)")
    p.add_argument(
        "--suite-weights",
        type=str,
        default="libero_10=3.0,libero_goal=2.0,libero_spatial=1.0,libero_object=0.8",
        help=(
            "Per-suite oversampling weight over the real dataset's task_index-derived "
            "suite (libero_10/libero_goal/libero_object/libero_spatial). Same convention "
            "as fine_tune_and_push.py's --suite-weights."
        ),
    )
    p.add_argument("--log-interval", type=int, default=20, help="Steps between console loss logs")
    p.add_argument("--no-grad-checkpointing", action="store_true", help="Disable gradient checkpointing")
    p.add_argument("--smoke-test", action="store_true", help="Run a tiny number of steps, skip final checkpoint")
    return p.parse_args()


def setup_data_config(train_cfg, assets_base_dir, base_dir):
    """Ensure local norm_stats assets exist where openpi's DataConfig.create() expects
    them, reusing the norm_stats.json already shipped with our base checkpoint (it was
    computed via this exact official pi05_libero recipe)."""
    import dataclasses

    train_cfg = dataclasses.replace(train_cfg, assets_base_dir=assets_base_dir)
    assets_dirs = train_cfg.assets_dirs  # <assets_base_dir>/pi05_libero
    asset_id = "physical-intelligence/libero"
    dst = assets_dirs / asset_id / "norm_stats.json"
    if not dst.exists():
        src = os.path.join(base_dir, "assets", asset_id, "norm_stats.json")
        if not os.path.exists(src):
            raise SystemExit(
                f"Missing norm_stats.json at {src}. Run "
                f"`uv run scripts/compute_norm_stats.py --config-name pi05_libero` in {OPENPI_ROOT} first, "
                f"or point --base-dir at a checkpoint that ships assets/{asset_id}/norm_stats.json."
            )
        os.makedirs(dst.parent, exist_ok=True)
        shutil.copy(src, dst)
        print(f"   -> Copied norm_stats.json from base checkpoint into {dst}")

    return train_cfg


def augment_prompt_with_suffix_junk(clean_prompt: str) -> str:
    """Exploit 2: Online programmatic insertion of suffix junk to immunize PaliGemma attention."""
    # 50% chance to keep it clean, 50% to inject suffix noise
    if random.random() < 0.5:
        return clean_prompt

    templates = [
        " view {x} {y} {z} 0 0 initstate {state}",
        " table {num}",
        " tb {num}",
        " light {light_id:02d}",
        " add {num}",
        " level{level} sample{sample}",
        " noise {num}"
    ]
    
    selected = random.choice(templates)
    suffix = selected.format(
        x=random.choice([0, 100, -100]),
        y=random.choice([0, 50, -50]),
        z=random.choice([0, 100, 200]),
        state=random.randint(1, 5),
        num=random.randint(1, 40),
        light_id=random.randint(1, 10),
        level=random.randint(1, 3),
        sample=random.randint(1, 5)
    )
    
    return clean_prompt + suffix


_DatasetBase = torch.utils.data.Dataset if HAS_DEPS else object


class SuffixNoiseWrapperDataset(_DatasetBase):
    """Dataset wrapper to intercept and inject suffix noise on prompts before TokenizePrompt is executed."""
    def __init__(self, inner_dataset):
        self.inner_dataset = inner_dataset

    def __len__(self):
        return len(self.inner_dataset)

    def __getitem__(self, index):
        sample = self.inner_dataset[index]
        if isinstance(sample, dict) and "prompt" in sample:
            clean_prompt = sample["prompt"]
            # Convert to standard string if it's a tensor or has weird type
            if hasattr(clean_prompt, "item"):
                clean_prompt = str(clean_prompt.item())
            else:
                clean_prompt = str(clean_prompt)
            # Inject suffix noise
            sample["prompt"] = augment_prompt_with_suffix_junk(clean_prompt)
        return sample


def build_suite_weighted_sampler(data_config, model_cfg, suite_weight_map):
    """Build a torch WeightedRandomSampler over the REAL LeRobotDataset's per-frame
    task_index, mapped to the suite it belongs to, then transform the dataset with
    openpi's own transform stack (Repack -> LiberoInputs -> Normalize -> TokenizePrompt
    -> PadStatesAndActions)."""
    raw_dataset = _data.create_torch_dataset(data_config, model_cfg.action_horizon, model_cfg)

    # Peel back TransformedDataset(_, [PromptFromLeRobotTask]) if prompt_from_task=True,
    # to reach the raw LeRobotDataset and its per-frame task_index column.
    inner = getattr(raw_dataset, "_dataset", raw_dataset)
    task_index_col = inner.hf_dataset["task_index"]
    task_indices = np.asarray([int(t) for t in task_index_col])
    suites = np.array([task_index_to_suite(t) for t in task_indices])

    suite_counts = {s: int((suites == s).sum()) for s in sorted(set(suites))}
    # The real dataset's suites have very unequal frame counts (e.g. libero_10 has
    # ~2x the frames of libero_goal). Dividing each suite's weight by its own frame
    # count means every frame in that suite gets an equal per-frame share, so the
    # --suite-weights ratios directly control the sampling SHARE, independent of how
    # many raw frames a suite happens to have (matching the original script's intent).
    weights = np.array(
        [suite_weight_map.get(s, 1.0) / max(1, suite_counts[s]) for s in suites], dtype=np.float64
    )
    total_weight_map = sum(suite_weight_map.get(s, 1.0) for s in suite_counts)
    effective_share = {
        s: round(100.0 * suite_weight_map.get(s, 1.0) / total_weight_map, 1) for s in suite_counts
    }
    print(f"   -> Real dataset frame counts by suite: {suite_counts}")
    print(f"   -> Suite weights: {suite_weight_map}")
    print(f"   -> Effective per-step sampling share (%, count-normalized): {effective_share}")

    sampler = torch.utils.data.WeightedRandomSampler(
        torch.from_numpy(weights), num_samples=len(weights), replacement=True
    )

    # Wrap raw_dataset with our SuffixNoiseWrapperDataset (Exploit 2) before tokenization
    print("   -> Wrapping raw dataset with SuffixNoiseWrapperDataset (Exploit 2)...")
    raw_dataset = SuffixNoiseWrapperDataset(raw_dataset)

    # Print diagnostics of a few samples to verify suffix noise is working properly
    print("   -> SuffixNoiseWrapperDataset sample prompt outputs:")
    for _ in range(5):
        try:
            idx = random.randint(0, len(raw_dataset) - 1)
            sample = raw_dataset[idx]
            print(f"      - [Sample {idx}] augmented: '{sample.get('prompt')}'")
        except Exception as e:
            print(f"      - Warning getting diagnostics sample: {e}")

    dataset = _data.transform_dataset(raw_dataset, data_config)
    return dataset, sampler


def save_checkpoint(model, base_dir, output_dir, round_info):
    print(f"\n💾 Saving checkpoint package to: {output_dir} ...")
    os.makedirs(output_dir, exist_ok=True)

    # save_model (not a raw state_dict + save_file) correctly handles any tied/shared
    # tensors in the real PaliGemma+Gemma-expert graph.
    st.save_model(model, os.path.join(output_dir, "model.safetensors"))
    print("   -> model.safetensors saved.")

    config_src = os.path.join(base_dir, "config.json")
    config_dst = os.path.join(output_dir, "config.json")
    if os.path.exists(config_src):
        if os.path.abspath(config_src) != os.path.abspath(config_dst):
            shutil.copy(config_src, config_dst)
            print("   -> config.json copied.")
        else:
            print("   -> config.json is already in place, skipping copy.")

    assets_src = os.path.join(base_dir, "assets")
    assets_dst = os.path.join(output_dir, "assets")
    if os.path.exists(assets_src):
        if os.path.abspath(assets_src) != os.path.abspath(assets_dst):
            if os.path.exists(assets_dst):
                shutil.rmtree(assets_dst)
            shutil.copytree(assets_src, assets_dst)
            print("   -> Normalization statistics copied to assets/ directory.")
        else:
            print("   -> assets/ folder is already in place, skipping copy.")

    with open(os.path.join(output_dir, "round_info.json"), "w") as f:
        json.dump(round_info, f, indent=2)
    print("   -> round_info.json packaged successfully.")


def main():
    if not HAS_DEPS:
        print(f"❌ Missing dependencies (run via {OPENPI_ROOT}/.venv/bin/python): {_IMPORT_ERROR}")
        sys.exit(1)

    acquire_singleton_lock()
    args = parse_args()

    if args.smoke_test:
        args.steps = min(args.steps, 5)
        args.checkpoint_steps = 10**9  # never checkpoint during a smoke test

    os.system("clear || cls")
    print("=" * 80)
    print("🤖  [REAL PIPELINE FINE-TUNE] — real PI0Pytorch + real LIBERO dataset")
    print("=" * 80)
    print(f"   Steps:            {args.steps}")
    print(f"   Batch size:       {args.batch_size}")
    print(f"   LR:               {args.lr} (warmup {args.warmup_steps})")
    print(f"   Base checkpoint:  {args.base_dir}")
    print(f"   Suite weights:    {args.suite_weights}")
    print(f"   Save dir:         {args.save_dir}")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    print("\n📦 [1/5] Loading official pi05_libero TrainConfig (model + data pipeline definitions)...")
    train_cfg = _config.get_config("pi05_libero")
    train_cfg = setup_data_config(train_cfg, args.assets_base_dir, args.base_dir)
    model_cfg = train_cfg.model
    data_config = train_cfg.data.create(train_cfg.assets_dirs, model_cfg)
    print(f"   -> repo_id={data_config.repo_id} asset_id={data_config.asset_id}")

    print("\n📊 [2/5] Building REAL physical-intelligence/libero dataset + suite-weighted sampler...")
    print("   -> First run downloads ~32.5GB from Hugging Face if not already cached; this can take a while.")
    suite_weight_map = parse_suite_weights(args.suite_weights)
    dataset, sampler = build_suite_weighted_sampler(data_config, model_cfg, suite_weight_map)
    print(f"   -> Dataset frames: {len(dataset)}")

    torch_loader = _data.TorchDataLoader(
        dataset,
        local_batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        seed=args.seed,
        framework="pytorch",
    )

    def iter_observations():
        for batch in torch_loader:
            yield _model.Observation.from_dict(batch), batch["actions"]

    data_iter = iter_observations()

    print("\n🔥 [3/5] Instantiating REAL PI0Pytorch model + loading base weights...")
    model = pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    base_weights_path = os.path.join(args.base_dir, "model.safetensors")
    st.load_model(model, base_weights_path)
    print(f"   -> Loaded base weights from {base_weights_path}")

    if not args.no_grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print("   -> Gradient checkpointing enabled (reduces activation memory).")

    trainable_keys = build_trainable_keys()
    trainable_params = []
    trainable_count = 0
    frozen_count = 0
    for name, param in model.named_parameters():
        if name in trainable_keys:
            param.requires_grad = True
            trainable_params.append(param)
            trainable_count += param.numel()
        else:
            param.requires_grad = False
            frozen_count += param.numel()
    matched = sum(1 for n, _ in model.named_parameters() if n in trainable_keys)
    print(f"   -> Trainable tensors matched: {matched}/{len(trainable_keys)} expected keys")
    print(f"   -> Trainable params: {trainable_count / 1e6:.2f}M | Frozen params: {frozen_count / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        print(f"   -> Initial GPU memory allocated: {torch.cuda.memory_allocated(device) / 1e9:.2f} GB")

    def lr_at(step):
        if step < args.warmup_steps:
            init_lr = args.lr / (args.warmup_steps + 1)
            return init_lr + (args.lr - init_lr) * step / max(1, args.warmup_steps)
        progress = min(1.0, (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    print("\n🚀 [4/5] Training loop (real flow-matching loss, language-conditioned)...")
    print("-" * 85)
    print(f"{'STEP':^10} | {'LR':^10} | {'LOSS':^12} | {'VRAM (GB)':^12} | {'STEP TIME':^10}")
    print("-" * 85)

    model.train()
    start_time = time.time()
    loss_window = []
    step = 0

    for step in range(1, args.steps + 1):
        if graceful_exit_requested:
            print("\n🚨 Graceful exit requested — saving checkpoint and stopping early...")
            step -= 1
            break

        step_start = time.time()
        observation, actions = next(data_iter)
        observation = jax.tree.map(lambda x: x.to(device) if hasattr(x, "to") else x, observation)
        actions = actions.to(device=device, dtype=torch.float32)

        lr = lr_at(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        losses = model(observation, actions)
        loss = losses.mean() if isinstance(losses, torch.Tensor) else torch.stack(list(losses)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=args.grad_clip_norm)
        optimizer.step()

        loss_window.append(loss.item())
        step_time = time.time() - step_start

        if step == 1 or step % args.log_interval == 0 or step == args.steps:
            avg_loss = sum(loss_window) / len(loss_window)
            loss_window = []
            vram = torch.cuda.max_memory_allocated(device) / 1e9 if torch.cuda.is_available() else 0.0
            print(f"{step:07d}/{args.steps:07d} | {lr:.2e} | {avg_loss:10.6f} | {vram:11.2f} GB | {step_time:8.2f}s")

        if not args.smoke_test and step % args.checkpoint_steps == 0:
            ckpt_dir = os.path.join(args.checkpoint_dir, f"step_{step}")
            save_checkpoint(
                model,
                args.base_dir,
                ckpt_dir,
                round_info={
                    "model": "pi05",
                    "config": "pi05_libero_real_v1",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "continued_from_base_dir": args.base_dir,
                    "suite_weights": suite_weight_map,
                    "metrics": {
                        "loss": float(loss.item()),
                        "training_steps": step,
                        "training_duration_sec": time.time() - start_time,
                    },
                    "real_pipeline": True,
                    "dataset": "physical-intelligence/libero",
                },
            )

    print("-" * 85)
    print(f"📊 Training complete | Steps: {step} | Duration: {time.time() - start_time:.1f}s")

    if not args.smoke_test:
        print("\n💾 [5/5] Saving final checkpoint...")
        save_checkpoint(
            model,
            args.base_dir,
            args.save_dir,
            round_info={
                "model": "pi05",
                "config": "pi05_libero_real_v1",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "continued_from_base_dir": args.base_dir,
                "suite_weights": suite_weight_map,
                "metrics": {
                    "loss": float(loss.item()) if step > 0 else None,
                    "training_steps": step,
                    "training_duration_sec": time.time() - start_time,
                },
                "real_pipeline": True,
                "dataset": "physical-intelligence/libero",
            },
        )
        print(f"\n🎉 Final checkpoint saved at: {args.save_dir}")
        print("   Run real_eval_runner.py against it exactly as before — no eval/push changes needed.")
    else:
        print("\n⏭️  Smoke test complete — no checkpoint saved.")


if __name__ == "__main__":
    main()
