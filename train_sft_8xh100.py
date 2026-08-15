#!/usr/bin/env python3
"""
train_sft_8xh100.py — High-Performance Distributed SFT on 8x H100 (80GB) using PyTorch FSDP.

Features:
1. Fully sharded data parallel (FSDP) full-parameter training.
2. BF16 mixed precision for maximum H100 Tensor Core throughput.
3. DistributedSampler for multi-GPU data coordination.
4. Cosine learning rate decay with linear warmup.
5. Safe gathered state-dict checkpoint saving.
"""

import os
import sys
import json
import time
import math
import shutil
import argparse
import random
import functools

# Setup paths to import openpi
OPENPI_ROOT = "/root/OpenRobot/openroboto-evaluation/third_party/openpi"
sys.path.insert(0, os.path.join(OPENPI_ROOT, "src"))
sys.path.insert(0, "/root/OpenRobot")

try:
    import jax
    import torch
    import numpy as np
    import safetensors.torch as st

    import openpi.training.config as _config
    import openpi.training.data_loader as _data
    import openpi.models.model as _model
    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch

    # Distributed imports
    import torch.distributed as dist
    from torch.utils.data.distributed import DistributedSampler
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import StateDictType, FullStateDictConfig
    from torch.distributed.fsdp.fully_sharded_data_parallel import CPUOffload, BackwardPrefetch
    from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

    HAS_DEPS = True
except ImportError as _e:
    HAS_DEPS = False
    _IMPORT_ERROR = _e

from fine_tune_real_v1 import (
    parse_suite_weights,
    setup_data_config,
    task_index_to_suite,
    SuffixNoiseWrapperDataset,
    ensure_libero_dataset_cached,
)


def init_distributed():
    """Initialize NCCL process group for distributed H100 training."""
    dist.init_process_group("nccl", init_method="env://")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return rank, local_rank, world_size


def wrap_pi0_fsdp(model, local_rank):
    """FSDP wrap after unifying dtypes and pinning the module to this rank's GPU.

    PI0 keeps layernorms/embeddings in fp32 while the rest is bf16. FSDP flatten
    requires a single dtype per wrap unit.
    """
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    model = model.to(device=device, dtype=torch.bfloat16)
    auto_wrap = functools.partial(size_based_auto_wrap_policy, min_num_params=20_000_000)
    return FSDP(
        model,
        auto_wrap_policy=auto_wrap,
        device_id=torch.device("cuda", local_rank),
        use_orig_params=True,
        limit_all_gathers=True,
    )


def parse_args():
    p = argparse.ArgumentParser(description="Distributed FSDP SFT for pi0.5 LIBERO")
    p.add_argument("--steps", type=int, default=10000, help="Number of training steps")
    p.add_argument("--warmup-steps", type=int, default=1000, help="LR warmup steps")
    p.add_argument("--lr", type=float, default=1.6e-4, help="Peak learning rate for global batch size 512")
    p.add_argument("--batch-size", type=int, default=64, help="Local batch size per GPU (64 * 8 = 512 global)")
    p.add_argument("--num-workers", type=int, default=8, help="Dataloader worker processes per GPU")
    p.add_argument("--grad-clip-norm", type=float, default=1.0, help="Gradient clipping max norm")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--base-dir", type=str, default="/root/OpenRobot/cache/pi05_king_current",
                    help="Base PyTorch checkpoint directory to warm-start from")
    p.add_argument("--save-dir", type=str, default="/root/OpenRobot/tmp/pi05-sft-king-8xh100",
                    help="Final checkpoint output directory")
    p.add_argument("--checkpoint-dir", type=str, default="/root/OpenRobot/tmp/robot_train_sft_8xh100",
                    help="Directory for periodic intermediate checkpoints")
    p.add_argument("--checkpoint-steps", type=int, default=2000, help="Step interval for intermediate checkpoints")
    p.add_argument("--assets-base-dir", type=str, default="/root/OpenRobot/tmp/openpi_train_assets_fsdp")
    p.add_argument(
        "--suite-weights",
        type=str,
        default="libero_10=3.0,libero_goal=2.0,libero_spatial=1.5,libero_object=0.8",
        help="Suite oversampling weights",
    )
    p.add_argument("--log-interval", type=int, default=20, help="Steps between console loss logs")
    return p.parse_args()


def build_distributed_sampler_and_dataset(data_config, model_cfg, suite_weight_map, rank, world_size):
    """Build a distributed, suite-weighted sampler over the REAL LeRobotDataset."""
    raw_dataset = _data.create_torch_dataset(data_config, model_cfg.action_horizon, model_cfg)
    inner = getattr(raw_dataset, "_dataset", raw_dataset)
    task_index_col = inner.hf_dataset["task_index"]
    task_indices = np.asarray([int(t) for t in task_index_col])
    suites = np.array([task_index_to_suite(t) for t in task_indices])

    suite_counts = {s: int((suites == s).sum()) for s in sorted(set(suites))}
    
    # Compute sampling weights
    weights = np.array(
        [suite_weight_map.get(s, 1.0) / max(1, suite_counts[s]) for s in suites], dtype=np.float64
    )

    if rank == 0:
        total_weight_map = sum(suite_weight_map.get(s, 1.0) for s in suite_counts)
        effective_share = {
            s: round(100.0 * suite_weight_map.get(s, 1.0) / total_weight_map, 1) for s in suite_counts
        }
        print(f"   -> Real dataset frame counts by suite: {suite_counts}")
        print(f"   -> Effective per-step sampling share (%, count-normalized): {effective_share}")

    # Wrap raw_dataset with SuffixNoiseWrapperDataset (Exploit 2) before tokenization
    raw_dataset = SuffixNoiseWrapperDataset(raw_dataset)
    dataset = _data.transform_dataset(raw_dataset, data_config)

    # Use DistributedSampler to shard the data indices across GPUs
    dist_sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=42,
        drop_last=True
    )

    # Combine DistributedSampler with WeightedRandomSampler weights
    indices = list(dist_sampler)
    local_weights = torch.from_numpy(weights[indices])
    weighted_sampler = torch.utils.data.WeightedRandomSampler(
        local_weights, num_samples=len(local_weights), replacement=True
    )

    return dataset, weighted_sampler, dist_sampler


def save_fsdp_checkpoint(model, base_dir, output_dir, round_info, rank):
    """Gather full model state dict on rank 0 and save cleanly."""
    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
        full_state_dict = model.state_dict()

    if rank == 0:
        print(f"\n💾 Saving gathered FSDP checkpoint package to: {output_dir} ...")
        os.makedirs(output_dir, exist_ok=True)

        # Save the gathered state dict directly
        st.save_file(full_state_dict, os.path.join(output_dir, "model.safetensors"))
        print("   -> model.safetensors saved.")

        # Copy assets and config from base_dir
        config_src = os.path.join(base_dir, "config.json")
        config_dst = os.path.join(output_dir, "config.json")
        if os.path.exists(config_src):
            shutil.copy(config_src, config_dst)
            print("   -> config.json copied.")

        assets_src = os.path.join(base_dir, "assets")
        assets_dst = os.path.join(output_dir, "assets")
        if os.path.exists(assets_src):
            if os.path.exists(assets_dst):
                shutil.rmtree(assets_dst)
            shutil.copytree(assets_src, assets_dst)
            print("   -> Normalization statistics copied to assets/ directory.")

        with open(os.path.join(output_dir, "round_info.json"), "w") as f:
            json.dump(round_info, f, indent=2)
        print("   -> round_info.json packaged successfully.")

    # Synchronize all processes after saving
    dist.barrier()


def main():
    if not HAS_DEPS:
        print(f"❌ Missing dependencies: {_IMPORT_ERROR}")
        sys.exit(1)

    rank, local_rank, world_size = init_distributed()
    args = parse_args()

    # Set up random seeds for reproducibility
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed(args.seed + rank)

    if rank == 0:
        print("=" * 80)
        print("🤖  [8x H100 FSDP SFT PIPELINE] — Full Parameter SFT")
        print("=" * 80)
        print(f"   World Size:       {world_size} GPUs")
        print(f"   Steps:            {args.steps}")
        print(f"   Batch size/GPU:   {args.batch_size} (Global: {args.batch_size * world_size})")
        print(f"   LR:               {args.lr} (warmup {args.warmup_steps})")
        print(f"   Base checkpoint:  {args.base_dir}")
        print(f"   Save dir:         {args.save_dir}")
        print("=" * 80)
        print("\n📦 Ensuring physical-intelligence/libero is fully cached...")
        ensure_libero_dataset_cached()
    dist.barrier()

    # 1. Load TrainConfig and DataConfig
    train_cfg = _config.get_config("pi05_libero")
    train_cfg = setup_data_config(train_cfg, args.assets_base_dir, args.base_dir)
    model_cfg = train_cfg.model
    data_config = train_cfg.data.create(train_cfg.assets_dirs, model_cfg)

    # 2. Build Dataset and Samplers
    suite_weight_map = parse_suite_weights(args.suite_weights)
    dataset, weighted_sampler, dist_sampler = build_distributed_sampler_and_dataset(
        data_config, model_cfg, suite_weight_map, rank, world_size
    )

    torch_loader = _data.TorchDataLoader(
        dataset,
        local_batch_size=args.batch_size,
        shuffle=False,
        sampler=weighted_sampler,
        num_workers=args.num_workers,
        seed=args.seed + rank,
        framework="pytorch",
    )

    def iter_observations():
        for batch in torch_loader:
            yield _model.Observation.from_dict(batch), batch["actions"]

    data_iter = iter_observations()

    # 3. Instantiate model and load base weights
    device = torch.device("cuda", local_rank)
    model = pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    base_weights_path = os.path.join(args.base_dir, "model.safetensors")
    st.load_model(model, base_weights_path)

    # Unfreeze all parameters for Full-Parameter SFT
    for param in model.parameters():
        param.requires_grad = True

    model = wrap_pi0_fsdp(model, local_rank)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    def lr_at(step):
        if step < args.warmup_steps:
            init_lr = args.lr / (args.warmup_steps + 1)
            return init_lr + (args.lr - init_lr) * step / max(1, args.warmup_steps)
        progress = min(1.0, (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    if rank == 0:
        print("\n🚀 Starting SFT training loop...")
        print("-" * 85)
        print(f"{'STEP':^10} | {'LR':^10} | {'LOSS':^12} | {'VRAM (GB)':^12} | {'STEP TIME':^10}")
        print("-" * 85)

    model.train()
    start_time = time.time()
    loss_window = []

    for step in range(1, args.steps + 1):
        # Set epoch for DistributedSampler to ensure proper shuffling
        dist_sampler.set_epoch(step)

        step_start = time.time()
        observation, actions = next(data_iter)
        def _to_device(x):
            if not hasattr(x, "to"):
                return x
            x = x.to(device, non_blocking=True)
            if torch.is_tensor(x) and x.is_floating_point() and x.dtype == torch.float32:
                return x.to(dtype=torch.bfloat16)
            return x

        observation = jax.tree.map(_to_device, observation)
        actions = actions.to(device=device, dtype=torch.float32)

        lr = lr_at(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses = model(observation, actions)
            loss = losses.mean() if isinstance(losses, torch.Tensor) else torch.stack(list(losses)).mean()
        loss.backward()
        
        # Clip gradients on FSDP sharded parameters
        model.clip_grad_norm_(args.grad_clip_norm)
        optimizer.step()

        loss_window.append(loss.item())
        step_time = time.time() - step_start

        # Log metrics
        if step == 1 or step % args.log_interval == 0 or step == args.steps:
            # Reduce loss across all GPUs
            dist.all_reduce(loss, op=dist.ReduceOp.SUM)
            avg_loss = (loss.item() / world_size)

            if rank == 0:
                vram = torch.cuda.max_memory_allocated(device) / 1e9
                print(f"{step:07d}/{args.steps:07d} | {lr:.2e} | {avg_loss:10.6f} | {vram:11.2f} GB | {step_time:8.2f}s")

        # Periodic FSDP checkpoint saving
        if step % args.checkpoint_steps == 0:
            ckpt_dir = os.path.join(args.checkpoint_dir, f"step_{step}")
            save_fsdp_checkpoint(
                model,
                args.base_dir,
                ckpt_dir,
                round_info={
                    "model": "pi05",
                    "config": "pi05_libero_fsdp_sft",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "continued_from_base_dir": args.base_dir,
                    "suite_weights": suite_weight_map,
                    "metrics": {
                        "loss": float(loss.item()),
                        "training_steps": step,
                        "training_duration_sec": time.time() - start_time,
                    },
                    "fsdp_sft": True,
                    "dataset": "physical-intelligence/libero",
                },
                rank=rank
            )

    # Save final model
    save_fsdp_checkpoint(
        model,
        args.base_dir,
        args.save_dir,
        round_info={
            "model": "pi05",
            "config": "pi05_libero_fsdp_sft",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "continued_from_base_dir": args.base_dir,
            "suite_weights": suite_weight_map,
            "metrics": {
                "loss": float(loss.item()),
                "training_steps": step,
                "training_duration_sec": time.time() - start_time,
            },
            "fsdp_sft": True,
            "dataset": "physical-intelligence/libero",
        },
        rank=rank
    )

    if rank == 0:
        print("-" * 85)
        print(f"📊 Training complete | Duration: {time.time() - start_time:.1f}s")
        print(f"🎉 Final checkpoint saved at: {args.save_dir}")


if __name__ == "__main__":
    main()
