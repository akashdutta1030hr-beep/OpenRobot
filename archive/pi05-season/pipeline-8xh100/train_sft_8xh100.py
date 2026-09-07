#!/usr/bin/env python3
"""
train_sft_8xh100.py — Distributed SFT for pi0.5 LIBERO.

Hopper default: DDP LoRA (adapters + action/time heads), then merge to a full
openpi package for GRPO/collect. Full-parameter mode remains via omitting --lora.
"""

import os

# JAX must stay off the GPU. Importing openpi.training.data_loader otherwise
# preallocates CUDA memory in every torchrun rank and OOMs / breaks NCCL.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OPENPI_DISABLE_TORCH_COMPILE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys
import time
import math
import argparse
import random

OPENPI_ROOT = "/root/OpenRobot/openroboto-evaluation/third_party/openpi"
sys.path.insert(0, os.path.join(OPENPI_ROOT, "src"))
sys.path.insert(0, "/root/OpenRobot")

try:
    import numpy as np
    import torch
    import torch.distributed as dist

    import openpi.training.config as _config
    import openpi.training.data_loader as _data
    import openpi.models.model as _model
    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch

    from fsdp_train_utils import (
        init_distributed,
        load_and_wrap_pi0,
        make_rank_weighted_sampler,
        tensors_to_device,
        reduce_mean,
        save_fsdp_checkpoint,
        unwrap_pi0,
        utc_now_iso,
        clip_pi0_grad_norm,
    )
    from train_optim import make_adamw, maybe_compile, training_autocast
    from fine_tune_lora_v1 import save_merged_checkpoint, save_raw_adapters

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


def parse_args():
    p = argparse.ArgumentParser(description="Distributed FSDP/DDP SFT for pi0.5 LIBERO")
    p.add_argument("--steps", type=int, default=10000, help="Number of training steps")
    p.add_argument("--warmup-steps", type=int, default=1000, help="LR warmup steps")
    p.add_argument("--lr", type=float, default=1.6e-4, help="Peak learning rate")
    p.add_argument("--batch-size", type=int, default=64, help="Local batch size per GPU")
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
    p.add_argument("--cpu-offload", action="store_true", help="FSDP CPU offload (required on 24GB cards)")
    p.add_argument("--no-grad-checkpointing", action="store_true", help="Disable gradient checkpointing")
    p.add_argument("--compile", action="store_true", help="torch.compile the FSDP module after wrap")
    p.add_argument("--ddp", action="store_true", help="DDP replica instead of FSDP (Hopper 80GB+)")
    p.add_argument("--fp8", action="store_true", help="FP8 Linear matmuls via Transformer Engine (Hopper)")
    p.add_argument("--lora", action="store_true", help="DDP LoRA SFT (merge to full openpi package at save)")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha (0 => 2*r)")
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument(
        "--lora-scope",
        type=str,
        default="lm_expert",
        choices=("lm_expert", "expert"),
        help="LoRA target scope",
    )
    return p.parse_args()


def build_dataset_and_sampler(data_config, model_cfg, suite_weight_map, rank, world_size, seed, batch_size):
    """Suite-weighted with-replacement sampler; each rank draws independently."""
    raw_dataset = _data.create_torch_dataset(data_config, model_cfg.action_horizon, model_cfg)
    inner = getattr(raw_dataset, "_dataset", raw_dataset)
    task_index_col = inner.hf_dataset["task_index"]
    task_indices = np.asarray([int(t) for t in task_index_col])
    suites = np.array([task_index_to_suite(t) for t in task_indices])

    suite_counts = {s: int((suites == s).sum()) for s in sorted(set(suites))}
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

    raw_dataset = SuffixNoiseWrapperDataset(raw_dataset)
    dataset = _data.transform_dataset(raw_dataset, data_config)
    sampler = make_rank_weighted_sampler(
        weights, rank=rank, world_size=world_size, seed=seed, batch_size=batch_size
    )
    return dataset, sampler


def _round_info(args, suite_weight_map, last_loss, steps, duration_sec):
    return {
        "model": "pi05",
        "config": "pi05_libero_ddp_lora_sft" if args.lora else "pi05_libero_fsdp_sft",
        "created_at": utc_now_iso(),
        "continued_from_base_dir": args.base_dir,
        "suite_weights": suite_weight_map,
        "metrics": {
            "loss": last_loss,
            "training_steps": steps,
            "training_duration_sec": duration_sec,
        },
        "ddp_sft": args.ddp,
        "fp8": args.fp8,
        "fsdp_sft": not args.ddp,
        "lora": bool(args.lora),
        "lora_r": args.lora_r if args.lora else None,
        "lora_alpha": args.lora_alpha if args.lora else None,
        "lora_dropout": args.lora_dropout if args.lora else None,
        "lora_scope": args.lora_scope if args.lora else None,
        "dataset": "physical-intelligence/libero",
    }


def _save_lora_merged(model, args, round_info, rank):
    """Barrier, then rank-0 merges adapters into a full openpi package (destructive)."""
    dist.barrier()
    if rank == 0:
        raw = unwrap_pi0(model)
        save_merged_checkpoint(raw, args.base_dir, args.save_dir, round_info)
    dist.barrier()


def _save_lora_adapters(model, adapter_dir, args, rank):
    """Non-destructive mid-run adapter archive (rank 0 only)."""
    dist.barrier()
    if rank == 0:
        raw = unwrap_pi0(model)
        save_raw_adapters(
            raw,
            adapter_dir,
            r=args.lora_r,
            alpha=args.lora_alpha if args.lora_alpha > 0 else 2 * args.lora_r,
            dropout=args.lora_dropout,
        )
    dist.barrier()


def main():
    if not HAS_DEPS:
        print(f"❌ Missing dependencies: {_IMPORT_ERROR}")
        sys.exit(1)

    rank, local_rank, world_size = init_distributed()
    args = parse_args()
    device = torch.device("cuda", local_rank)

    if args.lora:
        if args.lora_alpha <= 0:
            args.lora_alpha = 2 * args.lora_r
        if not args.ddp:
            if rank == 0:
                print("❌ --lora requires --ddp")
            dist.barrier()
            sys.exit(1)
        if args.cpu_offload:
            if rank == 0:
                print("❌ --lora does not support --cpu-offload")
            dist.barrier()
            sys.exit(1)

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed(args.seed + rank)

    weights_path = os.path.join(args.base_dir, "model.safetensors")
    if not os.path.isfile(weights_path):
        if rank == 0:
            print(f"❌ Missing base checkpoint: {weights_path}")
        dist.barrier()
        sys.exit(1)

    if rank == 0:
        mode = "DDP LoRA SFT" if args.lora else "Full Parameter SFT"
        print("=" * 80)
        print(f"🤖  [SFT PIPELINE] — {mode}")
        print("=" * 80)
        print(f"   World Size:       {world_size} GPUs")
        print(f"   Parallelism:      {'DDP' if args.ddp else 'FSDP'}")
        print(f"   LoRA:             {args.lora}")
        if args.lora:
            print(
                f"   LoRA cfg:         r={args.lora_r} alpha={args.lora_alpha} "
                f"dropout={args.lora_dropout} scope={args.lora_scope}"
            )
        print(f"   FP8:              {args.fp8}")
        print(f"   Steps:            {args.steps}")
        print(f"   Batch size/GPU:   {args.batch_size} (Global: {args.batch_size * world_size})")
        print(f"   LR:               {args.lr} (warmup {args.warmup_steps})")
        print(f"   Grad checkpoint:  {not args.no_grad_checkpointing}")
        print(f"   CPU offload:      {args.cpu_offload and not args.ddp}")
        print(f"   torch.compile:    {args.compile}")
        print(f"   Base checkpoint:  {args.base_dir}")
        print(f"   Save dir:         {args.save_dir}")
        print("=" * 80)
        print("\n📦 Ensuring physical-intelligence/libero is fully cached...")
        ensure_libero_dataset_cached()
    dist.barrier()

    train_cfg = _config.get_config("pi05_libero")
    train_cfg = setup_data_config(train_cfg, args.assets_base_dir, args.base_dir)
    model_cfg = train_cfg.model
    data_config = train_cfg.data.create(train_cfg.assets_dirs, model_cfg)

    suite_weight_map = parse_suite_weights(args.suite_weights)
    dataset, weighted_sampler = build_dataset_and_sampler(
        data_config, model_cfg, suite_weight_map, rank, world_size, args.seed, args.batch_size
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
    data_iter = iter(
        (_model.Observation.from_dict(batch), batch["actions"]) for batch in torch_loader
    )

    if rank == 0:
        print(f"\n🔥 Loading {weights_path} on CPU, then wrapping {'DDP' if args.ddp else 'FSDP'}...")
    model, trainable_params = load_and_wrap_pi0(
        lambda: pi0_pytorch.PI0Pytorch(model_cfg),
        weights_path,
        local_rank,
        trainable=True,
        grad_checkpoint=not args.no_grad_checkpointing,
        cpu_offload=args.cpu_offload and not args.ddp,
        ddp=args.ddp,
        fp8=args.fp8,
        lora=args.lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_scope=args.lora_scope,
    )
    opt_params = trainable_params if trainable_params is not None else list(model.parameters())
    optimizer = make_adamw(
        opt_params, lr=args.lr, weight_decay=1e-4, cpu_offload=args.cpu_offload and not args.ddp
    )
    model = maybe_compile(model, enabled=args.compile, rank=rank, fp8=args.fp8)
    if rank == 0:
        first_param = next(model.parameters())
        n_train = sum(p.numel() for p in opt_params)
        print(
            f"   -> param device={first_param.device} dtype={first_param.dtype} "
            f"allocated={torch.cuda.memory_allocated(device) / 1e9:.2f}GB "
            f"trainable={n_train / 1e6:.2f}M"
        )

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
    last_loss = 0.0

    try:
        for step in range(1, args.steps + 1):
            step_start = time.time()
            observation, actions = next(data_iter)
            observation = tensors_to_device(observation, device)
            actions = actions.to(device=device, dtype=torch.float32)

            lr = lr_at(step)
            for g in optimizer.param_groups:
                g["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            with training_autocast(fp8=args.fp8):
                losses = model(observation, actions)
                loss = losses.mean() if isinstance(losses, torch.Tensor) else torch.stack(list(losses)).mean()
            loss.backward()
            clip_pi0_grad_norm(model, args.grad_clip_norm)
            optimizer.step()

            last_loss = float(loss.detach().item())
            step_time = time.time() - step_start

            if step == 1 or step % args.log_interval == 0 or step == args.steps:
                avg_loss = reduce_mean(loss, world_size)
                if rank == 0:
                    vram = torch.cuda.max_memory_allocated(device) / 1e9
                    print(
                        f"{step:07d}/{args.steps:07d} | {lr:.2e} | {avg_loss:10.6f} | "
                        f"{vram:11.2f} GB | {step_time:8.2f}s",
                        flush=True,
                    )

            if args.checkpoint_steps > 0 and step % args.checkpoint_steps == 0:
                info = _round_info(
                    args, suite_weight_map, last_loss, step, time.time() - start_time
                )
                if args.lora:
                    adapter_dir = os.path.join(args.checkpoint_dir, f"step_{step}_adapters")
                    _save_lora_adapters(model, adapter_dir, args, rank)
                else:
                    ckpt_dir = os.path.join(args.checkpoint_dir, f"step_{step}")
                    save_fsdp_checkpoint(
                        model,
                        args.base_dir,
                        ckpt_dir,
                        round_info=info,
                        rank=rank,
                    )

        info = _round_info(
            args, suite_weight_map, last_loss, args.steps, time.time() - start_time
        )
        if args.lora:
            # Final merge is destructive — do it once at the end.
            _save_lora_merged(model, args, info, rank)
        else:
            save_fsdp_checkpoint(
                model,
                args.base_dir,
                args.save_dir,
                round_info=info,
                rank=rank,
            )
        if rank == 0:
            print("-" * 85)
            print(f"📊 Training complete | Duration: {time.time() - start_time:.1f}s")
            print(f"🎉 Final checkpoint saved at: {args.save_dir}")
    finally:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
