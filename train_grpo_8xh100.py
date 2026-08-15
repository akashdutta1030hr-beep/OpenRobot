#!/usr/bin/env python3
"""
train_grpo_8xh100.py — Distributed GRPO Alignment on 8x H100 (80GB) using PyTorch FSDP.

Features:
1. PyTorch FSDP sharded training for active and reference models.
2. Mixed dataset loading (official LIBERO anchor + advantage-filtered GRPO frontier).
3. Action-space KL divergence penalty against the reference (SFT) model.
4. Dynamic binding of `forward_with_vt` to extract the predicted vector fields.
5. Gathered state-dict saving on rank 0.
"""

import os
import sys
import json
import time
import math
import shutil
import argparse
import random
import types
import functools

# Setup paths to import openpi
OPENPI_ROOT = "/root/OpenRobot/openroboto-evaluation/third_party/openpi"
sys.path.insert(0, os.path.join(OPENPI_ROOT, "src"))
sys.path.insert(0, "/root/OpenRobot")

try:
    import jax
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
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

from fine_tune_lora_v1 import (
    build_mixed_dataset,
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
    p = argparse.ArgumentParser(description="Distributed FSDP GRPO for pi0.5 LIBERO")
    p.add_argument("--steps", type=int, default=1000, help="Number of alignment steps")
    p.add_argument("--warmup-steps", type=int, default=100, help="LR warmup steps")
    p.add_argument("--lr", type=float, default=3e-5, help="Peak learning rate for GRPO")
    p.add_argument("--batch-size", type=int, default=24, help="Local batch size per GPU (24 * 8 = 192 global; two models)")
    p.add_argument("--num-workers", type=int, default=8, help="Dataloader worker processes per GPU")
    p.add_argument("--grad-clip-norm", type=float, default=1.0, help="Gradient clipping max norm")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--base-dir", type=str, default="/root/OpenRobot/tmp/pi05-sft-king-8xh100",
                    help="Active model directory (warm-started SFT model)")
    p.add_argument("--ref-dir", type=str, default="/root/OpenRobot/tmp/pi05-sft-king-8xh100",
                    help="Reference model directory (frozen SFT model)")
    p.add_argument("--save-dir", type=str, default="/root/OpenRobot/tmp/pi05-grpo-king-8xh100",
                    help="Final checkpoint output directory")
    p.add_argument("--checkpoint-dir", type=str, default="/root/OpenRobot/tmp/robot_train_grpo_8xh100",
                    help="Directory for periodic intermediate checkpoints")
    p.add_argument("--checkpoint-steps", type=int, default=500, help="Step interval for intermediate checkpoints")
    p.add_argument("--assets-base-dir", type=str, default="/root/OpenRobot/tmp/openpi_train_assets_grpo")
    p.add_argument(
        "--suite-weights",
        type=str,
        default="libero_10=1.2,libero_goal=1.0,libero_spatial=1.2,libero_object=1.0",
        help="Suite oversampling weights for the anchor dataset",
    )
    p.add_argument(
        "--extra-repo-id",
        type=str,
        default="local/libero_pro_grpo_frontier",
        help="Advantage-filtered GRPO frontier dataset",
    )
    p.add_argument(
        "--extra-weight",
        type=float,
        default=4.0,
        help="Relative sampling weight for the GRPO frontier dataset",
    )
    p.add_argument("--kl-coeff", type=float, default=0.04, help="Action-space KL divergence penalty coefficient")
    p.add_argument("--log-interval", type=int, default=20, help="Steps between console loss logs")
    return p.parse_args()


def forward_with_vt(self, observation, actions, noise=None, time=None):
    """Custom forward pass that returns both the flow-matching loss and predicted vector field v_t."""
    images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=True)

    if noise is None:
        noise = self.sample_noise(actions.shape, actions.device)

    if time is None:
        time = self.sample_time(actions.shape[0], actions.device)

    time_expanded = time[:, None, None]
    x_t = time_expanded * noise + (1 - time_expanded) * actions
    u_t = noise - actions

    prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)
    
    if (
        self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        == torch.bfloat16
    ):
        suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
        prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

    pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
    att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

    att_2d_masks = pi0_pytorch.make_att_2d_masks(pad_masks, att_masks)
    position_ids = torch.cumsum(pad_masks, dim=1) - 1

    att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

    def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
        (_, suffix_out), _ = self.paligemma_with_expert.forward(
            attention_mask=att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )
        return suffix_out

    suffix_out = self._apply_checkpoint(
        forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
    )

    suffix_out = suffix_out[:, -self.config.action_horizon :]
    suffix_out = suffix_out.to(dtype=self.action_out_proj.weight.dtype)

    def action_out_proj_func(suffix_out):
        return self.action_out_proj(suffix_out)

    v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)

    loss = F.mse_loss(u_t.float(), v_t.float(), reduction="none")
    return loss, v_t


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
        print("🥣  [8x H100 FSDP GRPO ALIGNMENT PIPELINE] — Action-Space KL Regularized")
        print("=" * 80)
        print(f"   World Size:       {world_size} GPUs")
        print(f"   Steps:            {args.steps}")
        print(f"   Batch size/GPU:   {args.batch_size} (Global: {args.batch_size * world_size})")
        print(f"   LR:               {args.lr} (warmup {args.warmup_steps})")
        print(f"   KL Coefficient:   {args.kl_coeff}")
        print(f"   Active model:     {args.base_dir}")
        print(f"   Reference model:  {args.ref_dir}")
        print(f"   Save dir:         {args.save_dir}")
        print("=" * 80)
        print("\n📦 Ensuring physical-intelligence/libero is fully cached...")
        ensure_libero_dataset_cached()
    dist.barrier()

    # 1. Load TrainConfig and DataConfig
    train_cfg = _config.get_config("pi05_libero")
    train_cfg = setup_data_config(train_cfg, args.assets_base_dir, args.base_dir)
    model_cfg = train_cfg.model

    # 2. Build Mixed Dataset (LIBERO Anchor + GRPO Frontier)
    suite_weight_map = parse_suite_weights(args.suite_weights)
    combined_dataset, weighted_sampler, primary_cfg = build_mixed_dataset(
        train_cfg,
        model_cfg,
        suite_weight_map,
        repo_id="physical-intelligence/libero",
        extra_repo_id=args.extra_repo_id,
        extra_weight=args.extra_weight
    )

    # Wrap dataset with SuffixNoiseWrapperDataset
    combined_dataset = SuffixNoiseWrapperDataset(combined_dataset)

    # DistributedSampler to shard mixed dataset indices across GPUs
    dist_sampler = DistributedSampler(
        combined_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=42,
        drop_last=True
    )

    # Combine DistributedSampler with WeightedRandomSampler weights
    indices = list(dist_sampler)
    local_weights = torch.from_numpy(weighted_sampler.weights.numpy()[indices])
    local_weighted_sampler = torch.utils.data.WeightedRandomSampler(
        local_weights, num_samples=len(local_weights), replacement=True
    )

    torch_loader = _data.TorchDataLoader(
        combined_dataset,
        local_batch_size=args.batch_size,
        shuffle=False,
        sampler=local_weighted_sampler,
        num_workers=args.num_workers,
        seed=args.seed + rank,
        framework="pytorch",
    )

    def iter_observations():
        for batch in torch_loader:
            yield _model.Observation.from_dict(batch), batch["actions"]

    data_iter = iter_observations()

    # 3. Instantiate Active & Reference Models
    device = torch.device("cuda", local_rank)
    
    # Active Model (Trainable)
    model = pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    active_weights_path = os.path.join(args.base_dir, "model.safetensors")
    st.load_model(model, active_weights_path)
    for param in model.parameters():
        param.requires_grad = True

    # Reference Model (Frozen)
    ref_model = pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    ref_weights_path = os.path.join(args.ref_dir, "model.safetensors")
    st.load_model(ref_model, ref_weights_path)
    for param in ref_model.parameters():
        param.requires_grad = False
    ref_model.eval()

    # Dynamically bind custom forward pass to return predicted vector fields (v_t)
    model.forward_with_vt = types.MethodType(forward_with_vt, model)
    ref_model.forward_with_vt = types.MethodType(forward_with_vt, ref_model)

    model = wrap_pi0_fsdp(model, local_rank)
    ref_model = wrap_pi0_fsdp(ref_model, local_rank)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    def lr_at(step):
        if step < args.warmup_steps:
            init_lr = args.lr / (args.warmup_steps + 1)
            return init_lr + (args.lr - init_lr) * step / max(1, args.warmup_steps)
        progress = min(1.0, (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    if rank == 0:
        print("\n🚀 Starting GRPO alignment loop...")
        print("-" * 105)
        print(f"{'STEP':^10} | {'LR':^10} | {'FM LOSS':^12} | {'KL PENALTY':^12} | {'TOTAL LOSS':^12} | {'VRAM (GB)':^12} | {'TIME':^8}")
        print("-" * 105)

    model.train()
    start_time = time.time()

    for step in range(1, args.steps + 1):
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

        # 1. Forward pass on Active Model (returns loss and predicted vector field v_t)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses, v_t = model.forward_with_vt(observation, actions)
            loss_fm = losses.mean() if isinstance(losses, torch.Tensor) else torch.stack(list(losses)).mean()

            # 2. Forward pass on Frozen Reference Model (no gradients)
            with torch.no_grad():
                _, v_t_ref = ref_model.forward_with_vt(observation, actions)

            # 3. Compute Action-Space KL Penalty (MSE between active and reference predicted vector fields)
            kl_penalty = F.mse_loss(v_t, v_t_ref)

            # 4. Combine Flow-Matching Loss and KL Penalty
            total_loss = loss_fm + args.kl_coeff * kl_penalty

        total_loss.backward()
        model.clip_grad_norm_(args.grad_clip_norm)
        optimizer.step()

        step_time = time.time() - step_start

        # Log metrics
        if step == 1 or step % args.log_interval == 0 or step == args.steps:
            # Reduce metrics across all GPUs
            dist.all_reduce(loss_fm, op=dist.ReduceOp.SUM)
            dist.all_reduce(kl_penalty, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)

            avg_loss_fm = loss_fm.item() / world_size
            avg_kl_penalty = kl_penalty.item() / world_size
            avg_total_loss = total_loss.item() / world_size

            if rank == 0:
                vram = torch.cuda.max_memory_allocated(device) / 1e9
                print(f"{step:05d}/{args.steps:05d} | {lr:.2e} | {avg_loss_fm:10.6f} | {avg_kl_penalty:10.6f} | {avg_total_loss:10.6f} | {vram:11.2f} GB | {step_time:6.2f}s")

        # Periodic FSDP checkpoint saving
        if step % args.checkpoint_steps == 0:
            ckpt_dir = os.path.join(args.checkpoint_dir, f"step_{step}")
            save_fsdp_checkpoint(
                model,
                args.base_dir,
                ckpt_dir,
                round_info={
                    "model": "pi05",
                    "config": "pi05_libero_fsdp_grpo",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "continued_from_base_dir": args.base_dir,
                    "ref_dir": args.ref_dir,
                    "kl_coeff": args.kl_coeff,
                    "metrics": {
                        "flow_matching_loss": float(loss_fm.item()),
                        "kl_penalty": float(kl_penalty.item()),
                        "total_loss": float(total_loss.item()),
                        "training_steps": step,
                    },
                    "fsdp_grpo": True,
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
            "config": "pi05_libero_fsdp_grpo",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "continued_from_base_dir": args.base_dir,
            "ref_dir": args.ref_dir,
            "kl_coeff": args.kl_coeff,
            "metrics": {
                "flow_matching_loss": float(loss_fm.item()),
                "kl_penalty": float(kl_penalty.item()),
                "total_loss": float(total_loss.item()),
                "training_steps": step,
            },
            "fsdp_grpo": True,
        },
        rank=rank
    )

    if rank == 0:
        print("-" * 105)
        print(f"📊 GRPO complete | Duration: {time.time() - start_time:.1f}s")
        print(f"🎉 Final checkpoint saved at: {args.save_dir}")


if __name__ == "__main__":
    main()
