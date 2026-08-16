#!/usr/bin/env python3
"""
train_grpo_8xh100.py — Distributed FSDP GRPO alignment for pi0.5 LIBERO.

The KL term compares active vs frozen-reference vector fields at the SAME
(noise, time). The (loss, v_t) path is the module's forward() so FSDP
all-gathers parameters (a MethodType bound before wrap would skip that).
"""

import os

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
    import torch.nn.functional as F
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
        utc_now_iso,
        clip_pi0_grad_norm,
    )
    from train_optim import make_adamw, maybe_compile, training_autocast

    HAS_DEPS = True
except ImportError as _e:
    HAS_DEPS = False
    _IMPORT_ERROR = _e

from fine_tune_real_v1 import (
    parse_suite_weights,
    setup_data_config,
    SuffixNoiseWrapperDataset,
    ensure_libero_dataset_cached,
)

from fine_tune_lora_v1 import (
    build_mixed_dataset,
)


def parse_args():
    p = argparse.ArgumentParser(description="Distributed FSDP GRPO for pi0.5 LIBERO")
    p.add_argument("--steps", type=int, default=1000, help="Number of alignment steps")
    p.add_argument("--warmup-steps", type=int, default=100, help="LR warmup steps")
    p.add_argument("--lr", type=float, default=3e-5, help="Peak learning rate for GRPO")
    p.add_argument("--batch-size", type=int, default=24, help="Local batch size per GPU")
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
        default="",
        help="Advantage-filtered GRPO frontier dataset (empty to skip)",
    )
    p.add_argument(
        "--extra-weight",
        type=float,
        default=4.0,
        help="Relative sampling weight for the GRPO frontier dataset",
    )
    p.add_argument("--kl-coeff", type=float, default=0.04, help="Action-space KL divergence penalty coefficient")
    p.add_argument("--log-interval", type=int, default=20, help="Steps between console loss logs")
    p.add_argument("--cpu-offload", action="store_true", help="FSDP CPU offload (required on 24GB cards)")
    p.add_argument("--no-grad-checkpointing", action="store_true", help="Disable gradient checkpointing")
    p.add_argument("--compile", action="store_true", help="torch.compile the FSDP module after wrap")
    p.add_argument("--ddp", action="store_true", help="DDP replica instead of FSDP (Hopper 80GB+)")
    p.add_argument("--fp8", action="store_true", help="FP8 Linear matmuls via Transformer Engine (Hopper)")
    return p.parse_args()


def forward_with_vt(self, observation, actions, noise=None, time=None):
    """Flow-matching loss plus predicted vector field v_t, sharing noise/time for KL."""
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


class PI0PytorchVT(pi0_pytorch.PI0Pytorch):
    """Same as PI0Pytorch, but forward() returns (loss, v_t) so FSDP intercepts it."""

    def forward(self, observation, actions, noise=None, time=None):
        return forward_with_vt(self, observation, actions, noise=noise, time=time)


def sample_shared_noise_time(actions):
    """Match PI0Pytorch.sample_noise / sample_time without touching FSDP params."""
    noise = torch.normal(mean=0.0, std=1.0, size=tuple(actions.shape), dtype=torch.float32, device=actions.device)
    alpha = torch.tensor(1.5, dtype=torch.float32, device=actions.device)
    beta = torch.tensor(1.0, dtype=torch.float32, device=actions.device)
    time_beta = torch.distributions.Beta(alpha, beta).sample((actions.shape[0],))
    time = (time_beta * 0.999 + 0.001).to(dtype=torch.float32, device=actions.device)
    return noise, time


def main():
    if not HAS_DEPS:
        print(f"❌ Missing dependencies: {_IMPORT_ERROR}")
        sys.exit(1)

    rank, local_rank, world_size = init_distributed()
    args = parse_args()
    device = torch.device("cuda", local_rank)

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed(args.seed + rank)

    extra_repo_id = (args.extra_repo_id or "").strip()
    extra_weight = args.extra_weight if extra_repo_id else 0.0

    for label, path in (("active", args.base_dir), ("reference", args.ref_dir)):
        weights_path = os.path.join(path, "model.safetensors")
        if not os.path.isfile(weights_path):
            if rank == 0:
                print(f"❌ Missing {label} checkpoint: {weights_path}")
            dist.barrier()
            sys.exit(1)

    if rank == 0:
        print("=" * 80)
        print("🥣  [GRPO ALIGNMENT] — Action-Space KL Regularized")
        print("=" * 80)
        print(f"   World Size:       {world_size} GPUs")
        print(f"   Parallelism:      {'DDP' if args.ddp else 'FSDP'}")
        print(f"   FP8:              {args.fp8}")
        print(f"   Steps:            {args.steps}")
        print(f"   Batch size/GPU:   {args.batch_size} (Global: {args.batch_size * world_size})")
        print(f"   LR:               {args.lr} (warmup {args.warmup_steps})")
        print(f"   KL Coefficient:   {args.kl_coeff}")
        print(f"   Grad checkpoint:  {not args.no_grad_checkpointing}")
        print(f"   CPU offload:      {args.cpu_offload and not args.ddp}")
        print(f"   torch.compile:    {args.compile and not args.fp8}")
        print(f"   Extra repo:       {extra_repo_id or '(none — LIBERO anchor only)'}")
        print(f"   Active model:     {args.base_dir}")
        print(f"   Reference model:  {args.ref_dir}")
        print(f"   Save dir:         {args.save_dir}")
        print("=" * 80)
        print("\n📦 Ensuring physical-intelligence/libero is fully cached...")
        ensure_libero_dataset_cached()
    dist.barrier()

    train_cfg = _config.get_config("pi05_libero")
    train_cfg = setup_data_config(train_cfg, args.assets_base_dir, args.base_dir)
    model_cfg = train_cfg.model

    suite_weight_map = parse_suite_weights(args.suite_weights)
    combined_dataset, weighted_sampler, _primary_cfg = build_mixed_dataset(
        train_cfg,
        model_cfg,
        suite_weight_map,
        repo_id="physical-intelligence/libero",
        extra_repo_id=extra_repo_id,
        extra_weight=extra_weight,
    )
    combined_dataset = SuffixNoiseWrapperDataset(combined_dataset)

    sampler = make_rank_weighted_sampler(
        weighted_sampler.weights.detach().cpu().numpy(),
        rank=rank,
        world_size=world_size,
        seed=args.seed,
        batch_size=args.batch_size,
    )

    torch_loader = _data.TorchDataLoader(
        combined_dataset,
        local_batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        seed=args.seed + rank,
        framework="pytorch",
    )
    data_iter = iter(
        (_model.Observation.from_dict(batch), batch["actions"]) for batch in torch_loader
    )

    if rank == 0:
        print(f"\n🔥 Loading active + frozen reference models, then wrapping {'DDP' if args.ddp else 'FSDP'}...")
    model = load_and_wrap_pi0(
        lambda: PI0PytorchVT(model_cfg),
        os.path.join(args.base_dir, "model.safetensors"),
        local_rank,
        trainable=True,
        grad_checkpoint=not args.no_grad_checkpointing,
        cpu_offload=args.cpu_offload and not args.ddp,
        ddp=args.ddp,
        fp8=args.fp8,
    )
    ref_model = load_and_wrap_pi0(
        lambda: PI0PytorchVT(model_cfg),
        os.path.join(args.ref_dir, "model.safetensors"),
        local_rank,
        trainable=False,
        grad_checkpoint=False,
        cpu_offload=args.cpu_offload and not args.ddp,
        ddp=args.ddp,
        fp8=args.fp8,
    )

    optimizer = make_adamw(
        model.parameters(), lr=args.lr, weight_decay=1e-4, cpu_offload=args.cpu_offload and not args.ddp
    )
    model = maybe_compile(model, enabled=args.compile, rank=rank, fp8=args.fp8)
    if rank == 0:
        first_param = next(model.parameters())
        print(
            f"   -> param device={first_param.device} dtype={first_param.dtype} "
            f"allocated={torch.cuda.memory_allocated(device) / 1e9:.2f}GB"
        )

    def lr_at(step):
        if step < args.warmup_steps:
            init_lr = args.lr / (args.warmup_steps + 1)
            return init_lr + (args.lr - init_lr) * step / max(1, args.warmup_steps)
        progress = min(1.0, (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    if rank == 0:
        print("\n🚀 Starting GRPO alignment loop...")
        print("-" * 105)
        print(
            f"{'STEP':^10} | {'LR':^10} | {'FM LOSS':^12} | {'KL PENALTY':^12} | "
            f"{'TOTAL LOSS':^12} | {'VRAM (GB)':^12} | {'TIME':^8}"
        )
        print("-" * 105)

    model.train()
    ref_model.eval()
    start_time = time.time()
    last_fm = last_kl = last_total = 0.0

    try:
        for step in range(1, args.steps + 1):
            step_start = time.time()
            observation, actions = next(data_iter)
            observation = tensors_to_device(observation, device)
            actions = actions.to(device=device, dtype=torch.float32)
            noise, time_t = sample_shared_noise_time(actions)

            lr = lr_at(step)
            for g in optimizer.param_groups:
                g["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            with training_autocast(fp8=args.fp8):
                losses, v_t = model(observation, actions, noise=noise, time=time_t)
                loss_fm = losses.mean() if isinstance(losses, torch.Tensor) else torch.stack(list(losses)).mean()
                with torch.no_grad():
                    _, v_t_ref = ref_model(observation, actions, noise=noise, time=time_t)
                kl_penalty = F.mse_loss(v_t.float(), v_t_ref.float())
                total_loss = loss_fm + args.kl_coeff * kl_penalty

            total_loss.backward()
            clip_pi0_grad_norm(model, args.grad_clip_norm)
            optimizer.step()

            last_fm = float(loss_fm.detach().item())
            last_kl = float(kl_penalty.detach().item())
            last_total = float(total_loss.detach().item())
            step_time = time.time() - step_start

            if step == 1 or step % args.log_interval == 0 or step == args.steps:
                avg_loss_fm = reduce_mean(loss_fm, world_size)
                avg_kl_penalty = reduce_mean(kl_penalty, world_size)
                avg_total_loss = reduce_mean(total_loss, world_size)
                if rank == 0:
                    vram = torch.cuda.max_memory_allocated(device) / 1e9
                    print(
                        f"{step:05d}/{args.steps:05d} | {lr:.2e} | {avg_loss_fm:10.6f} | "
                        f"{avg_kl_penalty:10.6f} | {avg_total_loss:10.6f} | "
                        f"{vram:11.2f} GB | {step_time:6.2f}s",
                        flush=True,
                    )

            if args.checkpoint_steps > 0 and step % args.checkpoint_steps == 0:
                ckpt_dir = os.path.join(args.checkpoint_dir, f"step_{step}")
                save_fsdp_checkpoint(
                    model,
                    args.base_dir,
                    ckpt_dir,
                    round_info={
                        "model": "pi05",
                        "config": "pi05_libero_fsdp_grpo",
                        "created_at": utc_now_iso(),
                        "continued_from_base_dir": args.base_dir,
                        "ref_dir": args.ref_dir,
                        "kl_coeff": args.kl_coeff,
                        "metrics": {
                            "flow_matching_loss": last_fm,
                            "kl_penalty": last_kl,
                            "total_loss": last_total,
                            "training_steps": step,
                        },
                        "ddp_grpo": args.ddp,
                        "fp8": args.fp8,
                        "fsdp_grpo": not args.ddp,
                    },
                    rank=rank,
                )

        save_fsdp_checkpoint(
            model,
            args.base_dir,
            args.save_dir,
            round_info={
                "model": "pi05",
                "config": "pi05_libero_fsdp_grpo",
                "created_at": utc_now_iso(),
                "continued_from_base_dir": args.base_dir,
                "ref_dir": args.ref_dir,
                "kl_coeff": args.kl_coeff,
                "metrics": {
                    "flow_matching_loss": last_fm,
                    "kl_penalty": last_kl,
                    "total_loss": last_total,
                    "training_steps": args.steps,
                },
                "ddp_grpo": args.ddp,
                "fp8": args.fp8,
                "fsdp_grpo": not args.ddp,
            },
            rank=rank,
        )
        if rank == 0:
            print("-" * 105)
            print(f"📊 GRPO complete | Duration: {time.time() - start_time:.1f}s")
            print(f"🎉 Final checkpoint saved at: {args.save_dir}")
    finally:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
