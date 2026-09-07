#!/usr/bin/env python3
"""bench_ddp_h200.py — measure one SFT step configuration on the real replica.

Runs the pi0.5 training step (same wrap / autocast / optimizer helpers as
train_sft_8xh100.py) against synthetic batches shaped by the pi05_libero input
spec, so DDP + FP8 + checkpointing choices can be compared before committing a
10k-step run. Synthetic data keeps the dataloader out of the measurement.

    torchrun --nproc_per_node=8 --standalone bench_ddp_h200.py --batch-size 64
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OPENPI_DISABLE_TORCH_COMPILE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import sys
import time

OPENPI_ROOT = "/root/OpenRobot/openroboto-evaluation/third_party/openpi"
sys.path.insert(0, os.path.join(OPENPI_ROOT, "src"))
sys.path.insert(0, "/root/OpenRobot")

import torch
import torch.distributed as dist

import openpi.models.model as _model
import openpi.models_pytorch.pi0_pytorch as pi0_pytorch
import openpi.training.config as _config

from fsdp_train_utils import (
    clip_pi0_grad_norm,
    init_distributed,
    load_and_wrap_pi0,
    tensors_to_device,
    unwrap_pi0,
)
from train_optim import make_adamw, maybe_compile, training_autocast


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark one pi0.5 DDP step configuration")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--steps", type=int, default=12, help="Measured steps after warmup")
    p.add_argument("--warmup", type=int, default=4, help="Unmeasured steps (allocator + cuDNN autotune)")
    p.add_argument("--base-dir", default="/root/OpenRobot/cache/pi05_king_current")
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--no-grad-checkpointing", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--label", default="", help="Tag echoed into the result line")
    p.add_argument("--report-unused", action="store_true",
                   help="List parameters with no grad after one backward")
    p.add_argument("--json-out", default="", help="Append one JSON result record here (rank 0)")
    return p.parse_args()


def synthetic_batch(model_cfg, batch_size, generator):
    """A batch shaped like the pi05_libero dataloader output, pre-Observation.

    Images are uint8 NHWC so Observation.from_dict applies the same permute and
    [-1, 1] rescale the real pipeline uses.
    """
    obs_spec, act_spec = model_cfg.inputs_spec(batch_size=batch_size)
    images, image_masks = {}, {}
    for key in obs_spec.images:
        images[key] = torch.randint(
            0, 256, (batch_size, 224, 224, 3), dtype=torch.uint8, generator=generator
        )
        image_masks[key] = torch.ones(batch_size, dtype=torch.bool)
    batch = {
        "image": images,
        "image_mask": image_masks,
        "state": torch.randn(batch_size, model_cfg.action_dim, generator=generator),
        "tokenized_prompt": torch.randint(
            0, 32000, (batch_size, model_cfg.max_token_len), dtype=torch.long, generator=generator
        ),
        "tokenized_prompt_mask": torch.ones(
            batch_size, model_cfg.max_token_len, dtype=torch.bool
        ),
    }
    actions = torch.randn(*act_spec.shape, generator=generator)
    return _model.Observation.from_dict(batch), actions


def main():
    args = parse_args()
    rank, local_rank, world_size = init_distributed()
    device = torch.device("cuda", local_rank)
    torch.manual_seed(1234 + rank)
    generator = torch.Generator().manual_seed(1234 + rank)

    train_cfg = _config.get_config("pi05_libero")
    model_cfg = train_cfg.model

    model, _ = load_and_wrap_pi0(
        lambda: pi0_pytorch.PI0Pytorch(model_cfg),
        os.path.join(args.base_dir, "model.safetensors"),
        local_rank,
        trainable=True,
        grad_checkpoint=not args.no_grad_checkpointing,
        cpu_offload=False,
        ddp=True,
        fp8=args.fp8,
    )
    optimizer = make_adamw(model.parameters(), lr=1e-5, weight_decay=1e-4, cpu_offload=False)
    model = maybe_compile(model, enabled=args.compile, rank=rank, fp8=args.fp8)
    model.train()

    observation, actions = synthetic_batch(model_cfg, args.batch_size, generator)
    observation = tensors_to_device(observation, device)
    actions = actions.to(device=device, dtype=torch.float32)

    def one_step():
        optimizer.zero_grad(set_to_none=True)
        with training_autocast(fp8=args.fp8):
            losses = model(observation, actions)
            loss = losses.mean()
        loss.backward()
        clip_pi0_grad_norm(model, 1.0)
        optimizer.step()
        return loss

    for _ in range(args.warmup):
        one_step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    if args.report_unused and rank == 0:
        raw = unwrap_pi0(model)
        unused = [n for n, p in raw.named_parameters() if p.requires_grad and p.grad is None]
        total = sum(1 for _ in raw.named_parameters())
        print(f"[unused] {len(unused)}/{total} trainable params received no grad")
        for name in unused[:20]:
            print(f"   {name}")

    dist.barrier()
    start = time.perf_counter()
    for _ in range(args.steps):
        loss = one_step()
    torch.cuda.synchronize()
    dist.barrier()
    elapsed = time.perf_counter() - start

    step_time = elapsed / args.steps
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    reserved_gb = torch.cuda.max_memory_reserved(device) / 1e9
    global_batch = args.batch_size * world_size

    if rank == 0:
        record = {
            "label": args.label or "run",
            "world_size": world_size,
            "batch_size": args.batch_size,
            "global_batch": global_batch,
            "fp8": args.fp8,
            "fp8_backend": os.environ.get("OPENPI_FP8_BACKEND", "auto") if args.fp8 else None,
            "grad_checkpointing": not args.no_grad_checkpointing,
            "compile": args.compile,
            "ddp_bucket_mb": int(os.environ.get("OPENPI_DDP_BUCKET_MB", "256")),
            "ddp_static_graph": os.environ.get("OPENPI_DDP_STATIC_GRAPH", "1"),
            "ddp_find_unused": os.environ.get("OPENPI_DDP_FIND_UNUSED", "0"),
            "step_time_s": round(step_time, 4),
            "samples_per_s": round(global_batch / step_time, 1),
            "peak_alloc_gb": round(peak_gb, 2),
            "peak_reserved_gb": round(reserved_gb, 2),
            "loss": round(float(loss.detach().item()), 5),
        }
        print("RESULT " + json.dumps(record), flush=True)
        if args.json_out:
            with open(args.json_out, "a") as f:
                f.write(json.dumps(record) + "\n")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
