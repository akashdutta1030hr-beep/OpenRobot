#!/usr/bin/env python3
"""
fine_tune_lora_v1.py — Real PEFT LoRA fine-tune of openpi PI0Pytorch on LIBERO.

Trains LoRA adapters on the current king (or any PyTorch pi05 checkpoint), then
merges adapters back into a full openpi checkpoint package that check_model /
real_eval_runner accept (model.safetensors + config.json + assets/.../norm_stats.json).

Does NOT use suffix-prompt augmentation. Does NOT submit bare adapters.

Usage:
  /root/OpenRobot/openroboto-evaluation/third_party/openpi/.venv/bin/python -u \\
      fine_tune_lora_v1.py \\
      --base-dir /root/OpenRobot/tmp/kyleab-scmGbsBoEmiQ-pytorch \\
      --save-dir /root/OpenRobot/tmp/pi05-challenger-lora-v1 \\
      --steps 1500 --lr 2e-4 --lora-r 16
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import signal
import sys
import time
from datetime import datetime, timezone

OPENPI_ROOT = "/root/OpenRobot/openroboto-evaluation/third_party/openpi"
sys.path.insert(0, os.path.join(OPENPI_ROOT, "src"))
sys.path.insert(0, "/root/OpenRobot")

try:
    import jax
    import numpy as np
    import safetensors.torch as st
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    from peft.tuners.tuners_utils import BaseTunerLayer

    import openpi.models.model as _model
    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch
    import openpi.training.config as _config
    import openpi.training.data_loader as _data

    from fine_tune_real_v1 import (  # noqa: E402
        parse_suite_weights,
        setup_data_config,
        task_index_to_suite,
    )

    HAS_DEPS = True
except ImportError as _e:
    HAS_DEPS = False
    _IMPORT_ERROR = _e


graceful_exit_requested = False
LOCK_PATH = "/root/OpenRobot/tmp/fine_tune_lora_v1.lock"
_LOCK_FH = None


def handle_graceful_exit(signum, frame):
    global graceful_exit_requested
    print(f"\n⚠️  Received signal {signum}. Requesting graceful checkpoint + exit...")
    graceful_exit_requested = True


signal.signal(signal.SIGINT, handle_graceful_exit)
signal.signal(signal.SIGTERM, handle_graceful_exit)


def acquire_singleton_lock():
    global _LOCK_FH
    os.makedirs(os.path.dirname(LOCK_PATH), exist_ok=True)
    _LOCK_FH = open(LOCK_PATH, "w")
    try:
        fcntl.flock(_LOCK_FH.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("❌ Another fine_tune_lora_v1.py instance already holds the GPU lock.")
        print(f"   Lock file: {LOCK_PATH}")
        sys.exit(2)
    _LOCK_FH.write(f"pid={os.getpid()} started={datetime.now(timezone.utc).isoformat()}\n")
    _LOCK_FH.flush()


def parse_args():
    p = argparse.ArgumentParser(description="Real PEFT LoRA fine-tune for pi0.5 LIBERO")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=2e-4, help="Peak LR for LoRA adapters (not full-FT scale)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--base-dir", type=str, default="/root/OpenRobot/tmp/kyleab-scmGbsBoEmiQ-pytorch")
    p.add_argument("--save-dir", type=str, default="/root/OpenRobot/tmp/pi05-challenger-lora-v1")
    p.add_argument("--checkpoint-dir", type=str, default="/root/OpenRobot/tmp/robot_train_lora_v1")
    p.add_argument("--checkpoint-steps", type=int, default=500)
    p.add_argument("--assets-base-dir", type=str, default="/root/OpenRobot/tmp/openpi_train_assets_lora")
    p.add_argument(
        "--suite-weights",
        type=str,
        default="libero_10=3.0,libero_goal=2.0,libero_spatial=1.5,libero_object=0.8",
        help="Suite oversampling weights (king-weakness focused defaults)",
    )
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=0, help="Default 2*r when 0")
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--adapter-dir", type=str, default="", help="Optional dir to also save raw PEFT adapters")
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--no-grad-checkpointing", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def build_suite_weighted_sampler_clean(data_config, model_cfg, suite_weight_map):
    """Weighted sampler over official LIBERO — no suffix-prompt wrapping."""
    raw_dataset = _data.create_torch_dataset(data_config, model_cfg.action_horizon, model_cfg)
    inner = getattr(raw_dataset, "_dataset", raw_dataset)
    task_indices = np.asarray([int(t) for t in inner.hf_dataset["task_index"]])
    suites = np.array([task_index_to_suite(t) for t in task_indices])
    suite_counts = {s: int((suites == s).sum()) for s in sorted(set(suites))}
    weights = np.array(
        [suite_weight_map.get(s, 1.0) / max(1, suite_counts[s]) for s in suites], dtype=np.float64
    )
    total_w = sum(suite_weight_map.get(s, 1.0) for s in suite_counts)
    share = {s: round(100.0 * suite_weight_map.get(s, 1.0) / total_w, 1) for s in suite_counts}
    print(f"   -> Real dataset frame counts by suite: {suite_counts}")
    print(f"   -> Suite weights: {suite_weight_map}")
    print(f"   -> Effective per-step sampling share (%): {share}")
    sampler = torch.utils.data.WeightedRandomSampler(
        torch.from_numpy(weights), num_samples=len(weights), replacement=True
    )
    dataset = _data.transform_dataset(raw_dataset, data_config)
    return dataset, sampler


def collect_lora_target_names(model: torch.nn.Module) -> list[str]:
    """Full module paths for language + action-expert Linear projs (exclude vision)."""
    want_suffix = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    targets: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if "vision_tower" in name or "vision_model" in name:
            continue
        # language_model or gemma_expert only
        if "language_model" not in name and "gemma_expert" not in name:
            continue
        if name.rsplit(".", 1)[-1] in want_suffix:
            targets.append(name)
    return targets


def apply_lora(model: torch.nn.Module, *, r: int, alpha: int, dropout: float) -> torch.nn.Module:
    """Inject LoRA into language + action-expert projections; vision stays untouched."""
    targets = collect_lora_target_names(model)
    if not targets:
        raise SystemExit("No LoRA target Linear modules found on PI0Pytorch")
    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=targets,
        # Fully train small action/time heads (not LoRA) — cheap and task-critical.
        modules_to_save=["action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"],
    )
    print(f"   -> Injecting LoRA r={r} alpha={alpha} dropout={dropout}")
    print(f"   -> target Linear modules: {len(targets)} (language_model + gemma_expert)")
    print(f"   -> sample targets: {targets[:3]}")
    model = inject_adapter_in_model(cfg, model, adapter_name="default")
    return model


def freeze_non_adapter_params(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Train only LoRA (+ modules_to_save) params; hard-freeze vision."""
    trainable: list[torch.nn.Parameter] = []
    n_train = n_freeze = 0
    for name, param in model.named_parameters():
        is_vision = "vision_tower" in name or "vision_model" in name
        is_adapter = (
            "lora_A" in name
            or "lora_B" in name
            or "lora_embedding" in name
            or ".modules_to_save." in name
        )
        if is_vision:
            param.requires_grad = False
            n_freeze += param.numel()
        elif is_adapter:
            param.requires_grad = True
            trainable.append(param)
            n_train += param.numel()
        else:
            param.requires_grad = False
            n_freeze += param.numel()
    print(f"   -> Trainable (LoRA/modules_to_save): {n_train / 1e6:.2f}M")
    print(f"   -> Frozen: {n_freeze / 1e6:.2f}M")
    if not trainable:
        raise SystemExit("No trainable LoRA parameters found — check target_modules matching.")
    return trainable


def merge_lora_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Merge adapters into base weights and return a clean openpi state_dict."""
    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            module.merge(safe_merge=True)

    raw = model.state_dict()
    out: dict[str, torch.Tensor] = {}
    skip_sub = ("lora_A", "lora_B", "lora_embedding", "lora_magnitude", "original_module")
    for key, tensor in raw.items():
        if any(s in key for s in skip_sub):
            continue
        # modules_to_save wraps as *.modules_to_save.default.*
        if ".modules_to_save.default." in key:
            key = key.replace(".modules_to_save.default.", ".")
        # LoRA Linear wraps original as *.base_layer.*
        if ".base_layer." in key:
            key = key.replace(".base_layer.", ".")
        out[key] = tensor.detach().cpu().contiguous()

    # Drop tied embed_tokens if present — openpi pytorch king ckpts omit it (tied to lm_head)
    out.pop("paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight", None)

    # safetensors forbids shared storage (PaliGemma ties lm_head ↔ embed_tokens)
    seen: dict[int, str] = {}
    for key, tensor in list(out.items()):
        ptr = tensor.untyped_storage().data_ptr()
        if ptr in seen:
            out[key] = tensor.clone()
        else:
            seen[ptr] = key
    return out


def save_merged_checkpoint(model, base_dir: str, output_dir: str, round_info: dict) -> None:
    import shutil

    print(f"\n💾 Merging LoRA + saving openpi package to: {output_dir} ...")
    os.makedirs(output_dir, exist_ok=True)
    sd = merge_lora_state_dict(model)
    # Prefer save_model semantics via temporary module reload when possible;
    # save_file works once shared tensors are cloned.
    st.save_file(sd, os.path.join(output_dir, "model.safetensors"))
    print(f"   -> model.safetensors ({len(sd)} tensors)")

    config_src = os.path.join(base_dir, "config.json")
    if os.path.exists(config_src):
        shutil.copy(config_src, os.path.join(output_dir, "config.json"))
        print("   -> config.json copied.")

    assets_src = os.path.join(base_dir, "assets")
    assets_dst = os.path.join(output_dir, "assets")
    if os.path.exists(assets_src):
        if os.path.exists(assets_dst):
            shutil.rmtree(assets_dst)
        shutil.copytree(assets_src, assets_dst)
        print("   -> assets/ copied.")

    with open(os.path.join(output_dir, "round_info.json"), "w") as f:
        json.dump(round_info, f, indent=2)
    print("   -> round_info.json packaged.")


def save_raw_adapters(model: torch.nn.Module, adapter_dir: str, *, r: int, alpha: int, dropout: float) -> None:
    """Archive LoRA-only tensors for debugging (not valid for subnet submit)."""
    os.makedirs(adapter_dir, exist_ok=True)
    adapters = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if "lora_A" in k or "lora_B" in k or ".modules_to_save." in k
    }
    st.save_file(adapters, os.path.join(adapter_dir, "adapter_model.safetensors"))
    meta = {
        "peft_type": "LORA",
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "note": "Raw adapters only — merge before submit",
    }
    with open(os.path.join(adapter_dir, "adapter_config.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"   -> Raw adapters archived at {adapter_dir} ({len(adapters)} tensors)")


def main():
    if not HAS_DEPS:
        print(f"❌ Missing dependencies (use {OPENPI_ROOT}/.venv/bin/python): {_IMPORT_ERROR}")
        sys.exit(1)

    acquire_singleton_lock()
    args = parse_args()
    if args.lora_alpha <= 0:
        args.lora_alpha = 2 * args.lora_r
    if args.smoke_test:
        args.steps = min(args.steps, 5)
        args.checkpoint_steps = 10**9

    print("=" * 80)
    print("🤖  [LORA PIPELINE] — PEFT LoRA on real PI0Pytorch + LIBERO")
    print("=" * 80)
    print(f"   Steps:            {args.steps}")
    print(f"   Batch size:       {args.batch_size}")
    print(f"   LR:               {args.lr} (warmup {args.warmup_steps})")
    print(f"   LoRA:             r={args.lora_r} alpha={args.lora_alpha} dropout={args.lora_dropout}")
    print(f"   Base checkpoint:  {args.base_dir}")
    print(f"   Suite weights:    {args.suite_weights}")
    print(f"   Save dir:         {args.save_dir}")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    print("\n📦 [1/5] Loading pi05_libero TrainConfig...")
    train_cfg = _config.get_config("pi05_libero")
    train_cfg = setup_data_config(train_cfg, args.assets_base_dir, args.base_dir)
    model_cfg = train_cfg.model
    data_config = train_cfg.data.create(train_cfg.assets_dirs, model_cfg)
    print(f"   -> repo_id={data_config.repo_id} asset_id={data_config.asset_id}")

    print("\n📊 [2/5] Building suite-weighted LIBERO sampler (no suffix noise)...")
    suite_weight_map = parse_suite_weights(args.suite_weights)
    dataset, sampler = build_suite_weighted_sampler_clean(data_config, model_cfg, suite_weight_map)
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

    print("\n🔥 [3/5] Load king weights + inject LoRA...")
    # Disable compile during train — compile wraps sample_actions only but keep base simple.
    if getattr(model_cfg, "pytorch_compile_mode", None) is not None:
        import dataclasses

        model_cfg = dataclasses.replace(model_cfg, pytorch_compile_mode=None)

    model = pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    base_weights_path = os.path.join(args.base_dir, "model.safetensors")
    if not os.path.exists(base_weights_path):
        raise SystemExit(f"Missing base weights: {base_weights_path}")
    st.load_model(model, base_weights_path)
    print(f"   -> Loaded base weights from {base_weights_path}")

    model = apply_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    model = model.to(device)

    if not args.no_grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print("   -> Gradient checkpointing enabled.")

    trainable_params = freeze_non_adapter_params(model)
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        print(f"   -> Initial GPU memory allocated: {torch.cuda.memory_allocated(device) / 1e9:.2f} GB")

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            init_lr = args.lr / (args.warmup_steps + 1)
            return init_lr + (args.lr - init_lr) * step / max(1, args.warmup_steps)
        progress = min(1.0, (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    def make_round_info(step: int, loss_val: float | None, start_t: float) -> dict:
        return {
            "model": "pi05",
            "config": "pi05_libero_lora_v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "continued_from_base_dir": args.base_dir,
            "suite_weights": suite_weight_map,
            "lora": {
                "r": args.lora_r,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
                "merged": True,
            },
            "metrics": {
                "loss": loss_val,
                "training_steps": step,
                "training_duration_sec": time.time() - start_t,
            },
            "real_pipeline": True,
            "dataset": "physical-intelligence/libero",
            "method": "peft_lora_merged",
        }

    print("\n🚀 [4/5] Training loop (LoRA only)...")
    print("-" * 85)
    print(f"{'STEP':^10} | {'LR':^10} | {'LOSS':^12} | {'VRAM (GB)':^12} | {'STEP TIME':^10}")
    print("-" * 85)

    model.train()
    start_time = time.time()
    loss_window: list[float] = []
    step = 0
    loss = torch.tensor(0.0)

    for step in range(1, args.steps + 1):
        if graceful_exit_requested:
            print("\n🚨 Graceful exit requested — merging + saving then stop...")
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

        loss_window.append(float(loss.item()))
        step_time = time.time() - step_start

        if step == 1 or step % args.log_interval == 0 or step == args.steps:
            avg_loss = sum(loss_window) / len(loss_window)
            loss_window = []
            vram = torch.cuda.max_memory_allocated(device) / 1e9 if torch.cuda.is_available() else 0.0
            print(f"{step:07d}/{args.steps:07d} | {lr:.2e} | {avg_loss:10.6f} | {vram:11.2f} GB | {step_time:8.2f}s")

        if not args.smoke_test and step % args.checkpoint_steps == 0:
            # Mid-run: archive adapters only (merge is destructive; final step merges once).
            adapter_mid = os.path.join(args.checkpoint_dir, f"step_{step}_adapters")
            save_raw_adapters(
                model, adapter_mid, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout
            )
            with open(os.path.join(adapter_mid, "train_meta.json"), "w") as f:
                json.dump(make_round_info(step, float(loss.item()), start_time), f, indent=2)
    print("-" * 85)
    print(f"📊 Training complete | Steps: {step} | Duration: {time.time() - start_time:.1f}s")

    if not args.smoke_test:
        print("\n💾 [5/5] Merge LoRA → final openpi checkpoint...")
        if args.adapter_dir:
            save_raw_adapters(
                model, args.adapter_dir, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout
            )
        else:
            save_raw_adapters(
                model,
                os.path.join(args.checkpoint_dir, "final_adapters"),
                r=args.lora_r,
                alpha=args.lora_alpha,
                dropout=args.lora_dropout,
            )
        save_merged_checkpoint(
            model,
            args.base_dir,
            args.save_dir,
            make_round_info(step, float(loss.item()) if step > 0 else None, start_time),
        )
        print(f"\n🎉 Merged checkpoint saved at: {args.save_dir}")
        print("   Submit only this merged dir (not adapter/). Run check_model / real_eval_runner on it.")
    else:
        print("\n⏭️  Smoke test complete — verifying one merge export...")
        smoke_out = os.path.join(args.checkpoint_dir, "smoke_merged")
        save_merged_checkpoint(
            model,
            args.base_dir,
            smoke_out,
            make_round_info(step, float(loss.item()) if step > 0 else None, start_time),
        )
        print(f"   smoke merged → {smoke_out}")


if __name__ == "__main__":
    main()
