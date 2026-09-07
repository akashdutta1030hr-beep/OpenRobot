"""Shared FSDP helpers for the multi-GPU pi0.5 SFT / GRPO trainers."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timedelta, timezone

import safetensors.torch as st
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions
from torch.distributed.checkpoint.state_dict import get_model_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy
from torch.distributed.fsdp import FullStateDictConfig
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.fsdp import OffloadPolicy
from torch.distributed.fsdp import ShardingStrategy
from torch.distributed.fsdp import StateDictType
from torch.distributed.fsdp import fully_shard
from torch.nn.parallel import DistributedDataParallel as DDP

_DEVICE_MESH = None
_LEAF_TYPES = (torch.nn.Linear, torch.nn.Embedding, torch.nn.Conv2d)


def init_distributed():
    """Initialize NCCL. Must run after JAX_PLATFORMS=cpu is set."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    timeout_min = int(os.environ.get("NCCL_TIMEOUT_MINUTES", "60"))
    dist.init_process_group(
        "nccl",
        init_method="env://",
        timeout=timedelta(minutes=timeout_min),
        device_id=torch.device("cuda", local_rank),
    )
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        from train_optim import apply_sdpa_patches, configure_cuda_kernels

        configure_cuda_kernels()
        apply_sdpa_patches()
    except Exception:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    return rank, local_rank, world_size


def _cuda_mesh():
    global _DEVICE_MESH
    if _DEVICE_MESH is None:
        _DEVICE_MESH = init_device_mesh("cuda", (dist.get_world_size(),))
    return _DEVICE_MESH


def unwrap_pi0(model):
    """Strip DDP / FSDP wrappers for logging and checkpoint export."""
    if isinstance(model, DDP):
        return model.module
    return model


def wrap_pi0_fsdp(model, local_rank, *, cpu_offload: bool = False):
    """Shard PI0 for this machine's VRAM.

    24GB + cpu_offload: FSDP2 per Linear/Embedding so we never all-gather the
    full 8GB model. Adam lives on CPU. Do not wrap LayerNorm or the root
    (DTensor norms crash checkpoint recompute).

    80GB H100 without offload: one FSDP1 unit. All-gather of the full model
    fits, and PI0 activation checkpointing is safe inside that unit.
    """
    torch.cuda.set_device(local_rank)
    model = model.to(dtype=torch.bfloat16)
    if cpu_offload:
        return _wrap_pi0_fsdp2_leaves(model, local_rank, cpu_offload=True)
    return _wrap_pi0_fsdp1_unit(model, local_rank)


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def ddp_tuning() -> dict:
    """DDP knobs, tuned for a single NVLink/NVSwitch node.

    static_graph subsumes find_unused_parameters for a graph whose used/unused
    parameter set is fixed, and is what makes activation checkpointing legal
    under DDP. Keeping find_unused_parameters off avoids re-walking the autograd
    graph on every step.

    Gradient buckets default well above the 25 MB PyTorch default: a 3.6B replica
    would otherwise need ~290 allreduces per step, and launch overhead dominates
    when the fabric is 450+ GB/s NVLink.

    Buffers (rotary inv_freq, FP8 scales) are rank-identical after loading the
    same safetensors, or are backend-private, so per-step broadcast is dropped.
    """
    return {
        "bucket_cap_mb": int(os.environ.get("OPENPI_DDP_BUCKET_MB", "256")),
        "static_graph": _env_flag("OPENPI_DDP_STATIC_GRAPH", True),
        "find_unused_parameters": _env_flag("OPENPI_DDP_FIND_UNUSED", False),
        "broadcast_buffers": _env_flag("OPENPI_DDP_BROADCAST_BUFFERS", False),
        "gradient_as_bucket_view": True,
    }


def wrap_pi0_ddp(model, local_rank, *, fp8: bool = False, use_ddp: bool = True):
    """Replicate PI0 on Hopper. H100/H200 can hold a full 3.6B replica + Adam.

    Cast floating params to bf16 (same as the FSDP path) so Linear/Conv GEMMs
    hit Tensor Cores without a per-op fp32→bf16 cast. AdaRMS / selected LayerNorm
    weights that OpenPI constructs as fp32 stay fp32 because we only cast
    parameters that are already floating and leave non-floating buffers alone;
    OpenPI's AdaRMS path keeps its conditional norms in fp32 via module logic
    after the cast matching FSDP1's `model.to(dtype=bfloat16)`.

    FP8 (Transformer Engine / torchao Linear) is applied after the GPU move and
    before DDP so delayed-scaling amax buffers live on CUDA. Frozen reference
    models set use_ddp=False (no grads to allreduce).
    """
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    # Match FSDP1: bf16 weights on device. Factory+safetensors load leaves fp32
    # Parameter storage even when the checkpoint tensors are bf16.
    model = model.to(device=device, dtype=torch.bfloat16)
    if fp8:
        from train_optim import enable_fp8

        rank = dist.get_rank() if dist.is_initialized() else 0
        enable_fp8(model, rank=rank)
    if use_ddp:
        tuning = ddp_tuning()
        if dist.is_initialized() and dist.get_rank() == 0:
            print(
                "   -> DDP "
                + " ".join(f"{k}={v}" for k, v in sorted(tuning.items()))
            )
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, **tuning)
        # nanochrono: bf16 gradient allreduce compression (free bandwidth win).
        try:
            from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import (
                bf16_compress_hook,
            )

            model.register_comm_hook(state=None, hook=bf16_compress_hook)
            if dist.get_rank() == 0:
                print("   -> DDP comm hook=bf16_compress")
        except Exception as exc:
            if dist.get_rank() == 0:
                print(f"   -> DDP bf16_compress unavailable: {exc}")
    torch.cuda.empty_cache()
    return model


def _wrap_pi0_fsdp1_unit(model, local_rank):
    wrapped = FSDP(
        model,
        device_id=local_rank,
        use_orig_params=True,
        limit_all_gathers=True,
        sync_module_states=True,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        ),
    )
    torch.cuda.empty_cache()
    return wrapped


def _wrap_pi0_fsdp2_leaves(model, local_rank, *, cpu_offload: bool):
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor

    mesh = _cuda_mesh()
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    offload_policy = CPUOffloadPolicy(pin_memory=True) if cpu_offload else OffloadPolicy()
    device = torch.device("cuda", local_rank)

    for module in reversed(list(model.modules())):
        if module is model:
            continue
        if isinstance(module, _LEAF_TYPES):
            fully_shard(
                module,
                mesh=mesh,
                mp_policy=mp_policy,
                offload_policy=offload_policy,
                reshard_after_forward=True,
            )

    for module in model.modules():
        if isinstance(module, FSDPModule):
            continue
        for key, param in list(module._parameters.items()):
            if param is None or isinstance(param, DTensor):
                continue
            module._parameters[key] = torch.nn.Parameter(
                param.detach().to(device), requires_grad=param.requires_grad
            )
        for key, buf in list(module._buffers.items()):
            if buf is None or isinstance(buf, DTensor):
                continue
            module._buffers[key] = buf.to(device)

    torch.cuda.empty_cache()
    return model


def load_and_wrap_pi0(
    factory,
    weights_path: str,
    local_rank: int,
    *,
    trainable: bool,
    grad_checkpoint: bool,
    cpu_offload: bool,
    ddp: bool = False,
    fp8: bool = False,
    lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_scope: str = "lm_expert",
):
    """Instantiate on CPU, load weights, then shard (FSDP) or replicate (DDP).

    When ``lora=True``, PEFT adapters are injected and non-adapter params are
    frozen **before** wrap. LoRA is DDP-only (Hopper); FSDP + PEFT is rejected.
    Returns ``(model, trainable_params)`` — trainable_params is None unless LoRA.
    """
    from train_optim import apply_sdpa_patches, set_sdpa_attention

    apply_sdpa_patches()
    model = factory()
    missing, unexpected = st.load_model(model, weights_path, strict=False)
    if missing or unexpected:
        print(
            f"   -> load_model strict=False missing={len(missing)} unexpected={len(unexpected)}"
            + (f" unexpected[:3]={unexpected[:3]}" if unexpected else "")
            + (f" missing[:3]={missing[:3]}" if missing else "")
        )

    trainable_params = None
    if lora:
        if not ddp:
            raise SystemExit("LoRA Stage 1 requires --ddp (FSDP + PEFT is unsupported)")
        if cpu_offload:
            raise SystemExit("LoRA Stage 1 does not support --cpu-offload")
        if not trainable:
            raise SystemExit("LoRA requires trainable=True")
        from fine_tune_lora_v1 import apply_lora, freeze_non_adapter_params

        if lora_alpha <= 0:
            lora_alpha = 2 * lora_r
        model = apply_lora(
            model, r=lora_r, alpha=lora_alpha, dropout=lora_dropout, scope=lora_scope
        )
        trainable_params = freeze_non_adapter_params(model)
    else:
        for param in model.parameters():
            param.requires_grad = trainable

    if not trainable:
        model.eval()
    set_sdpa_attention(model)
    if grad_checkpoint and hasattr(model, "gradient_checkpointing_enable"):
        # Enable BEFORE wrap. Safe for FSDP1 single-unit and for DDP.
        # Consumer profile passes --no-grad-checkpointing because FSDP2 +
        # checkpoint recomputes mix plain Tensors with DTensor weights.
        model.gradient_checkpointing_enable()
    if ddp:
        wrapped = wrap_pi0_ddp(model, local_rank, fp8=fp8, use_ddp=trainable)
        if trainable_params is not None:
            # Re-bind to wrapped module params (same storage, DDP-safe handles).
            trainable_params = [p for p in wrapped.parameters() if p.requires_grad]
        return wrapped, trainable_params
    if fp8:
        print("   -> FP8 requested without --ddp; Hopper FP8 path is DDP-only, ignoring FP8")
    return wrap_pi0_fsdp(model, local_rank, cpu_offload=cpu_offload), trainable_params


def clip_pi0_grad_norm(model, max_norm: float):
    """Clip grads for DDP, FSDP1 root, or mixed FSDP2 DTensor / plain params."""
    if isinstance(model, DDP):
        return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    if isinstance(model, FSDP):
        return model.clip_grad_norm_(max_norm)

    from torch.distributed.tensor import DTensor

    device = torch.device("cuda", torch.cuda.current_device())
    total_sq = torch.zeros((), device=device, dtype=torch.float32)
    grads = []
    for param in model.parameters():
        grad = param.grad
        if grad is None:
            continue
        grads.append(grad)
        if isinstance(grad, DTensor):
            local = grad.to_local().detach().float()
        else:
            local = grad.detach().float()
        if local.device.type != "cuda":
            local = local.to(device, non_blocking=True)
        total_sq = total_sq + local.pow(2).sum()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(total_sq, op=dist.ReduceOp.SUM)
    total_norm = total_sq.sqrt()
    coef = float((max_norm / (total_norm + 1e-6)).item())
    if coef < 1.0:
        for grad in grads:
            grad.mul_(coef)
    return total_norm


def make_rank_weighted_sampler(weights, *, rank: int, world_size: int, seed: int, batch_size: int):
    """Independent with-replacement sampler per rank (correct for WeightedRandomSampler)."""
    import numpy as np

    weights_np = np.asarray(weights, dtype=np.float64)
    n = int(weights_np.shape[0])
    num_samples = max(n // max(world_size, 1), max(1, batch_size) * 8)
    gen = torch.Generator()
    gen.manual_seed(int(seed) + int(rank) * 10007)
    return torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(weights_np, dtype=torch.double),
        num_samples=num_samples,
        replacement=True,
        generator=gen,
    )


def tensors_to_device(tree, device):
    """Move a jax-pytree of tensors to device, casting fp32 activations to bf16."""
    import jax

    def _to_device(x):
        if not hasattr(x, "to"):
            return x
        x = x.to(device, non_blocking=True)
        if torch.is_tensor(x) and x.ndim == 4:
            x = x.contiguous(memory_format=torch.channels_last)
        if torch.is_tensor(x) and x.is_floating_point() and x.dtype == torch.float32:
            return x.to(dtype=torch.bfloat16)
        return x

    return jax.tree.map(_to_device, tree)


def reduce_mean(tensor, world_size: int) -> float:
    """All-reduce a detached clone so logging cannot corrupt the training graph."""
    x = tensor.detach().clone()
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return float(x.item() / world_size)


def _clone_cpu_state_dict(state_dict: dict, *, allowed_keys: set[str] | None = None) -> dict:
    """Clone to CPU and break tied/shared storage so safetensors.save_file can succeed.

    If allowed_keys is set (usually the keys in the base openpi package), drop
    extras created by untying embeddings so serve_policy can load the file.
    """
    out = {}
    for key, value in state_dict.items():
        if allowed_keys is not None and key not in allowed_keys:
            continue
        if torch.is_tensor(value):
            out[key] = value.detach().to("cpu").contiguous().clone()
        else:
            out[key] = value
    return out


def _safetensors_keys(path: str) -> set[str] | None:
    if not os.path.isfile(path):
        return None
    from safetensors import safe_open

    with safe_open(path, framework="pt") as handle:
        return set(handle.keys())


def save_fsdp_checkpoint(model, base_dir, output_dir, round_info, rank):
    """Gather full model state dict on rank 0 and write an openpi checkpoint package."""
    wrapped_ddp = isinstance(model, DDP)
    raw = unwrap_pi0(model)
    if isinstance(raw, FSDP):
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(raw, StateDictType.FULL_STATE_DICT, save_policy):
            full_state_dict = raw.state_dict()
    elif wrapped_ddp:
        # DDP replica: every rank already has the full weights (world_size=1 included).
        full_state_dict = raw.state_dict()
    else:
        try:
            options = StateDictOptions(full_state_dict=True, cpu_offload=True)
            full_state_dict = get_model_state_dict(raw, options=options)
        except Exception:
            full_state_dict = raw.state_dict()

    if rank == 0:
        print(f"\n💾 Saving gathered FSDP checkpoint package to: {output_dir} ...")
        os.makedirs(output_dir, exist_ok=True)
        allowed = _safetensors_keys(os.path.join(base_dir, "model.safetensors"))
        cpu_sd = _clone_cpu_state_dict(full_state_dict, allowed_keys=allowed)
        dropped = 0 if allowed is None else len(full_state_dict) - len(cpu_sd)
        st.save_file(cpu_sd, os.path.join(output_dir, "model.safetensors"))
        print(f"   -> model.safetensors saved ({len(cpu_sd)} tensors"
              + (f", dropped {dropped} tied extras" if dropped else "")
              + ").")

        config_src = os.path.join(base_dir, "config.json")
        config_dst = os.path.join(output_dir, "config.json")
        if os.path.exists(config_src) and os.path.abspath(config_src) != os.path.abspath(config_dst):
            shutil.copy(config_src, config_dst)
            print("   -> config.json copied.")

        assets_src = os.path.join(base_dir, "assets")
        assets_dst = os.path.join(output_dir, "assets")
        if os.path.exists(assets_src) and os.path.abspath(assets_src) != os.path.abspath(assets_dst):
            if os.path.exists(assets_dst):
                shutil.rmtree(assets_dst)
            shutil.copytree(assets_src, assets_dst)
            print("   -> Normalization statistics copied to assets/ directory.")

        round_info = dict(round_info)
        round_info.setdefault("created_at", datetime.now(timezone.utc).isoformat())
        with open(os.path.join(output_dir, "round_info.json"), "w") as f:
            json.dump(round_info, f, indent=2)
        print("   -> round_info.json packaged successfully.")

    dist.barrier()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
