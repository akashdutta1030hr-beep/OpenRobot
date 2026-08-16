"""Kernel / optimizer helpers for pi0.5 training on Ampere (3090) and Hopper (H100)."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F


def configure_cuda_kernels():
    """Enable TF32, Flash/MemEfficient SDPA, and cuDNN autotune."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda, "matmul") and hasattr(
        torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"
    ):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True


def set_sdpa_attention(model) -> None:
    """Ask HF submodules (SigLIP / Gemma) to use PyTorch SDPA instead of eager."""
    for module in model.modules():
        cfg = getattr(module, "config", None)
        if cfg is None:
            continue
        if hasattr(cfg, "_attn_implementation"):
            cfg._attn_implementation = "sdpa"
        vision = getattr(cfg, "vision_config", None)
        if vision is not None and hasattr(vision, "_attn_implementation"):
            vision._attn_implementation = "sdpa"
        text = getattr(cfg, "text_config", None)
        if text is not None and hasattr(text, "_attn_implementation"):
            text._attn_implementation = "sdpa"


def sdpa_attention_forward(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    """Drop-in replacement for Gemma eager_attention_forward using SDPA/FA2.

    Matches eager layout: output is (batch, seq, heads, head_dim).
    Custom additive masks typically select the mem-efficient kernel; unmasked /
    boolean-keep masks can use FlashAttention-2 on Ampere.
    """
    if hasattr(module, "num_key_value_groups") and module.num_key_value_groups > 1:
        from transformers.models.gemma.modeling_gemma import repeat_kv

        key = repeat_kv(key, module.num_key_value_groups)
        value = repeat_kv(value, module.num_key_value_groups)

    attn_mask = attention_mask
    if attn_mask is not None:
        attn_mask = attn_mask[:, :, :, : key.shape[-2]]
        if attn_mask.dtype.is_floating_point:
            # PI0 uses 0 (keep) / large negative (drop). Bool masks are more
            # likely to hit FlashAttention than additive float masks.
            attn_mask = attn_mask > -1e4
        else:
            attn_mask = attn_mask.bool()
        if attn_mask.dtype != torch.bool:
            attn_mask = attn_mask.to(dtype=query.dtype)

    drop = dropout if getattr(module, "training", False) else 0.0
    sdpa_kwargs = {
        "attn_mask": attn_mask,
        "dropout_p": drop,
        "is_causal": False,
        "scale": scaling,
    }
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backends = (
        [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        if attn_mask is not None
        else [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    )
    with sdpa_kernel(backends):
        try:
            attn_output = F.scaled_dot_product_attention(query, key, value, **sdpa_kwargs)
        except (RuntimeError, TypeError):
            sdpa_kwargs.pop("scale", None)
            attn_output = F.scaled_dot_product_attention(query, key, value, **sdpa_kwargs)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None


def make_adamw(params, *, lr: float, weight_decay: float, cpu_offload: bool):
    """Fused AdamW on GPU; foreach AdamW when FSDP has offloaded states to CPU."""
    kwargs = {
        "lr": lr,
        "weight_decay": weight_decay,
        "betas": (0.9, 0.95),
        "eps": 1e-8,
    }
    if cpu_offload:
        return torch.optim.AdamW(params, foreach=True, fused=False, **kwargs)
    try:
        return torch.optim.AdamW(params, fused=True, foreach=False, **kwargs)
    except RuntimeError:
        return torch.optim.AdamW(params, foreach=True, fused=False, **kwargs)


def maybe_compile(model, *, enabled: bool, rank: int = 0):
    """torch.compile the training module. Safe no-op if compile is unavailable."""
    if not enabled:
        return model
    mode = os.environ.get("OPENPI_COMPILE_MODE", "default")
    try:
        compiled = torch.compile(model, mode=mode, fullgraph=False, dynamic=True)
        if rank == 0:
            print(f"   -> torch.compile enabled (mode={mode})")
        return compiled
    except Exception as exc:
        if rank == 0:
            print(f"   -> torch.compile skipped: {exc}")
        return model


def images_to_channels_last(tree):
    """Use NHWC-friendly conv layout for SigLIP on Ampere."""

    def _convert(x):
        if torch.is_tensor(x) and x.ndim == 4:
            return x.contiguous(memory_format=torch.channels_last)
        return x

    if isinstance(tree, dict):
        return {k: images_to_channels_last(v) for k, v in tree.items()}
    if hasattr(tree, "images") and isinstance(tree.images, dict):
        tree.images = {k: _convert(v) for k, v in tree.images.items()}
        return tree
    return _convert(tree)
