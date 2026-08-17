"""Kernel / optimizer helpers for pi0.5 training on Ampere (3090) and Hopper (H100/H200)."""

from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext

import torch
import torch.nn.functional as F

# Set by enable_fp8(). "te" needs a Transformer Engine autocast; "torchao" does not.
_FP8_BACKEND: str | None = None
_FP8_RECIPE = None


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


def maybe_compile(model, *, enabled: bool, rank: int = 0, fp8: bool = False):
    """torch.compile the training module. Safe no-op if compile is unavailable.

    Must be called after enable_fp8 so the chosen backend is known. Transformer
    Engine's Linear carries its own autograd + fp8 autocast and does not survive
    tracing; torchao's Float8Linear is the opposite — it only reaches parity with
    bf16 once compiled, because that is what fuses the scale/cast ops and hoists
    the weight cast out of the step.
    """
    if not enabled:
        return model
    if fp8 and _FP8_BACKEND == "te":
        if rank == 0:
            print("   -> torch.compile skipped (Transformer Engine Linear is not traceable)")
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


def is_hopper() -> bool:
    """Hopper/Blackwell (sm90+) have FP8 Tensor Cores. Ampere 3090 does not."""
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] >= 9


def apply_sdpa_patches() -> None:
    """Replace Gemma eager attention with SDPA (mem-efficient when masked)."""
    try:
        from transformers.models.gemma import modeling_gemma

        modeling_gemma.eager_attention_forward = sdpa_attention_forward
    except Exception:
        pass


def _linear_fp8_aligned(module, *, align: int = 16) -> bool:
    if not isinstance(module, torch.nn.Linear):
        return False
    if module.in_features % align != 0 or module.out_features % align != 0:
        return False
    return True


def _try_enable_fp8_te(model, *, rank: int = 0) -> int:
    """Swap nn.Linear → transformer_engine.pytorch.Linear for Hopper GEMMs."""
    global _FP8_BACKEND, _FP8_RECIPE
    import transformer_engine.pytorch as te
    from transformer_engine.common import recipe as te_recipe

    converted = 0
    skipped = 0
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, torch.nn.Linear):
                continue
            if not _linear_fp8_aligned(child):
                skipped += 1
                continue
            kwargs = {
                "bias": child.bias is not None,
            }
            te_lin = None
            for extra in (
                {"params_dtype": child.weight.dtype, "device": child.weight.device},
                {"dtype": child.weight.dtype, "device": child.weight.device},
                {"device": child.weight.device},
                {},
            ):
                try:
                    te_lin = te.Linear(child.in_features, child.out_features, **kwargs, **extra)
                    break
                except TypeError:
                    te_lin = None
            if te_lin is None:
                skipped += 1
                continue
            te_lin = te_lin.to(device=child.weight.device, dtype=child.weight.dtype)
            with torch.no_grad():
                te_lin.weight.copy_(child.weight.detach())
                if child.bias is not None and getattr(te_lin, "bias", None) is not None:
                    te_lin.bias.copy_(child.bias.detach())
            te_lin.weight.requires_grad = child.weight.requires_grad
            if child.bias is not None and getattr(te_lin, "bias", None) is not None:
                te_lin.bias.requires_grad = child.bias.requires_grad
            setattr(parent, child_name, te_lin)
            converted += 1

    if converted == 0:
        raise RuntimeError(f"Transformer Engine swapped 0 Linear layers (skipped={skipped})")

    # Hopper: E4M3 forward / E5M2 backward. Norms and the flow-matching loss stay outside this.
    try:
        _FP8_RECIPE = te_recipe.DelayedScaling(
            margin=0,
            fp8_format=getattr(te_recipe.Format, "HYBRID", te_recipe.Format.E4M3),
            amax_history_len=16,
            amax_compute_algo="max",
        )
    except TypeError:
        _FP8_RECIPE = te_recipe.DelayedScaling(margin=0, fp8_format=te_recipe.Format.E4M3)

    _FP8_BACKEND = "te"
    if rank == 0:
        print(f"   -> FP8 backend=transformer_engine  converted={converted} Linear  skipped={skipped}")
    return converted


class HopperFP8Linear(torch.nn.Linear):
    """nn.Linear whose forward GEMM runs on Hopper FP8 Tensor Cores via torch._scaled_mm.

    Weights stay bf16 in memory (same checkpoint keys as nn.Linear). Backward is bf16
    for stability. AdaRMS / flow-matching loss are not converted — only this matmul.
    """

    @staticmethod
    def from_linear(linear: torch.nn.Linear) -> "HopperFP8Linear":
        layer = HopperFP8Linear(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        with torch.no_grad():
            layer.weight.copy_(linear.weight.detach())
            if linear.bias is not None:
                layer.bias.copy_(linear.bias.detach())
        layer.weight.requires_grad = linear.weight.requires_grad
        if layer.bias is not None:
            layer.bias.requires_grad = linear.bias.requires_grad
        return layer

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A003
        return _HopperFP8Mm.apply(input, self.weight, self.bias)


def _to_fp8_e4m3(x: torch.Tensor):
    x = x.contiguous()
    fp8 = torch.float8_e4m3fn
    amax = x.abs().amax().to(torch.float32).clamp_min(1e-12)
    scale = amax / torch.finfo(fp8).max
    x_fp8 = (x.to(torch.float32) / scale).clamp(
        torch.finfo(fp8).min, torch.finfo(fp8).max
    ).to(fp8)
    return x_fp8, scale.reshape(1)


def _pad_rows(x: torch.Tensor, align: int = 16) -> tuple[torch.Tensor, int]:
    pad = (align - x.shape[0] % align) % align
    if pad:
        x = torch.nn.functional.pad(x, (0, 0, 0, pad))
    return x, pad


class _HopperFP8Mm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        x_pad, pad_m = _pad_rows(x2d)
        a_fp8, a_scale = _to_fp8_e4m3(x_pad)
        b_fp8, b_scale = _to_fp8_e4m3(weight)
        out = torch._scaled_mm(
            a_fp8,
            b_fp8.t(),
            scale_a=a_scale,
            scale_b=b_scale,
            out_dtype=x.dtype,
            use_fast_accum=True,
        )
        if isinstance(out, tuple):
            out = out[0]
        if pad_m:
            out = out[: x2d.shape[0]]
        if bias is not None:
            out = out + bias.to(dtype=out.dtype)
        ctx.save_for_backward(x2d, weight, bias)
        ctx.orig_shape = orig_shape
        return out.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out):
        x2d, weight, bias = ctx.saved_tensors
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1]).to(dtype=x2d.dtype)
        x_f = x2d.to(dtype=torch.float32)
        w_f = weight.to(dtype=torch.float32)
        g_f = grad_2d.to(dtype=torch.float32)
        grad_x = (g_f @ w_f).to(dtype=x2d.dtype).reshape(ctx.orig_shape)
        grad_w = (g_f.t() @ x_f).to(dtype=weight.dtype)
        grad_b = g_f.sum(0).to(dtype=bias.dtype) if bias is not None else None
        return grad_x, grad_w, grad_b


def _try_enable_fp8_scaled_mm(model, *, rank: int = 0) -> int:
    """Swap nn.Linear → HopperFP8Linear using torch._scaled_mm (no TE build needed)."""
    global _FP8_BACKEND
    if not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("torch._scaled_mm / float8_e4m3fn unavailable")
    converted = 0
    skipped = 0
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, HopperFP8Linear):
                continue
            if not isinstance(child, torch.nn.Linear):
                continue
            if not _linear_fp8_aligned(child):
                skipped += 1
                continue
            setattr(parent, child_name, HopperFP8Linear.from_linear(child))
            converted += 1
    if converted == 0:
        raise RuntimeError(f"scaled_mm swapped 0 Linear layers (skipped={skipped})")
    _FP8_BACKEND = "scaled_mm"
    if rank == 0:
        print(f"   -> FP8 backend=torch._scaled_mm  converted={converted} Linear  skipped={skipped}")
    return converted


def _try_enable_fp8_torchao(model, *, rank: int = 0) -> int:
    """Optional torchao path. Skipped if torchao is absent or conflicts with transformers."""
    global _FP8_BACKEND
    from torchao.float8 import convert_to_float8_training
    from torchao.float8.float8_linear import Float8Linear

    def _filter(mod, _fqn):
        return _linear_fp8_aligned(mod) and not isinstance(mod, HopperFP8Linear)

    convert_to_float8_training(model, module_filter_fn=_filter)
    converted = sum(1 for m in model.modules() if isinstance(m, Float8Linear))
    if converted == 0:
        raise RuntimeError("torchao convert_to_float8_training swapped 0 Linear layers")
    _FP8_BACKEND = "torchao"
    if rank == 0:
        print(f"   -> FP8 backend=torchao  converted={converted} Linear")
    return converted


_FP8_BACKENDS = {
    "te": _try_enable_fp8_te,
    "torchao": _try_enable_fp8_torchao,
    "scaled_mm": _try_enable_fp8_scaled_mm,
}

# Transformer Engine and torchao both keep the backward GEMM in FP8/bf16. The
# scaled_mm path recomputes grad_x / grad_w in fp32, so it is a throughput
# regression against plain bf16 and is only used when nothing else builds.
_FP8_ORDER = ("te", "torchao", "scaled_mm")


def enable_fp8(model, *, rank: int = 0) -> str | None:
    """Convert Linear matmuls to FP8 on Hopper. AdaRMS / loss stay in higher precision."""
    global _FP8_BACKEND
    if not is_hopper():
        if rank == 0:
            cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
            print(f"   -> FP8 skipped (need sm90+ Hopper/Blackwell, got {cap})")
        return None

    forced = os.environ.get("OPENPI_FP8_BACKEND", "").strip().lower()
    if forced in ("none", "off", "0"):
        if rank == 0:
            print("   -> FP8 disabled by OPENPI_FP8_BACKEND")
        return None
    if forced and forced not in _FP8_BACKENDS:
        raise ValueError(f"OPENPI_FP8_BACKEND={forced!r} not in {sorted(_FP8_BACKENDS)} or 'none'")
    order = (forced,) if forced else _FP8_ORDER

    errors = []
    for name in order:
        try:
            _FP8_BACKENDS[name](model, rank=rank)
            return _FP8_BACKEND
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    if rank == 0:
        print("   -> FP8 enable failed: " + " | ".join(errors))
    _FP8_BACKEND = None
    return None


def _te_autocast():
    import transformer_engine.pytorch as te
    import torch.distributed as dist

    group = None
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        group = dist.group.WORLD
    recipe = _FP8_RECIPE
    if hasattr(te, "autocast"):
        for kwargs in (
            {"enabled": True, "recipe": recipe, "amax_reduction_group": group},
            {"enabled": True, "recipe": recipe, "fp8_group": group},
            {"enabled": True, "recipe": recipe},
        ):
            try:
                return te.autocast(**kwargs)
            except TypeError:
                continue
    if hasattr(te, "fp8_autocast"):
        for kwargs in (
            {"enabled": True, "fp8_recipe": recipe, "fp8_group": group},
            {"enabled": True, "fp8_recipe": recipe},
        ):
            try:
                return te.fp8_autocast(**kwargs)
            except TypeError:
                continue
    return nullcontext()


@contextmanager
def training_autocast(*, fp8: bool = False):
    """bf16 autocast, plus Transformer Engine FP8 autocast when Linear layers were swapped."""
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        if fp8 and _FP8_BACKEND == "te":
            with _te_autocast():
                yield
        else:
            yield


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
