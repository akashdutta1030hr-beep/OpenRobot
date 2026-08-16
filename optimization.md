# Training optimizations (pi0.5 SFT + GRPO)

This file tracks kernel / parallelism work for `train_sft_8xh100.py` and `train_grpo_8xh100.py`.

The model is a 4.1B VLA (PaliGemma + Gemma action expert), not a decoder-only LLM. Dual-stream attention concatenates prefix (vision+language) and suffix (state+actions) and always uses a custom prefix/suffix mask.

## Applied

### Precision and CUDA kernels

| Tech | Where | Notes |
|---|---|---|
| bf16 autocast | `train_sft_8xh100.py`, `train_grpo_8xh100.py` | Forward in bf16; selected norms stay fp32 inside OpenPI |
| TF32 Tensor Cores | `train_optim.configure_cuda_kernels`, `fsdp_train_utils.init_distributed` | Ampere (3090) and Hopper (H100) |
| cuDNN benchmark | `train_optim.configure_cuda_kernels` | Autotune convs (SigLIP) |
| High float32 matmul precision | `torch.set_float32_matmul_precision("high")` | |
| SDPA (mem-efficient / math) | `gemma_pytorch._sdpa_attention_forward` | Replaces eager `matmul + softmax` on the dual-stream loop |
| HF `_attn_implementation=sdpa` | `gemma_pytorch._set_sdpa_attention` | SigLIP / Gemma submodules |
| `channels_last` images | `fsdp_train_utils.tensors_to_device` | 4D NCHW → channels_last for convs |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | `run_pipeline_8xh100.sh`, `start_pm2_pipeline_8xh100.sh` | Less fragmentation |

**FlashAttention-2 is not used on the dual-stream Gemma loop.** PyTorch FA2 rejects a non-null `attn_mask`; PI0 always passes one. Masked attention is pinned to `SDPBackend.EFFICIENT_ATTENTION` then `MATH`. Verified vs eager: max abs error `7.81e-3` (one bf16 ULP), mean `4.7e-4`. Unmasked attention (typical SigLIP) can still hit FA2.

### Parallelism and memory

| Tech | 2x3090 (`consumer`) | 8xH100 (`h100`) |
|---|---|---|
| FSDP | FSDP2 per `Linear` / `Embedding` / `Conv2d` | FSDP1, whole PI0 as one unit |
| CPU offload | `CPUOffloadPolicy` (Adam on CPU) | off |
| Activation checkpointing | **off** (FSDP2 DTensor + recompute mixes Tensor/DTensor) | **on** (PI0 native, safe inside one FSDP1 unit) |
| JAX off GPU | `JAX_PLATFORMS=cpu` | same |
| NCCL | `NCCL_IB_DISABLE=1` | IB left on |

### Optimizer

| Tech | When |
|---|---|
| AdamW `foreach=True` | CPU-offload path (3090). `fused=True` cannot run on CPU states |
| AdamW `fused=True` | GPU param path (H100) |
| Grad clip safe for DTensor/CPU | `fsdp_train_utils.clip_pi0_grad_norm` |

### Throughput

| Tech | Where | 3090 notes |
|---|---|---|
| Local batch | `run_pipeline_8xh100.sh` | SFT bs **2** (was 1); GRPO bs 1 (actor+ref) |
| `pin_memory` | OpenPI `TorchDataLoader` | `framework=="pytorch"` |
| `prefetch_factor=4` | same | when `num_workers>0` |
| `persistent_workers` | same | already on |
| `torch.compile` | `--compile` on consumer SFT/GRPO | Works. First-step compile tax ~2 min; little steady-state gain with CPU offload |

### Verified on this 2x3090

- SFT: SDPA + bs=2 + CPU offload, ~15.6 GB, ~15 s/step after warmup
- GRPO: same stack + compile, ~17.2 GB, ~15 s/step after warmup
- FA2 does **not** run on masked dual-stream attention (explicit PyTorch abort)

## Pending

### FP8

Not applied. RTX 3090 (Ampere) has no FP8 Tensor Cores. H100/H200 (Hopper) does, via Transformer Engine.

Blockers for this model: AdaRMS and fp32 norms, dual expert widths, custom dual-stream attention, flow-matching loss that should stay in higher precision. First target is Linear matmuls only, not the loss or AdaRMS, and only on Hopper.

### DDP

Not applied on 3090. DDP replicates the full 4.1B replica on **each** GPU:

- bf16 weights ~8.3 GB
- bf16 grads ~8.3 GB
- AdamW fp32 states ~33 GB
- total ~50 GB vs 24 GB

FSDP shards that footprint; that is why 2x3090 can train.

DDP (or FSDP `SHARD_GRAD_OP` / ZeRO-2) is a **pending H100 item**: 80 GB can hold a replica, and DDP is often faster than full FSDP on a 4B model because it skips weight all-gathers. Try on 8xH100 with fused AdamW + activation checkpointing; keep FSDP as fallback if activations at bs=64 do not fit.

## How to toggle

```bash
# 2x3090 smoke (SDPA, FSDP2, CPU offload, compile, bs=2)
PIPELINE_SMOKE=1 ./start_pm2_pipeline_8xh100.sh

# 8xH100 full recipe (FSDP1, checkpointing, large batch)
PIPELINE_SMOKE=0 PIPELINE_PROFILE=h100 ./start_pm2_pipeline_8xh100.sh
```

`--compile` is on the consumer profile. `--cpu-offload --no-grad-checkpointing` is required on 24 GB cards.
