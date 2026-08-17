# Training optimizations (pi0.5 SFT + GRPO)

Aligned with `/root/nanochrono-ft/optimization.md` on Hopper, **except FlashAttention-2**
(PI0 dual-stream always passes a custom attn mask; PyTorch FA2 rejects non-null masks).
Masked attention uses `SDPBackend.EFFICIENT_ATTENTION` then `MATH`. Unmasked SigLIP can still hit FA2.

## Hopper recipe (8x H200) — current default

| Tech | Status | Notes |
|---|---|---|
| DDP full replica | on (`--ddp`) | nanochrono §11; `static_graph`, `gradient_as_bucket_view`, `find_unused=False` |
| bf16_compress DDP hook | on | nanochrono `train_multigpu.py` |
| torchao FP8 Linear | on (`--fp8`, `OPENPI_FP8_BACKEND=torchao`) | Master weights BF16; needs `--compile` for speed |
| `torch.compile` | on (`--compile`) | **After** DDP (DDPOptimizer). Mode=`OPENPI_COMPILE_MODE` |
| Fused AdamW | on | GPU param path |
| TF32 / cudnn.benchmark / high matmul | on | `train_optim.configure_cuda_kernels` |
| `expandable_segments` | on | `PYTORCH_CUDA_ALLOC_CONF` |
| pin_memory + prefetch_factor=4 | on | OpenPI `TorchDataLoader` when `framework=pytorch` |
| non_blocking H2D | on | `tensors_to_device` |
| channels_last images | on | SigLIP convs |
| SDPA (mem-efficient) | on | dual-stream Gemma loop (not FA2) |
| Dual-stream layer ckpt | on | forced in `gemma_pytorch` so BS≈64 fits ~114GB |
| PI0 embed ckpt | off (`--no-grad-checkpointing`) | throughput |
| FlashAttention-2 on dual-stream | **off** | architectural; do not force |
| Local batch | 64 | ~114GB reserved on H200 (near ~100GB occupancy band) |
| `TORCHINDUCTOR_CACHE_DIR` | `/root/OpenRobot/tmp/torchinductor` | warm compile cache |

```bash
PIPELINE_SMOKE=0 PIPELINE_PROFILE=h100 ./start_pm2_pipeline_8xh100.sh
pm2 logs pipeline_8xh100
```

## Consumer (2x3090)

FSDP2 leaf-shard + CPU offload + `--compile` + SDPA. No FP8 (no FP8 Tensor Cores). FA2 still unused on masked dual-stream.

## Verified notes

- Eager torchao FP8 **without** compile was 30–40% slower than bf16 on this VLA.
- nanochrono’s ~2.5× came from **FP8 + compile together** — that is why Hopper defaults enable both.
- True “no checkpointing anywhere” OOMs by BS=28 on H200; dual-stream ckpt is required for large batch.
