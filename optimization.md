# Training optimizations (pi0.5 SFT + GRPO)

Hopper defaults follow what is **stable and fast** on this VLA. nanochrono-ft FP8+compile is not enabled by default here (see notes).

Masked dual-stream attention uses `SDPBackend.EFFICIENT_ATTENTION` then `MATH` (FA2 rejects non-null masks). Unmasked SigLIP can still hit FA2.

## Hopper recipe (8x H200) — current default

| Tech | Status | Notes |
|---|---|---|
| DDP full replica | on (`--ddp`) | `static_graph`, large buckets, `find_unused=False` |
| bf16_compress DDP hook | on | allreduce bandwidth |
| Master / compute dtype | bf16 | DDP path casts model to bf16 |
| torchao FP8 Linear | **off** | eager FP8 slower; FP8+compile crashes Dynamo+AC |
| `torch.compile` | **off** | `BackendCompilerFailed` with activation ckpt |
| Fused AdamW | on | GPU param path |
| TF32 / cudnn.benchmark / high matmul | on | `train_optim.configure_cuda_kernels` |
| `expandable_segments` | on | `PYTORCH_CUDA_ALLOC_CONF` |
| pin_memory + prefetch_factor=4 | on | OpenPI `TorchDataLoader` |
| non_blocking H2D | on | `tensors_to_device` |
| channels_last images | on | SigLIP convs |
| SDPA (mem-efficient) | on | dual-stream Gemma (not FA2) |
| Dual-stream layer ckpt | on | forced in `gemma_pytorch` so BS≈64 fits ~114GB |
| PI0 embed ckpt | off (`--no-grad-checkpointing`) | throughput |
| FlashAttention-2 on dual-stream | **off** | architectural |
| Local batch | 64 | ~114GB reserved (~3.2s/step validated) |

```bash
PIPELINE_SMOKE=0 PIPELINE_PROFILE=h100 ./start_pm2_pipeline_8xh100.sh
pm2 logs pipeline_8xh100
```

## Consumer (2x3090)

FSDP2 leaf-shard + CPU offload + `--compile` + SDPA. No FP8. FA2 still unused on masked dual-stream.

## Verified notes

- Eager torchao FP8 without compile: 30–40% slower than bf16.
- `torch.compile` + dual-stream activation checkpoint: Dynamo crash (`'bool' object has no attribute 'op'`).
- True “no checkpointing anywhere” OOMs by BS≈28; dual-stream ckpt is required for large batch.
