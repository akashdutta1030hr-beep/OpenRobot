# Training optimizations (pi0.5 SFT + GRPO)

Hopper defaults follow what is **stable and fast** on this VLA. Stage 1 is **DDP LoRA** by default (merge to full weights before GRPO). nanochrono-ft FP8+compile is not enabled (see notes).

Masked dual-stream attention uses `SDPBackend.EFFICIENT_ATTENTION` then `MATH` (FA2 rejects non-null masks). Unmasked SigLIP can still hit FA2.

## Hopper recipe (8x H200) — current default

| Tech | Status | Notes |
|---|---|---|
| Stage 1 | **DDP LoRA** (`--ddp --lora`) | r=16/α=32, `lm_expert` + action/time `modules_to_save` |
| Stage 1 steps | 2000 | warmup 150, LR `2e-4`, local BS 32 |
| Merge | on | `save_merged_checkpoint` → full `model.safetensors` for collect/GRPO |
| Full-parameter SFT | opt-in | `PIPELINE_SFT_MODE=full` (10k steps, BS 64) |
| DDP | on | `static_graph`, large buckets, bf16 compress hook |
| Master / compute dtype | bf16 | DDP path casts model to bf16 |
| torchao FP8 Linear | **off** | eager FP8 slower; FP8+compile crashes Dynamo+AC |
| `torch.compile` | **off** | `BackendCompilerFailed` with activation ckpt |
| Fused AdamW | on | trainable params only under LoRA |
| TF32 / cudnn.benchmark / high matmul | on | `train_optim.configure_cuda_kernels` |
| pin_memory + prefetch_factor=4 | on | OpenPI `TorchDataLoader` |
| SDPA (mem-efficient) | on | dual-stream Gemma (not FA2) |
| Dual-stream layer ckpt | on | forced in `gemma_pytorch` |
| PI0 embed ckpt | off (`--no-grad-checkpointing`) | throughput |
| FlashAttention-2 on dual-stream | **off** | architectural |
| GRPO | full-weight DDP | unchanged; base+ref = Stage 1 merge |

```bash
PIPELINE_SMOKE=0 PIPELINE_PROFILE=h100 ./start_pm2_pipeline_8xh100.sh
# Full FT rollback:
PIPELINE_SFT_MODE=full ./start_pm2_pipeline_8xh100.sh
pm2 logs pipeline_8xh100
```

## Consumer (2x3090)

FSDP2 leaf-shard + CPU offload + `--compile` + SDPA. No LoRA in consumer path by default. No FP8. FA2 still unused on masked dual-stream.

## Verified notes

- Eager torchao FP8 without compile: 30–40% slower than bf16.
- `torch.compile` + dual-stream activation checkpoint: Dynamo crash (`'bool' object has no attribute 'op'`).
- True “no checkpointing anywhere” OOMs by BS≈28 on full FT; dual-stream ckpt remains for LoRA too.
- LoRA Stage 1 expected **~1–2 h** vs ~9 h full SFT at BS 64.
