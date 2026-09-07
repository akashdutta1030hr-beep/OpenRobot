#!/usr/bin/env bash
# bench_sweep.sh — compare DDP / FP8 / checkpointing configurations for the
# pi0.5 SFT step on this box. Writes one JSON record per config to
# logs/bench_results.jsonl. See bench_ddp_h200.py for the step itself.
set -u

ROOT=/root/OpenRobot
cd "$ROOT"
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

TR="$ROOT/openroboto-evaluation/third_party/openpi/.venv/bin/torchrun"
OUT="$ROOT/logs/bench_results.jsonl"
NPROC="${NPROC:-8}"
STEPS="${STEPS:-10}"
WARMUP="${WARMUP:-4}"

# run <label> <env assignments...> -- <bench args...>
run() {
  local label="$1"; shift
  local -a envs=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do envs+=("$1"); shift; done
  shift || true
  echo "########## $label ##########"
  timeout 1500 env "${envs[@]}" "$TR" --nproc_per_node="$NPROC" --standalone \
    "$ROOT/bench_ddp_h200.py" --steps "$STEPS" --warmup "$WARMUP" \
    --json-out "$OUT" --label "$label" "$@" 2>&1 \
    | grep -aE "RESULT|-> (DDP|FP8|torch.compile)|CUDA out of memory|^(Traceback|RuntimeError|ValueError)" \
    | tail -14
  echo
}

# 1) DDP knobs at the recipe batch size, bf16 only.
run bf16_ckpt_ddp_default \
  OPENPI_DDP_STATIC_GRAPH=0 OPENPI_DDP_FIND_UNUSED=1 OPENPI_DDP_BUCKET_MB=25 \
  OPENPI_DDP_BROADCAST_BUFFERS=1 -- --batch-size 64
run bf16_ckpt_ddp_tuned \
  OPENPI_DDP_STATIC_GRAPH=1 OPENPI_DDP_FIND_UNUSED=0 OPENPI_DDP_BUCKET_MB=256 -- --batch-size 64

# 2) Activation checkpointing: 143 GB may make recompute unnecessary.
run bf16_nockpt_ddp_tuned \
  OPENPI_DDP_STATIC_GRAPH=1 OPENPI_DDP_FIND_UNUSED=0 OPENPI_DDP_BUCKET_MB=256 \
  -- --batch-size 64 --no-grad-checkpointing

# 3) FP8 Linear GEMMs, both available Hopper backends.
run fp8_torchao_ckpt \
  OPENPI_FP8_BACKEND=torchao OPENPI_DDP_STATIC_GRAPH=1 OPENPI_DDP_FIND_UNUSED=0 \
  OPENPI_DDP_BUCKET_MB=256 -- --batch-size 64 --fp8
run fp8_scaled_mm_ckpt \
  OPENPI_FP8_BACKEND=scaled_mm OPENPI_DDP_STATIC_GRAPH=1 OPENPI_DDP_FIND_UNUSED=0 \
  OPENPI_DDP_BUCKET_MB=256 -- --batch-size 64 --fp8
run fp8_torchao_nockpt \
  OPENPI_FP8_BACKEND=torchao OPENPI_DDP_STATIC_GRAPH=1 OPENPI_DDP_FIND_UNUSED=0 \
  OPENPI_DDP_BUCKET_MB=256 -- --batch-size 64 --fp8 --no-grad-checkpointing

echo "===== summary ====="
python3 - "$OUT" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
if not rows:
    sys.exit("no results")
base = next((r["step_time_s"] for r in rows if r["label"] == "bf16_ckpt_ddp_default"), rows[0]["step_time_s"])
hdr = f"{'label':24} {'s/step':>8} {'samp/s':>8} {'peak GB':>8} {'vs base':>8}"
print(hdr); print("-" * len(hdr))
for r in sorted(rows, key=lambda r: r["step_time_s"]):
    print(f"{r['label']:24} {r['step_time_s']:8.3f} {r['samples_per_s']:8.1f} "
          f"{r['peak_reserved_gb']:8.1f} {base / r['step_time_s']:7.2f}x")
PY
