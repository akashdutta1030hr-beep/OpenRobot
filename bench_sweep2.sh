#!/usr/bin/env bash
# bench_sweep2.sh — second pass: does torch.compile pay for itself here, and does
# it rescue FP8? Appends to the same logs/bench_results.jsonl as bench_sweep.sh.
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

run() {
  local label="$1"; shift
  local -a envs=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do envs+=("$1"); shift; done
  shift || true
  echo "########## $label ##########"
  timeout 2400 env "${envs[@]}" "$TR" --nproc_per_node="$NPROC" --standalone \
    "$ROOT/bench_ddp_h200.py" --steps 10 --warmup 4 \
    --json-out "$OUT" --label "$label" "$@" 2>&1 \
    | grep -aE "RESULT|-> (DDP|FP8|torch.compile)|CUDA out of memory|^(Traceback|RuntimeError|ValueError|torch._dynamo)" \
    | tail -16
  echo
}

TUNED=(OPENPI_DDP_STATIC_GRAPH=1 OPENPI_DDP_FIND_UNUSED=0 OPENPI_DDP_BUCKET_MB=256)

run bf16_nockpt_compile   "${TUNED[@]}" -- --batch-size 64 --no-grad-checkpointing --compile
run fp8_torchao_nockpt_compile \
  OPENPI_FP8_BACKEND=torchao "${TUNED[@]}" -- --batch-size 64 --no-grad-checkpointing --fp8 --compile

echo "===== summary (all runs) ====="
python3 - "$OUT" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
base = next((r["step_time_s"] for r in rows if r["label"] == "bf16_ckpt_ddp_default"), rows[0]["step_time_s"])
hdr = f"{'label':32} {'s/step':>8} {'samp/s':>8} {'peak GB':>8} {'vs base':>8} {'loss':>9}"
print(hdr); print("-" * len(hdr))
for r in sorted(rows, key=lambda r: r["step_time_s"]):
    print(f"{r['label']:32} {r['step_time_s']:8.3f} {r['samples_per_s']:8.1f} "
          f"{r['peak_reserved_gb']:8.1f} {base / r['step_time_s']:7.2f}x {r['loss']:9.4f}")
PY
