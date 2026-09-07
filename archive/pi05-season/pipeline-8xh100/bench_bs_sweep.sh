#!/usr/bin/env bash
# Find the local batch size that maximizes samples/sec for bf16 DDP, no grad-ckpt.
set -u
ROOT=/root/OpenRobot
cd "$ROOT"
export JAX_PLATFORMS=cpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OPENPI_DDP_STATIC_GRAPH=1
export OPENPI_DDP_FIND_UNUSED=0
export OPENPI_DDP_BUCKET_MB=256

TR="$ROOT/openroboto-evaluation/third_party/openpi/.venv/bin/torchrun"
OUT="$ROOT/logs/bs_sweep.jsonl"
: > "$OUT"

for bs in 28 32 36 40 44 48 52; do
  echo "===== BS=$bs ====="
  rm -f /tmp/bs_one.log
  nohup "$TR" --nproc_per_node=8 --standalone "$ROOT/bench_ddp_h200.py" \
    --batch-size "$bs" --steps 6 --warmup 2 --no-grad-checkpointing \
    --json-out "$OUT" --label "nockpt_bs${bs}" > /tmp/bs_one.log 2>&1 &
  pid=$!
  ok=0
  for i in $(seq 1 24); do
    sleep 20
    if grep -qE "RESULT|OutOfMemoryError" /tmp/bs_one.log; then
      grep -aE "RESULT|OutOfMemoryError" /tmp/bs_one.log | tail -3
      ok=1
      break
    fi
  done
  if [[ "$ok" -eq 0 ]]; then
    echo "TIMEOUT at bs=$bs"
    kill "$pid" 2>/dev/null || true
  fi
  wait "$pid" 2>/dev/null || true
  # drain GPU
  sleep 4
  if grep -q OutOfMemoryError /tmp/bs_one.log; then
    echo "OOM at bs=$bs — stopping sweep upward"
    break
  fi
done

python3 - "$OUT" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
if not rows:
    raise SystemExit("no results")
rows.sort(key=lambda r: -r["samples_per_s"])
print("\n===== RANKED BY samples/sec =====")
print(f"{'label':16} {'bs':>4} {'s/step':>8} {'samp/s':>8} {'peakGB':>8}")
for r in rows:
    print(f"{r['label']:16} {r['batch_size']:4d} {r['step_time_s']:8.3f} {r['samples_per_s']:8.1f} {r['peak_reserved_gb']:8.1f}")
best = rows[0]
print(f"\nBEST={best['batch_size']}  {best['samples_per_s']:.1f} samp/s  {best['peak_reserved_gb']:.1f} GB")
open("/tmp/best_bs.txt","w").write(str(best["batch_size"]))
PY
