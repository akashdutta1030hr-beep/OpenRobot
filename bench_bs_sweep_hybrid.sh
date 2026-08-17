#!/usr/bin/env bash
# Hybrid: dual-stream layer ckpt forced ON, PI0 embed ckpt OFF (--no-grad-checkpointing).
# Push local BS until ~100-125GB; pick max samples/sec.
set -u
ROOT=/root/OpenRobot
cd "$ROOT"
export JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OPENPI_DDP_STATIC_GRAPH=1 OPENPI_DDP_FIND_UNUSED=0 OPENPI_DDP_BUCKET_MB=256

TR="$ROOT/openroboto-evaluation/third_party/openpi/.venv/bin/torchrun"
OUT="$ROOT/logs/bs_sweep_hybrid.jsonl"
: > "$OUT"

for bs in 64 72 80 88 96 104; do
  echo "===== HYBRID BS=$bs ====="
  rm -f /tmp/bs_one.log
  nohup "$TR" --nproc_per_node=8 --standalone "$ROOT/bench_ddp_h200.py" \
    --batch-size "$bs" --steps 6 --warmup 2 --no-grad-checkpointing \
    --json-out "$OUT" --label "hybrid_bs${bs}" > /tmp/bs_one.log 2>&1 &
  pid=$!
  ok=0
  for i in $(seq 1 30); do
    sleep 20
    if grep -qE "RESULT|OutOfMemoryError" /tmp/bs_one.log; then
      grep -aE "RESULT|OutOfMemoryError" /tmp/bs_one.log | tail -2
      ok=1
      break
    fi
  done
  [[ "$ok" -eq 0 ]] && echo TIMEOUT && kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  sleep 4
  if grep -q OutOfMemoryError /tmp/bs_one.log; then
    echo "OOM at bs=$bs — stop"
    break
  fi
done

python3 - "$OUT" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
if not rows:
    raise SystemExit("no results")
print("\n===== ALL (hybrid dual-stream ckpt, embed no-ckpt) =====")
print(f"{'bs':>4} {'s/step':>8} {'samp/s':>8} {'peakGB':>8}")
for r in sorted(rows, key=lambda r: r["batch_size"]):
    print(f"{r['batch_size']:4d} {r['step_time_s']:8.3f} {r['samples_per_s']:8.1f} {r['peak_reserved_gb']:8.1f}")
# Prefer highest samp/s; tie-break larger BS in 95-125GB band
band = [r for r in rows if 95 <= r["peak_reserved_gb"] <= 125]
cands = band or rows
cands.sort(key=lambda r: (r["samples_per_s"], r["batch_size"]), reverse=True)
pick = cands[0]
print(f"\nPICK bs={pick['batch_size']}  {pick['samples_per_s']:.1f} samp/s  {pick['peak_reserved_gb']:.1f} GB")
open("/tmp/best_bs.txt","w").write(str(pick["batch_size"]))
PY
