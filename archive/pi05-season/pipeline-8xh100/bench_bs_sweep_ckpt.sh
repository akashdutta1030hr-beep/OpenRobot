#!/usr/bin/env bash
# Sweep local batch with bf16 DDP + grad-checkpointing (required to reach the
# ~100GB H200 occupancy band). Pick max samples/sec.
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
OUT="$ROOT/logs/bs_sweep_ckpt.jsonl"
: > "$OUT"

# With dual-stream checkpointing, BS=64 used ~114GB. Probe around the user's
# ~98GB LLM sweet spot and above until OOM / throughput drops.
for bs in 48 56 64 72 80 88 96; do
  echo "===== BS=$bs (ckpt ON) ====="
  rm -f /tmp/bs_one.log
  nohup "$TR" --nproc_per_node=8 --standalone "$ROOT/bench_ddp_h200.py" \
    --batch-size "$bs" --steps 6 --warmup 2 \
    --json-out "$OUT" --label "ckpt_bs${bs}" > /tmp/bs_one.log 2>&1 &
  pid=$!
  ok=0
  for i in $(seq 1 30); do
    sleep 20
    if grep -qE "RESULT|OutOfMemoryError" /tmp/bs_one.log; then
      grep -aE "RESULT|OutOfMemoryError" /tmp/bs_one.log | tail -3
      ok=1
      break
    fi
  done
  [[ "$ok" -eq 0 ]] && echo "TIMEOUT bs=$bs" && kill "$pid" 2>/dev/null || true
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
rows.sort(key=lambda r: -r["samples_per_s"])
print("\n===== RANKED BY samples/sec =====")
print(f"{'label':14} {'bs':>4} {'s/step':>8} {'samp/s':>8} {'peakGB':>8}")
for r in rows:
    print(f"{r['label']:14} {r['batch_size']:4d} {r['step_time_s']:8.3f} {r['samples_per_s']:8.1f} {r['peak_reserved_gb']:8.1f}")
best = rows[0]
# Prefer the largest BS whose samp/s is within 3% of the best AND VRAM in 90-125GB
# if possible (occupancy band), else pure max samp/s.
band = [r for r in rows if 90 <= r["peak_reserved_gb"] <= 125]
if band:
    band.sort(key=lambda r: (-r["samples_per_s"], -r["batch_size"]))
    pick = band[0]
else:
    pick = best
print(f"\nPICK bs={pick['batch_size']}  {pick['samples_per_s']:.1f} samp/s  {pick['peak_reserved_gb']:.1f} GB")
open("/tmp/best_bs.txt","w").write(str(pick["batch_size"]))
PY
