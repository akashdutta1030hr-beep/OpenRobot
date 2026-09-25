#!/usr/bin/env bash
# One expert-iteration round, end to end:
#   dataset (npz dirs → LeRobot) → train (pad-mode, from the base) → 20-trial sim eval of each
#   checkpoint → comparison table → delete every checkpoint except the best (by 20-task sum).
#
#   bash tools/axis-train/round.sh <name> "<oversample>" <src_dir> [<src_dir> ...]
#   bash tools/axis-train/round.sh v7 "34:3,37:3,55:3,56:2,31:2" /var/lib/k0s/axis/gen/stage_v7
#
# Env: STEPS="400 600 800 1199" (checkpoints to eval), BALANCE=60, CONFIG=pi05_axis_joint_ft74_v2
set -euo pipefail
# bash reads scripts incrementally: editing this file while a round runs corrupts that run (it happened
# on round 10). Re-exec from a private frozen copy so edits only affect future rounds.
if [ -z "${ROUND_FROZEN:-}" ]; then
  frozen="$(mktemp /tmp/round.XXXXXX.sh)"; cp "$0" "$frozen"
  ROUND_FROZEN=1 ROUND_SRC="$(cd "$(dirname "$0")" && pwd)" exec bash "$frozen" "$@"
fi
NAME="$1"; OVERSAMPLE="$2"; shift 2; SRCS=("$@")
REPO="$(cd "${ROUND_SRC:-$(dirname "$0")}/../.." && pwd)"
STEPS="${STEPS:-400 600 800 1199}"; BALANCE="${BALANCE:-60}"; CONFIG="${CONFIG:-pi05_axis_joint_ft74_v2}"
export HF_LEROBOT_HOME=/var/lib/k0s/axis/lerobot
RUN=/var/lib/k0s/axis/runs/$CONFIG/ft74_$NAME
EVALS=/data/axis/evals
TASKS="22 31 33 34 35 37 40 41 42 43 46 48 49 50 51 52 53 54 55 56"
cd "$REPO"

echo "== [$NAME] dataset"
if [ -n "${SKIP_DATASET:-}" ]; then
  echo "   (SKIP_DATASET: using existing local/axis_c6_$NAME)"
elif [ -n "${FRAMES_PER_TASK:-}" ]; then
  DSARGS=(--frames-per-task "$FRAMES_PER_TASK" --frame-weight "$OVERSAMPLE")   # OVERSAMPLE = frame weights here
else
  DSARGS=(--balance "$BALANCE" --oversample "$OVERSAMPLE")
fi
if [ -z "${SKIP_DATASET:-}" ]; then
  /data/openpi-axis/.venv/bin/python tools/axis-train/npz_to_lerobot.py --src "${SRCS[@]}" \
    --repo-id "local/axis_c6_$NAME" "${DSARGS[@]}" 2>&1 | grep -E "wrote"
fi

echo "== [$NAME] train"
pm2 delete "axis-ft74-$NAME" >/dev/null 2>&1 || true
: > "/root/.pm2/logs/axis-ft74-$NAME-error.log" 2>/dev/null || true
env -u AXIS_INPUT_MODE pm2 start tools/axis-train/run_ft.sh --name "axis-ft74-$NAME" --no-autorestart \
  --interpreter bash -- "ft74_$NAME" "local/axis_c6_$NAME" "$CONFIG" >/dev/null
LAST=$(echo $STEPS | awk '{print $NF}')
until [ -f "$RUN/$LAST/_CHECKPOINT_METADATA" ]; do
  if grep -qE "Traceback|RESOURCE_EXHAUSTED|Killed" "/root/.pm2/logs/axis-ft74-$NAME-error.log" 2>/dev/null; then
    echo "!! training failed:"; grep -E "Error|RESOURCE" "/root/.pm2/logs/axis-ft74-$NAME-error.log" | tail -3; break
  fi
  sleep 20
done
sleep 30
pm2 stop "axis-ft74-$NAME" >/dev/null 2>&1 || true   # release the GPU before serving checkpoints
sleep 10

echo "== [$NAME] eval"
i=0
for s in $STEPS; do
  [ -f "$RUN/$s/_CHECKPOINT_METADATA" ] || { echo "   (no checkpoint $s)"; continue; }
  MEM_FRACTION=0.17 WORKERS=5 bash tools/axis-train/eval_ckpt.sh "$RUN/$s" "$EVALS/ft74_${NAME}_s${s}_pad.json" \
    $((8200 + i)) 20 --tasks $TASKS > "$EVALS/ft74_${NAME}_s${s}_pad.log" 2>&1 &
  i=$((i + 1)); sleep 20
done
wait

python3 - "$NAME" "$STEPS" "$RUN" "${KEEP_ALL:-}" <<'EOF'
import json, os, shutil, sys
name, steps, run, keep_all = sys.argv[1], sys.argv[2].split(), sys.argv[3], bool(sys.argv[4])
def load(p): return {r['task_id']: r['success_rate'] for r in json.load(open(p))['results']}
d = {'base': load('/data/axis/evals/c74_camv1_t20.json'), 'SUB1': load('/data/axis/evals/ft74_v4_s400_pad.json')}
for s in steps:
    p = f'/data/axis/evals/ft74_{name}_s{s}_pad.json'
    if os.path.exists(p): d[f'step{s}'] = load(p)
tasks = sorted(d['base'])
print("task  " + " ".join(f"{k:<8}" for k in d))
for t in tasks: print(f"{t:>4}  " + " ".join(f"{d[k][t]:.2f}    " for k in d))
sums = {k: sum(v.values()) for k, v in d.items()}
print("sum20 " + " ".join(f"{sums[k]:.2f}   " for k in d))
# only this round's own checkpoints compete (an earlier version matched 'sub1' as a step and deleted
# the whole round); keep the top two, delete the rest
cands = {k: v for k, v in sums.items() if k.startswith('step')}
if cands:
    ranked = sorted(cands, key=cands.get, reverse=True)
    keep = set(ranked[:2])
    print(f"BEST {name} {ranked[0]} sum20={cands[ranked[0]]:.2f} (kept: {sorted(keep)})")
    for s in steps:
        if keep_all:
            break  # KEEP_ALL: a later gate (e.g. drift on unsimulated tasks) still has to choose
        if f'step{s}' not in keep and os.path.isdir(f'{run}/{s}'):
            shutil.rmtree(f'{run}/{s}')
    open(f'{run}/BEST', 'w').write(f"{ranked[0][4:]} {cands[ranked[0]]:.2f}\n")
EOF
df -h /var/lib/k0s | tail -1
