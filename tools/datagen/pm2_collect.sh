#!/usr/bin/env bash
# Rollout collection loop (foreground, for pm2):
#   pm2 start pm2_collect.sh --name datagen-collect
#
# Collects king-policy successes on the weak suites, sequentially. Resume-safe:
# on restart it skips tasks that already reached their target. Sleeps forever
# when the full plan is done (so pm2 autorestart does not spin).
set -uo pipefail

ROOT=/root/OpenRobot
OPENPI=$ROOT/openroboto-evaluation/third_party/openpi
CLIENT_PY=$OPENPI/examples/libero/.venv/bin/python
OUT=$ROOT/data/king_selfplay_v1/staging
PORT="${DATAGEN_PORT:-9100}"

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1

BASE_LIBERO_PATH="$OPENPI/third_party/libero"
PRO_LIBERO_PATH="$ROOT/openroboto-evaluation/third_party/LIBERO-PRO"
PRO_CONFIG="$HOME/.cache/libero_pro/config"

# Collection plan, validator-aligned (libero_pro_custom_1 runs ONLY the 16
# LIBERO-Pro perturbation suites; swap suites are double-counted in scoring).
# Priority: swaps first, then all libero_10 dims (weakest base), then goal.
# Format: suite target_successes max_attempts
PLAN=(
  "libero_object_swap  15 40"
  "libero_spatial_swap 15 40"
  "libero_10_swap      15 40"
  "libero_10_object    15 40"
  "libero_10_lan       15 40"
  "libero_10_task      15 40"
  "libero_goal_swap    15 40"
  "libero_goal_object  15 40"
  "libero_goal_lan     15 40"
  "libero_goal_task    15 40"
  "libero_object_object 12 30"
  "libero_object_lan    12 30"
  "libero_object_task   12 30"
  "libero_spatial_object 12 30"
  "libero_spatial_lan    12 30"
  "libero_spatial_task   12 30"
)

echo "[collect] waiting for policy server on :$PORT ..."
for i in $(seq 1 120); do
  curl -s "http://localhost:$PORT/" >/dev/null 2>&1 && break
  sleep 5
done

for entry in "${PLAN[@]}"; do
  read -r SUITE TARGET MAX_ATT <<< "$entry"
  # LIBERO-Pro suites ({base}_{object|swap|lan|task}) need the Pro fork on
  # PYTHONPATH, the Pro config dir, and the bddl-derived prompt.
  if [[ "$SUITE" =~ _(object|swap|lan|task)$ ]]; then
    export PYTHONPATH="$PRO_LIBERO_PATH"
    export LIBERO_CONFIG_PATH="$PRO_CONFIG"
    PROMPT_SOURCE=env
  else
    export PYTHONPATH="$BASE_LIBERO_PATH"
    export LIBERO_CONFIG_PATH="$HOME/.libero"
    PROMPT_SOURCE=task
  fi
  # N parallel env workers share the one policy server: env stepping (CPU/EGL)
  # overlaps with inference (GPU), ~2x throughput at NUM_WORKERS=3.
  NUM_WORKERS="${DATAGEN_WORKERS:-3}"
  for (( W=0; W<NUM_WORKERS; W++ )); do
    (
      for TASK in 0 1 2 3 4 5 6 7 8 9; do
        (( TASK % NUM_WORKERS == W )) || continue
        echo "[collect][w$W] === $SUITE task $TASK (target $TARGET) ==="
        "$CLIENT_PY" "$ROOT/tools/datagen/collect_rollouts.py" \
          --suite "$SUITE" --task-id "$TASK" --out "$OUT" --port "$PORT" \
          --target-successes "$TARGET" --max-attempts "$MAX_ATT" \
          --prompt-source "$PROMPT_SOURCE" \
          --replan-steps "${DATAGEN_REPLAN:-8}" \
          --abort-after "${DATAGEN_ABORT_AFTER:-15}" \
          || echo "[collect][w$W] WARNING: $SUITE task $TASK exited non-zero; continuing"
      done
    ) &
  done
  wait  # finish this suite (priority order) before the next
done

TOTAL=$(find "$OUT" -name meta.json | wc -l)
echo "[collect] PLAN COMPLETE — $TOTAL successful episodes staged. Sleeping."
touch "$OUT/.collection_done"
sleep infinity
