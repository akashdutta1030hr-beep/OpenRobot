#!/usr/bin/env bash
# One-shot setup of the SN80 competition-6 (AXIS v1.0 · π0.5) stack on a fresh GPU box.
#
#   bash tools/axis-train/setup_machine.sh            # everything
#   DATA=/mnt/big bash tools/axis-train/setup_machine.sh
#
# Builds, under $DATA (default /data — keep it OFF a small /root volume):
#   $DATA/openpi-axis      openpi @ 15a9616a (the baseline's training commit) + our AXIS patch, uv venv (JAX)
#   $DATA/axis-sim/.venv   MuJoCo 3.11.0 + OSMesa + openpi-client (the evaluator's runtime contract)
#   $DATA/axis/            baseline checkpoint, AXIS task MJCFs + assets
# and starts the competitor monitor under PM2. Resume-safe: re-running skips finished steps.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="${DATA:-/data}"
OPENPI_COMMIT=15a9616a00943ada6c20a0f158e3adb39df2ccac
BASE_REPO=Fisher-Wang/pi05-axis-v0.2-all30-40p50
BASE_REV=6c1a780d59551ea0a09204a592ead726a809e80b
export UV_CACHE_DIR="$DATA/uv-cache" HF_HOME="$DATA/hf" GIT_LFS_SKIP_SMUDGE=1

log() { printf '\n== %s\n' "$*"; }
mkdir -p "$DATA/axis" "$REPO/logs"
df -h "$DATA" | tail -1

log "system packages (OSMesa for the evaluator's renderer)"
if ! ldconfig -p | grep -q libOSMesa; then
  apt-get update -q && apt-get install -y -q libosmesa6 git curl
fi
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

log "openpi @ ${OPENPI_COMMIT:0:8} + AXIS patch"
if [ ! -d "$DATA/openpi-axis/.git" ]; then
  git clone -q https://github.com/Physical-Intelligence/openpi.git "$DATA/openpi-axis"
  git -C "$DATA/openpi-axis" checkout -q "$OPENPI_COMMIT"
  git -C "$DATA/openpi-axis" submodule update -q --init --recursive
fi
if ! grep -q pi05_axis_joint "$DATA/openpi-axis/src/openpi/training/config.py"; then
  git -C "$DATA/openpi-axis" apply "$REPO/tools/axis-train/openpi_axis.patch"
fi
(cd "$DATA/openpi-axis" && uv sync -q)
"$DATA/openpi-axis/.venv/bin/python" -c "import jax; print('jax', jax.__version__, jax.devices())"

log "sim venv (MuJoCo 3.11.0)"
if [ ! -x "$DATA/axis-sim/.venv/bin/python" ]; then
  mkdir -p "$DATA/axis-sim"
  uv venv -q --python 3.11 "$DATA/axis-sim/.venv"
fi
uv pip install -q --python "$DATA/axis-sim/.venv/bin/python" mujoco==3.11.0 numpy pillow imageio imageio-ffmpeg PyOpenGL websockets msgpack
uv pip install -q --python "$DATA/axis-sim/.venv/bin/python" -e "$DATA/openpi-axis/packages/openpi-client"

log "baseline checkpoint"
if [ ! -f "$DATA/axis/pi05-axis-v0.2-all30-40p50/params/_METADATA" ]; then
  "$DATA/openpi-axis/.venv/bin/hf" download "$BASE_REPO" --revision "$BASE_REV" \
    --local-dir "$DATA/axis/pi05-axis-v0.2-all30-40p50" || \
  "$DATA/openpi-axis/.venv/bin/huggingface-cli" download "$BASE_REPO" --revision "$BASE_REV" \
    --local-dir "$DATA/axis/pi05-axis-v0.2-all30-40p50"
fi

log "calibrated camera0 estimate (fitted to the evaluator by camera_probe/calibrate_camera)"
cp "$REPO/tools/axis-sim/camera0_est_v1.json" "$DATA/axis/camera0_est_v1.json"

log "AXIS task MJCFs + assets"
python3 "$REPO/tools/axis-sim/fetch_assets.py" --root "$DATA/axis/sim_assets"

log "repo symlinks"
[ -e "$REPO/cache/axis" ] || { mkdir -p "$REPO/cache"; ln -s "$DATA/axis" "$REPO/cache/axis"; }
[ -e "$REPO/third_party/openpi-axis" ] || { mkdir -p "$REPO/third_party"; ln -s "$DATA/openpi-axis" "$REPO/third_party/openpi-axis"; }

log "sim self-test: replay the evaluator's recorded successes"
MUJOCO_GL=osmesa "$DATA/axis-sim/.venv/bin/python" "$REPO/tools/axis-sim/replay_validate.py" --replays 2 | tail -3

log "competitor monitor (PM2)"
if command -v pm2 >/dev/null && ! pm2 describe sn80-monitor >/dev/null 2>&1; then
  pm2 start "$REPO/tools/sn80-monitor/monitor.py" --name sn80-monitor --interpreter python3 \
    --cwd "$REPO" -- --interval 300
fi

log "done. Next: fill axisminer/miner.yaml (hotkey, HF token) and run 'openroboto doctor' in axisminer/."
