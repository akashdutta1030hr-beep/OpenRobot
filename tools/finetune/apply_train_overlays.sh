#!/usr/bin/env bash
# Apply portable training overlays on a checked-out lingbot-vla-v2 tree.
# Safe to re-run. Used by setup_finetune_machine.sh after clone+pin.
set -euo pipefail

LINGBOT_REPO="${1:?usage: apply_train_overlays.sh /path/to/lingbot-vla-v2}"
MUON_PY="$LINGBOT_REPO/lingbotvla/optim/muon.py"
OPT_PY="$LINGBOT_REPO/lingbotvla/optim/optimizer.py"

[ -f "$MUON_PY" ] || { echo "ERROR: missing $MUON_PY"; exit 1; }

# 1) Muon: allow MUON_MEGABATCH_MAX_GROUP_SIZE env (default 32 = upstream).
if ! grep -q 'MUON_MEGABATCH_MAX_GROUP_SIZE' "$MUON_PY"; then
  python3 - "$MUON_PY" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
text = path.read_text()
if "import os\n" not in text:
    text = text.replace("import math\n", "import math\nimport os\n", 1)
old = "_MEGABATCH_MAX_GROUP_SIZE = 32"
new = '_MEGABATCH_MAX_GROUP_SIZE = int(os.environ.get("MUON_MEGABATCH_MAX_GROUP_SIZE", "32"))'
if old not in text:
    raise SystemExit(f"overlay failed: marker not found in {path}")
path.write_text(text.replace(old, new, 1))
print(f"[overlay] muon megabatch env support -> {path}")
PY
else
  echo "[overlay] muon megabatch env already present"
fi

# 2) AdamW: disable foreach temps (harmless on H100; needed near OOM on 32G).
if [ ! -f "$OPT_PY" ]; then
  echo "[overlay] optimizer.py missing — skip adamw overlay"
elif grep -q 'foreach = False' "$OPT_PY" && grep -q 'optimizer_type == "adamw"' "$OPT_PY"; then
  echo "[overlay] adamw foreach=False already present"
else
  python3 - "$OPT_PY" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
text = path.read_text()
old = """    if optimizer_type == \"adamw\":
        foreach = False if is_torch_npu_available() else (not fused)
        fused = False if is_torch_npu_available() else fused
        optim = AdamW(param_groups, lr, betas, eps, weight_decay, fused=fused, foreach=foreach)"""
new = """    if optimizer_type == \"adamw\":
        # OpenRobot FT: foreach disabled — multi-tensor Adam allocates large temps.
        foreach = False
        fused = False if is_torch_npu_available() else fused
        optim = AdamW(param_groups, lr, betas, eps, weight_decay, fused=fused, foreach=foreach)"""
if old not in text:
    raise SystemExit(f"overlay failed: adamw block not found in {path}")
path.write_text(text.replace(old, new, 1))
print(f"[overlay] adamw foreach=False -> {path}")
PY
fi
