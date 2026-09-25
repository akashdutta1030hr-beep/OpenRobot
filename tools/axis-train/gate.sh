#!/usr/bin/env bash
# Submission gate for a candidate checkpoint — the only "ready" signal we trust after two misses:
#   1. paired 40-trial sim eval vs the current champion (same eval settings; champion result cached),
#      gain = sum20(candidate) - sum20(champion); projected prod = champion prod + gain;
#   2. behaviour drift on unsimulated tasks (stove 44/57, task 46) vs the base's recorded actions —
#      round 9 collapsed on task 44 in prod at drift 0.030; prod-safe models sit at ~0.014.
# READY only if gain >= +1.0 task AND drift44 <= 0.018.
#   bash tools/axis-train/gate.sh <ckpt_dir> [name]
set -euo pipefail
CKPT="$1"; NAME="${2:-$(basename "$(dirname "$CKPT")")_$(basename "$CKPT")}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
EV=/data/axis/evals
CHAMP_JSON="${CHAMP_JSON:-$EV/champ_bruna_t40.json}"
CHAMP_REPO="${CHAMP_REPO:-iX58tVHFJ52L}"
T="22 31 33 34 35 37 40 41 42 43 46 48 49 50 51 52 53 54 55 56"
cd "$REPO"
MEM_FRACTION=0.3 WORKERS=9 bash tools/axis-train/eval_ckpt.sh "$CKPT" "$EV/gate_${NAME}_t40.json" 8650 40 --tasks $T --seed 7 \
  > "$EV/gate_${NAME}_t40.log" 2>&1
DRIFT=$(/data/openpi-axis/.venv/bin/python tools/axis-train/drift_score.py --ref /var/lib/k0s/axis/gen/anchor_base74 \
  --tasks 44 57 46 --ckpt "cand=$CKPT" 2>&1 | grep -E "^cand" || true)
python3 - "$EV/gate_${NAME}_t40.json" "$CHAMP_JSON" "$CHAMP_REPO" "$DRIFT" <<'EOF'
import json, re, sys, urllib.request
cand_p, champ_p, champ_repo, drift = sys.argv[1:5]
load = lambda p: {str(r['task_id']): r['success_rate'] for r in json.load(open(p))['results']}
d, c = load(cand_p), load(champ_p)
h = json.load(urllib.request.urlopen("https://api.openroboto.ai/api/v1/submissions/history?competition=6&limit=100", timeout=30))["data"]
cprod = sum(t['success_rate'] for s in h if champ_repo in s['hf_repo_id'] for t in s['result']['per_task_scores'])
bar = json.load(urllib.request.urlopen("https://api.openroboto.ai/api/v1/competitions/6", timeout=30))["data"]["champion"]["score"] + 0.01
gain = sum(d.values()) - sum(c.values())
m = re.search(r"task44=([0-9.]+)", drift); d44 = float(m.group(1)) if m else float("nan")
worse = {t: round(d[t] - c[t], 2) for t in d if d[t] - c[t] <= -0.15}
better = {t: round(d[t] - c[t], 2) for t in d if d[t] - c[t] >= 0.15}
proj = (cprod + gain) / 30
ready = gain >= 1.0 and d44 <= 0.018
print(f"sum20 cand {sum(d.values()):.2f} vs champion {sum(c.values()):.2f} → gain {gain:+.2f} | drift44 {d44:.4f}")
print(f"better: {better}\nworse:  {worse}")
print(f"projected prod {proj:.4f} vs bar >{bar:.4f} → {'READY' if ready else 'NOT READY'}"
      f"{'' if ready else ' (' + ('gain<1.0' if gain < 1.0 else '') + (' drift' if d44 > 0.018 else '') + ')'}")
EOF
