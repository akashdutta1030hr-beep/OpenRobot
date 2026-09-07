# Experiment versions (π0.5 lab)

Near-identical clones (`auto_eval_v*`, `ecosystem.v*`, `run_fine_tune_v*`) were removed.
This file is the version index only.

## Fine-tune lineage (v4 → v20)

| Ver | Idea (from script headers) |
|-----|----------------------------|
| v4 | Continuation hop; longer schedule |
| v6 | From v4; weak-suite focus (libero_10 / goal / spatial) |
| v7 | From v6; heavier weak suites — starved object, hurt object_swap |
| v8 | Gentle v6 continue; keep object share; lower LR |
| v10 | Short king→hop (≈76%); bar was ~76.86% (+0.02). Best early clone |
| v11 | From v10; boost 10+goal — **net regression** (~74.7%) |
| v12 | Rebalance from v10 (not v11); defend spatial/object |
| v13 | Re-roll king→short-hop lottery (a/b/c); do not continue v10 |
| v14 | Short hop from v10-as-king; gentler LR |
| v15 | King→hop from edward56 (~76.69%); v10-clone settings |
| v16 | edward56 hop; gentler LR than v15 |
| v17 | Toy Multimodal hop toward stronger king (~80%+) |
| v18 | Switch to **real** OpenPI/LeRobot gentle hop |
| v19 | Real FT + prompt-suffix noise |
| v20 | Spatial-focused prompt-suffix; resume after disk crash |

Also: `real_v1` / `real_v3` / `real_v4`, `grpo_v2` / `grpo_real_v2`.

## Script families that were deleted (N ≈ clones)

| Family | Count | Notes |
|--------|------:|-------|
| `run_fine_tune_v*.sh` | 15 | Train entrypoints |
| `auto_eval_v*.sh` | 15 | Wait-for-train then eval |
| `ecosystem.v*.config.cjs` | 15 | PM2 wrappers |
| `auto_eval_real_v*` / `ecosystem.real_v*` | few | Real-pipeline variants |
| `wait_and_start_v*.sh` | 2 | v4, v13 |

## Named one-offs also removed

Opponent / soup / seed scripts (filename = identity):

- `run_kyleab_*`, `run_edward56_*`, `run_jerryhome_*`, `run_apexultron_*`
- `run_king_*`, `run_robot*`, `run_grpo_*`, `run_swap_*`, `run_*soup*`
- `gate_eval.py`, `calculate_seed.py`, `push_protocol_model.py`, …

Full former file list lived under this folder before cleanup; recover from git history if needed:

```bash
git log --all -- archive/pi05-season/experiments/
```
