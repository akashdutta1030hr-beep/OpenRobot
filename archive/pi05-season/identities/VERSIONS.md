# Identity versions (π0.5 lab)

Per-hotkey clones (`miner_*.yaml`, `submit_*`, `my_miner*`) were removed.
They differed mainly by hotkey name / HF repo / commit — not by logic.
**Do not restore secrets into git.**

## Hotkey / submit labels that existed

| Label | Related filenames (deleted) |
|-------|-----------------------------|
| aiu21 | `miner_aiu21.yaml`, `submit_aiu21_kyleab2_a35.*`, `my_miner_aiu21_*` |
| aiu22 | `miner_aiu22.yaml`, `submit_aiu22_{a40,kyleab2,upload}.*`, `my_miner_aiu22_*` |
| aiu23 | `miner_aiu23.yaml`, `submit_aiu23_{a30,upload}.*`, `my_miner_aiu23_*` |
| kkk | `miner_kkk.yaml`, `submit_kkk_upload.*` |
| ok | `miner_ok.yaml`, `submit_ok_upload.*` |
| tiger | `miner_tiger.yaml`, `submit_tiger_upload.*` |
| ttt | `miner_ttt.yaml`, `submit_ttt_kyleab_scm.*` |
| xyz | `miner_xyz.yaml`, `submit_xyz_upload.*` |
| robot / success | `submit_robot_upload.sh`, `submit_success_upload.sh` |
| epoch_70000 | `submit_epoch_70000.sh` |

## Shared templates also removed

- `submit.sh`, `start_pm2_submit.sh`, `ecosystem.submit.config.cjs`
- `miner.yaml.example`, `upload_a30.sh`, `upload_a35.sh`
- `verify_miner_naming.py`, `write_submit_from_merge.py`

## Live season

Use `openroboto init` + one `miner.yaml` (gitignored). Do not revive these π0.5 identity clones for LingBot submit.

Recover from git if needed:

```bash
git log --all -- archive/pi05-season/identities/
```
