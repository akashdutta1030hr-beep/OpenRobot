# π0.5 season archive

Everything under this tree is the **old OpenRobot mining lab** from the π0.5 / OpenPI / `rt.py` era.

It was moved here during cleanup (2026-09) so the repo root stays usable for the live **LingBot-VLA 2.0** season.

## Do not use for live sim submit

- Live sim competition expects **LingBot** checkpoints via `openroboto` CLI.
- Submitting these π0.5 artifacts can burn the evaluation fee and still be rejected.

## Layout

| Path | What it was |
|------|-------------|
| `pipeline-8xh100/` | Documented Hopper LoRA SFT + GRPO pipeline |
| `experiments/` | **VERSIONS.md only** — π0.5 fine-tune lineage index (clones deleted) |
| `ops/` | Overlapping fine-tune / merge / oracle / upload pipelines |
| `identities/` | **VERSIONS.md only** — hotkey/submit label index (clones deleted) |
| `soup/` | Model-soup fetch / merge / diagnose |
| `eval_archive/` | Saved local eval JSON summaries |
| `misc/` | Odds and ends (e.g. local `advanced_strategy.py`) |

## If you need something

```bash
find archive/pi05-season -name 'run_pipeline_8xh100.sh'
find archive/pi05-season -name 'train_sft_8xh100.py'
```

Scripts may still hard-code `/root/OpenRobot/...` paths — adjust if you revive them.
