# Cursor prompt for the fine-tuning machine

Copy-paste the prompt below into Cursor (Agent mode) on the new GPU machine,
after cloning this repo. Replace `<HF_TOKEN>` with your Hugging Face token.
(Do NOT commit the token anywhere.)

---

I am a challenger miner on the OpenRoboto subnet. This machine's job is ONE
thing: run the round-1 challenger fine-tune exactly as specified in
@OPTIMIZATION.md, using @tools/finetune/setup_finetune_machine.sh,
@tools/finetune/run_finetune.sh and
@tools/finetune/finetune_libero_selfplay.template.yaml.

Context you must respect (all pinned, all documented in OPTIMIZATION.md):
- Goal: beat the current king (real validator score 0.7882; I need > 0.7982).
- Strategy: success-filtered self-imitation — fine-tune the KING's checkpoint
  (ApexUltron/pi05-KsYerY3Q8siH @ 4ac5fea) on a mix of the owner dataset
  (lerobot/libero @ a1aaacb) and my self-play dataset (private HF repo
  SniperMinion/Lingbot). All artifact revisions are pinned in
  tools/finetune/king_recipe/pins.json — never substitute different revisions.
- HARD RULES: never recompute or modify norm stats
  (tools/finetune/king_recipe/norm_stats.json is frozen); keep LR/steps as in
  the template unless training diverges (LR 1e-5, 8000 steps, save every 1000);
  global batch must stay 64 (the launcher auto-derives grad accumulation).

Do this, in order:
1. Read OPTIMIZATION.md fully before running anything.
2. export HF_TOKEN=<HF_TOKEN> (session env only — never write it into a file),
   then run: WORKSPACE=/data/challenger bash tools/finetune/setup_finetune_machine.sh
   This downloads ~40 GB of models/teachers/datasets and builds the training
   venv. If any download or dependency fails, fix the environment (missing
   system packages, CUDA/torch wheel mismatch, python3.12 availability) and
   re-run — the script is resume-safe. If corpus/hf_backup has only
   staging.tar and no lerobot/ folder, the script converts it automatically
   (takes ~2-3 h; that is expected, let it run).
3. Sanity-check before training: confirm models/king_ckpt has 6 safetensors
   shards + training/norm_stats.json; models/base has depth/ and dino_video/;
   corpus/train_tasks.txt lists exactly two dataset paths that exist.
4. Launch training in a way that survives disconnects (tmux/nohup/pm2):
   WORKSPACE=/data/challenger bash tools/finetune/run_finetune.sh
   Verify it prints the expected GPU line (on 8xH100: micro_bs=8 grad_accum=1
   global_bs=64) and that all GPUs reach high utilization within ~15 min.
5. Monitor: loss should decrease smoothly from the start (warm start = low
   initial loss). If loss spikes or NaNs, stop, halve LR (LR=5e-6 env var),
   restart from scratch. Report progress every ~1000 steps.
6. When 8000 steps finish, list the saved HF-weight checkpoints in
   /data/challenger/output/challenger_r1/ (expect one per 1000 steps) and
   report their paths and sizes. Do NOT delete any checkpoint. Do NOT submit
   anything anywhere — checkpoint screening happens separately per §5 of
   OPTIMIZATION.md.

If anything in the scripts conflicts with the machine (GPU count, memory,
missing tools), adapt the environment, not the training recipe: the
hyperparameters and pinned revisions are the strategy.

---
