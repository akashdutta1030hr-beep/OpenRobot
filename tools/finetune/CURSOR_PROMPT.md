# Cursor prompt for the fine-tuning machine

Copy-paste the prompt below into Cursor (Agent mode) on the new GPU machine,
after cloning this repo. Replace `<HF_TOKEN>` with your Hugging Face token.
(Do NOT commit the token anywhere.)

---

I am a challenger miner on the OpenRoboto subnet. This machine's job is ONE
thing: run the round-1 challenger fine-tune exactly as specified in
@OPTIMIZATION.md, using @tools/finetune/pm2_finetune.sh (which wraps
@tools/finetune/setup_finetune_machine.sh + @tools/finetune/run_finetune.sh)
and @tools/finetune/finetune_libero_selfplay.template.yaml.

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
2. Install host deps if missing (`curl`, `git`, `pm2`). Create `/data/challenger`.
3. export HF_TOKEN=<HF_TOKEN> (session env only — never write it into a file),
   then confirm the auto GPU plan:
     WORKSPACE=/data/challenger bash tools/finetune/run_finetune.sh --dry-run
   On 8xH100 expect exactly:
     GPUs=8 … micro_bs=8 grad_accum=1 global_bs=64 grad_ckpt=false
     attn=flex_cached fp32=true full_shard=false freeze_vision=false opt=muon
   Then launch the full pipeline under PM2:
     WORKSPACE=/data/challenger bash tools/finetune/pm2_finetune.sh
   This runs setup then training as PM2 apps `ft-setup` (one-shot) and
   `ft-train` (long-running), both with --no-autorestart. Setup downloads
   ~40+ GB and builds the FULL conda training env. Resume-safe.
4. Sanity-check: models/king_ckpt has 6 safetensors shards; models/base has
   depth/ and dino_video/; corpus/train_tasks.txt lists exactly two THIS-
   machine paths. After ft-train starts, verify
   output/robot_configs/libero.yaml points norm_stats: at frozen
   king_recipe/norm_stats.json.
5. Monitor: `pm2 logs ft-train`. Loss should decrease smoothly (warm start).
   On 8xH100 expect ~3–6 h for 8000 steps. On ≤40GB cards the launcher
   auto-adapts memory (eager/bf16/full_shard/freeze_vision/Muon megabatch=1)
   while keeping LR/steps/global_bs — much slower (~minutes/step).
6. When 8000 steps finish, list checkpoints in
   /data/challenger/output/challenger_r1/ (one per 1000 steps). Do NOT delete
   any. Do NOT submit — screening is separate per §5 of OPTIMIZATION.md.

If anything in the scripts conflicts with the machine (GPU count, memory,
missing tools), adapt the environment, not the training recipe: the
hyperparameters and pinned revisions are the strategy.

---
