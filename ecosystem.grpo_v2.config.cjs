/**
 * grpo-king-v2 — advantage-filtered self-improvement on the frontier tasks.
 *
 * Replaces swap-distill, which cloned the king's own successes and so had no ascent
 * direction (spatial_swap 0.79 -> 0.72, zero tasks improved). This one keeps only
 * successes from groups that also contained failures, so the training set is the
 * decision boundary rather than the interior.
 *
 *   pm2 start ecosystem.grpo_v2.config.cjs
 *   pm2 logs grpo-king-v2
 *
 * Resume a stage after a stop:  FROM=train pm2 restart grpo-king-v2 --update-env
 * Stages: plan collect build train gate soup eval upload
 */
module.exports = {
  apps: [
    {
      name: "grpo-king-v2",
      script: "/root/OpenRobot/run_grpo_king_v2.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/grpo_king_v2_run.log",
      error_file: "/root/OpenRobot/logs/grpo_king_v2_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
        XLA_PYTHON_CLIENT_PREALLOCATE: "false",
        JAX_PLATFORMS: "cpu",

        RUN_NAME: "grpo-king-v2",
        // Data is already collected (407 frontier episodes from the stopped run),
        // so this starts at build. One round keeps it inside a 6h window and avoids
        // the round-2 disk wall.
        FROM: "build",
        ROUNDS: "1",
        BAR: "0.8498",
        TARGET: "0.867",

        // Group of 8 on a task at p=0.2 leaves only a 17% chance of an all-fail
        // group; at 4 it was 41%, i.e. two of every five groups yielded nothing.
        GROUP_SIZE: "8",
        BUDGET_ROLLOUTS: "2400",
        MAX_TRIALS: "20",
        // Gate scores init states 0..9, so collect from 10 up and the gate stays
        // a held-out measurement.
        INIT_OFFSET: "10",

        EXTRA_WEIGHT: "3.0",
        // Switch to "expert" if the gate reports RETAIN DAMAGE: it cannot re-ground
        // the language referent, but it cannot bleed into the language tower either.
        LORA_SCOPE: "lm_expert",

        // ~2h train + ~1.5h gate + at most one soup alpha = well inside 6h.
        TRAIN_STEPS: "1200",
        ALPHAS: "0.35",
        FULL_EVAL: "0",
        // Collection is already done, so peak is the dataset (raw shrinks as it
        // converts) plus one 7 GB challenger -- not the 25 GiB a full run needs.
        MIN_FREE_GIB: "14",
        // LeRobot conversion is ~1.2 episodes/min single-threaded (the historical
        // swap-distill build took 7h for 327). 110 episodes ~= 1.5h, chosen so the
        // 6h window still fits a 2h train and a 1.5h gate. The cap keeps the highest
        // -leverage episodes: spatial_swap first (scored twice, 20.8%), largest
        // advantage first inside each cell.
        BUILD_MAX_EPISODES: "110",
        BUILD_MAX_COPIES: "1",
        // Keep the raw .npz: a capped build leaves most of them unconverted, and a
        // killed build already cost ~26 episodes to pruning.
        PRUNE_CONVERTED: "",

        GATE_TRIALS: "10",
        GATE_SEED: "20260813",
        FINAL_SEEDS: "20260813,777001",

        // Measure only. The seeded confirmation still runs and reports whether the
        // model would beat the king; nothing is published or submitted.
        UPLOAD: "0",
      },
    },
  ],
};
