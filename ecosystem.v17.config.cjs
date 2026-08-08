/**
 * Fine_Tune_v17 — Optimized king→short-hop from dsaddsaf @ 80.9583% local score.
 * Highly focused suite weights and robust augmentations.
 * Bar: 82.9583% (+0.02).
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v17",
      script: "/root/OpenRobot/run_fine_tune_v17.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v17_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v17_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_v17",
      script: "/root/OpenRobot/auto_eval_v17.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v17_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v17_watcher.log",
      merge_logs: true,
      time: false,
      env: {
        REAL_EVAL_WORKERS_PER_GPU: "20",
        REAL_EVAL_MAX_BATCH: "1",
        REAL_EVAL_TORCH_COMPILE: "1",
        V17_KING_SCORE: "0.809583",
      },
    },
  ],
};
