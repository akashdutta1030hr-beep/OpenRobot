/**
 * PM2 ecosystem for Fine_Tune_v13 — king→short-hop sweep (NOT from v10).
 *
 * Three independent rolls (a/b/c) of the proven v10-family recipe with
 * LR / aug / length variants. Champion tmp/pi05-challenger-v10 is never written.
 *
 * auto_eval_v13 scores epoch_* (>=2000) + finals between hops; hard-rejects
 * ckpts that tank object_swap / spatial_swap.
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v13",
      script: "/root/OpenRobot/run_fine_tune_v13_sweep.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v13_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v13_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_v13",
      script: "/root/OpenRobot/auto_eval_v13.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v13_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v13_watcher.log",
      merge_logs: true,
      time: false,
    },
  ],
};
