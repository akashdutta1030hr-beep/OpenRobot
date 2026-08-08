/**
 * PM2 ecosystem for Fine_Tune_v6 — old-method continuation from v4.
 *
 * Continues pi05-challenger-v4 (71.92%) with heavier weak-suite oversampling
 * (libero_10 / libero_goal / libero_spatial) and more epochs than v4.
 * auto_eval_v6 scores each checkpoint after training releases the GPU.
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v6",
      script: "/root/OpenRobot/run_fine_tune_v6.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v6_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v6_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_v6",
      script: "/root/OpenRobot/auto_eval_v6.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v6_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v6_watcher.log",
      merge_logs: true,
      time: false,
    },
  ],
};
