/**
 * PM2 ecosystem for Fine_Tune_v11 — specialized hop from v10 (76.0%→bar/79%).
 * Not a v6 clone: milder LR/epochs, keep object share ≥10%, boost 10+goal.
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v11",
      script: "/root/OpenRobot/run_fine_tune_v11.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v11_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v11_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_v11",
      script: "/root/OpenRobot/auto_eval_v11.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v11_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v11_watcher.log",
      merge_logs: true,
      time: false,
    },
  ],
};
