/**
 * PM2 ecosystem for Fine_Tune_v8 — gentle v6 continuation targeting ~76%.
 *
 * Base: pi05-challenger-v6 (73.25%). Balanced weak-suite weights that protect
 * object/object_swap. auto_eval_v8 scores ONLY the final finished model.
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v8",
      script: "/root/OpenRobot/run_fine_tune_v8.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v8_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v8_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_v8",
      script: "/root/OpenRobot/auto_eval_v8.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v8_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v8_watcher.log",
      merge_logs: true,
      time: false,
    },
  ],
};
