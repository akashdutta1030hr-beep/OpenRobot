/**
 * PM2 ecosystem for Fine_Tune_v7 — continue Fine_Tune_v6 with weak-suite focus.
 *
 * Base: pi05-challenger-v6 (73.25%). Heavier oversampling on libero_10 /
 * libero_goal / libero_spatial. auto_eval_v7 scores ONLY the final finished
 * model after training releases the GPU (skips epoch_* checkpoints).
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v7",
      script: "/root/OpenRobot/run_fine_tune_v7.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v7_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v7_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_v7",
      script: "/root/OpenRobot/auto_eval_v7.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v7_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v7_watcher.log",
      merge_logs: true,
      time: false,
    },
  ],
};
