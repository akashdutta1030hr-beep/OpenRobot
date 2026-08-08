/**
 * PM2 ecosystem for Fine_Tune_v12 — balanced continuation from v10 (76.0%).
 * Branches from v10, NOT v11 (v11 net-regressed to 74.7% — see run_fine_tune_v12.sh
 * header for the full v10->v11 delta/noise analysis).
 * Goal: raise libero_10/goal moderately while protecting the double-weighted,
 * low-sample swap suites (spatial_swap, object_swap) that regressed under v11.
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v12",
      script: "/root/OpenRobot/run_fine_tune_v12.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v12_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v12_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_v12",
      script: "/root/OpenRobot/auto_eval_v12.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v12_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v12_watcher.log",
      merge_logs: true,
      time: false,
    },
  ],
};
