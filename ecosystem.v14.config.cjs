/**
 * Fine_Tune_v14 — base→v2 short hop from v10 (local king @ 76.17%).
 * Need ~78.17% (+0.02); stretch ~80%. Never overwrites v10.
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v14",
      script: "/root/OpenRobot/run_fine_tune_v14.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v14_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v14_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_v14",
      script: "/root/OpenRobot/auto_eval_v14.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v14_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v14_watcher.log",
      merge_logs: true,
      time: false,
      env: {
        REAL_EVAL_WORKERS_PER_GPU: "20",
        REAL_EVAL_MAX_BATCH: "1",
        REAL_EVAL_TORCH_COMPILE: "1",
      },
    },
  ],
};
