/**
 * Fine_Tune_v15 — base→v2 from new king edward56/pi05-sn80-CqAkpFWmxR1X @ 76.69%.
 * Bar: 78.69% (+0.02); stretch ~82%.
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v15",
      script: "/root/OpenRobot/run_fine_tune_v15.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v15_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v15_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_v15",
      script: "/root/OpenRobot/auto_eval_v15.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v15_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v15_watcher.log",
      merge_logs: true,
      time: false,
      env: {
        REAL_EVAL_WORKERS_PER_GPU: "20",
        REAL_EVAL_MAX_BATCH: "1",
        REAL_EVAL_TORCH_COMPILE: "1",
        V15_KING_SCORE: "0.7669",
      },
    },
  ],
};
