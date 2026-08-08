/**
 * Fine_Tune_v16 — king→short-hop from edward56 @ 76.69%.
 * Same strategy as king→v10; gentler/tuned settings (v15 clone tied).
 * Bar: 78.69% (+0.02).
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v16",
      script: "/root/OpenRobot/run_fine_tune_v16.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v16_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v16_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_v16",
      script: "/root/OpenRobot/auto_eval_v16.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v16_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v16_watcher.log",
      merge_logs: true,
      time: false,
      env: {
        REAL_EVAL_WORKERS_PER_GPU: "20",
        REAL_EVAL_MAX_BATCH: "1",
        REAL_EVAL_TORCH_COMPILE: "1",
        V16_KING_SCORE: "0.7669",
      },
    },
  ],
};
