/**
 * Fine_Tune_v18 — real OpenPI/LeRobot ultra-gentle hop from current king.
 * Base: cache/pi05_king_current_pytorch (dsaddsaf @ ~80.96% local).
 * Bar: 82.9583% (+0.02).
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v18",
      script: "/root/OpenRobot/run_fine_tune_v18.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v18_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v18_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
        XLA_PYTHON_CLIENT_PREALLOCATE: "false",
        JAX_PLATFORMS: "cpu",
      },
    },
    {
      name: "auto_eval_v18",
      script: "/root/OpenRobot/auto_eval_v18.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v18_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v18_watcher.log",
      merge_logs: true,
      time: false,
      env: {
        REAL_EVAL_WORKERS_PER_GPU: "20",
        REAL_EVAL_MAX_BATCH: "1",
        REAL_EVAL_TORCH_COMPILE: "1",
        V18_KING_SCORE: "0.809583",
        V18_MIN_OBJECT_SWAP: "0.90",
        V18_MIN_SPATIAL_SWAP: "0.75",
      },
    },
  ],
};
