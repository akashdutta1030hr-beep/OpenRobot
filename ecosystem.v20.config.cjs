/**
 * Fine_Tune_v20 — Spatial-Focused Prompt Suffix Noise fine-tuning.
 * Oversamples spatial and object suites to perfect precision on double-weighted swap tasks.
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v20",
      script: "/root/OpenRobot/run_fine_tune_v20.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v20_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v20_run.log",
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
      name: "auto_eval_v20",
      script: "/root/OpenRobot/auto_eval_v20.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v20_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v20_watcher.log",
      merge_logs: true,
      time: false,
      env: {
        REAL_EVAL_WORKERS_PER_GPU: "20",
        REAL_EVAL_MAX_BATCH: "1",
        REAL_EVAL_TORCH_COMPILE: "1",
        V20_KING_SCORE: "0.809583",
        V20_MIN_OBJECT_SWAP: "0.90",
        V20_MIN_SPATIAL_SWAP: "0.75",
      },
    },
  ],
};
