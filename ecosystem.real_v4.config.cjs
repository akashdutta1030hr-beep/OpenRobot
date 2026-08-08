/**
 * PM2 ecosystem for Fine_Tune_real_v4 — real LIBERO pipeline from v10 (76.0%).
 *
 * Train: 2500 steps, ckpt every 1250, batch 16 → ~16-18GB VRAM target.
 * Real-pipeline specialized: LR 8e-6, shares ~40/30/20/10 (10/goal/sp/obj)
 *   to lift libero_10+goal (language-conditioned) while protecting swap parents.
 * Eval: sequential after train exits — each step_* + final (~12GB each).
 * Concurrent train+eval is NOT supported on this single 32GB GPU.
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_real_v4",
      script: "/root/OpenRobot/run_fine_tune_real_v4.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_real_v4_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_real_v4_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        HF_HUB_DISABLE_XET: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_real_v4",
      script: "/root/OpenRobot/auto_eval_real_v4.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_real_v4_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_real_v4_watcher.log",
      merge_logs: true,
      time: false,
      env: {
        REAL_EVAL_MAX_BATCH: "1",
        REAL_EVAL_WORKERS_PER_GPU: "10",
        REAL_EVAL_TORCH_COMPILE: "1",
      },
    },
  ],
};
