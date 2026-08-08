/**
 * PM2 ecosystem for Fine_Tune_real_v3 — 6h real openpi pipeline from v6.
 *
 * Goal: maximize chance of beating ~71% / approaching mid-70s–76% within ~6h.
 *
 * Design (learned from old-method plateau + prior real_v2):
 *  - Base: Fine_Tune_v6 (best weights)
 *  - Larger batch (30) to use ~full 32GB and more samples/hour than bs24/~20GB
 *  - ~3400 steps ≈ ~6h wall at measured ~6.4s/step (bs30)
 *  - Gentler LR than real_v2 (8e-6 vs 1.5e-5) so we don't wipe v6
 *  - Balanced suite weights (protect object / object_swap)
 *  - auto_eval_real_v3 scores ONLY the final model (no mid-checkpoint evals)
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_real_v3",
      script: "/root/OpenRobot/fine_tune_real_v1.py",
      interpreter: "/root/OpenRobot/openroboto-evaluation/third_party/openpi/.venv/bin/python",
      interpreter_args: "-u",
      args: [
        "--steps", "3400",
        "--batch-size", "30",
        "--warmup-steps", "200",
        "--lr", "8e-6",
        "--num-workers", "6",
        "--checkpoint-steps", "1700",
        "--base-dir", "/root/OpenRobot/tmp/pi05-challenger-v6",
        "--checkpoint-dir", "/root/OpenRobot/tmp/robot_train_real_v3",
        "--save-dir", "/root/OpenRobot/tmp/pi05-challenger-v9",
        "--suite-weights", "libero_10=3.5,libero_goal=2.5,libero_spatial=1.8,libero_object=1.0",
        "--log-interval", "25",
      ],
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_real_v3_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_real_v3_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        HF_HUB_DISABLE_XET: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_real_v3",
      script: "/root/OpenRobot/auto_eval_real_v3.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_real_v3_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_real_v3_watcher.log",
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
