/**
 * PM2 ecosystem for hybrid REAL-pipeline fine-tune (weak-suite focus).
 *
 * Continues from Fine_Tune_v4 (71.92% local) using openpi PI0Pytorch + full
 * physical-intelligence/libero dataset with language conditioning.
 * Heavy oversampling on libero_10 / libero_goal / libero_spatial (helps
 * spatial_swap) — the suites that blocked king+0.02.
 *
 * Critical:
 *  - autorestart: false on both (no restart storm / double GPU OOM)
 *  - auto_eval waits for trainer exit before ANY eval (single 32GB GPU)
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_real_v1",
      script: "/root/OpenRobot/fine_tune_real_v1.py",
      interpreter: "/root/OpenRobot/openroboto-evaluation/third_party/openpi/.venv/bin/python",
      interpreter_args: "-u",
      args: [
        "--steps", "2800",
        "--batch-size", "24",
        "--warmup-steps", "150",
        "--lr", "1.5e-5",
        "--num-workers", "4",
        "--checkpoint-steps", "700",
        "--base-dir", "/root/OpenRobot/tmp/pi05-challenger-v4",
        "--checkpoint-dir", "/root/OpenRobot/tmp/robot_train_real_v2",
        "--save-dir", "/root/OpenRobot/tmp/pi05-challenger-v5",
        "--suite-weights", "libero_10=4.5,libero_goal=3.5,libero_spatial=2.0,libero_object=0.5",
        "--log-interval", "25",
      ],
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_real_v2_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_real_v2_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        HF_HUB_DISABLE_XET: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_real_v1",
      script: "/root/OpenRobot/auto_eval_real_v1.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_real_v2_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_real_v2_watcher.log",
      merge_logs: true,
      time: false,
      env: {
        CKPT_DIR: "/root/OpenRobot/tmp/robot_train_real_v2",
        FINAL_DIR: "/root/OpenRobot/tmp/pi05-challenger-v5",
        EVALUATED_FILE: "/root/OpenRobot/tmp/auto_eval_real_v2_evaluated.txt",
        BEST_FILE: "/root/OpenRobot/tmp/best_checkpoint_real_v2.json",
        // Wait for training to exit — full-speed eval (max_batch=1 like the
        // 71.79% reference run) once the GPU is free.
        REAL_EVAL_MAX_BATCH: "1",
        REAL_EVAL_WORKERS_PER_GPU: "10",
        REAL_EVAL_TORCH_COMPILE: "1",
      },
    },
  ],
};
