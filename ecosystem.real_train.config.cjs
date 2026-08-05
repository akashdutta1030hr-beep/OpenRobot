/**
 * PM2 ecosystem for the hybrid REAL-pipeline fine-tune (fine_tune_real_v1.py)
 * and its checkpoint auto-eval-gating watcher (auto_eval_real_v1.sh).
 *
 * Critical:
 *  - fine_tune_real_v1: autorestart false -> a crash should NOT silently
 *    restart training from the base checkpoint again (loses all progress
 *    and risks a restart storm on the GPU). If it crashes, investigate the
 *    log and relaunch manually with pm2.
 *  - auto_eval_real_v1: autorestart false too -> this watcher exits on
 *    purpose once training is done and every checkpoint has been scored;
 *    that's a successful terminal state, not a crash.
 *  - Single GPU: the watcher internally waits for fine_tune_real_v1.py to
 *    fully exit before running ANY eval (intermediate or final) - running
 *    an eval server alongside an active training step OOMs both.
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_real_v1",
      script: "/root/OpenRobot/fine_tune_real_v1.py",
      interpreter: "/root/OpenRobot/openroboto-evaluation/third_party/openpi/.venv/bin/python",
      interpreter_args: "-u",
      args: [
        "--steps", "9000",
        "--batch-size", "24",
        "--warmup-steps", "450",
        "--lr", "2e-5",
        "--num-workers", "4",
        "--checkpoint-steps", "1500",
        "--checkpoint-dir", "/root/OpenRobot/tmp/robot_train_real_v1",
        "--save-dir", "/root/OpenRobot/tmp/pi05-challenger-v3",
        "--log-interval", "25",
      ],
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_real_v1_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_real_v1_run.log",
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
      out_file: "/root/OpenRobot/logs/auto_eval_real_v1_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_real_v1_watcher.log",
      merge_logs: true,
      time: false,
    },
  ],
};
