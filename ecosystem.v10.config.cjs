/**
 * PM2 ecosystem for Fine_Tune_v10 — old-method from NEW king (74.86%).
 *
 * Base: tensor-tailor/pi05-Sp1twzSYiYbu converted to PyTorch.
 * Recipe: proven base→v2 (4000 ep, lr 5e-6, suite 10=3/goal=2/sp=1/obj=0.8).
 * auto_eval_v10 scores ONLY the final finished model.
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v10",
      script: "/root/OpenRobot/run_fine_tune_v10.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v10_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v10_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_v10",
      script: "/root/OpenRobot/auto_eval_v10.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v10_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v10_watcher.log",
      merge_logs: true,
      time: false,
    },
  ],
};
