/**
 * PM2 ecosystem for the "old method" v4 continuation run.
 *
 * fine_tune_v4: wait_and_start_v4.sh polls until fine_tune_real_v1.py (and any
 *   eval server) has fully released the GPU, then execs into
 *   fine_tune_and_push.py so PM2 tracks the real training PID. Continues from
 *   pi05-challenger-v2 (71.79% real score) with heavier oversampling on
 *   libero_10 / libero_goal (the weakest suites) and more total epochs.
 *
 * auto_eval_v4: watches tmp/robot_train_vla_miner_v4/epoch_* + the final
 *   tmp/pi05-challenger-v4 dir, real-evals each new checkpoint once training
 *   has released the GPU, and tracks the best-scoring checkpoint so far.
 *
 * Both autorestart:false -> a clean "watcher finished" exit is a successful
 * terminal state, not a crash to restart.
 */
module.exports = {
  apps: [
    {
      name: "fine_tune_v4",
      script: "/root/OpenRobot/wait_and_start_v4.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/fine_tune_v4_run.log",
      error_file: "/root/OpenRobot/logs/fine_tune_v4_run.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
      },
    },
    {
      name: "auto_eval_v4",
      script: "/root/OpenRobot/auto_eval_v4.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/auto_eval_v4_watcher.log",
      error_file: "/root/OpenRobot/logs/auto_eval_v4_watcher.log",
      merge_logs: true,
      time: false,
    },
  ],
};
