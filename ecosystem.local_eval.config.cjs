/**
 * Local eval on 1× RTX 5090 32GB.
 * PyTorch compile forces max_batch=1, so we fill the GPU with 24 MuJoCo workers.
 */
const NODE_BIN = "/root/OpenRobot/node-v22.14.0-linux-x64/bin";
const PATH = `${NODE_BIN}:/root/.local/bin:/usr/local/bin:/usr/bin:/bin`;

module.exports = {
  apps: [
    {
      name: "openrobot-local-tester",
      cwd: "/root/OpenRobot/openrobot-local-tester",
      script: "/root/OpenRobot/openrobot-local-tester/main.py",
      interpreter: "/usr/bin/python3",
      instances: 1,
      exec_mode: "fork",
      autorestart: true,
      max_restarts: 20,
      min_uptime: "5s",
      watch: false,
      out_file: "/root/OpenRobot/logs/local_tester.out.log",
      error_file: "/root/OpenRobot/logs/local_tester.err.log",
      merge_logs: true,
      env: {
        PATH,
        PYTHONUNBUFFERED: "1",
        USE_REAL_EVAL: "1",
        REAL_EVAL_BENCHMARK: "libero_pro_custom_1",
        REAL_EVAL_TRIALS: "10",
        REAL_EVAL_GPUS: "0",
        REAL_EVAL_WORKERS_PER_GPU: "24",
        REAL_EVAL_SERVER_IMPL: "batched",
        REAL_EVAL_MAX_BATCH: "1",
        REAL_EVAL_SAVE_VIDEOS: "0",
        MUJOCO_GL: "egl",
        PYOPENGL_PLATFORM: "egl",
        LIBERO_CONFIG_PATH: "/root/.libero",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
        XLA_PYTHON_CLIENT_PREALLOCATE: "false",
        JAX_PLATFORMS: "cpu",
      },
    },
    {
      name: "eval_edward56_soup",
      cwd: "/root/OpenRobot",
      script: "/root/OpenRobot/run_edward56_soup_eval.py",
      interpreter: "/usr/bin/python3",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/eval_edward56_soup.log",
      error_file: "/root/OpenRobot/logs/eval_edward56_soup.log",
      merge_logs: true,
      env: {
        PATH,
        PYTHONUNBUFFERED: "1",
        REAL_EVAL_GPUS: "0",
        REAL_EVAL_WORKERS_PER_GPU: "24",
        REAL_EVAL_MAX_BATCH: "1",
        REAL_EVAL_SERVER_IMPL: "batched",
        REAL_EVAL_TRIALS: "10",
        MUJOCO_GL: "egl",
        PYOPENGL_PLATFORM: "egl",
        LIBERO_CONFIG_PATH: "/root/.libero",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
        XLA_PYTHON_CLIENT_PREALLOCATE: "false",
        JAX_PLATFORMS: "cpu",
      },
    },
  ],
};
