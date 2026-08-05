/**
 * PM2 ecosystem for Multimodal V3 deep fine-tune.
 *
 * Critical:
 *  - script is the Python trainer itself (not a bash wrapper that exits)
 *  - autorestart: false  -> no restart storm / CUDA OOM pile-up
 *  - instances: 1        -> exactly one GPU trainer
 */
module.exports = {
  apps: [
    {
      name: "run_deep_fine_tune",
      script: "/root/OpenRobot/fine_tune_and_push.py",
      interpreter: "/root/OpenRobot/local-venv/bin/python3",
      args: [
        "--epochs",
        "6000",
        "--lr",
        "8e-6",
        "--batch-size",
        "12",
        "--noise",
        "0.02",
        "--stretch",
        "0.05",
        "--rotate",
        "0.06",
        "--smoothness-beta",
        "0.05",
        "--save-dir",
        "/root/OpenRobot/tmp/pi05-challenger-build",
        "--checkpoint-epochs",
        "500",
        "--base-dir",
        "/root/OpenRobot/cache/pi05_valor_pytorch",
        "--hotkey-ss58",
        "5Hb34nL1v4vG9a1ahgUJ5j7rgTXTQzKhLm34A4X878g2F2T2",
        "--hf-user",
        "joseneto023dev",
      ],
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      out_file: "/root/OpenRobot/logs/deep_fine_tune.log",
      error_file: "/root/OpenRobot/logs/deep_fine_tune.log",
      merge_logs: true,
      time: false,
      env: {
        PYTHONUNBUFFERED: "1",
        PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
        HOTKEY_SS58: "5Hb34nL1v4vG9a1ahgUJ5j7rgTXTQzKhLm34A4X878g2F2T2",
        HF_USER: "joseneto023dev",
        HF_TOKEN: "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",
      },
    },
  ],
};
