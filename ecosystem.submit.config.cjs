/**
 * PM2 ecosystem for OpenRoboto on-chain submit (upload → burn → announce).
 *
 * Critical:
 *  - script is submit.sh itself (foreground; ends with exec rt.py)
 *  - autorestart: false  -> never restart-burn TAO in a loop
 *  - instances: 1
 *
 * Start with:
 *   bash /root/OpenRobot/start_pm2_submit.sh
 */
module.exports = {
  apps: [
    {
      name: "openrobot-submit",
      script: "/root/OpenRobot/submit.sh",
      interpreter: "bash",
      cwd: "/root/OpenRobot",
      instances: 1,
      exec_mode: "fork",
      autorestart: false,
      max_restarts: 0,
      watch: false,
      kill_timeout: 120000,
      out_file: "/root/OpenRobot/logs/submit.log",
      error_file: "/root/OpenRobot/logs/submit.log",
      merge_logs: true,
      time: true,
      env: {
        PYTHONUNBUFFERED: "1",
        HF_HUB_DISABLE_PROGRESS_BARS: "1",
        MODEL_DIR: "/root/OpenRobot/tmp/pi05-challenger-build",
        ROUND: "1",
        MINER_CONFIG: "/root/OpenRobot/miner.yaml",
        HF_USER: "joseneto023dev",
        // Set via submit.env / process env — do not hardcode tokens
        HF_TOKEN: process.env.HF_TOKEN || "",
        HOTKEY_SS58: "5GbMw1L3y1zPhHKNgd8bsmnVhCKbqDPp5nr86YM1X5xNCoQZ",
        COLDKEY: "ai",
        HOTKEY_NAME: "aiu22",
        FORCE_SUBMIT: "1",
        SKIP_EVAL_GATE: "0",
        // WALLET_PASSWORD: set in submit.env if wallet is encrypted
      },
    },
  ],
};
