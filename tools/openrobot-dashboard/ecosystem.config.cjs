const path = require("path");
const os = require("os");

const root = __dirname;
const backend = path.join(root, "backend");
const frontend = path.join(root, "frontend");
const localBin = path.join(os.homedir(), ".local", "bin");
const nodeBin =
  process.env.OR_DASH_NODE ||
  [
    path.join(os.homedir(), ".local", "node-v22.12.0-linux-x64", "bin", "node"),
    "/usr/bin/node",
  ].find((p) => {
    try {
      return require("fs").existsSync(p);
    } catch {
      return false;
    }
  }) || "node";

const API_HOST = process.env.OR_DASH_API_HOST || "127.0.0.1";
const API_PORT = process.env.OR_DASH_API_PORT || "8897";
const UI_HOST = process.env.OR_DASH_UI_HOST || "127.0.0.1";
const UI_PORT = process.env.OR_DASH_UI_PORT || "5297";

module.exports = {
  apps: [
    {
      name: "openrobot-dashboard-api",
      cwd: backend,
      script: "python3",
      args: `-m uvicorn main:app --host ${API_HOST} --port ${API_PORT}`,
      interpreter: "none",
      autorestart: true,
      max_restarts: 20,
      min_uptime: "5s",
      env: {
        PATH: `${localBin}:${process.env.PATH || ""}`,
        OR_DASH_UPSTREAM_BASE:
          process.env.OR_DASH_UPSTREAM_BASE || "https://api.openroboto.ai",
        OR_DASH_CACHE_TTL_SECONDS: process.env.OR_DASH_CACHE_TTL_SECONDS || "20",
      },
    },
    {
      name: "openrobot-dashboard-ui",
      cwd: frontend,
      script: path.join(frontend, "node_modules/vite/bin/vite.js"),
      args: `--host ${UI_HOST} --port ${UI_PORT}`,
      interpreter: nodeBin,
      autorestart: true,
      max_restarts: 20,
      min_uptime: "5s",
    },
  ],
};
