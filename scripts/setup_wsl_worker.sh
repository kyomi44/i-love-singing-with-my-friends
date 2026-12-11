#!/usr/bin/env bash
# 1-command WSL2 (Ubuntu) / Linux GPU worker setup for deepcuts (e.g. RTX 2080 on Windows 10/11).
#
# Usage inside Ubuntu WSL2:
#   DEEPCUTS_WORKER_TOKEN="norae-2080" ./scripts/setup_wsl_worker.sh
#
# Installs system deps + uv, syncs CUDA PyTorch + RoFormer + Qwen3/CTC aligner extras,
# and optionally installs + starts a user-level systemd service on port 8787.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${DEEPCUTS_WORKER_PORT:-8787}"
TOKEN="${DEEPCUTS_WORKER_TOKEN:-}"

echo "==> [1/4] Checking NVIDIA GPU passthrough..."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found. Install the NVIDIA Game Ready/Studio driver on Windows first!"
fi

echo "==> [2/4] Installing system packages (ffmpeg, git, build-essential)..."
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq ffmpeg git build-essential curl
fi

echo "==> [3/4] Installing uv & syncing deepcuts GPU extras (separate + align + align-qwen)..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
UV_BIN="$(command -v uv)"

cd "$REPO_DIR"
"$UV_BIN" sync --extra separate --extra align --extra align-qwen

echo "==> [4/4] Configuring systemd auto-start service (deepcuts-worker.service)..."
if command -v systemctl >/dev/null 2>&1 && systemctl is-system-running >/dev/null 2>&1 || [ -d /run/systemd/system ]; then
  SERVICE_FILE="/etc/systemd/system/deepcuts-worker.service"
  sudo tee "$SERVICE_FILE" >/dev/null <<EOF
[Unit]
Description=deepcuts GPU Worker (RoFormer + Qwen3/CTC Forced Aligner)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$REPO_DIR
Environment="PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
Environment="DEEPCUTS_WORKER_TOKEN=$TOKEN"
ExecStart=$UV_BIN run deepcuts worker --host 0.0.0.0 --port $PORT
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

  sudo systemctl daemon-reload
  sudo systemctl enable --now deepcuts-worker.service
  echo ""
  echo "✓ deepcuts-worker.service is LIVE on 0.0.0.0:$PORT!"
  echo "  Logs:   sudo journalctl -u deepcuts-worker -f"
  echo "  Health: curl http://127.0.0.1:$PORT/health"
else
  echo ""
  echo "systemd is not enabled in /etc/wsl.conf yet — starting worker directly in foreground:"
  echo "(Tip: add '[boot]\nsystemd=true' to /etc/wsl.conf and run 'wsl --shutdown' in PowerShell for 24/7 auto-start.)"
  echo ""
  exec "$UV_BIN" run deepcuts worker --host 0.0.0.0 --port "$PORT"
fi
