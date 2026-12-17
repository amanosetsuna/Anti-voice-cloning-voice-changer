#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${ROOT_DIR}"

if [ ! -d ".venv" ]; then
  echo "未找到 .venv 虚拟环境，请先执行: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

echo "正在启动 VoiceChanger2 控制台: http://127.0.0.1:8765"
exec "${ROOT_DIR}/.venv/bin/uvicorn" backend.main:app --host 127.0.0.1 --port 8765
