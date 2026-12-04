#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "未找到 python3，请先安装 Python 3.10+。"
  exit 1
fi

if ! "$PYTHON_BIN" -c "import fastapi, uvicorn" >/dev/null 2>&1; then
  echo "首次启动：正在安装轻量化 Web 依赖 (fastapi, uvicorn)..."
  if [ ! -d ".venv" ]; then
    "$PYTHON_BIN" -m venv .venv
  fi
  PYTHON_BIN=".venv/bin/python"
  "$PYTHON_BIN" -m pip install -q fastapi uvicorn
fi

exec "$PYTHON_BIN" run.py "$@"
