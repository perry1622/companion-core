#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "未找到 python3。如果是手机使用，无需安装 Python，直接用浏览器打开 docs/index.html 或在线页即可！"
  exit 1
fi

# Zero third-party dependencies required: run.py uses FastAPI if present, else pure Python stdlib!
exec "$PYTHON_BIN" run.py "$@"
