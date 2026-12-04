@echo off
chcp 65001 >nul
cd /d "%~dp0"

where python >nul 2>nul
if %errorlevel% neq 0 (
  echo 未检测到 Python，请先安装 Python 3.10+。
  pause
  exit /b 1
)

python -c "import fastapi, uvicorn" >nul 2>nul
if %errorlevel% neq 0 (
  echo 首次启动：正在安装轻量化 Web 依赖 ^(fastapi, uvicorn^)...
  if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
  )
  .venv\Scripts\python.exe -m pip install -q fastapi uvicorn
  .venv\Scripts\python.exe run.py %*
  exit /b %errorlevel%
)

python run.py %*
