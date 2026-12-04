@echo off
chcp 65001 >nul
cd /d "%~dp0"

where python >nul 2>nul
if %errorlevel% neq 0 (
  echo 未检测到 Python。你也可以直接双击 docs\index.html 在浏览器中纯前端打开使用！
  pause
  exit /b 1
)

python run.py %*
