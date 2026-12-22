@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo ============================================
echo  切回本地 demo 模式（Qwen3-4B @ 8080）
echo ============================================
echo.
set MAT_AI_BASE_URL=
set MAT_AI_MODEL=
set MAT_AI_TIMEOUT=
echo 环境变量已清除（仅当前窗口有效）。
echo 前置条件：先双击根目录 start-server.bat 启动本地 4B。
echo.
echo 验证：python scripts\demo_cli.py
cmd /k
