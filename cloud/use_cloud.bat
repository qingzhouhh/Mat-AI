@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo ============================================
echo  切换到云端开发模式（Qwen3-14B @ SSH隧道8081）
echo ============================================
echo.
echo 前置条件：先在另一个窗口建好 SSH 隧道：
echo   ssh -N -L 8081:127.0.0.1:8080 user@云服务器IP
echo.
set MAT_AI_BASE_URL=http://127.0.0.1:8081
set MAT_AI_MODEL=qwen3-14b-q4_k_m
set MAT_AI_TIMEOUT=600
echo 环境变量已设置（仅当前窗口有效）：
echo   MAT_AI_BASE_URL=%MAT_AI_BASE_URL%
echo   MAT_AI_MODEL=%MAT_AI_MODEL%
echo.
echo 验证：python scripts\demo_cli.py
cmd /k
