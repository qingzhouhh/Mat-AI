@echo off
chcp 65001 >nul
echo ============================================
echo  SSH 隧道：本地 8081 -^> 云端 127.0.0.1:8080
echo ============================================
echo.
echo 用法：把下面一行里的 user@IP 换成你的云服务器，
echo       在本机执行（需要本机有 ssh 客户端，Win10+ 自带）：
echo.
echo   ssh -N -L 8081:127.0.0.1:8080 user@你的云服务器IP
echo.
echo 若用指定密钥：
echo   ssh -N -L 8081:127.0.0.1:8080 -i %USERPROFILE%\.ssh\你的密钥 user@IP
echo.
echo 保持此窗口开着即为隧道通畅；Ctrl+C 断开。
echo 隧道建好后，另开一个窗口运行 cloud\use_cloud.bat。
echo.
ssh -N -L 8081:127.0.0.1:8080 %*
pause
