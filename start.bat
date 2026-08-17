@echo off
title 通用数学建模平台
cd /d "%~dp0"

echo ============================================
echo   通用数学建模平台 · 一键启动
echo ============================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 Python。
    echo   请先安装 Python 3.10 或更高版本：https://www.python.org/downloads/
    echo   安装时务必勾选 "Add Python to PATH"。
    pause
    exit /b 1
)

echo [1/2] 检查依赖...
python -c "import modeling, numpy, scipy, sympy, pandas, matplotlib" >nul 2>nul
if errorlevel 1 (
    echo       首次运行：正在安装依赖（numpy scipy sympy pandas matplotlib statsmodels ...）
    echo       可能需要几分钟，请耐心等待...
    python -m pip install -e ".[stats]" 1>nul 2>nul
    if errorlevel 1 (
        echo [错误] 依赖安装失败。请手动执行: pip install -e ".[stats]"
        pause
        exit /b 1
    )
    echo       依赖安装完成。
)

echo [2/2] 启动服务：http://127.0.0.1:8000/
echo       按 Ctrl+C 停止服务；关闭本窗口也会停止服务。
echo.

REM 服务就绪后自动打开浏览器（延迟 3 秒）
start "" cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8000/"
python web_app.py --host 127.0.0.1 --port 8000

echo.
echo 服务已停止。
pause
