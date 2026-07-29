@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在检查 LensMind 环境...
where conda >nul 2>nul
if errorlevel 1 (
    echo [失败] 未找到 conda，请先双击 setup_lensmind.bat 完成安装。
    pause
    exit /b 1
)
conda run --no-capture-output -n lensmind python scripts\check_environment.py
if errorlevel 1 (
    echo.
    echo [失败] 环境检查未通过，请重新运行 setup_lensmind.bat。
    pause
    exit /b 1
)
echo.
echo 启动后浏览器将自动打开 http://localhost:8501
echo 停止 LensMind 请在本窗口按 Ctrl+C。
conda run --no-capture-output -n lensmind python -m streamlit run app.py --server.headless=false --browser.gatherUsageStats=false
if errorlevel 1 (
    echo.
    echo [失败] LensMind 运行异常，请保留上方错误信息。
    pause
)

