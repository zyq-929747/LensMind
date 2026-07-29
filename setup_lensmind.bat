@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo LensMind Windows 一键安装
echo.
set "SAMPLE_ARG="
set /p CREATE_SAMPLES=是否生成四张演示图片？(Y/N，默认 N): 
if /I "%CREATE_SAMPLES%"=="Y" set "SAMPLE_ARG=-CreateSamples"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_windows.ps1" %SAMPLE_ARG%
if errorlevel 1 (
    echo.
    echo 安装失败，请保留上方完整错误信息。
) else (
    echo.
    echo 安装完成，可以双击 start_lensmind.bat 启动。
)
pause

