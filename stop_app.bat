@echo off
REM Menu Curator - double-click to STOP the Streamlit app running on port 8501.
title Menu Curator - Stop
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\app_control.ps1" -Action stop
echo.
pause
