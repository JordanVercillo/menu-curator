@echo off
REM Menu Curator - double-click to START the Streamlit app (detached) and open it.
REM Safe to run twice: it will not launch a second copy of a running app.
title Menu Curator - Start
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\app_control.ps1" -Action start
echo.
pause
