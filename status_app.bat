@echo off
REM Menu Curator - double-click to see whether the app (and Ollama) is up.
title Menu Curator - Status
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\app_control.ps1" -Action status
echo.
pause
