@echo off
REM VisionForge automatic installer — Windows.
REM Double-click this file. It runs install-windows.ps1, which checks
REM Node.js and Python, installs what is missing, sets up VisionForge,
REM and starts it. Running it again just starts VisionForge.
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -NoProfile -File "%~dp0install-windows.ps1"
if errorlevel 1 (
  echo.
  echo The installer stopped with an error. See the messages above.
  pause
  exit /b 1
)
