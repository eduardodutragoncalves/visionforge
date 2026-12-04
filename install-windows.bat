@echo off
setlocal
rem This bypass applies only to this child PowerShell process, not the device policy.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-windows.ps1" %*
set "installerExit=%errorlevel%"
if not "%installerExit%"=="0" if "%~1"=="" pause
exit /b %installerExit%
