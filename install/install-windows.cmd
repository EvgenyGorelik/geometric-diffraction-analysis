@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-windows.ps1"
set "exitCode=%ERRORLEVEL%"
if not "%exitCode%"=="0" echo Installation failed. See the error above.
pause
exit /b %exitCode%
