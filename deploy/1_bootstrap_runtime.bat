@echo off
rem med_assistant runtime in one click: the embedded python\ that the deploy
rem zip ships. The work is in 1_bootstrap_runtime.ps1 next to this file; it is
rem run in the built-in Windows PowerShell with script execution allowed for
rem this process only, and the window stays open so the result can be read.
rem Arguments are passed through (for example -Target or -Force).
setlocal
set "SCRIPT=%~dp0"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%1_bootstrap_runtime.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo Finished.) else echo FAILED with exit code %RC%. Read the lines above.
pause
exit /b %RC%
