@echo off
rem med_assistant runtime in one click:
rem the embedded python\ that the deploy zip ships.
rem The work is in internal\1_bootstrap_runtime.ps1; it is run in the built-in Windows PowerShell with script execution allowed for this process only, and the window stays open so the result can be read.
rem Arguments are passed through.
setlocal
set "SCRIPT=%~dp0"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%internal\1_bootstrap_runtime.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo Finished.) else echo FAILED with exit code %RC%. Read the lines above.
pause
exit /b %RC%
