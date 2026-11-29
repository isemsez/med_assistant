@echo off
rem med_assistant engine in one click:
rem the pinned llama.cpp build that runs the models, into engine\llamacpp.
rem The work is in internal\fetch_llamacpp.ps1; it is run in the built-in Windows PowerShell with script execution allowed for this process only, and the window stays open so the result can be read.
rem Arguments are passed through.
setlocal
set "SCRIPT=%~dp0"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%internal\fetch_llamacpp.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo Finished.) else echo FAILED with exit code %RC%. Read the lines above.
pause
exit /b %RC%
