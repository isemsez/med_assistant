@echo off
rem med_assistant setup in one click: prepares the project on this machine for
rem development and for running the app: python\, the engine, both models, the
rem example chats and the search index. Safe to run again: what is already there
rem is left alone. A fresh machine downloads about 5 GB.
rem The work is in internal\1_setup.ps1; it is run in the built-in Windows PowerShell with script execution allowed for this process only, and the window stays open so the result can be read.
rem Arguments are passed through.
setlocal
set "SCRIPT=%~dp0"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%internal\1_setup.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo Finished.) else echo FAILED with exit code %RC%. Read the lines above.
pause
exit /b %RC%
