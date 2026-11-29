@echo off
rem med_assistant deploy zip in one click: packs medassistant.zip, about 5.5 GB,
rem from the full project tree. The work is in internal\2_build_deploy_zip.ps1 and
rem needs PowerShell 7, command pwsh: the one step that does not run in the built-in
rem Windows PowerShell. The window stays open so the result can be read. Arguments
rem are passed through.
setlocal
set "SCRIPT=%~dp0"
where pwsh.exe >nul 2>nul
if errorlevel 1 goto no_pwsh
pwsh.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%internal\2_build_deploy_zip.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo Finished.) else echo FAILED with exit code %RC%. Read the lines above.
pause
exit /b %RC%

:no_pwsh
echo PowerShell 7 is not installed on this machine, and packing the zip needs it.
echo It is the only step that does not run in the built-in Windows PowerShell.
echo Install PowerShell 7, or run this step on the machine where the project is built.
echo.
pause
exit /b 1
