@echo off
rem med_assistant deploy zip in one click: packs medassistant.zip, about 5.5 GB,
rem for the doctor's machine, from the prepared project tree. Downloads what only
rem the archive needs (the guideline PDFs and the video). Run deploy\1_setup.bat
rem first.
rem The work is in internal\2_build_deploy_zip.ps1; it is run in the built-in
rem Windows PowerShell with script execution allowed for this process only, and the
rem window stays open so the result can be read. Arguments are passed through.
setlocal
set "SCRIPT=%~dp0"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%internal\2_build_deploy_zip.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo Finished.) else echo FAILED with exit code %RC%. Read the lines above.
pause
exit /b %RC%
