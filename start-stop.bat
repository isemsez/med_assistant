@echo off
rem med_assistant portable entry point (policy-immune: plain cmd, no PowerShell)
rem Runs the stdlib-only launcher module against the embedded python runtime.
if not exist "%~dp0python\python.exe" (
    echo python\python.exe not found - the archive was extracted incompletely.
    echo Re-extract med_assistant.zip into a short path, e.g. C:\med_assistant.
    pause
    exit /b 1
)
rem The launcher owns the no-auto-close-on-error guarantee (2026-10-07) —
rem this guard only covers the "launcher itself never started" case.
call "%~dp0launcher\hide_coding_dirs.bat" >nul 2>&1
"%~dp0python\python.exe" -m medassistant.launcher %*
