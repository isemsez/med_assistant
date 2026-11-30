@echo off
rem med_assistant portable entry point (policy-immune: plain cmd, no PowerShell)
rem Runs the stdlib-only launcher module against the embedded python runtime.
rem Only starts and stops the app: whatever is missing is named in one line,
rem never downloaded (owner decision).
rem Without python\python.exe there is no Python to word the message. The
rem doctor's Russian line is printed from launcher\not_ready.txt (it ships in
rem the archive); a development checkout gets the English one.
if not exist "%~dp0python\python.exe" (
    if exist "%~dp0launcher\not_ready.txt" (
        chcp 65001 >nul
        type "%~dp0launcher\not_ready.txt"
    ) else (
        echo python\python.exe not found: run deploy\1_setup.bat first.
    )
    pause
    exit /b 1
)
rem The launcher owns the no-auto-close-on-error guarantee ;
rem this guard only covers the "launcher itself never started" case.
call "%~dp0launcher\hide_coding_dirs.bat" >nul 2>&1
"%~dp0python\python.exe" -m medassistant.launcher %*
