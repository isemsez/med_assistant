@echo off
rem med_assistant portable entry point (policy-immune: plain cmd, no PowerShell)
rem Runs the stdlib-only launcher module against the embedded python runtime.
rem Only starts and stops the app: whatever is missing is named in one line,
rem never downloaded (owner decision).
rem Without python\python.exe there is no Python to word the message. The
rem doctor's Russian line is printed from launcher\not_ready.txt (it ships in
rem the archive); a development checkout gets the English one.
rem It is a file, not an echo line. cmd reads a .bat line by line in the
rem console's code page, so Russian text inside it needs a chcp 65001 on the
rem line before it, and that chcp loses the next line where the console is
rem already 65001.
if not exist "%~dp0python\python.exe" goto :notready
rem The launcher owns the no-auto-close-on-error guarantee ;
rem this guard only covers the "launcher itself never started" case.
call "%~dp0launcher\hide_coding_dirs.bat" >nul 2>&1
"%~dp0python\python.exe" -m medassistant.launcher %*
exit /b %errorlevel%

:notready
rem The code page is switched on a line of its own, before the type. cmd
rem fixes the code page when it reads a line, and a block is one line: a
rem chcp inside the block never reaches the type next to it, and the Russian
rem text came out garbled on a Russian Windows (console code page 866).
if exist "%~dp0launcher\not_ready.txt" for /f "tokens=2 delims=:." %%c in ('chcp') do set "_cp=%%c"
if exist "%~dp0launcher\not_ready.txt" chcp 65001 >nul
if exist "%~dp0launcher\not_ready.txt" type "%~dp0launcher\not_ready.txt"
if not exist "%~dp0launcher\not_ready.txt" echo python\python.exe not found: run deploy\1_setup.bat first.
rem The console's own code page is put back before the pause: the prompt then
rem comes in the system's language, and a window this was typed into is left
rem as it was.
if exist "%~dp0launcher\not_ready.txt" chcp %_cp% >nul
pause
exit /b 1
