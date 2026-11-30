@echo off
rem Idempotent: re-hide everything except start-stop.bat, README.txt and
rem the video presentation after unpacking so Explorer extracts give the
rem doctor a one-click folder.
rem Covers launcher, data, engine (llama.cpp and the models), python,
rem medassistant, logs - dist-manifest.json too; logs exists only after the
rem first run. Safe to run repeatedly.
rem Invoked by start-stop.bat on every run.
pushd "%~dp0.."
for %%D in (python engine medassistant data launcher logs) do attrib +h "%%D" /d 2>nul
for %%F in (dist-manifest.json) do attrib +h "%%F" 2>nul
popd
