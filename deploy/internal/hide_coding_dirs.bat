@echo off
rem Idempotent: hide everything except start-stop.bat, README.txt and the
rem video presentation, so the doctor gets a one-click folder. The archive
rem already carries the Hidden attribute; this repeats it for whatever an
rem unpacking tool dropped.
rem Covers launcher, data, engine (llama.cpp and the models), python,
rem medassistant, logs - dist-manifest.json and LICENSE too; logs exists only
rem after the first run. Safe to run repeatedly.
rem Invoked by start-stop.bat on every run.
pushd "%~dp0.."
for %%D in (python engine medassistant data launcher logs) do attrib +h "%%D" /d 2>nul
for %%F in (dist-manifest.json LICENSE) do attrib +h "%%F" 2>nul
popd
