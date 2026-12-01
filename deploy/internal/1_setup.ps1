<#
.SYNOPSIS
    Prepares the project on this machine in one click: everything a developer
    needs to work on the app and to run it.

.DESCRIPTION
    Five steps, each left alone when it is already done. The first failure
    stops the run (deploy\1_setup.bat keeps the window open), so nothing
    half-made is handed to the next step:

      1. python\                 the embedded runtime (build_runtime.ps1)
      2. engine\llamacpp         the pinned llama.cpp (fetch_llamacpp.ps1)
      3. engine\models           the embedding model (fetch_bge.ps1) and the
                                 chat model (fetch_chat_model.ps1)
      4. data\sessions.sqlite    the example chats, where no chat list exists
         data\example_audit.jsonl  their logs for /admin, on every run
      5. data\index              the embedding index

    A fresh machine downloads about 5 GB. The guideline PDFs are NOT part of
    it (owner decision): a developer's app links them to the Ministry's site,
    the zip build downloads them for the doctor's archive.

    Runs in the built-in Windows PowerShell 5.1 (a clean Windows has neither
    pwsh nor Python), so this file stays pure ASCII. start-stop.bat only
    starts and stops the app: all downloading and preparing lives here.

.PARAMETER IndexUrl
    Passed to the runtime step: the package indexes to try, in order.
.PARAMETER Force
    Passed to the runtime step: rebuild python\ from scratch.

.EXAMPLE
    deploy\1_setup.bat
    # Double-click: prepares the project, or reports every step as already done.
#>
[CmdletBinding()]
param(
    [string[]]$IndexUrl,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Here = $PSScriptRoot
$RepoRoot = (Resolve-Path (Join-Path $Here '..\..')).Path
$PowerShell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$PythonExe = Join-Path $RepoRoot 'python\python.exe'

function Stop-OnFailure {
    param([string]$Name)
    throw "Step '$Name' failed (exit code $LASTEXITCODE). Read the lines above; the steps after it were not run."
}

function Invoke-Step {
    # one internal script per child process: a script's own `exit` ends that
    # process only, and its exit code says whether the step is done
    param([string]$Name, [string]$Script, [string[]]$StepArgs = @())
    Write-Host ""
    Write-Host "=== $Name"
    & $PowerShell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Here $Script) @StepArgs
    if ($LASTEXITCODE -ne 0) { Stop-OnFailure $Name }
}

function Invoke-Python {
    param([string]$Name, [string[]]$StepArgs)
    Write-Host ""
    Write-Host "=== $Name"
    & $PythonExe @StepArgs
    if ($LASTEXITCODE -ne 0) { Stop-OnFailure $Name }
}

Write-Host "Project: $RepoRoot"

# --- 1-3. the runtime, the engine, the models ---------------------------------
$RuntimeArgs = @()
if ($IndexUrl) { $RuntimeArgs = @('-IndexUrl', ($IndexUrl -join ',')) }
if ($Force) { $RuntimeArgs += '-Force' }
Invoke-Step 'python\ (the embedded runtime)' 'build_runtime.ps1' $RuntimeArgs
Invoke-Step 'engine\llamacpp (the engine)' 'fetch_llamacpp.ps1'
Invoke-Step 'engine\models (the embedding model)' 'fetch_bge.ps1'
Invoke-Step 'engine\models (the chat model)' 'fetch_chat_model.ps1'

# --- 4. the example chats ------------------------------------------------------
# The six example conversations (docs\example_chats) are what a fresh chat
# list opens on - the doctor's archive carries the same list. An existing
# chat list is never touched. Their logs (docs\example_chats\*.audit.jsonl)
# are gathered into data\example_audit.jsonl for /admin on every run: the
# file is made of the sources alone, so rewriting it touches nothing else.
$Sessions = Join-Path $RepoRoot 'data\sessions.sqlite'
if (Test-Path -LiteralPath $Sessions) {
    Write-Host ""
    Write-Host "=== data\sessions.sqlite (the example chats)"
    Write-Host "A chat list already exists at data\sessions.sqlite - left alone."
} else {
    Invoke-Python 'data\sessions.sqlite (the example chats)' @(
        '-I', (Join-Path $Here 'scripts\example_chats.py'), 'build', '--out', $Sessions)
}
$ExampleAudit = Join-Path $RepoRoot 'data\example_audit.jsonl'
Invoke-Python 'data\example_audit.jsonl (the logs of the example chats)' @(
    '-I', (Join-Path $Here 'scripts\example_chats.py'), 'audit', '--out', $ExampleAudit)

# --- 5. the embedding index ----------------------------------------------------
# starts an embedding server of its own only when none is up, builds, and
# stops what it started: a running stack is never touched
Invoke-Python 'data\index (the embedding index)' @(
    '-m', 'medassistant.launcher', '--build-index')

Write-Host ""
Write-Host "Done. The project is ready: double-click start-stop.bat to run the app."
