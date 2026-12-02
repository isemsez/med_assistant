# Build the chat model (engine\models\medgemma1.5-4b-q4km-text-only.gguf) from
# Ollama's pinned MedGemma 1.5 4B download (chat-model-pin.txt next to this
# file): download, check against the digest, cut with
# scripts\make_chat_model.py (drop the vision part, add one metadata key,
# rename two word-list entries), check the result against the pin.
# Idempotent: a file that already matches the pin is left alone.
# Run by 1_setup.ps1 (the setup button deploy\1_setup.bat). Needs python\.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File deploy/internal/fetch_chat_model.ps1
#   powershell ... fetch_chat_model.ps1 -Force     # rebuild even if present
param([switch]$Force)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
try {
    [Net.ServicePointManager]::SecurityProtocol =
        [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch { }

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$PythonExe = Join-Path $RepoRoot 'python\python.exe'
if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "python\python.exe not found: the runtime step of deploy\1_setup.bat builds it."
}

function Read-Pin {
    param([string]$Path)
    $pin = @{}
    Get-Content -LiteralPath $Path | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith('#') -and $line -match '^([^=]+)=(.*)$') {
            $pin[$Matches[1].Trim()] = $Matches[2].Trim()
        }
    }
    foreach ($k in 'url', 'sha256', 'size', 'result_sha256', 'result_size', 'result_name') {
        if (-not $pin[$k]) { throw "pin file $Path is missing key '$k'" }
    }
    return $pin
}

function Get-Sha256 {
    param([string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLower()
}

function Get-Download {
    # Resumable download for the big file: a run that dies (network, reboot)
    # continues where it stopped instead of starting over. Prints progress
    # every 10 seconds - the console must not look hung for minutes.
    param([string]$Url, [string]$OutFile, [int64]$Total)
    $have = if (Test-Path -LiteralPath $OutFile) { (Get-Item -LiteralPath $OutFile).Length } else { 0 }
    $request = [Net.HttpWebRequest]::Create($Url)
    $request.UserAgent = 'med_assistant-setup'
    $request.ReadWriteTimeout = 120000
    if ($have -gt 0) { $request.Headers.Add('Range', "bytes=$have-") }
    $response = $request.GetResponse()
    try {
        $append = ($have -gt 0 -and $response.StatusCode -eq [Net.HttpStatusCode]::PartialContent)
        $mode = if ($append) { [IO.FileMode]::Append } else { [IO.FileMode]::Create }
        if (-not $append) { $have = 0 }
        $stream = $response.GetResponseStream()
        $buffer = New-Object byte[] (4MB)
        $file = [IO.File]::Open($OutFile, $mode, [IO.FileAccess]::Write)
        $clock = [Diagnostics.Stopwatch]::StartNew()
        try {
            while (($n = $stream.Read($buffer, 0, $buffer.Length)) -gt 0) {
                $file.Write($buffer, 0, $n)
                $have += $n
                if ($clock.Elapsed.TotalSeconds -ge 10) {
                    Write-Host ("  {0:N2} of {1:N2} GB" -f ($have / 1GB), ($Total / 1GB))
                    $clock.Restart()
                }
            }
        } finally {
            $file.Close()
            $stream.Close()
        }
    } finally {
        $response.Close()
    }
}

$PinFile = Join-Path $PSScriptRoot 'chat-model-pin.txt'
$pin = Read-Pin $PinFile
$Target = Join-Path $RepoRoot ('engine\models\' + $pin.result_name)

# --- idempotency ---------------------------------------------------------------
if ((Test-Path -LiteralPath $Target) -and -not $Force) {
    Write-Host "Checking the chat model against the pin (sha256 of 2.5 GB, about half a minute)..."
    if ((Get-Sha256 $Target) -eq $pin.result_sha256) {
        Write-Host "engine\models\$($pin.result_name) already matches the pin - nothing to do."
        exit 0
    }
    Write-Warning "engine\models\$($pin.result_name) does not match the pin - rebuilding it."
}

$TempRoot = Join-Path $env:TEMP 'med_assistant\chat_model'
New-Item -ItemType Directory -Force -Path $TempRoot | Out-Null
$Blob = Join-Path $TempRoot 'download.gguf'

# --- download + digest ---------------------------------------------------------
if ((Test-Path -LiteralPath $Blob) -and ((Get-Item -LiteralPath $Blob).Length -eq [int64]$pin.size)) {
    Write-Host "Reusing the previous download $Blob"
} else {
    Write-Host "Downloading the MedGemma 1.5 4B file from Ollama (3.3 GB)..."
    try {
        Get-Download -Url $pin.url -OutFile $Blob -Total ([int64]$pin.size)
    } catch {
        throw "the download failed ($($_.Exception.Message)). What arrived is kept at '$Blob': run the setup again to continue it."
    }
}
$blobHash = Get-Sha256 $Blob
if ($blobHash -ne $pin.sha256) {
    Remove-Item -LiteralPath $Blob -Force
    throw "the download failed pin verification: got sha256 $blobHash, the pin expects $($pin.sha256). The bad download was deleted; run the setup again."
}
Write-Host "Download verified (sha256 = the pinned digest)."

# --- build + result check ------------------------------------------------------
$Built = $Target + '.tmp'
Remove-Item -LiteralPath $Built -Force -ErrorAction SilentlyContinue
Write-Host "Building the text-only model (about a minute)..."
& $PythonExe -I (Join-Path $PSScriptRoot 'scripts\make_chat_model.py') --src $Blob --out $Built
if ($LASTEXITCODE -ne 0) {
    Remove-Item -LiteralPath $Built -Force -ErrorAction SilentlyContinue
    throw "make_chat_model.py failed (exit code $LASTEXITCODE)."
}
$resultHash = Get-Sha256 $Built
if ($resultHash -ne $pin.result_sha256) {
    Remove-Item -LiteralPath $Built -Force
    throw "the built model failed pin verification: got sha256 $resultHash, the pin expects $($pin.result_sha256). The file was deleted."
}
Move-Item -LiteralPath $Built -Destination $Target -Force
Remove-Item -LiteralPath $TempRoot -Recurse -Force
Write-Host "Done: engine\models\$($pin.result_name) (sha256 verified against the pin)."
