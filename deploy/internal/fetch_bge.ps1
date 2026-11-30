# Fetch the pinned bge-m3 F16 GGUF (bge-pin.txt next to this file) into
# <repo>\engine\models. Idempotent: skips the download when the file already
# matches the pin hash. Run by 1_setup.ps1 (the setup button deploy\1_setup.bat).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File deploy/internal/fetch_bge.ps1            # -> engine\models\bge-m3-f16.gguf
#   powershell -NoProfile -ExecutionPolicy Bypass -File deploy/internal/fetch_bge.ps1 -Force     # re-download even if present
[CmdletBinding()]
param([switch]$Force)

$ErrorActionPreference = 'Stop'
# no progress bar: it slows Invoke-WebRequest in Windows PowerShell 5.1 several
# times over on this 1.1 GB download
$ProgressPreference = 'SilentlyContinue'
try {
    [Net.ServicePointManager]::SecurityProtocol =
        [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch { }

# the technical files sit one level below the clickable wrappers in deploy\
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Target = Join-Path $RepoRoot 'engine\models\bge-m3-f16.gguf'

$PinFile = Join-Path $PSScriptRoot 'bge-pin.txt'
$pin = @{}
Get-Content -LiteralPath $PinFile | ForEach-Object {
    $line = $_.Trim()
    if ($line -and -not $line.StartsWith('#') -and $line -match '^([^=]+)=(.*)$') {
        $pin[$Matches[1].Trim()] = $Matches[2].Trim()
    }
}
foreach ($k in 'url', 'sha256') {
    if (-not $pin[$k]) { throw "pin file $PinFile is missing key '$k'" }
}

if ((Test-Path -LiteralPath $Target) -and -not $Force) {
    $hash = (Get-FileHash -LiteralPath $Target -Algorithm SHA256).Hash.ToLower()
    if ($hash -eq $pin['sha256']) {
        Write-Host "engine\models\bge-m3-f16.gguf already matches the pin - nothing to do."
        exit 0
    }
    Write-Warning 'existing engine\models\bge-m3-f16.gguf does not match the pin - re-downloading.'
}

$TempRoot = Join-Path $env:TEMP 'kilo\med_assistant_bge'
New-Item -ItemType Directory -Force -Path $TempRoot | Out-Null
$Tmp = Join-Path $TempRoot 'bge-m3-f16.gguf'

if (-not (Test-Path -LiteralPath $Tmp)) {
    Write-Host "Downloading $($pin['url']) ..."
    Invoke-WebRequest -Uri $pin['url'] -OutFile $Tmp -UseBasicParsing
} else {
    Write-Host "Reusing cached $Tmp"
}

Write-Host 'Verifying sha256 ...'
$hash = (Get-FileHash -LiteralPath $Tmp -Algorithm SHA256).Hash.ToLower()
if ($hash -ne $pin['sha256']) {
    Remove-Item -LiteralPath $Tmp -Force
    throw "sha256 mismatch: got $hash, pin expects $($pin['sha256']). Deleted the bad download."
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Target) | Out-Null
Move-Item -LiteralPath $Tmp -Destination $Target -Force
Write-Host "Done: $Target"
