<#
.SYNOPSIS
    Reproducibly builds the portable CPython embeddable runtime (python\) used by
    med_assistant's launcher (stdlib-only entry, but the runtime itself is a
    full embeddable CPython + freeze-pinned site-packages).

.DESCRIPTION
    Downloads the official CPython embeddable package, extracts it to -Target
    (default: <repo>\python), enables site-packages via python3*._pth,
    bootstraps pip via get-pip.py, then installs the pinned runtime
    requirements (deploy/internal/requirements.txt).

    The stock embeddable ships WITHOUT pip, so get-pip.py is used to bootstrap
    it. Network access to python.org and a package index is required. Target
    machine is offline by design: python\ is baked into the zip once here.

    Both downloads are sha256-verified against deploy/internal/cpython-pin.txt: the
    interpreter baked into every deploy zip must not come from an unverified
    fetch (same pattern as llamacpp-pin / bge-pin / chat-model-pin).

    Meant to be run without thinking about the machine it runs on:

    - Packages come from pypi.org when it answers. Where it does not (some
      networks filter it out) the same pinned packages are taken from the
      first mirror in the list that does answer; the index in use is printed.
    - A run that fails midway leaves a half-built Target, and the next run
      resumes it in place. A complete runtime is reported as already built
      and left alone; only an unrelated non-empty directory is refused.
    - Runs under Windows PowerShell 5.1 (all a clean Windows ships with) as
      well as pwsh 7, so this file stays pure ASCII: 5.1 reads a BOM-less
      script in the system ANSI codepage, where a typographic dash decodes to
      a quote character and the script stops parsing. It is the first step of
      1_setup.ps1, the setup button deploy\1_setup.bat.

.PARAMETER Target
    Destination directory for the runtime. Defaults to <repo>\python. A missing
    or empty directory is built; an incomplete runtime (python.exe and a
    python*._pth, packages still missing) is finished in place; a complete one
    is left as is; any other non-empty directory is refused unless -Force is
    given.

.PARAMETER PythonVersion
    Exact CPython version to fetch from python.org. Default: 3.13.5. Must
    match the pin file: a different version fails verification until
    cpython-pin.txt is re-pinned consciously.

.PARAMETER IndexUrl
    Package index (simple API) for get-pip.py and pip. They are tried in the
    order given and the first one that answers is used. Default: pypi.org,
    then two public mirrors of it.

.PARAMETER Force
    Delete Target first and rebuild from scratch (also to replace a complete
    runtime of another Python version).

.EXAMPLE
    deploy\1_setup.bat
    # The setup button runs this step first (python\), then everything else.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File deploy/internal/build_runtime.ps1 -Target "$env:TEMP\py_repro"
    # Safe test build into a throwaway location without touching the live python\.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File deploy/internal/build_runtime.ps1 -IndexUrl https://my-mirror/simple
    # Only this index: nothing else is tried.
#>
[CmdletBinding()]
param(
    [string]$Target,
    [string]$PythonVersion = '3.13.5',
    [string[]]$IndexUrl,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
# no progress bar: it slows Invoke-WebRequest in Windows PowerShell 5.1
$ProgressPreference = 'SilentlyContinue'

# TLS: ensure modern protocols for downloads on older PowerShell
try {
    [Net.ServicePointManager]::SecurityProtocol =
        [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {
    # PowerShell 7 / .NET Core: managed independently, ignore.
}

# the technical files sit one level below the clickable wrappers in deploy\
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $Target) { $Target = Join-Path $RepoRoot 'python' }
$Requirements = Join-Path $PSScriptRoot 'requirements.txt'

$EmbedUrl = "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip"
$GetPipUrl = 'https://bootstrap.pypa.io/get-pip.py'
$TempRoot = Join-Path $env:TEMP 'kilo\med_assistant_bootstrap'
$EmbedZip = Join-Path $TempRoot "python-$PythonVersion-embed-amd64.zip"
$GetPipPy  = Join-Path $TempRoot 'get-pip.py'
$PythonExe = Join-Path $Target 'python.exe'

# Package indexes for pip, most trusted first: the official one, then public
# mirrors holding the same packages for networks where pypi.org is filtered
# out. A list given on the command line may arrive as one comma- or
# semicolon-separated string (-File passes arguments as strings).
$IndexUrl = @($IndexUrl | ForEach-Object { $_ -split '[,;]' } |
    ForEach-Object { $_.Trim() } | Where-Object { $_ })
if (-not $IndexUrl) {
    $IndexUrl = @('https://pypi.org/simple',
                  'https://pypi.tuna.tsinghua.edu.cn/simple',
                  'https://mirrors.aliyun.com/pypi/simple')
}

# Two short programs are fed to the Target's own interpreter on stdin: its
# answer is the one that matters, and it needs no helper files on disk.
# This one prints the pinned requirements that are not installed at their
# version and exits non-zero when there are any.
$PinCheck = @'
import re, sys
import importlib.metadata as md
missing = []
for line in open(sys.argv[1], encoding="utf-8"):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    name = re.split(r"[=<>!~;\[ ]", line, maxsplit=1)[0]
    pin = line.split("==", 1)[1] if "==" in line else None
    try:
        have = md.version(name)
    except md.PackageNotFoundError:
        have = None
    if have != pin:
        missing.append(line)
print("; ".join(missing))
sys.exit(1 if missing else 0)
'@
# This one exits zero when a package index answers. Asked through the
# runtime's own Python and TLS stack, a dead index costs seconds here instead
# of pip's whole retry cycle.
$Probe = @'
import sys, urllib.request
try:
    urllib.request.urlopen(sys.argv[1].rstrip("/") + "/pip/", timeout=8)
except Exception:
    sys.exit(1)
'@

Write-Host "Repo root     : $RepoRoot"
Write-Host "Target        : $Target"
Write-Host "Python version: $PythonVersion"

# --- Target: build, finish, leave alone or refuse ------------------------------
# The runtime may be serving a running stack, so an existing Target is never
# overwritten on a guess. Our own layouts are recognised by their interpreter:
# a python*._pth is the embeddable marker, and the interpreter's version and
# the pinned packages tell a complete runtime from an unfinished one.
if (Test-Path -LiteralPath $Target) {
    $existing = @(Get-ChildItem -LiteralPath $Target -Force -ErrorAction SilentlyContinue)
    if ($existing.Count -gt 0) {
        if ($Force) {
            Write-Host "Cleaning existing Target (Force)..."
            Remove-Item -LiteralPath $Target -Recurse -Force
        } elseif (@(Get-ChildItem -LiteralPath $Target -Filter 'python*._pth' -ErrorAction SilentlyContinue).Count -and
                  (Test-Path -LiteralPath $PythonExe)) {
            $have = $null
            try { $have = "$(& $PythonExe -c "import sys; print(sys.version.split()[0])")".Trim() } catch { }
            if ($have -eq $PythonVersion) {
                $missing = "$($PinCheck | & $PythonExe - $Requirements)".Trim()
                if ($LASTEXITCODE -eq 0) {
                    Write-Host "Runtime already built at: $Target"
                    Write-Host "(every pinned package is installed; add -Force to rebuild)"
                    exit 0
                }
                Write-Host "Target holds an unfinished runtime, finishing it in place"
                Write-Host "(not installed yet: $missing)"
            } elseif ($have) {
                throw "Target '$Target' holds Python $have and this build pins $PythonVersion. " +
                    "Pass -Force to overwrite."
            } else {
                Write-Host "Target holds a runtime whose interpreter does not start, rebuilding it in place"
            }
        } else {
            throw "Target '$Target' exists and is not empty. Pass -Force to overwrite."
        }
    }
}

New-Item -ItemType Directory -Force -Path $Target | Out-Null
New-Item -ItemType Directory -Force -Path $TempRoot | Out-Null

# --- pin verification (owner review) ------------------------------------------
# The interpreter and get-pip.py are baked into every deploy zip: a corrupted
# or substituted download must not ship to the doctor's machine. sha256 (+size)
# verified against deploy\internal\cpython-pin.txt BEFORE use, same pattern as
# fetch_llamacpp.ps1 / fetch_bge.ps1 / fetch_chat_model.ps1: a mismatch
# deletes the artifact and fails the build; a genuine upstream change is
# re-pinned consciously.
$PinFile = Join-Path $PSScriptRoot 'cpython-pin.txt'
function Get-PinValue {
    param([string]$Content, [string]$Key)
    if ($Content -match "(?m)^\s*$Key\s*=\s*(.+)$") {
        return $matches[1].Trim().Trim("`"","'")
    }
    throw "Missing key: $Key in $PinFile"
}
$pin = Get-Content -LiteralPath $PinFile -Raw -Encoding UTF8
$PinUrl = Get-PinValue $pin 'url'
if ($EmbedUrl -ne $PinUrl) {
    throw "-PythonVersion $PythonVersion does not match the pin (cpython-pin.txt pins $PinUrl). " +
        "Re-download and re-pin cpython-pin.txt consciously first."
}
function Confirm-PinnedDownload {
    param([string]$Path, [string]$Sha, [string]$Size, [string]$Label)
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "$Label missing at '$Path': the download step did not run."
    }
    $hash = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLower()
    $len = (Get-Item -LiteralPath $Path).Length
    if ($hash -ne $Sha.ToLower() -or $len -ne [long]$Size) {
        Remove-Item -LiteralPath $Path -Force
        throw "$Label failed pin verification: got sha256 $hash ($len bytes), " +
            "pinned $Sha ($Size bytes). The bad artifact was DELETED: re-run to " +
            "re-download; if the source genuinely moved, re-pin cpython-pin.txt."
    }
    Write-Host "$Label verified (sha256 + size ok)."
}

# 1. Download embeddable
if (-not (Test-Path -LiteralPath $EmbedZip)) {
    Write-Host "Downloading $EmbedUrl ..."
    Invoke-WebRequest -Uri $EmbedUrl -OutFile $EmbedZip -UseBasicParsing
} else {
    Write-Host "Reusing cached $EmbedZip"
}
Confirm-PinnedDownload -Path $EmbedZip `
    -Sha (Get-PinValue $pin 'sha256') -Size (Get-PinValue $pin 'size') `
    -Label 'CPython embeddable'

# 2. Extract embeddable into Target. Over an unfinished runtime this restores
# the stock files; what pip installed there is left as it is.
Write-Host "Extracting embeddable into $Target ..."
Expand-Archive -LiteralPath $EmbedZip -DestinationPath $Target -Force

# 3. Enable site-packages in python3*._pth (uncomment 'import site')
$PthFile = Get-ChildItem -LiteralPath $Target -Filter 'python*._pth' -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $PthFile) { throw "No python*._pth found in $Target after extraction." }
$pthContent = Get-Content -LiteralPath $PthFile.FullName -Raw
if ($pthContent -match '(?m)^\s*#\s*import\s+site\s*$') {
    $pthContent = $pthContent -replace '(?m)^\s*#\s*import\s+site\s*$', 'import site'
    Set-Content -LiteralPath $PthFile.FullName -Value $pthContent -NoNewline
    Write-Host "Enabled site in $($PthFile.Name) (uncommented 'import site')."
} elseif ($pthContent -match '(?m)^\s*import\s+site\s*$') {
    Write-Host "$($PthFile.Name) already has 'import site' enabled."
} else {
    Add-Content -LiteralPath $PthFile.FullName -Value "`r`nimport site"
    Write-Host "Appended 'import site' to $($PthFile.Name)."
}

# 3b. Put the app root on sys.path. Embedded Python resolves sys.path from the
# ._pth file and ignores CWD/PYTHONPATH, so start-stop.bat's `-m medassistant.launcher`
# would fail without an explicit relative entry (.. = the extracted zip root).
$pthContent = Get-Content -LiteralPath $PthFile.FullName -Raw
if ($pthContent -notmatch '(?m)^\s*\.\.\s*$') {
    Add-Content -LiteralPath $PthFile.FullName -Value "`r`n.."
    Write-Host "Added '..' to $($PthFile.Name) (app root on sys.path)."
}

if (-not (Test-Path -LiteralPath $PythonExe)) { throw "python.exe missing at $PythonExe after extraction." }

# 4. pip via get-pip.py (the stock embeddable has none) and 5. the pinned
# runtime requirements (transitives must not float): both from the first index
# that answers and carries the install through.
if (-not (Test-Path -LiteralPath $Requirements)) {
    throw "requirements file not found: $Requirements"
}
if (-not (Test-Path -LiteralPath $GetPipPy)) {
    Write-Host "Downloading $GetPipUrl ..."
    Invoke-WebRequest -Uri $GetPipUrl -OutFile $GetPipPy -UseBasicParsing
} else {
    Write-Host "Reusing cached $GetPipPy"
}
Confirm-PinnedDownload -Path $GetPipPy `
    -Sha (Get-PinValue $pin 'getpip_sha256') -Size (Get-PinValue $pin 'getpip_size') `
    -Label 'get-pip.py'

$Installed = $false
foreach ($index in @($IndexUrl)) {
    $Probe | & $PythonExe - $index
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Package index does not answer: $index"
        continue
    }
    Write-Host "Package index: $index"
    Write-Host "Bootstrapping pip ..."
    & $PythonExe $GetPipPy --no-warn-script-location --index-url $index
    if ($LASTEXITCODE -ne 0) {
        Write-Host "pip could not be installed from $index, trying the next index."
        continue
    }
    Write-Host "Installing runtime requirements ($Requirements) ..."
    & $PythonExe -m pip install --no-warn-script-location -r $Requirements --index-url $index
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Requirements could not be installed from $index, trying the next index."
        continue
    }
    $Installed = $true
    break
}
if (-not $Installed) {
    throw "Could not install the runtime from any package index ($(@($IndexUrl) -join ', ')). " +
        "Check the network, or pass -IndexUrl with an index this machine can reach."
}

# 6. Report
Write-Host ""
Write-Host "Versions installed in $Target :"
& $PythonExe -m pip freeze
& $PythonExe -c "import sys; print('python', sys.version.split()[0])"

Write-Host ""
Write-Host "Done. Runtime built at: $Target"
