<#
.SYNOPSIS
    Packs medassistant.zip - the archive the doctor's machine runs.

.DESCRIPTION
    Written entry by entry straight from the project tree, in one pass, in
    the built-in Windows PowerShell 5.1: no staging copy of 5.5 GB, no pwsh 7.
    Everything in the archive comes from a whitelist - a stray file never ships.

    Downloaded first, because only the archive needs them (owner decision:
    the setup button leaves them out) and checked against their pins:
      - the 757 guideline PDFs into data\clinrec_minzdrav, the local copies of
        the register (the ones already on disk are kept);
      - the video presentation to the repo root, where no copy is.
    Everything else must already be in place - deploy\1_setup.bat prepares
    it: python\, engine\ (llama.cpp and both models), the embedding index.

    The chat list (data\sessions.sqlite) is written fresh from
    docs\example_chats by scripts\example_chats.py: the example conversations
    exactly as shipped, never the developer's own chats. Their logs
    (data\example_audit.jsonl) come from the *.audit.jsonl files of the same
    folder: /admin shows the errors of the example conversations.

    In the archive a guideline PDF travels under its short name
    <code_version>.pdf instead of the Ministry's file name (owner decision):
    Windows Explorer refuses a whole archive in which one entry name reaches
    260 bytes, and 21 register names do. The checkout keeps the Ministry's
    names; the app looks a PDF up under both.

    The Visual C++ runtime (vcruntime140.dll, vcruntime140_1.dll,
    msvcp140.dll) is copied from this machine's system folder next to
    llama-server.exe: the engine imports it, Windows does not ship it, and
    the doctor's machine is offline. Their hashes and versions go into the
    manifest. LICENSE travels at the root, hidden, as the MIT licence of the
    code requires of every copy.

    A stale index, a module the whitelist would drop, a stray data entry or
    an entry name of 260 bytes or more fails the build. The zip is written
    under a temporary name and renamed only after its entry count, its byte
    count and the Hidden attributes of its technical folders match what was
    added.

.PARAMETER ZipName
    File name of the archive. Default: medassistant.zip.
.PARAMETER ZipDir
    Folder to write the archive to. Default: the repo root.

.EXAMPLE
    deploy\2_build_deploy_zip.bat
    # Double-click: packs the archive after deploy\1_setup.bat has run.
#>
[CmdletBinding()]
param(
    [string]$ZipName = 'medassistant.zip',
    [string]$ZipDir,
    [ValidateSet('Optimal', 'Fastest', 'NoCompression')]
    [string]$CompressionLevel = 'Fastest'
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
try {
    [Net.ServicePointManager]::SecurityProtocol =
        [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch { }
try {
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
} catch {
    throw "the zip library of .NET did not load ($($_.Exception.Message))."
}

# --- build mutex (owner review) -----------------------------------------------
# Two concurrent builds share the zip path and the work folder, and the
# per-build guards below run after the fact: build B's zip overwrite can
# still destroy build A's VERIFIED artifact after A passed its own checks.
# One build at a time, machine-wide. A crashed holder abandons the mutex:
# ownership transfers on the next WaitOne (AbandonedMutexException), so a
# dead build never wedges the machine.
$BuildMutex = New-Object System.Threading.Mutex($false,
    'Local\med_assistant_build_deploy_zip')
$MutexAcquired = $false
try {
    $MutexAcquired = $BuildMutex.WaitOne([TimeSpan]::Zero)
} catch [System.Threading.AbandonedMutexException] {
    $MutexAcquired = $true
}
if (-not $MutexAcquired) {
    throw "Another build is already running (mutex Local\med_assistant_build_deploy_zip): one build at a time."
}

# --- paths, pins, helpers -----------------------------------------------------
# the technical files sit one level below the clickable wrappers in deploy\
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$PySrc  = Join-Path $RepoRoot 'python'
$EngSrc = Join-Path $RepoRoot 'engine'
$AppSrc = Join-Path $RepoRoot 'medassistant'
$DataSrc = Join-Path $RepoRoot 'data'
$PythonExe = Join-Path $PySrc 'python.exe'

function Get-PinValue {
    param([string]$Content, [string]$Key, [string]$From)
    if ($Content -match "(?m)^\s*$Key\s*=\s*(.+)$") {
        return $matches[1].Trim().Trim("`"","'")
    }
    throw "Missing key: $Key in $From"
}
function Read-Pin {
    param([string]$Name)
    $path = Join-Path $PSScriptRoot $Name
    $text = Get-Content -LiteralPath $path -Raw -Encoding UTF8
    $pin = @{}
    foreach ($k in 'url', 'sha256', 'size', 'tag') {
        if ($text -match "(?m)^\s*$k\s*=") {
            $pin[$k] = Get-PinValue $text $k $path
        }
    }
    return $pin
}
function Get-Sha256 {
    param([string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLower()
}
function Test-Pdf {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    if ((Get-Item -LiteralPath $Path).Length -lt 1024) { return $false }
    $fs = [IO.File]::OpenRead($Path)
    try {
        $head = New-Object byte[] 5
        $n = $fs.Read($head, 0, 5)
        return ($n -eq 5 -and [Text.Encoding]::ASCII.GetString($head) -eq '%PDF-')
    } finally {
        $fs.Close()
    }
}
function Test-PeX64 {
    # True when the file is a 64-bit PE (a DLL or an EXE): the Machine field
    # of the COFF header is 0x8664
    param([string]$Path)
    $fs = [IO.File]::OpenRead($Path)
    try {
        $br = New-Object IO.BinaryReader($fs)
        if ($br.ReadUInt16() -ne 0x5A4D) { return $false }
        $fs.Position = 0x3C
        $pe = $br.ReadInt32()
        $fs.Position = $pe
        if ($br.ReadUInt32() -ne 0x00004550) { return $false }
        return ($br.ReadUInt16() -eq 0x8664)
    } finally {
        $fs.Close()
    }
}
function Assert-Python {
    # the Python steps of this build print their own message on failure
    param([string]$What)
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE): read its message above." }
}

Write-Host "Repo root: $RepoRoot"

# --- what the setup button must have prepared ---------------------------------
if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "python\python.exe not found. Run deploy\1_setup.bat first: it prepares the project."
}
$IndexCheck = @'
import json, sys
from medassistant import config, gindex
meta = json.loads((config.INDEX_DIR / "meta.json").read_text(encoding="utf-8"))
if meta.get("docs_meta_sha1") != gindex.docs_hash(config.load_docs_meta()):
    print("index is STALE: it was built against another docs_meta.json")
    sys.exit(1)
print(meta["docs_meta_sha1"])
'@
foreach ($f in 'llamacpp\llama-server.exe', 'models\medgemma1.5-4b-q4km-text-only.gguf',
             'models\bge-m3-f16.gguf', 'models\answerer.jinja', 'models\labeler.jinja') {
    if (-not (Test-Path -LiteralPath (Join-Path $EngSrc $f))) {
        throw "engine\$f not found. Run deploy\1_setup.bat first: it prepares the project."
    }
}

# --- data\ whitelist guard (owner decision) -----------------------------------
# Never ship anything but the whitelist: stray files do land in data\.
# sessions.sqlite, backups\, logs\ are runtime artifacts of the developer's
# machine; the archive gets a chat list of its own, written below from
# docs\example_chats.
$DataWhitelist = @(
    'docs_meta.json',
    'clinrec_minzdrav',
    'index',
    'drugs.sqlite',
    'abbr2term.yaml',
    'drug_aliases.yaml',
    'patient_cards'
)
# Local-only entries: runtime artifacts and build-time inputs that must exist
# in the dev tree but are never packed. Anything outside both lists is a stray
# file the whitelist copy would silently ignore: fail loudly instead.
# select_cache.yaml: the machine-written pair-verdict select cache with the
# owner's thumbs-down/thumbs-up revisions: per-machine state, like sessions.sqlite.
# example_audit.jsonl: made from docs\example_chats on this machine; the archive
# gets a copy of its own, written below, like sessions.sqlite.
$DataLocalOnly = @(
    'backups',
    'sessions.sqlite',
    'sessions.sqlite-shm',
    'sessions.sqlite-wal',
    'example_audit.jsonl',
    'select_cache.yaml',
    'grls.xlsx',
    'inn_gloss.yaml',
    'inn_list_en-lat.txt'
)
$Bad = Get-ChildItem -LiteralPath $DataSrc -Force -ErrorAction SilentlyContinue |
    Where-Object {
        -not ($_.Name -in $DataWhitelist) -and -not ($_.Name -in $DataLocalOnly)
    }
if ($Bad) {
    $names = ($Bad | ForEach-Object { $_.Name }) -join ', '
    throw "data\ contains unexpected entries that the whitelist would ignore: $names. " +
        "Remove them, or add them to `$DataLocalOnly if they are local-only."
}

# --- index freshness stamp ---------------------------------------------------
# The index must have been built against the current docs_meta. The stamp is
# computed by the package itself (gindex.docs_hash), so the two
# representations cannot drift. A stale index fails the build. The program
# travels on stdin: no helper file is written.
$IndexMeta = Join-Path $DataSrc 'index\meta.json'
if (-not (Test-Path -LiteralPath $IndexMeta)) {
    throw "data\index\meta.json missing: run deploy\1_setup.bat, it builds the index."
}
$IndexStamp = @($IndexCheck | & $PythonExe - | Select-Object -Last 1)
Assert-Python 'the index freshness check'
$IndexStamp = "$IndexStamp".Trim()
if (-not $IndexStamp) { throw "data\index\meta.json has no docs_meta_sha1 stamp: run deploy\1_setup.bat, it builds the index." }
$IndexMetaJson = Get-Content -LiteralPath $IndexMeta -Raw -Encoding UTF8 | ConvertFrom-Json

# --- guideline PDFs: only the archive needs them -----------------------------
$DocsMeta = Get-Content -LiteralPath (Join-Path $DataSrc 'docs_meta.json') -Raw -Encoding UTF8 |
    ConvertFrom-Json
$Corpus = Join-Path $DataSrc 'clinrec_minzdrav'
# The built-in PowerShell (.NET Framework) refuses paths over 259 characters
# whatever the system's long-path setting says. Guideline names are long: a
# deep checkout cannot hold the corpus - say so before downloading 2 GB.
$Longest = ($DocsMeta | ForEach-Object { $Corpus.Length + 1 + $_.file.Length } |
    Measure-Object -Maximum).Maximum
if ($Longest -gt 259) {
    throw ("the project lies too deep for the guideline PDFs: with their names the paths reach {0} characters, and this PowerShell handles 259. " +
        "Move the project to a short folder (for example C:\ma) and run again." -f $Longest)
}
if (-not (Test-Path -LiteralPath $Corpus)) {
    New-Item -ItemType Directory -Path $Corpus | Out-Null
}
$Missing = @($DocsMeta | Where-Object { -not (Test-Path -LiteralPath (Join-Path $Corpus $_.file)) })
if ($Missing.Count -gt 0) {
    Write-Host "Downloading $($Missing.Count) guideline PDFs from the Ministry's register (the whole set is about 2 GB)..."
    # WebClient takes the destination as a literal path. Invoke-WebRequest
    # reads -OutFile as a wildcard pattern, and seven guideline names contain
    # [ ]: on a clean machine those seven could never be saved.
    $Client = New-Object System.Net.WebClient
    $Failed = New-Object System.Collections.Generic.List[string]
    $Done = 0
    foreach ($row in $Missing) {
        $dst = Join-Path $Corpus $row.file
        $ok = $false
        $why = ''
        for ($try = 1; ($try -le 3) -and (-not $ok); $try++) {
            try {
                $Client.DownloadFile($row.url, $dst)
                $ok = Test-Pdf $dst
                if (-not $ok) { $why = 'the answer is not a PDF' }
            } catch {
                $why = $_.Exception.Message
            }
            if (-not $ok) { Start-Sleep -Seconds (2 * $try) }
        }
        if ($ok) {
            $Done++
            if ($Done % 50 -eq 0) { Write-Host "  $Done of $($Missing.Count)" }
        } else {
            Remove-Item -LiteralPath $dst -Force -ErrorAction SilentlyContinue
            $Failed.Add("$($row.code_version) ($why)")
        }
    }
    $Client.Dispose()
    if ($Failed.Count -gt 0) {
        $first = ($Failed | Select-Object -First 3) -join '; '
        throw ("{0} guideline PDFs did not download (first: {1}). Run the button again: the ones already downloaded are kept." -f
            $Failed.Count, $first)
    }
    Write-Host "All $($Missing.Count) PDFs downloaded and verified."
} else {
    Write-Host "Guideline PDFs: all $($DocsMeta.Count) already on disk."
}

# --- video presentation ------------------------------------------------------
# It ships at the root of the archive next to README.txt and start-stop.bat;
# the repo root keeps a copy (a gitignored build input like the models).
$VideoName = 'med_assistant_presentation.mp4'
$VideoSrc = Join-Path $RepoRoot $VideoName
$VideoPin = Read-Pin 'video-pin.txt'
if ((Test-Path -LiteralPath $VideoSrc) -and ((Get-Sha256 $VideoSrc) -eq $VideoPin.sha256)) {
    Write-Host "Video presentation: found at the repo root (matches the pin)."
} else {
    Write-Host "Downloading the video presentation from the GitHub release..."
    Invoke-WebRequest -Uri $VideoPin.url -OutFile $VideoSrc -UseBasicParsing
    if ((Get-Sha256 $VideoSrc) -ne $VideoPin.sha256) {
        Remove-Item -LiteralPath $VideoSrc -Force
        throw "the video presentation failed pin verification (sha256). The bad download was deleted; run again."
    }
    Write-Host "Video presentation: downloaded and verified."
}

# --- work folder: the few files this build writes ----------------------------
$Work = Join-Path $env:TEMP 'kilo\med_assistant_deploy'
if (Test-Path -LiteralPath $Work) { Remove-Item -LiteralPath $Work -Recurse -Force }
New-Item -ItemType Directory -Force -Path (Join-Path $Work 'launcher') | Out-Null

# the chat list: the example conversations, never the developer's own chats,
# and the one log made of the logs they ship with
Write-Host "Writing the example chats into the archive's chat list..."
$Sessions = Join-Path $Work 'sessions.sqlite'
$ExampleAudit = Join-Path $Work 'example_audit.jsonl'
& $PythonExe -I (Join-Path $PSScriptRoot 'scripts\example_chats.py') build --out $Sessions --audit-out $ExampleAudit
Assert-Python 'writing the example chats'

# launcher\: the archive already hides the technical folders; this repeats
# it for whatever an unpacking tool dropped (start-stop.bat runs it)
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'hide_coding_dirs.bat') `
    -Destination (Join-Path $Work 'launcher\hide_coding_dirs.bat') -Force
# the one Russian line start-stop.bat prints when python\ is missing
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'not_ready.txt') `
    -Destination (Join-Path $Work 'launcher\not_ready.txt') -Force

$LlamaCppPin = Read-Pin 'llamacpp-pin.txt'
# llama.cpp's binaries import the Visual C++ runtime (VCRUNTIME140.dll in 50
# of its files, MSVCP140.dll in 42). Windows does not ship it and the doctor's
# machine is offline: app-local copies from this machine's system folder
# travel next to llama-server.exe, so the archive also starts where the
# redistributable was never installed. The files are added to the entry list
# below, once Add-Entry exists; a 32-bit PowerShell must not ship the 32-bit
# system folder's copies.
$VcRuntimeFiles = [ordered]@{}   # name -> source path on this machine
$VcRuntime = [ordered]@{}        # name -> sha256 + version, for the manifest
foreach ($d in 'vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll') {
    $src = Join-Path $env:SystemRoot "System32\$d"
    if (-not (Test-Path -LiteralPath $src)) {
        throw "$d not found in the system folder. llama-server needs the Microsoft Visual C++ 2015-2022 runtime (x64): install it on this machine and run again."
    }
    if (-not (Test-PeX64 $src)) {
        throw "$d in the system folder is not a 64-bit file: this PowerShell sees the 32-bit system folder. Run the button from the 64-bit Windows PowerShell."
    }
    $VcRuntimeFiles[$d] = $src
    $VcRuntime[$d] = [ordered]@{
        sha256  = (Get-Sha256 $src)
        version = (Get-Item -LiteralPath $src).VersionInfo.FileVersion
    }
}
$Manifest = [ordered]@{
    llamacpp_tag     = $LlamaCppPin.tag
    llamacpp_sha256  = $LlamaCppPin.sha256
    vc_runtime       = $VcRuntime
    index_stamp      = $IndexStamp
    index_rows       = if ($IndexMetaJson.PSObject.Properties.Name -contains 'rows') {
        @($IndexMetaJson.rows).Count
    } else { $null }
    index_dim        = if ($IndexMetaJson.PSObject.Properties.Name -contains 'dim') {
        $IndexMetaJson.dim
    } else { $null }
    built_at         = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')
}
$ManifestPath = Join-Path $Work 'dist-manifest.json'
[IO.File]::WriteAllText($ManifestPath, ($Manifest | ConvertTo-Json -Depth 10),
    (New-Object System.Text.UTF8Encoding($false)))

# --- the entry list: every file of the archive, from whitelists ---------------
function Get-EntryLevel {
    param([string]$Rel)
    if ($Rel -match '\.(gguf|pdf)$') { return 'NoCompression' }
    return $CompressionLevel
}

$Entries = New-Object System.Collections.Generic.List[object]
function Add-Entry {
    param([string]$Source, [string]$Rel, [bool]$Hidden)
    $Entries.Add([pscustomobject]@{
        Source = $Source; Rel = $Rel; Hidden = $Hidden
        Level = (Get-EntryLevel $Rel)
        Length = (Get-Item -LiteralPath $Source -Force).Length
    })
}
function Add-Tree {
    # every file below a folder; $Keep receives the path relative to it and
    # decides whether it ships, $Name (optional) turns that path into the
    # entry name under $Rel.
    # (PowerShell variable names are case-insensitive: $Rel and $rel would be
    # one variable, so the relative path is called $under.)
    param([string]$Source, [string]$Rel, [bool]$Hidden, [scriptblock]$Keep, [scriptblock]$Name)
    foreach ($f in Get-ChildItem -LiteralPath $Source -Recurse -File -Force) {
        $under = $f.FullName.Substring($Source.Length + 1).Replace('\', '/')
        if (-not (& $Keep $under)) { continue }
        if ($Name) { $under = [string](& $Name $under) }
        Add-Entry $f.FullName "$Rel/$under" $Hidden
    }
}

# root of the archive: what the doctor sees
Add-Entry (Join-Path $PSScriptRoot 'README.txt') 'README.txt' $false
Add-Entry (Join-Path $RepoRoot 'start-stop.bat') 'start-stop.bat' $false
Add-Entry $VideoSrc $VideoName $false
# the licence of the code travels with every copy of it; hidden, like every
# other file the doctor does not click
if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot 'LICENSE'))) {
    throw "LICENSE not found in the repo root. It is tracked in git: restore it and run again."
}
Add-Entry (Join-Path $RepoRoot 'LICENSE') 'LICENSE' $true
Add-Entry $ManifestPath 'dist-manifest.json' $true
Add-Entry (Join-Path $Work 'launcher\hide_coding_dirs.bat') 'launcher/hide_coding_dirs.bat' $true
Add-Entry (Join-Path $Work 'launcher\not_ready.txt') 'launcher/not_ready.txt' $true

# python\: the runtime without pip and without development packages
$DevPkgs = @('pytest', '_pytest', 'pluggy', 'iniconfig', 'pygments', 'colorama',
             'pip', 'setuptools', 'wheel')
Add-Tree $PySrc 'python' $true {
    param($rel)
    if ($rel -match '__pycache__|\.py[co]$') { return $false }
    $parts = $rel -split '/'
    if ($parts[0] -eq 'Scripts') { return $false }
    if (($parts.Length -ge 3) -and ($parts[0] -eq 'Lib') -and ($parts[1] -eq 'site-packages')) {
        $base = $parts[2] -replace '-\d.*\.dist-info$', ''
        if (($DevPkgs -icontains $parts[2]) -or ($DevPkgs -icontains $base)) { return $false }
    }
    return $true
}

# engine\: llama.cpp (its stamp file is a build marker) and the four model files.
# A runtime DLL that already lies in the folder is left to the entry added
# below, so no name travels twice.
Add-Tree (Join-Path $EngSrc 'llamacpp') 'engine/llamacpp' $true {
    param($rel)
    ($rel -ne 'STAMP.txt') -and -not ($VcRuntimeFiles.Keys -contains $rel)
}
foreach ($d in $VcRuntimeFiles.Keys) {
    Add-Entry $VcRuntimeFiles[$d] "engine/llamacpp/$d" $true
}
foreach ($f in 'medgemma1.5-4b-q4km-text-only.gguf', 'bge-m3-f16.gguf',
             'answerer.jinja', 'labeler.jinja') {
    Add-Entry (Join-Path $EngSrc "models\$f") "engine/models/$f" $true
}

# medassistant\: the runtime package (.py + server\static)
$AppModules = @(
    '__init__.py', '__main__.py', 'abbr.py', 'appendix.py', 'audit.py', 'canary.py',
    'cards.py', 'cli.py', 'config.py', 'drugmap.py', 'gindex.py', 'health.py',
    'launcher.py', 'llm.py', 'loopguard.py', 'pipeline.py', 'prompts.py',
    'regression.py', 'select_cache.py', 'stats.py', 'store.py'
)
# A module missing from this list ships an archive that crashes at startup
# with ModuleNotFoundError: fail the build on any .py the whitelist would drop.
$BadMod = Get-ChildItem -LiteralPath $AppSrc -Filter '*.py' -File |
    Where-Object { -not ($_.Name -in $AppModules) }
if ($BadMod) {
    $names = ($BadMod | ForEach-Object { $_.Name }) -join ', '
    throw "medassistant\ contains .py files the module whitelist would silently drop: $names. Add them to `$AppModules."
}
foreach ($m in $AppModules) { Add-Entry (Join-Path $AppSrc $m) "medassistant/$m" $true }
Add-Entry (Join-Path $AppSrc 'server\__init__.py') 'medassistant/server/__init__.py' $true
Add-Tree (Join-Path $AppSrc 'server\static') 'medassistant/server/static' $true { param($rel) $true }

# --- data\: the whitelist, plus the chat list written above -------------------
# A guideline PDF ships as <code_version>.pdf (owner decision): Windows
# Explorer refuses a whole archive in which one entry name reaches 260 bytes,
# and the Ministry's names of 21 guidelines do (220 Cyrillic letters are 361
# bytes). The checkout keeps those names - only the archive's entry name
# changes, and the app looks a PDF up under both (appendix.pdf_link). A file
# of the folder that is not in the register keeps its name.
$ShortPdf = @{}
foreach ($row in $DocsMeta) { $ShortPdf[$row.file] = "$($row.code_version).pdf" }
$ShortNames = @($DocsMeta | ForEach-Object { "$($_.code_version).pdf" })
if (@($ShortNames | Sort-Object -Unique).Count -ne $ShortNames.Count) {
    throw ("the register has guidelines sharing a code_version: the archive names a PDF <code_version>.pdf, so they would overwrite each other. Fix data\docs_meta.json.")
}
$ByShortName = {
    param($rel)
    if ($ShortPdf.ContainsKey($rel)) { return $ShortPdf[$rel] }
    return $rel
}
foreach ($w in $DataWhitelist) {
    $src = Join-Path $DataSrc $w
    if (-not (Test-Path -LiteralPath $src)) {
        throw "whitelisted data entry missing: data\$w"
    }
    if ((Get-Item -LiteralPath $src).PSIsContainer) {
        if ($w -eq 'clinrec_minzdrav') {
            Add-Tree $src "data/$w" $true -Keep { param($rel) $true } -Name $ByShortName
        } else {
            Add-Tree $src "data/$w" $true { param($rel) $true }
        }
    } else {
        Add-Entry $src "data/$w" $true
    }
}
Add-Entry $Sessions 'data/sessions.sqlite' $true
if (Test-Path -LiteralPath $ExampleAudit) {
    Add-Entry $ExampleAudit 'data/example_audit.jsonl' $true
}

# --- write the zip -------------------------------------------------------------
if (-not $ZipDir) { $ZipDir = $RepoRoot }
# a zip folder named on the command line may not exist yet: create it, instead
# of failing after all the downloads
if (-not (Test-Path -LiteralPath $ZipDir)) {
    New-Item -ItemType Directory -Force -Path $ZipDir | Out-Null
}
$ZipPath = Join-Path $ZipDir $ZipName
$TmpZip = $ZipPath + '.tmp'

# Disk-space guard: the archive can never exceed the bytes that go into it,
# so require them plus headroom on the target drive BEFORE writing anything:
# a zip write that dies on a full disk leaves a truncated file that still
# looks like a normal artifact.
$TotalBytes = [int64](($Entries | Measure-Object -Property Length -Sum).Sum)
$ZipDrive = [System.IO.DriveInfo]::new((Split-Path -Qualifier $ZipPath))
$Need = $TotalBytes + 1GB
if ($ZipDrive.AvailableFreeSpace -lt $Need) {
    throw ("not enough free space on {0}: {1:N1} GB free, need {2:N1} GB (the archive holds {3:N1} GB uncompressed)." -f
        $ZipDrive.Name, ($ZipDrive.AvailableFreeSpace / 1GB), ($Need / 1GB), ($TotalBytes / 1GB))
}

# File attributes: every entry carries DOS attributes the way Windows
# Explorer and 7-Zip write them, in the LOW byte of the external attributes
# (0x20 Archive on a file, 0x10 Directory, 0x2 Hidden), and both read them
# back from there. The technical folders and dist-manifest.json add Hidden,
# so an unpack with Explorer ("Extract All", a drag out of the archive) or
# with 7-Zip leaves them hidden at once. The upper 16 bits (the PKZIP/NTFS
# placement) are ignored by both: nothing is written there. A tool that
# drops attributes altogether is covered by launcher\hide_coding_dirs.bat.
# On a .NET older than 4.7 the property is read-only: the flags are skipped.
$CanFlag = [System.IO.Compression.ZipArchiveEntry].GetProperty('ExternalAttributes').CanWrite
$DosFile       = [int]0x20    # FILE_ATTRIBUTE_ARCHIVE
$DosHiddenFile = [int]0x22    # ... | FILE_ATTRIBUTE_HIDDEN
$DosHiddenDir  = [int]0x12    # FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_HIDDEN
$DosDir        = [int]0x10    # FILE_ATTRIBUTE_DIRECTORY
$HiddenDosBit  = [int]0x2     # FILE_ATTRIBUTE_HIDDEN

Write-Host ""
Write-Host "Packing $($Entries.Count) files, $([math]::Round($TotalBytes / 1GB, 2)) GB uncompressed..."
Write-Host "Zip target: $ZipPath"
if (Test-Path -LiteralPath $TmpZip) { Remove-Item -LiteralPath $TmpZip -Force }
$Top = 'med_assistant'
$Clock = [System.Diagnostics.Stopwatch]::StartNew()
$Archive = [System.IO.Compression.ZipFile]::Open($TmpZip,
    [System.IO.Compression.ZipArchiveMode]::Create, [System.Text.Encoding]::UTF8)
try {
    # The top folder has an entry of its own, visible: without one a viewer
    # makes it up from its first child, and the first child is a hidden
    # folder (Total Commander then shows med_assistant as hidden).
    $e = $Archive.CreateEntry("$Top/", [System.IO.Compression.CompressionLevel]::NoCompression)
    if ($CanFlag) { $e.ExternalAttributes = $DosDir }
    foreach ($dir in 'python', 'engine', 'medassistant', 'data', 'launcher') {
        $e = $Archive.CreateEntry("$Top/$dir/", [System.IO.Compression.CompressionLevel]::NoCompression)
        if ($CanFlag) { $e.ExternalAttributes = $DosHiddenDir }
    }
    $n = 0
    foreach ($item in $Entries) {
        $level = [System.IO.Compression.CompressionLevel]$item.Level
        $entry = [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $Archive, $item.Source, "$Top/$($item.Rel)", $level)
        if ($CanFlag) {
            $entry.ExternalAttributes = if ($item.Hidden) { $DosHiddenFile } else { $DosFile }
        }
        $n++
        if ($n % 250 -eq 0) { Write-Host "  $n of $($Entries.Count)" }
    }
} finally {
    $Archive.Dispose()
}
$Clock.Stop()
Write-Host "Zip written in $([math]::Round($Clock.Elapsed.TotalSeconds, 1)) s."

# --- integrity check ----------------------------------------------------------
# The archive is renamed to its final name only once it holds exactly what
# was added: a write that died midway (disk full) loses its central directory.
if ($CanFlag) {
    # the entries that must come out of an unpack hidden, and only those:
    # README.txt, start-stop.bat and the video are what the doctor clicks
    $HiddenNames = New-Object 'System.Collections.Generic.HashSet[string]'
    foreach ($dir in 'python', 'engine', 'medassistant', 'data', 'launcher') {
        [void]$HiddenNames.Add("$Top/$dir/")
    }
    foreach ($item in $Entries) {
        if ($item.Hidden) { [void]$HiddenNames.Add("$Top/$($item.Rel)") }
    }
}
$Check = [System.IO.Compression.ZipFile]::OpenRead($TmpZip)
$NameBytes = [Text.Encoding]::UTF8
try {
    $Packed = @($Check.Entries | Where-Object { -not $_.FullName.EndsWith('/') })
    $PackedBytes = [int64](($Packed | Measure-Object -Property Length -Sum).Sum)
    if (($Packed.Count -ne $Entries.Count) -or ($PackedBytes -ne $TotalBytes)) {
        throw ("zip integrity check failed: {0} file entries / {1} bytes against {2} / {3}: the archive is incomplete and was NOT renamed to {4}." -f
            $Packed.Count, $PackedBytes, $Entries.Count, $TotalBytes, $ZipName)
    }
    # Windows Explorer refuses the WHOLE archive when one entry name is 260
    # bytes or more (the path inside the archive, UTF-8: Cyrillic is two
    # bytes a letter): the doctor's default unpacker would call it invalid.
    $TooLong = @($Check.Entries | Where-Object { $NameBytes.GetByteCount($_.FullName) -ge 260 })
    if ($TooLong.Count -gt 0) {
        throw ("zip integrity check failed: {0} entry names reach 260 bytes, and Windows Explorer refuses a whole archive over one (first: {1}, {2} bytes): the archive was NOT renamed to {3}." -f
            $TooLong.Count, $TooLong[0].FullName, $NameBytes.GetByteCount($TooLong[0].FullName), $ZipName)
    }
    $LongestNameBytes = ($Check.Entries | ForEach-Object { $NameBytes.GetByteCount($_.FullName) } |
        Measure-Object -Maximum).Maximum
    if ($CanFlag) {
        $Wrong = @($Check.Entries | Where-Object {
            $HiddenNames.Contains($_.FullName) -ne (($_.ExternalAttributes -band $HiddenDosBit) -ne 0)
        })
        if ($Wrong.Count -gt 0) {
            throw ("zip integrity check failed: the Hidden attribute is wrong on {0} entries (first: {1}): the archive was NOT renamed to {2}." -f
                $Wrong.Count, $Wrong[0].FullName, $ZipName)
        }
    }
} finally {
    $Check.Dispose()
}
if (Test-Path -LiteralPath $ZipPath) { Remove-Item -LiteralPath $ZipPath -Force }
Move-Item -LiteralPath $TmpZip -Destination $ZipPath
Remove-Item -LiteralPath $Work -Recurse -Force -ErrorAction SilentlyContinue

$sizeMB = [math]::Round((Get-Item -LiteralPath $ZipPath).Length / 1MB, 2)
Write-Host ""
Write-Host "Done. Built: $ZipPath ($sizeMB MB)"
Write-Host "dist-manifest: llamacpp $($LlamaCppPin.tag) ($($LlamaCppPin.sha256)), index stamp $IndexStamp"
Write-Host "Entry names: the longest is $LongestNameBytes bytes (Windows Explorer refuses an archive at 260). Guideline PDFs travel as <code_version>.pdf."
Write-Host "Visual C++ runtime: vcruntime140.dll, vcruntime140_1.dll and msvcp140.dll travel next to llama-server.exe (hashes and versions in dist-manifest.json). LICENSE travels at the root."
if ($CanFlag) {
    Write-Host "Hidden at unpack: python, engine, medassistant, data, launcher, dist-manifest.json and LICENSE carry the Hidden attribute (Explorer and 7-Zip keep it)."
} else {
    Write-Host "Hidden flags not embedded on this .NET: start-stop.bat hides the technical folders on the doctor's machine anyway."
}

# release the build mutex (a thrown build exits the process, which closes the
# handle: the next run acquires it abandoned)
if ($MutexAcquired) { $BuildMutex.ReleaseMutex() }
$BuildMutex.Dispose()
