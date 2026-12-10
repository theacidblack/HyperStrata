# HyperStrata Windows prerequisites installer.
#
# This is the source-build path for a normal user. It installs what a fresh Windows PC
# needs to build the engine locally, then points at the lab. No prebuilt binary is
# published today: the engine is built from source on the machine that runs it, and
# that native build is also the fastest build for that machine.
#
# Usage (from the dev folder, in an elevated PowerShell):
#   powershell -ExecutionPolicy Bypass -File tools\install-prereqs.ps1
#   powershell -ExecutionPolicy Bypass -File tools\install-prereqs.ps1 -CudaVersion 12.4
#
# CUDA version by card (dev/AGENTS.md):
#   RTX 50 / Blackwell and newer -> CUDA 13.0 (the default here)
#   GTX 10 / Pascal and older    -> CUDA 12.4 (pass -CudaVersion 12.4)
#
# The script is idempotent: it checks first, installs only what is missing, and can be
# run again safely. It never builds the engine and never starts the server.

[CmdletBinding()]
param(
    [ValidatePattern('^[0-9]+\.[0-9]+(\.[0-9]+)?$')]
    [string]$CudaVersion = '13.0'
)

$ErrorActionPreference = 'Stop'

function Write-Head([string]$Text) {
    Write-Host ''
    Write-Host ('== ' + $Text) -ForegroundColor Cyan
}

function Write-Ok([string]$Text) {
    Write-Host ('  [ok] ' + $Text) -ForegroundColor Green
}

function Write-Note([string]$Text) {
    Write-Host ('  ' + $Text) -ForegroundColor Gray
}

function Write-Attention([string]$Text) {
    Write-Host ('  [!] ' + $Text) -ForegroundColor Yellow
}

function Test-Command([string]$Name) {
    return [bool](Get-Command $Name -ErrorAction SilentlyContinue)
}

function Update-SessionPath {
    $machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $user = [Environment]::GetEnvironmentVariable('Path', 'User')
    $parts = @($machine, $user) | Where-Object { $_ }
    $env:Path = ($parts -join ';')
}

function Invoke-Winget([string]$Id, [string[]]$ExtraArgs = @()) {
    $wingetArgs = @(
        'install',
        '--id', $Id,
        '--exact',
        '--accept-package-agreements',
        '--accept-source-agreements'
    )
    if ($ExtraArgs.Count -gt 0) { $wingetArgs += $ExtraArgs }
    & winget @wingetArgs
    if ($LASTEXITCODE -ne 0) {
        throw ('winget install failed for ' + $Id + ' (exit ' + $LASTEXITCODE + ').')
    }
}

function Get-VcToolsPath {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) { return '' }
    $path = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
    if ($path) { return ($path | Select-Object -First 1) }
    return ''
}

function Get-CMakeVersion {
    if (-not (Test-Command 'cmake')) { return $null }
    $line = (& cmake --version | Select-Object -First 1)
    if ($line -match 'cmake version\s+([0-9][0-9.]*)') { return [version]$Matches[1] }
    return $null
}

function Get-PythonVersion {
    foreach ($cmd in @('py', 'python')) {
        if (-not (Test-Command $cmd)) { continue }
        $code = 'import sys; print(str(sys.version_info[0]) + "." + str(sys.version_info[1]))'
        $cmdArgs = @()
        if ($cmd -eq 'py') { $cmdArgs += '-3' }
        $cmdArgs += @('-c', $code)
        try {
            $text = & $cmd @cmdArgs 2>$null
            if ($text) { return [version](($text | Select-Object -First 1)) }
        }
        catch {
            # Try the next launcher name.
        }
    }
    return $null
}

function Show-NextSteps {
    Write-Host ''
    Write-Host 'Next: build the engine from source in the lab.' -ForegroundColor Cyan
    Write-Note '1. Close this window and open a new terminal, so PATH is current.'
    Write-Note '2. Double-click hyper_lab.bat in the dev folder.'
    Write-Note '3. On the Build page press B to build hyper.exe for this PC.'
    Write-Note '4. Add a GGUF model on the Models page, then start the server.'
    Write-Host ''
    Write-Note 'The build is native to this PC: it is also the fastest build for this PC.'
    Write-Note 'No prebuilt binary is published: signing is the future unlock for one.'
}

# ---------------------------------------------------------------------------
# Read the machine first. Nothing is installed until every check has run.
# ---------------------------------------------------------------------------

if (-not (Test-Command 'winget')) {
    throw 'winget is missing. Install "App Installer" from the Microsoft Store, then run this script again.'
}

$current = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal -ArgumentList $current
$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)

$missing = @()

Write-Head ('CUDA toolkit (' + $CudaVersion + ')')
if (Test-Command 'nvcc') {
    $line = (& nvcc --version 2>$null | Select-String 'release' | Select-Object -First 1)
    Write-Ok ('nvcc found: ' + $line)
    $foundMajor = $CudaVersion.Split('.')[0]
    if ($line -and ($line.ToString() -notmatch ('release\s+' + $foundMajor + '\.'))) {
        Write-Attention ('nvcc is not CUDA ' + $CudaVersion + '. If this PC needs that version, install it and open a new terminal.')
    }
}
else {
    Write-Note 'nvcc not found.'
    $missing += 'cuda'
}

Write-Head 'Visual Studio 2022 Build Tools (C++ workload)'
$vcPath = Get-VcToolsPath
if ($vcPath) {
    Write-Ok ('C++ tools found: ' + $vcPath)
}
else {
    Write-Note 'The C++ tools (VCTools workload) not found.'
    $missing += 'vs'
}

Write-Head 'CMake'
$cmakeVersion = Get-CMakeVersion
if ($cmakeVersion -and ($cmakeVersion -ge [version]'3.24')) {
    Write-Ok ('cmake ' + $cmakeVersion)
}
elseif ($cmakeVersion) {
    Write-Note ('cmake ' + $cmakeVersion + ' is older than 3.24.')
    $missing += 'cmake'
}
else {
    Write-Note 'cmake not found.'
    $missing += 'cmake'
}

Write-Head 'Ninja'
if (Test-Command 'ninja') {
    Write-Ok 'ninja found.'
}
else {
    Write-Note 'ninja not found (used for cards below compute capability 7.5).'
    $missing += 'ninja'
}

Write-Head 'sccache (the compiler cache the lab wires in when it is on PATH)'
# winget id "Mozilla.sccache" is the upstream project's package.  It was not
# verified in this change (the change was written without running winget).  If
# winget does not know it, install the release zip from
# https://github.com/mozilla/sccache/releases and put sccache.exe on PATH.
if (Test-Command 'sccache') {
    Write-Ok 'sccache found.'
}
else {
    Write-Note 'sccache not found (an unchanged file is recompiled without it).'
    $missing += 'sccache'
}

Write-Head 'Python 3.11 or newer (the lab)'
$pythonVersion = Get-PythonVersion
if ($pythonVersion -and ($pythonVersion -ge [version]'3.11')) {
    Write-Ok ('python ' + $pythonVersion)
}
elseif ($pythonVersion) {
    Write-Note ('python ' + $pythonVersion + ' is older than 3.11.')
    $missing += 'python'
}
else {
    Write-Note 'Python not found.'
    $missing += 'python'
}

# ---------------------------------------------------------------------------
# Install only the missing pieces.
# ---------------------------------------------------------------------------

if ($missing.Count -eq 0) {
    Write-Host ''
    Write-Ok 'Every prerequisite is already installed.'
    Show-NextSteps
    exit 0
}

Write-Host ''
Write-Note ('Missing: ' + ($missing -join ', '))

if (-not $isAdmin) {
    Write-Host ''
    Write-Attention 'Administrator rights are required to install these packages.'
    Write-Note 'Right-click PowerShell, choose "Run as administrator", then run:'
    Write-Note '  powershell -ExecutionPolicy Bypass -File tools\install-prereqs.ps1'
    exit 1
}

$failures = @()

foreach ($item in $missing) {
    try {
        switch ($item) {
            'cuda' {
                Write-Head ('Installing CUDA ' + $CudaVersion)
                try {
                    Invoke-Winget 'Nvidia.CUDA' @('--version', $CudaVersion)
                }
                catch {
                    Write-Attention ('Could not install CUDA ' + $CudaVersion + ' through winget.')
                    Write-Note 'List the versions winget knows: winget show Nvidia.CUDA --versions'
                    Write-Note 'Then run this script again with -CudaVersion <version>.'
                    throw
                }
            }
            'vs' {
                Write-Head 'Installing Visual Studio 2022 Build Tools'
                Invoke-Winget 'Microsoft.VisualStudio.2022.BuildTools' @(
                    '--override',
                    '--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'
                )
            }
            'cmake' {
                Write-Head 'Installing CMake'
                Invoke-Winget 'Kitware.CMake'
            }
            'ninja' {
                Write-Head 'Installing Ninja'
                Invoke-Winget 'Ninja-build.Ninja'
            }
            'sccache' {
                Write-Head 'Installing sccache'
                Invoke-Winget 'Mozilla.sccache'
            }
            'python' {
                Write-Head 'Installing Python 3.12'
                Invoke-Winget 'Python.Python.3.12'
            }
        }
    }
    catch {
        $failures += ($item + ': ' + $_.Exception.Message)
    }
}

Update-SessionPath

# ---------------------------------------------------------------------------
# Check the result and print the next step.
# ---------------------------------------------------------------------------

Write-Head 'Verify'
$stillMissing = @()

if (Test-Command 'nvcc') { Write-Ok 'nvcc is available.' } else { Write-Attention 'nvcc is not on PATH yet.'; $stillMissing += 'nvcc' }
if ((Get-VcToolsPath)) { Write-Ok 'C++ tools are available.' } else { Write-Attention 'C++ tools are still missing.'; $stillMissing += 'C++ tools' }
$cmakeVersion = Get-CMakeVersion
if ($cmakeVersion -and ($cmakeVersion -ge [version]'3.24')) { Write-Ok ('cmake ' + $cmakeVersion) } else { Write-Attention 'CMake is still missing or too old.'; $stillMissing += 'CMake' }
if (Test-Command 'ninja') { Write-Ok 'ninja is available.' } else { Write-Attention 'ninja is not on PATH yet.'; $stillMissing += 'ninja' }
if (Test-Command 'sccache') { Write-Ok 'sccache is available.' } else { Write-Attention 'sccache is not on PATH yet.'; $stillMissing += 'sccache' }
$pythonVersion = Get-PythonVersion
if ($pythonVersion -and ($pythonVersion -ge [version]'3.11')) { Write-Ok ('python ' + $pythonVersion) } else { Write-Attention 'Python is still missing or too old.'; $stillMissing += 'Python' }

Write-Host ''
if ($failures.Count -gt 0) {
    Write-Attention 'Some installs failed:'
    foreach ($failure in $failures) { Write-Note $failure }
}
if ($stillMissing.Count -gt 0) {
    Write-Attention ('Not found on PATH yet: ' + ($stillMissing -join ', '))
    Write-Note 'Open a new terminal before building. If a package is still missing, run this script again.'
    Show-NextSteps
    exit 1
}

Write-Ok 'All prerequisites are in place.'
Show-NextSteps
exit 0
