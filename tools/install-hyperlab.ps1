param(
    [switch]$Uninstall,
    [switch]$Quiet,
    [string]$Name = "hyperlab"
)
# Put a `hyperlab` command on the user PATH. It forwards every argument to this
# tree's hyper_lab.bat, so the lab opens from any terminal and any folder.
# hyper_lab.bat runs this on its first plain start; run it by hand after moving
# the tree. -Uninstall removes the shim and the PATH entry it added.
$ErrorActionPreference = "Stop"

function Say([string]$text) {
    if (-not $Quiet) { Write-Output $text }
}

$here = Split-Path -Parent $PSScriptRoot
$bat = Join-Path $here "hyper_lab.bat"
$bin = Join-Path $env:LOCALAPPDATA "HyperStrata\bin"
$shim = Join-Path $bin ($Name + ".cmd")
$key = "HKCU:\Environment"
$marker = "; " + $bin

function Get-UserPath {
    $p = [Environment]::GetEnvironmentVariable("PATH", "User")
    if ($null -eq $p) { return "" }
    return "$p"
}

function Set-UserPath([string]$value) {
    [Environment]::SetEnvironmentVariable("PATH", $value, "User")
}

if ($Uninstall) {
    if (Test-Path -LiteralPath $shim) { Remove-Item -LiteralPath $shim -Force }
    $p = Get-UserPath
    $parts = @($p.Split(";") | Where-Object { $_ -and ($_.TrimEnd("\") -ne $bin.TrimEnd("\")) })
    Set-UserPath ($parts -join ";")
    Write-Output ("removed " + $shim)
    Write-Output "open a new terminal for the change to apply"
    exit 0
}

if (-not (Test-Path -LiteralPath $bat)) { throw ("hyper_lab.bat is not here: " + $bat) }

$expected = @(
    "@echo off",
    ("rem HyperStrata lab, started from any folder by the " + $Name + " command."),
    ("call `"$bat`" %*")
)

# Already installed and current: nothing to write, nothing to change.
$p = Get-UserPath
$parts = @($p.Split(";") | Where-Object { $_ })
$has = $false
foreach ($x in $parts) { if ($x.TrimEnd("\") -eq $bin.TrimEnd("\")) { $has = $true } }
$same = $false
if (Test-Path -LiteralPath $shim) {
    try {
        $now = @(Get-Content -LiteralPath $shim)
        $same = (($now -join "`n") -eq ($expected -join "`n"))
    } catch { $same = $false }
}
if ($same -and $has) {
    Say ("already installed: " + $shim)
    exit 0
}

New-Item -ItemType Directory -Path $bin -Force | Out-Null
Set-Content -LiteralPath $shim -Value $expected -Encoding ASCII

if (-not $has) {
    $new = (@($parts) + @($bin)) -join ";"
    Set-UserPath $new
}

Say ("installed " + $shim)
Say ("it points at " + $bat)
Say ("open a new terminal, then type: " + $Name)
Say "the lab takes the whole window; close it with Q"
