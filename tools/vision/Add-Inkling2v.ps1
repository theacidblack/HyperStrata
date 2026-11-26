# Add-Inkling2v.ps1 - put the Inkling 2 vision projector into a llama.cpp checkout.
#
# The pinned llama.cpp (0.4.1, 3cf03257f) has no "inkling2v" projector, so
# strata-vision cannot encode an Inkling 2 picture until these nine files are
# in its checkout.  This script copies them from patch-inkling2v/ and is safe to
# run again: a file already carrying the projector is left alone.
#
# It refuses when the checkout's own files do not match the base the patch was
# written against.  A newer llama.cpp may have moved these functions; copying
# over a different version would compile into a wrong graph or not at all, so
# the patch is re-synced instead of guessed.
#
# Usage: powershell -File Add-Inkling2v.ps1 -LlamaDir "D:\path\to\llama.cpp"

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$LlamaDir
)

$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$pack = Join-Path $here 'patch-inkling2v'
$manifestPath = Join-Path $pack 'manifest.json'
if (-not (Test-Path -LiteralPath $manifestPath)) {
    Write-Host "FAIL: the patch manifest is missing: $manifestPath"
    exit 1
}
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json

$mtmd = Join-Path $LlamaDir 'tools\mtmd'
if (-not (Test-Path -LiteralPath (Join-Path $mtmd 'clip.cpp'))) {
    Write-Host "FAIL: not a llama.cpp checkout with tools/mtmd: $LlamaDir"
    exit 1
}

function Get-Sha([string]$p) {
    if (-not (Test-Path -LiteralPath $p)) { return '' }
    return (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant()
}

# The files the patch does not touch are the version fingerprint.
$bad = @()
foreach ($prop in $manifest.base_fingerprint.PSObject.Properties) {
    $rel = $prop.Name
    $want = "$($prop.Value)"
    $got = Get-Sha (Join-Path $mtmd $rel)
    if ($got -ne $want) { $bad += $rel }
}
if ($bad.Count -gt 0) {
    Write-Host ("FAIL: this llama.cpp is not the version the Inkling 2 patch was written for (" +
                ($bad -join ', ') + " differ).")
    Write-Host "      Update patch-inkling2v/ from the newer checkout, then run this again."
    exit 1
}

$copied = 0
$already = 0
foreach ($prop in $manifest.files.PSObject.Properties) {
    $rel = $prop.Name
    $want = "$($prop.Value)"
    $target = Join-Path $mtmd $rel
    $got = Get-Sha $target
    if ($got -eq $want) { $already++; continue }
    $dir = Split-Path -Parent $target
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    Copy-Item -LiteralPath (Join-Path $pack ('tools\mtmd\' + $rel)) -Destination $target -Force
    $copied++
}
Write-Host ("inkling2v: {0} file(s) patched, {1} already in place, in {2}" -f $copied, $already, $mtmd)
exit 0
