# Add-Inkling2v.ps1 - put the Inkling 2 vision projector into a llama.cpp checkout.
#
# The pinned llama.cpp (0.4.1, 3cf03257f) has no "inkling2v" projector, so
# strata-vision cannot encode an Inkling 2 picture until the projector is in
# its checkout.  This script applies the delta in third_party/records/llama.cpp/patches/inkling2v/delta.json:
# for each affected file it holds the exact base hash, the exact result hash
# and a list of {old, new} text hunks, plus models/inkling2v.cpp as a new file.
# It is safe to run again: a file already carrying the projector is left alone.
#
# It refuses when the checkout's own files do not match the hashes the delta was
# written against.  A newer llama.cpp may have moved these functions; patching a
# different version would compile into a wrong graph or not at all, so the delta
# is re-synced instead of guessed.  No git and no external patch tool are used.
#
# Usage: powershell -File Add-Inkling2v.ps1 -LlamaDir "D:\path\to\llama.cpp"

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$LlamaDir
)

$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$pack = Join-Path $here '..\..\third_party\records\llama.cpp\patches\inkling2v'
$deltaPath = Join-Path $pack 'delta.json'
if (-not (Test-Path -LiteralPath $deltaPath)) {
    Write-Host "FAIL: the patch delta is missing: $deltaPath"
    exit 1
}
$delta = Get-Content -LiteralPath $deltaPath -Raw | ConvertFrom-Json

$mtmd = Join-Path $LlamaDir 'tools\mtmd'
if (-not (Test-Path -LiteralPath (Join-Path $mtmd 'clip.cpp'))) {
    Write-Host "FAIL: not a llama.cpp checkout with tools/mtmd: $LlamaDir"
    exit 1
}

function Get-Sha([string]$p) {
    if (-not (Test-Path -LiteralPath $p)) { return '' }
    return (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant()
}

# The files the delta does not touch are the version fingerprint.
$bad = @()
foreach ($prop in $delta.base_fingerprint.PSObject.Properties) {
    $rel = $prop.Name
    $want = "$($prop.Value)"
    $got = Get-Sha (Join-Path $mtmd $rel)
    if ($got -ne $want) { $bad += $rel }
}
if ($bad.Count -gt 0) {
    Write-Host ("FAIL: this llama.cpp is not the version the Inkling 2 patch was written for (" +
                ($bad -join ', ') + " differ).")
    Write-Host "      Update third_party/records/llama.cpp/patches/inkling2v/ from the newer checkout, then run this again."
    exit 1
}

$utf8 = New-Object System.Text.UTF8Encoding($false)
$patched = 0
$already = 0
$fail = $null
$pending = @()

# Check and build every new file body first; write nothing until all are valid.
foreach ($prop in $delta.files.PSObject.Properties) {
    $rel = $prop.Name
    $entry = $prop.Value
    $target = Join-Path $mtmd $rel
    if (-not (Test-Path -LiteralPath $target)) {
        $fail = "$rel is missing from the checkout"
        break
    }
    $got = Get-Sha $target
    if ($got -eq "$($entry.result_sha256)") { $already++; continue }
    if ($got -ne "$($entry.base_sha256)") {
        $fail = "$rel does not match the base the patch was written against"
        break
    }
    $text = [System.IO.File]::ReadAllText($target, $utf8)
    foreach ($hunk in $entry.hunks) {
        $old = "$($hunk.old)"
        $new = "$($hunk.new)"
        $at = $text.IndexOf($old, [System.StringComparison]::Ordinal)
        if ($at -lt 0) {
            $fail = "${rel}: a hunk does not apply (base text not found)"
            break
        }
        if ($text.IndexOf($old, $at + 1, [System.StringComparison]::Ordinal) -ge 0) {
            $fail = "${rel}: a hunk is ambiguous (base text found more than once)"
            break
        }
        $text = $text.Substring(0, $at) + $new + $text.Substring($at + $old.Length)
    }
    if ($fail) { break }
    $bytes = $utf8.GetBytes($text)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $got = ([System.BitConverter]::ToString($sha.ComputeHash($bytes)) -replace '-', '').ToLowerInvariant()
    $sha.Dispose()
    if ($got -ne "$($entry.result_sha256)") {
        $fail = "${rel}: patched text does not match the recorded result hash"
        break
    }
    $pending += [pscustomobject]@{ Path = $target; Text = $text }
}
if ($fail) {
    Write-Host "FAIL: $fail."
    Write-Host "      Nothing was changed. Update third_party/records/llama.cpp/patches/inkling2v/ from the newer checkout, then run this again."
    exit 1
}
foreach ($item in $pending) {
    [System.IO.File]::WriteAllText($item.Path, $item.Text, $utf8)
    $patched++
}

# New files that are entirely Hyper's own work, copied in as-is.
foreach ($prop in $delta.new_files.PSObject.Properties) {
    $rel = $prop.Name
    if ((Get-Sha (Join-Path $pack ('tools\mtmd\' + $rel))) -ne "$($prop.Value)") {
        Write-Host "FAIL: third_party/records/llama.cpp/patches/inkling2v/ does not hold the recorded $rel."
        exit 1
    }
}
$newCopied = 0
foreach ($prop in $delta.new_files.PSObject.Properties) {
    $rel = $prop.Name
    $want = "$($prop.Value)"
    $target = Join-Path $mtmd $rel
    if ((Get-Sha $target) -eq $want) { $already++; continue }
    $dir = Split-Path -Parent $target
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    Copy-Item -LiteralPath (Join-Path $pack ('tools\mtmd\' + $rel)) -Destination $target -Force
    if ((Get-Sha $target) -ne $want) {
        Write-Host "FAIL: $rel was copied but does not match the recorded hash."
        exit 1
    }
    $newCopied++
}
$patched += $newCopied
Write-Host ("inkling2v: {0} file(s) patched, {1} already in place, in {2}" -f $patched, $already, $mtmd)
exit 0
