# tests/edge/config_edge_test.ps1 - the lab's number parsing and lane lookup under a foreign locale.
#
# Two bugs this guards, both seen in the field: a config written "0.95" read as 95 on de-DE, so no
# preset could start; and a lane looked up from a card name instead of its compute capability, so a
# wrong sentence was shown.  It dot-sources the real platform file, not a copy.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $PSCommandPath
$dev = Split-Path -Parent (Split-Path -Parent $here)
. (Join-Path $dev "launcher\legacy\lab\platform.ps1")

$checks = 0
$failed = 0
function Check([string]$name, [bool]$ok) {
    $script:checks++
    if (-not $ok) { $script:failed++; Write-Host ("FAIL " + $name) }
}

$saved = [Threading.Thread]::CurrentThread.CurrentCulture
try {
    foreach ($culture in @("de-DE", "fr-FR", "en-US")) {
        [Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::GetCultureInfo($culture)

        # A dot is the only decimal separator the launcher writes, in every culture.
        Check "$culture reads 0.95" ((ConvertTo-LabDouble "0.95") -eq 0.95)
        Check "$culture reads 1" ((ConvertTo-LabDouble "1") -eq 1.0)
        Check "$culture reads -0.5" ((ConvertTo-LabDouble "-0.5") -eq -0.5)
        # A comma is never a decimal separator: it is a rejected value, not 0.95.
        Check "$culture rejects 0,95" ($null -eq (ConvertTo-LabDouble "0,95"))
        Check "$culture rejects empty" ($null -eq (ConvertTo-LabDouble ""))
        Check "$culture rejects text" ($null -eq (ConvertTo-LabDouble "abc"))

        # A number written for the engine always carries a dot.
        Check "$culture writes 0.95" ((Format-LabDouble 0.95) -eq "0.95")
        Check "$culture writes 0.5" ((Format-LabDouble 0.5) -eq "0.5")
        Check "$culture writes 1" ((Format-LabDouble 1.0) -eq "1")
    }
} finally {
    [Threading.Thread]::CurrentThread.CurrentCulture = $saved
}

# The lane table: a compute capability, with or without the lab's -real suffix.
Check "lane 86 exists" ($null -ne (Get-GpuLane "86"))
Check "lane 86-real is 86" ((Get-GpuLane "86-real").Cc -eq "86")
Check "lane 60 exists" ($null -ne (Get-GpuLane "60"))
Check "lane 72 is gone" ($null -eq (Get-GpuLane "72"))
Check "lane 110 is gone" ($null -eq (Get-GpuLane "110"))
Check "lane '' is null" ($null -eq (Get-GpuLane ""))
Check "lane 86 has no note" ("" -eq (Get-GpuLaneNote "86"))
Check "lane 61 has a note" ("" -ne (Get-GpuLaneNote "61"))
Check "lane 61 advises q8_0" ("" -ne (Get-GpuLaneKvNote "61" "q4_0"))
Check "lane 86 gives no kv advice" ("" -eq (Get-GpuLaneKvNote "86" "q4_0"))
Check "lane 60 stops at 12.9" ((Get-GpuLaneCuda "60") -eq "12.9")
Check "lane 86 is current" ((Get-GpuLaneCuda "86") -eq "current")

if ($failed -eq 0) {
    Write-Host ("config_edge: " + $checks + " checks")
    exit 0
}
Write-Host ("config_edge: " + $failed + " of " + $checks + " checks failed")
exit 1
