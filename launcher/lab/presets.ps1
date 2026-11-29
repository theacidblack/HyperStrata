# HyperStrata lab - presets.json and the per-arch preset template.


# Presets are the tuning half of a launcher: context, sampling, batch, cache.
# They are read from presets.json and keyed by family, so a new file and a new
# hand-made row both get the same choices. The file path, name, title, arch and
# port are never part of a preset.
function Get-PresetFile {
    if ($PresetsDefaults) { return $PresetsDefaults }
    if ($CatalogDefaults) { return (Join-Path (Split-Path -Parent $CatalogDefaults) "presets.json") }
    return ""
}


function Get-PresetList([string]$family) {
    $file = Get-PresetFile
    if (-not $file) { return @() }
    $all = @(Read-JsonArray $file)
    if (-not $family) { return @() }
    # There is one template per family. A Tiel distill resolves through the arch
    # table to qwen36, so it reads the qwen36 template.
    $fam = Get-ArchFamily "$family"
    if (-not $fam) { $fam = "$family" }
    return @($all | Where-Object { "$($_.family)" -eq $fam })
}


function Get-DefaultPreset([string]$family) {
    $list = @(Get-PresetList $family)
    if ($list.Count -eq 0) { return $null }
    return $list[0]
}


function Apply-Preset($m, $p) {
    if (-not $m -or -not $p) { return }
    foreach ($pr in $p.fields.PSObject.Properties) {
        $m | Add-Member -NotePropertyName $pr.Name -NotePropertyValue $pr.Value -Force
    }
    $m | Add-Member -NotePropertyName "preset" -NotePropertyValue "$($p.name)" -Force
    # args is authoritative, so a preset writes the same values into it. A
    # switch the preset does not name (for example --no-graphs) is kept.
    $arch = "$(Get-RowField $m "arch")"
    if (-not (Test-KnownArch $arch)) { return }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map -or $map.Count -eq 0) { $map = New-ModelFlags $arch }
    if ($null -eq $map) { return }
    foreach ($k in $script:ArgFieldPairs.Keys) {
        $v = Get-RowField $m $script:ArgFieldPairs[$k]
        if ($null -eq $v) { continue }
        if ("$v" -eq "") { continue }
        $map[$k] = Convert-ArgValue $v
    }
    $draft = Get-RowField $m "draft"
    if ($null -ne $draft) {
        $isDraft = $false
        if ($draft -is [bool]) { $isDraft = [bool]$draft }
        else { $isDraft = ("$draft" -eq "true" -or "$draft" -eq "1" -or "$draft" -eq "on") }
        if ($isDraft) { $map["--no-draft"] = "off" } else { $map["--no-draft"] = "on" }
    }
    $kvWhole = Get-RowField $m "kv_whole"
    if ($null -ne $kvWhole) {
        if (Test-RowOn $kvWhole) { $map["--kv-whole"] = "on" } else { $map["--kv-whole"] = "off" }
    }
    $kvRotate = Get-RowField $m "kv_rotate"
    if ($null -ne $kvRotate) {
        if (Test-RowOn $kvRotate) { $map["--kv-rotate"] = "on" } else { $map["--kv-rotate"] = "off" }
    }
    Set-RowField $m "extra" (Merge-ExtraToArgs $m $map)
    [void](Apply-ModelCaps $m $map)
    Set-ModelArgs $m $map
}


# The preset for an engine arch. An alias resolves through the arch table, and
# an empty or unknown arch falls through to no path.
function Get-ArchTemplate([string]$arch) {
    $file = Get-PresetFile
    if (-not $file) { return $null }
    $all = @(Read-JsonArray $file)
    $a = Get-ArchFlagName "$arch"
    if (-not $a) { $a = "$arch" }
    if ($a) {
        foreach ($p in $all) { if ("$($p.arch)" -eq $a) { return $p } }
    }
    $fam = Get-ArchFamily "$arch"
    if (-not $fam) { return $null }
    foreach ($p in $all) { if ("$($p.family)" -eq $fam) { return $p } }
    return $null
}
