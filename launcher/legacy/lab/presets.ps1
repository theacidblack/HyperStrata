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


# A preset the user saves lives beside the catalog, not in the shipped file.
function Get-UserPresetFile {
    $home2 = Split-Path -Parent $UserCatalog
    if (-not $home2) { return "" }
    return (Join-Path $home2 "presets.json")
}

# The tuning a launcher carries now, in the same shape presets.json uses.
function Get-PresetFieldsFromModel($m) {
    $f = [ordered]@{}
    foreach ($k in @("ctx", "kv", "kv_whole", "kv_rotate", "temp", "top_p", "top_k", "min_p",
                     "presence", "preserve_thinking", "batch", "window", "tail_skip", "swaps",
                     "threads", "ram_experts", "vram_reserve", "phase_prefill", "phase_decode", "extra")) {
        $v = Get-RowField $m $k
        if ($null -eq $v) { $v = "" }
        $f[$k] = $v
    }
    return $f
}

# Save a preset under the launcher's family. The same name is replaced.
function Save-UserPreset([string]$family, [string]$name, $fields) {
    $file = Get-UserPresetFile
    if (-not $file -or [string]::IsNullOrWhiteSpace($name)) { return $false }
    $all = @(Read-JsonArray $file)
    $out = @()
    $done = $false
    foreach ($p in $all) {
        if ("$($p.family)" -eq $family -and "$($p.name)" -eq $name) {
            $out += [ordered]@{ family = $family; name = $name; note = "saved from a launcher"; fields = $fields }
            $done = $true
        } else { $out += $p }
    }
    if (-not $done) {
        $out += [ordered]@{ family = $family; name = $name; note = "saved from a launcher"; fields = $fields }
    }
    try {
        Write-TextFileAtomic $file (ConvertTo-Json -InputObject @($out) -Depth 8)
        return $true
    } catch {
        Toast ("the preset was not saved: " + $_.Exception.Message)
        return $false
    }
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
    $user = @()
    $uf = Get-UserPresetFile
    if ($uf) { $user = @(Read-JsonArray $uf) }
    $mine = @($user | Where-Object { "$($_.family)" -eq $fam })
    $out = @()
    foreach ($p in @($all | Where-Object { "$($_.family)" -eq $fam })) {
        $u = @($mine | Where-Object { "$($_.name)" -eq "$($p.name)" })
        if ($u.Count -gt 0) { $out += $u[0] } else { $out += $p }
    }
    foreach ($u in $mine) {
        if (@($out | Where-Object { "$($_.name)" -eq "$($u.name)" }).Count -eq 0) { $out += $u }
    }
    return @($out)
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
        # A blank field means the engine decides, so a fixed value an older
        # launcher carried must leave the args with it. Keeping the stale key
        # is how a 1536 reserve survived an "auto" preset.
        if ("$v" -eq "") { [void]$map.Remove($k); continue }
        $map[$k] = Convert-ArgValue $v
    }
    # --phase-swap is two fields in one flag; blank both means no flag.
    $pp = Get-RowField $m "phase_prefill"
    $pd = Get-RowField $m "phase_decode"
    if ("$pp" -ne "" -and "$pd" -ne "") { $map["--phase-swap"] = "$pp,$pd" }
    else { [void]$map.Remove("--phase-swap") }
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
