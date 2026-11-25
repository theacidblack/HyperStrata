# HyperStrata lab - GGUF picker.

function Screen-Picker($lay) {
    $p = $script:Picker
    $list = @($p.Items)
    if ($p.Sel -ge $list.Count) { $p.Sel = [Math]::Max(0, $list.Count - 1) }
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add("")
    [void]$body.Add("  " + (Mute ("Found " + $list.Count + " model files.  Enter picks one.  M types a path.")))
    [void]$body.Add("")
    $tw = [Math]::Max(14, $lay.Inner - 26)
    [void]$body.Add("    " + (Mute ("FILE".PadRight($tw) + "  " + "SIZE".PadLeft(7) + "  FAMILY")))
    $i = 0
    foreach ($x in $list) {
        if ($body.Count -ge ($lay.Body - 1)) { break }
        $name = "$($x.Name)"
        if ($name.Length -gt $tw) { $name = $name.Substring(0, [Math]::Max(1, $tw - 3)) + "..." }
        $fam = "$($x.Family)"
        if (-not $fam) { $fam = "?" }
        if ($i -eq $p.Sel) {
            $plain = "  > " + $name.PadRight($tw) + "  " + ("$($x.GB) GB").PadLeft(7) + "  " + $fam
            [void]$body.Add((Row-Sel $plain $lay.Inner))
        } else {
            [void]$body.Add("    " + (C $script:Text $name.PadRight($tw)) + "  " + (Mute ("$($x.GB) GB").PadLeft(7)) + "  " + (C $script:Accent2 $fam))
        }
        $i++
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Hints @(@("w/s", "select"), @("enter", "use"), @("m", "type path"), @("esc", "cancel")))
    return @{ Body = @($body); Hint = $hint; Title = "Pick a GGUF" }
}

function Handle-PickerKey($k) {
    $p = $script:Picker
    if (-not $p) { $script:Mode = "tab"; return }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $count = @($p.Items).Count
    if ($kn -eq "Escape") {
        $script:Mode = $p.Back
        if ($p.Back -eq "tab") { $script:Tab = "Models" }
        return
    }
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($p.Sel -gt 0) { $p.Sel-- }; return }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($p.Sel -lt $count - 1) { $p.Sel++ }; return }
    if ($kn -eq "Enter") { Apply-Picker; return }
    if ($kc -eq "M") {
        $script:Edit = @{ Prompt = "GGUF path"; Value = "$($p.Model.gguf)"; Kind = "picker-path"; Key = ""; Model = $p.Model }
        return
    }
}

function Open-Picker($model, [string]$back, [int]$sel) {
    $script:Picker = @{ Items = @(Get-Discovered); Sel = $sel; Model = $model; Back = $back }
    if ($script:Picker.Sel -ge $script:Picker.Items.Count) { $script:Picker.Sel = 0 }
    $script:Mode = "picker"
}

function Apply-Picker {
    $p = $script:Picker
    $item = $null
    if ($p -and $p.Sel -ge 0 -and $p.Sel -lt @($p.Items).Count) { $item = @($p.Items)[$p.Sel] }
    if ($item) {
        $m = $p.Model
        if ($m) {
            $m.gguf = $item.Path
            if ($item.Family) { $m.family = $item.Family }
            if ($item.Arch) {
                $m.arch = "$($item.Arch)"
                $fam = Get-FamilyForArch "$($item.Arch)"
                if ($fam) { $m.family = $fam }
                if (-not $m.preset) {
                    $dp = Get-DefaultPreset "$($m.family)"
                    if ($dp) { Apply-Preset $m $dp }
                }
            }
            if ($item.Mmproj) { $m.mmproj = $item.Mmproj; $m.vision = $true }
            Save-Catalog $script:Cat
            Reload-Catalog
            Toast ("picked " + $item.Name)
        }
    }
    $back = "tab"
    if ($p) { $back = $p.Back }
    $script:Mode = $back
    if ($back -eq "tab") { $script:Tab = "Models" }
}
