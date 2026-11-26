# HyperStrata lab - GGUF picker.

function Screen-Picker($lay) {
    $p = $script:Picker
    $list = @($p.Items)
    if ($p.Sel -ge $list.Count) { $p.Sel = [Math]::Max(0, $list.Count - 1) }
    $body = New-Object System.Collections.ArrayList
    $tw = [Math]::Max(14, $lay.Inner - 26)
    # The list starts at body row 0 like the tabs: found line, blank, column
    # header, then the window. The window is the real room left, so a page key
    # moves by exactly what is painted.
    $room = [Math]::Max(1, $lay.Body - 3)
    $first = Win-Start $p.Sel $room $list.Count
    $label = Win-Label $first $room $list.Count
    $p.Room = $room
    $found = "Found " + $list.Count + " model files."
    if ($label) { $found += "   " + $label.Trim() }
    $tail = "   Enter picks one.  M types a path."
    if ((2 + $found.Length + $tail.Length) -le $lay.Inner) { $found += $tail }
    [void]$body.Add("  " + (Mute $found))
    [void]$body.Add("")
    [void]$body.Add("    " + (Mute ("FILE".PadRight($tw) + "  " + "SIZE".PadLeft(7) + "  FAMILY")))
    $i = $first
    while ($i -lt $list.Count -and $body.Count -lt $lay.Body) {
        $x = $list[$i]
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
    $hint = (Get-ScreenHints "Picker" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "Pick a GGUF" }
}

function Handle-PickerKey($k) {
    $p = $script:Picker
    if (-not $p) { $script:Mode = "tab"; return }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $count = @($p.Items).Count
    if ($kn -eq "Escape" -or $kn -eq "Backspace") {
        $back = "$($p.Back)"
        $script:Picker = $null
        $script:Mode = $back
        if ($back -eq "tab") { $script:Tab = "Models" }
        return
    }
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($p.Sel -gt 0) { $p.Sel-- }; return }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($p.Sel -lt $count - 1) { $p.Sel++ }; return }
    # The page step is the room the screen painted, not a guess from the window.
    $page = 0
    if ($null -ne $p.Room) { $page = [int]$p.Room }
    if ($page -lt 1) { $page = [Math]::Max(1, $script:Lay.Body - 3) }
    if ($kn -eq "PageUp") { $p.Sel = [Math]::Max(0, $p.Sel - $page); return }
    if ($kn -eq "PageDown") { $p.Sel = [Math]::Min([Math]::Max(0, $count - 1), $p.Sel + $page); return }
    if ($kn -eq "Home") { $p.Sel = 0; return }
    if ($kn -eq "End") { $p.Sel = [Math]::Max(0, $count - 1); return }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return }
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
    $script:Picker = $null
    $script:Mode = $back
    if ($back -eq "tab") { $script:Tab = "Models" }
}
