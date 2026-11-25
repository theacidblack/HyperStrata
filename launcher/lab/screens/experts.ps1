# HyperStrata lab - Experts heat map.

function Get-HeatCached($file) {
    $now = Get-Date
    if ($script:HeatCache.File -eq $file -and ($now - $script:HeatCache.At).TotalSeconds -lt 5) { return $script:HeatCache.Data }
    $d = Get-Heat $file
    $script:HeatCache = @{ File = $file; At = $now; Data = $d }
    return $d
}

function Get-HeatFams {
    $fams = @()
    if (-not $script:Cat) { Reload-Catalog }
    foreach ($m in @($script:Cat.models)) {
        $f = Join-Path $Packs ($m.family + "\expert-profile.txt")
        if ((Test-Path $f) -and ($fams -notcontains $m.family)) { $fams += $m.family }
    }
    return $fams
}

function Screen-Experts($lay) {
    $fams = @(Get-HeatFams)
    $body = New-Object System.Collections.ArrayList
    if ($fams.Count -eq 0) {
        [void]$body.Add("")
        [void]$body.Add("  " + (C $script:Warn "No expert profile yet."))
        [void]$body.Add("  " + (Mute "The engine writes it under the lab data folder after a run."))
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        return @{ Body = @($body); Hint = (Hints @(@("esc", "back"))); Title = "Experts" }
    }
    if ($script:ExpFam -ge $fams.Count) { $script:ExpFam = 0 }
    $fam = $fams[$script:ExpFam]
    $file = Join-Path $Packs ($fam + "\expert-profile.txt")
    $heat = Get-HeatCached $file
    $max = [long]1
    foreach ($l in $heat.Counts.Keys) { foreach ($e in $heat.Counts[$l].Keys) { if ($heat.Counts[$l][$e] -gt $max) { $max = $heat.Counts[$l][$e] } } }
    $cols = [Math]::Max(10, $lay.Inner - 10)
    if ($lay.Compact) { $cols = [Math]::Max(8, [int]($cols / 2)) }
    $cols = [Math]::Min($cols, [Math]::Max(1, $heat.Experts))
    if ($script:ExpE -lt 0) { $script:ExpE = 0 }
    if ($script:ExpE -ge $heat.Experts) { $script:ExpE = [Math]::Max(0, $heat.Experts - 1) }
    $panMax = [Math]::Max(0, $heat.Experts - $cols)
    if ($script:ExpE -lt $script:ExpPan) { $script:ExpPan = $script:ExpE }
    if ($script:ExpE -ge $script:ExpPan + $cols) { $script:ExpPan = $script:ExpE - $cols + 1 }
    if ($script:ExpPan -gt $panMax) { $script:ExpPan = $panMax }
    $rows = [Math]::Min([Math]::Max(4, $lay.Body - 5), [Math]::Max(1, $heat.Layers))
    if ($script:ExpL -lt 0) { $script:ExpL = 0 }
    if ($script:ExpL -ge $heat.Layers) { $script:ExpL = [Math]::Max(0, $heat.Layers - 1) }
    $panLMax = [Math]::Max(0, $heat.Layers - $rows)
    if ($script:ExpL -lt $script:ExpPanL) { $script:ExpPanL = $script:ExpL }
    if ($script:ExpL -ge $script:ExpPanL + $rows) { $script:ExpPanL = $script:ExpL - $rows + 1 }
    if ($script:ExpPanL -gt $panLMax) { $script:ExpPanL = $panLMax }
    if ($script:ExpPanL -lt 0) { $script:ExpPanL = 0 }

    [void]$body.Add("")
    $lvl = ""
    $info = Get-ServerInfoCached
    if ($info.Running -and $script:Live) {
        $tag = "$(Val $script:Live 'live.state' '-')"
        $rate = Val $script:Live "live.tok_s" $null
        $lvl = (C $script:Accent ("live " + $tag + " " + (Fmt $rate 1) + " tok/s"))
    } else {
        $lvl = (Mute "no server")
    }
    [void]$body.Add("  " + (Mute ($heat.Layers.ToString() + " layers x " + $heat.Experts + " experts   " + $heat.Total + " uses   cols " + ($script:ExpPan + 1) + "-" + ($script:ExpPan + $cols))) + "   " + $lvl)
    [void]$body.Add("")
    $l = $script:ExpPanL
    while ($l -lt $script:ExpPanL + $rows -and $body.Count -lt ($lay.Body - 1)) {
        $line = "  L" + $l.ToString("00") + " "
        $e = $script:ExpPan
        while ($e -lt $script:ExpPan + $cols) {
            $c = 0
            if ($heat.Counts.ContainsKey($l) -and $heat.Counts[$l].ContainsKey($e)) { $c = $heat.Counts[$l][$e] }
            $v = [double]$c / [double]$max
            $col = Get-HeatColor $v
            if ($l -eq $script:ExpL -and $e -eq $script:ExpE) {
                $line += "$script:E[48;2;229;231;235m$script:E[38;2;0;0;0m#"
            } elseif ($c -eq 0) {
                $line += "$script:E[38;2;55;65;81m."
            } else {
                $line += "$script:E[38;2;" + $col + "m#"
            }
            $e++
        }
        $line += "$script:E[0m"
        [void]$body.Add($line)
        $l++
    }
    $sc = 0
    if ($heat.Counts.ContainsKey($script:ExpL) -and $heat.Counts[$script:ExpL].ContainsKey($script:ExpE)) { $sc = $heat.Counts[$script:ExpL][$script:ExpE] }
    $pct = [math]::Round(100.0 * $sc / [Math]::Max(1, $max), 1)
    if ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -lt $lay.Body) { [void]$body.Add("  " + (C $script:Warn ("L" + $script:ExpL + " E" + $script:ExpE)) + (Mute ("   " + $sc + " uses   " + $pct + "% of peak"))) }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Hints @(@("w/s", "layer"), @("a/d", "pan"), @("left/right", "expert"), @("f", "family"), @("r", "reload"), @("esc", "back")))
    return @{ Body = @($body); Hint = $hint; Title = ("Experts - " + $fam) }
}

function Handle-ExpertsKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $fams = @(Get-HeatFams)
    if ($kc -eq "F" -and $fams.Count -gt 0) {
        $script:ExpFam = ($script:ExpFam + 1) % $fams.Count
        $script:ExpL = 0; $script:ExpE = 0; $script:ExpPan = 0; $script:ExpPanL = 0
        $script:HeatCache.At = [datetime]::MinValue
        return $true
    }
    if ($kn -eq "UpArrow" -or $kc -eq "W") {
        if ($script:ExpL -gt 0) { $script:ExpL-- }
        return $true
    }
    if ($kn -eq "DownArrow" -or $kc -eq "S") {
        $script:ExpL++
        return $true
    }
    if ($kn -eq "LeftArrow") {
        if ($script:ExpE -gt 0) { $script:ExpE-- }
        return $true
    }
    if ($kn -eq "RightArrow") {
        $script:ExpE++
        return $true
    }
    if ($kc -eq "A") {
        $script:ExpPan = [Math]::Max(0, $script:ExpPan - 10)
        $script:ExpE = [Math]::Max(0, $script:ExpE - 10)
        return $true
    }
    if ($kc -eq "D") {
        $script:ExpPan += 10
        $script:ExpE += 10
        return $true
    }
    if ($kc -eq "R") { $script:HeatCache.At = [datetime]::MinValue; return $true }
    return $false
}
