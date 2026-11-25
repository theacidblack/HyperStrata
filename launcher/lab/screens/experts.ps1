# HyperStrata lab - Experts heat map.
#
# Two stages. Stage 1 reads the profile once per file change into a dense
# layers x experts matrix. Stage 2 turns that matrix into printable rows for the
# current terminal box. Stage 2 is cached; a frame that changes nothing reuses
# the rows and touches no file. Every layer and every expert is always on
# screen: a drawn cell is the max of the data cells it covers, and the header
# and labels state the grouping.

$script:HeatGlyphs = @('.', ':', '-', '=', '+', '*', '#', '@')
if ($null -eq $script:HeatReads)  { $script:HeatReads = 0 }
if ($null -eq $script:HeatBuilds) { $script:HeatBuilds = 0 }
if ($null -eq $script:HeatHits)   { $script:HeatHits = 0 }
$script:HeatImg = @{ Key = ''; Sel = ''; Base = $null; Out = $null }
$script:HeatFamsAt = [datetime]::MinValue
$script:HeatFamsList = @()
$script:HeatHint = $null
$script:HeatHintAnsi = $null
if ($null -eq $script:HeatCache) { $script:HeatCache = @{ File = ''; Key = ''; At = [datetime]::MinValue; Data = $null } }

function Get-HeatHint {
    if ($null -eq $script:HeatHint -or $script:HeatHintAnsi -ne $script:Ansi) {
        $script:HeatHint = (Hints @(@("w/s", "layer"), @("left/right", "expert"), @("f", "family"), @("r", "reload"), @("esc", "back")))
        $script:HeatHintAnsi = $script:Ansi
    }
    return $script:HeatHint
}

function Get-HeatFams {
    $age = ((Get-Date) - $script:HeatFamsAt).TotalSeconds
    if ($age -lt 2 -and $script:HeatFamsList.Count -gt 0) { return $script:HeatFamsList }
    if (-not $script:Cat) { Reload-Catalog }
    $fams = @()
    foreach ($m in @($script:Cat.models)) {
        $f = "$($m.family)"
        if ($f -and ($fams -notcontains $f)) { $fams += $f }
    }
    if ($fams.Count -eq 0 -and $Packs -and (Test-Path -LiteralPath $Packs)) {
        foreach ($dir in @(Get-ChildItem -LiteralPath $Packs -Directory -ErrorAction SilentlyContinue)) {
            if (Test-Path -LiteralPath (Join-Path $dir.FullName 'expert-profile.txt')) { $fams += $dir.Name }
        }
    }
    $script:HeatFamsList = $fams
    $script:HeatFamsAt = Get-Date
    return $fams
}

function Get-HeatTitle($fam) {
    if (-not $script:Cat) { Reload-Catalog }
    foreach ($m in @($script:Cat.models)) {
        if ("$($m.family)" -eq $fam -and $m.title) { return "$($m.title)" }
    }
    return $fam
}

# Stage 1. Returns the dense matrix plus the totals and the ranked lists the
# detail rows need. The result is cached by path and file timestamp.
function Get-HeatProfile($file) {
    $exists = $false
    $key = "missing|$file"
    $mtime = [datetime]::MinValue
    if ($file) {
        $exists = [System.IO.File]::Exists($file)
        if ($exists) {
            $mtime = [System.IO.File]::GetLastWriteTimeUtc($file)
            $key = "$file|$($mtime.Ticks)"
        }
    }
    $force = ($script:HeatCache.At -eq [datetime]::MinValue)
    if (-not $force -and $script:HeatCache.Data -and $script:HeatCache.Key -eq $key) {
        $script:HeatHits++
        return $script:HeatCache.Data
    }

    $script:HeatReads++
    $hdrL = 0; $hdrE = 0; $dense = $false; $hdrName = ""
    $counts = @{}
    $maxL = -1; $maxE = -1
    $rowCount = 0
    if ($exists) {
        foreach ($line in @(Get-Content -LiteralPath $file -ErrorAction SilentlyContinue)) {
            $t = "$line".Trim()
            if ($t.Length -eq 0) { continue }
            $c0 = $t[0]
            if ($c0 -eq '#' -or $c0 -eq ';') {
                $low = $t.ToLowerInvariant()
                if ($low.IndexOf('dense') -ge 0) { $dense = $true }
                $mm = [regex]::Match($low, 'layers\s*[=:]?\s*(\d+)')
                if ($mm.Success) { $hdrL = [int]$mm.Groups[1].Value }
                $mm = [regex]::Match($low, 'experts\s*[=:]?\s*(\d+)')
                if ($mm.Success) { $hdrE = [int]$mm.Groups[1].Value }
                $mm = [regex]::Match($t, 'model\s*[=:]\s*(.+)$')
                if ($mm.Success) { $hdrName = $mm.Groups[1].Value.Trim() }
                continue
            }
            $p = $t -split '\s+'
            if ($p.Count -lt 3) { continue }
            $lv = 0; $ev = 0; $n = [long]0
            if (-not [int]::TryParse($p[0], [ref]$lv)) { continue }
            if (-not [int]::TryParse($p[1], [ref]$ev)) { continue }
            if (-not [long]::TryParse($p[2], [ref]$n)) { continue }
            if ($lv -lt 0 -or $ev -lt 0) { continue }
            if (-not $counts.ContainsKey($lv)) { $counts[$lv] = @{} }
            $counts[$lv][$ev] = $n
            if ($lv -gt $maxL) { $maxL = $lv }
            if ($ev -gt $maxE) { $maxE = $ev }
            $rowCount++
        }
    }

    $L = 0; $E = 0
    if ($hdrL -gt 0) { $L = $hdrL } elseif ($maxL -ge 0) { $L = $maxL + 1 }
    if ($hdrE -gt 0) { $E = $hdrE } elseif ($maxE -ge 0) { $E = $maxE + 1 }
    if ($dense) { $E = 0 }

    $M = $null; $ls = $null; $es = $null; $total = [long]0; $peak = [long]0
    $skipped = 0
    if ($L -gt 0 -and $E -gt 0) {
        $M = New-Object 'int[]' ($L * $E)
        $ls = New-Object 'long[]' $L
        $es = New-Object 'long[]' $E
        foreach ($li in @($counts.Keys)) {
            if ($li -lt 0 -or $li -ge $L) { $skipped += $counts[$li].Count; continue }
            $row = $counts[$li]
            $off = $li * $E
            foreach ($ei in @($row.Keys)) {
                if ($ei -lt 0 -or $ei -ge $E) { $skipped++; continue }
                $v = [long]$row[$ei]
                if ($v -lt 0) { $v = 0 }
                if ($v -gt 2147483647) { $v = 2147483647 }
                $M[$off + $ei] = [int]$v
                $ls[$li] += $v
                $es[$ei] += $v
                $total += $v
            }
        }
        for ($i = 0; $i -lt $M.Length; $i++) { if ($M[$i] -gt $peak) { $peak = $M[$i] } }
    }

    $lpk = [long]0; $epk = [long]0
    $tl = @(); $te = @()
    if ($L -gt 0 -and $null -ne $ls) {
        for ($i = 0; $i -lt $L; $i++) {
            if ($ls[$i] -gt $lpk) { $lpk = $ls[$i] }
            $tl += [pscustomobject]@{ I = $i; S = $ls[$i] }
        }
        for ($i = 0; $i -lt $E; $i++) {
            if ($es[$i] -gt $epk) { $epk = $es[$i] }
            $te += [pscustomobject]@{ I = $i; S = $es[$i] }
        }
        if ($tl.Count -gt 0) { $tl = @($tl | Sort-Object S -Descending | Select-Object -First 200) }
        if ($te.Count -gt 0) { $te = @($te | Sort-Object S -Descending | Select-Object -First 200) }
    }

    $d = [pscustomobject]@{
        File = "$file"; Key = $key; Mtime = $mtime
        Layers = $L; Experts = $E; Total = $total; Peak = $peak
        Matrix = $M; LayerSum = $ls; ExpertSum = $es
        LayerPeak = $lpk; ExpertPeak = $epk
        TopLayers = $tl; TopExperts = $te
        Dense = $dense; Rows = $rowCount; Skipped = $skipped; Model = $hdrName
        HasData = ($rowCount -gt 0 -and $L -gt 0 -and $E -gt 0)
    }
    $script:HeatCache = @{ File = $file; Key = $key; At = (Get-Date); Mtime = $mtime; Data = $d }
    return $d
}

function Get-HeatTint([double]$t) {
    if ($t -ge 0.67) { return $script:Log }
    if ($t -ge 0.34) { return $script:Muted }
    return $script:Dim
}

function Get-HeatGroupLabel([string]$pre, $g) {
    if ($g[0] -eq $g[1]) { return ($pre + $g[0]) }
    return ($pre + $g[0] + "-" + $g[1])
}

# n items into g contiguous groups; every item lands in exactly one group.
function New-HeatGroups([int]$n, [int]$g) {
    $out = @()
    if ($n -le 0 -or $g -le 0) { return ,$out }
    if ($g -gt $n) { $g = $n }
    $base = [int][Math]::Floor($n / $g)
    $rem = $n % $g
    $s = 0
    for ($i = 0; $i -lt $g; $i++) {
        $len = $base
        if ($i -lt $rem) { $len++ }
        $out += ,@($s, ($s + $len - 1))
        $s += $len
    }
    return $out
}

function New-HeatRowLine([string]$prefix, $cells, [int]$sel, [string]$selText) {
    if ($sel -ge 0 -and $sel -lt $cells.Count) {
        $copy = New-Object 'string[]' $cells.Count
        for ($x = 0; $x -lt $cells.Count; $x++) { $copy[$x] = $cells[$x] }
        $copy[$sel] = $selText
        return ($prefix + (-join $copy))
    }
    return ($prefix + (-join $cells))
}

function New-HeatAxis($eg, [int]$gutter, [int]$pad) {
    $gw = $eg.Count
    $w = $gw * 2
    $chars = New-Object 'char[]' $w
    for ($i = 0; $i -lt $w; $i++) { $chars[$i] = [char]32 }
    $maxLen = 0
    foreach ($g in $eg) {
        $lab = Get-HeatGroupLabel "E" $g
        if ($lab.Length -gt $maxLen) { $maxLen = $lab.Length }
    }
    $step = 1
    while ((2 * $step) -lt ($maxLen + 2) -and $step -lt $gw) { $step++ }
    for ($j = 0; $j -lt $gw; $j += $step) {
        $lab = Get-HeatGroupLabel "E" $eg[$j]
        $at = $j * 2
        if (($at + $lab.Length) -le $w) {
            for ($k = 0; $k -lt $lab.Length; $k++) { $chars[$at + $k] = $lab[$k] }
        }
    }
    $sb = New-Object System.Text.StringBuilder
    for ($i = 0; $i -lt $w; $i++) { [void]$sb.Append($chars[$i]) }
    return ("  " + (" " * ($gutter + $pad)) + (Mute $sb.ToString()))
}

function Find-HeatGroup($groups, [int]$idx) {
    for ($i = 0; $i -lt $groups.Count; $i++) {
        if ($idx -ge $groups[$i][0] -and $idx -le $groups[$i][1]) { return $i }
    }
    if ($groups.Count -eq 0) { return 0 }
    if ($idx -lt $groups[0][0]) { return 0 }
    return ($groups.Count - 1)
}

function New-HeatCursor($d, $meta, [int]$sl, [int]$se, [int]$budget) {
    $v = 0
    if ($sl -ge 0 -and $se -ge 0 -and $sl -lt $d.Layers -and $se -lt $d.Experts) {
        $v = $d.Matrix[$sl * $d.Experts + $se]
    }
    $pct = 0.0
    if ($d.Peak -gt 0) { $pct = [Math]::Round(100.0 * $v / $d.Peak, 1) }
    $gli = Find-HeatGroup $meta.LayerGroups $sl
    $gei = Find-HeatGroup $meta.ExpertGroups $se
    $lr = Get-HeatGroupLabel "L" $meta.LayerGroups[$gli]
    $er = Get-HeatGroupLabel "E" $meta.ExpertGroups[$gei]
    $head = "  " + (CB $script:Accent ("L" + $sl + " E" + $se))
    $line = $head + (Mute ("  " + $v + " uses  " + $pct + "% of peak  peak " + $d.Peak + "   cell " + $lr + " x " + $er))
    if ((Vis $line).Length -gt $budget) {
        $line = $head + (Mute ("  " + $v + " uses  " + $pct + "% of peak  peak " + $d.Peak))
    }
    if ((Vis $line).Length -gt $budget) {
        $line = $head + (Mute ("  " + $v + " uses  " + $pct + "% of peak"))
    }
    if ((Vis $line).Length -gt $budget) {
        $line = $head + (Mute ("  " + $v + " uses"))
    }
    return $line
}

function New-HeatDetail($d, [int]$count, [int]$gutter) {
    $out = @()
    if ($count -le 0) { return $out }
    foreach ($t in @($d.TopLayers)) {
        if ($out.Count -ge $count) { break }
        $frac = 0.0
        if ($d.LayerPeak -gt 0) { $frac = [double]$t.S / [double]$d.LayerPeak }
        $lab = ("L" + $t.I).PadRight($gutter)
        $out += "  " + (Mute $lab) + (C (Get-HeatTint $frac) (Bar $frac 14)) + " " + (Mute ("layer " + $t.S + " uses"))
    }
    foreach ($t in @($d.TopExperts)) {
        if ($out.Count -ge $count) { break }
        $frac = 0.0
        if ($d.ExpertPeak -gt 0) { $frac = [double]$t.S / [double]$d.ExpertPeak }
        $lab = ("E" + $t.I).PadRight($gutter)
        $out += "  " + (Mute $lab) + (C (Get-HeatTint $frac) (Bar $frac 14)) + " " + (Mute ("expert " + $t.S + " uses"))
    }
    return $out
}

# Stage 2. Computes the box, the groups and every string for one key.
function New-HeatImage($d, $lay, $title, $fam) {
    $script:HeatBuilds++
    $L = [int]$d.Layers
    $E = [int]$d.Experts
    $gutter = 2 + 2 * ([string]($L - 1)).Length + 1

    $mapW = [Math]::Max(4, $lay.Inner - 4 - $gutter)
    $maxGw = [Math]::Max(1, [int][Math]::Floor($mapW / 2))
    $band = [Math]::Max(1, $lay.Body - 4)
    $maxRows = [Math]::Min($band, $L)
    $ratio = [double]$E / [double]$L
    $gh = $maxRows
    $gw = [int][Math]::Floor($gh * $ratio + 0.5)
    if ($gw -lt 1) { $gw = 1 }
    $clamped = $false
    if ($gw -gt $maxGw) {
        $clamped = $true
        $gw = $maxGw
        $gh = [int][Math]::Floor($gw / $ratio + 0.5)
        if ($gh -lt 1) { $gh = 1 }
        if ($gh -gt $maxRows) { $gh = $maxRows }
    }
    if ($gw -gt $E) { $gw = $E }
    if ($gw -lt 1) { $gw = 1 }

    $lg = New-HeatGroups $L $gh
    $eg = New-HeatGroups $E $gw
    $aggL = 1; $aggE = 1
    foreach ($g in $lg) { $w = $g[1] - $g[0] + 1; if ($w -gt $aggL) { $aggL = $w } }
    foreach ($g in $eg) { $w = $g[1] - $g[0] + 1; if ($w -gt $aggE) { $aggE = $w } }

    # Aggregate: max of the covered data cells.
    $M = $d.Matrix
    $pairs = @()
    for ($ki = 0; $ki -lt 8; $ki++) { $pairs += ($script:HeatGlyphs[$ki] + $script:HeatGlyphs[$ki]) }
    $tintTokens = @($script:Dim, $script:Muted, $script:Log)
    $look = @()
    for ($ki = 0; $ki -lt 8; $ki++) {
        $tri = New-Object 'string[]' 3
        $tri[0] = (C $tintTokens[0] $pairs[$ki])
        $tri[1] = (C $tintTokens[1] $pairs[$ki])
        $tri[2] = (C $tintTokens[2] $pairs[$ki])
        $look += ,$tri
    }
    $cellRows = @()
    $glyphRows = @()
    $cellText = @()
    $labels = @()
    for ($gi = 0; $gi -lt $gh; $gi++) {
        $l0 = $lg[$gi][0]; $l1 = $lg[$gi][1]
        $vals = New-Object 'int[]' $gw
        $glyphs = New-Object 'string[]' $gw
        $cells = New-Object 'string[]' $gw
        for ($gj = 0; $gj -lt $gw; $gj++) {
            $e0 = $eg[$gj][0]; $e1 = $eg[$gj][1]
            $mx = 0
            for ($li = $l0; $li -le $l1; $li++) {
                $off = $li * $E
                for ($ei = $e0; $ei -le $e1; $ei++) {
                    $v = $M[$off + $ei]
                    if ($v -gt $mx) { $mx = $v }
                }
            }
            $vals[$gj] = $mx
            $t = 0.0
            if ($d.Peak -gt 0) { $t = [double]$mx / [double]$d.Peak }
            if ($t -gt 1.0) { $t = 1.0 }
            $idx = [int][Math]::Floor($t * 8)
            if ($idx -gt 7) { $idx = 7 }
            $ti = 0
            if ($t -ge 0.67) { $ti = 2 } elseif ($t -ge 0.34) { $ti = 1 }
            $glyphs[$gj] = $pairs[$idx]
            $cells[$gj] = $look[$idx][$ti]
        }
        $cellRows += ,$vals
        $glyphRows += ,$glyphs
        $cellText += ,$cells
        $labels += (Get-HeatGroupLabel "L" $lg[$gi])
    }

    $labels = @($labels | ForEach-Object { $_.PadRight($gutter) })

    $pad = [Math]::Max(0, [int][Math]::Floor(($mapW - 2 * $gw) / 2))

    $shape = "$L layers x $E experts"
    $peakTail = "  peak " + $d.Peak
    $useTail = "  " + $d.Total + " uses"
    if ($lay.Compact) { $suffix = $useTail } else { $suffix = $useTail + $peakTail }
    $nameMax = $lay.Inner - 2 - $shape.Length - $suffix.Length - 2
    if ($nameMax -lt 4) { $suffix = ""; $nameMax = $lay.Inner - 2 - $shape.Length - 2 }
    if ($nameMax -lt 4) { $nameMax = 4 }
    $name = "$title"
    if ($name.Length -gt $nameMax) {
        $keep = [Math]::Max(1, $nameMax - 3)
        $name = $name.Substring(0, $keep) + "..."
    }
    $hdr = "  " + (CB $script:Text $name) + (Mute ("  " + $shape + $suffix))
    if ((Vis $hdr).Length -gt $lay.Inner) { $hdr = "  " + (CB $script:Text $name) + (Mute ("  " + $shape)) }
    $aggLong = "  max of " + $aggL + " layers x " + $aggE + " experts per cell"
    if (-not $lay.Compact -and ((Vis $hdr).Length + $aggLong.Length) -le $lay.Inner) {
        $hdr += (Mute $aggLong)
    }

    $ramp = ""
    for ($i = 0; $i -lt 8; $i++) { $ramp += (C (Get-HeatTint ($i / 7.0)) $script:HeatGlyphs[$i]) }
    $aggTxt = "max of " + $aggL + " layers x " + $aggE + " experts per cell"
    $leg = "  " + $ramp + "  " + (Mute $aggTxt)
    if (-not $lay.Compact -and ((Vis $leg).Length + ($peakTail.Length)) -le $lay.Inner) {
        $leg += (Mute $peakTail)
    }

    $meta = @{
        Layers = $L; Experts = $E; Gh = $gh; Gw = $gw; Band = $band; Clamped = $clamped
        Ratio = $ratio; Aspect = ([double]$gw / [double]$gh)
        AggL = $aggL; AggE = $aggE; Gutter = $gutter; Pad = $pad
        LayerGroups = $lg; ExpertGroups = $eg; Header = (Vis $hdr)
        GridStart = 2; GridRows = $gh; Peak = $d.Peak; Total = $d.Total
        CellMax = $cellRows
    }
    $meta.AspectErr = [Math]::Abs($meta.Aspect - $ratio) / $ratio

    $rows = New-Object System.Collections.ArrayList
    [void]$rows.Add($hdr)
    [void]$rows.Add($leg)
    $prefixes = @()
    for ($gi = 0; $gi -lt $gh; $gi++) {
        $prefixes += ("  " + (Mute $labels[$gi]) + (" " * $pad))
        [void]$rows.Add($prefixes[$gi] + (-join $cellText[$gi]))
    }
    [void]$rows.Add((New-HeatAxis $eg $gutter $pad))
    $selL = 0; $selE = 0
    if ($script:ExpL -ge 0 -and $script:ExpL -lt $L) { $selL = $script:ExpL }
    if ($script:ExpE -ge 0 -and $script:ExpE -lt $E) { $selE = $script:ExpE }
    $cursorIndex = $rows.Count
    [void]$rows.Add((New-HeatCursor $d $meta $selL $selE ($lay.Inner - 2)))
    $detailCount = $lay.Body - $rows.Count
    if ($detailCount -gt 0) {
        foreach ($x in @(New-HeatDetail $d $detailCount $gutter)) {
            if ($rows.Count -lt $lay.Body) { [void]$rows.Add($x) }
        }
    }
    while ($rows.Count -lt $lay.Body) { [void]$rows.Add("") }
    if ($rows.Count -gt $lay.Body) { $rows.RemoveRange($lay.Body, $rows.Count - $lay.Body) }

    return @{
        Out = @($rows); Meta = $meta; Labels = $labels; Glyphs = $glyphRows
        Cells = $cellText; Prefixes = $prefixes; CursorIndex = $cursorIndex; GridStart = 2
    }
}

function Get-HeatEmptyView($lay, $fam, $title, $d, $file) {
    $body = New-Object System.Collections.ArrayList
    $name = "$title"
    if (-not $name) { $name = "$fam" }
    $nameMax = $lay.Inner - 2
    if ($name.Length -gt $nameMax) { $name = $name.Substring(0, [Math]::Max(1, $nameMax - 3)) + "..." }
    [void]$body.Add("  " + (CB $script:Text $name))
    [void]$body.Add("")
    if ($d -and $d.Dense) {
        [void]$body.Add("  " + (C $script:Text "This model has no expert cache to show."))
        if (-not $lay.Compact) { [void]$body.Add("  " + (Mute "The profile marks the model as dense, so there are no experts to map.")) }
    } elseif ($d -and $d.File -and (Test-Path -LiteralPath $d.File)) {
        if ($lay.Compact) { [void]$body.Add("  " + (C $script:Text "No expert rows yet: run this model once.")) }
        else { [void]$body.Add("  " + (C $script:Text "The expert profile has no expert rows yet: run this model once.")) }
    } else {
        if ($lay.Compact) { [void]$body.Add("  " + (C $script:Text "No expert profile yet: run this once.")) }
        else { [void]$body.Add("  " + (C $script:Text "No expert profile yet: run this model once.")) }
    }
    $shape = "-"
    if ($d -and $d.Layers -gt 0 -and $d.Experts -gt 0) { $shape = "$($d.Layers) layers x $($d.Experts) experts" }
    [void]$body.Add("  " + (Mute ("shape: " + $shape)))
    if ($file) { [void]$body.Add("  " + (Mute ("file: " + (Trunc-Path "$file" ([Math]::Max(10, $lay.Inner - 10)))))) }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    $hint = (Hints @(@("f", "family"), @("r", "reload"), @("esc", "back")))
    $vin = "Experts"
    if ($fam) { $vin = "Experts - " + $fam }
    return @{ Body = @($body); Hint = $hint; Title = "Heat Map"; Heat = @{ Layers = 0; Experts = 0; Empty = $true } }
}

function Screen-Experts($lay) {
    $fams = @(Get-HeatFams)
    if ($fams.Count -eq 0) {
        return (Get-HeatEmptyView $lay "" "Heat Map" $null "")
    }
    # Follow the model that is serving. A run changes the family once; after
    # that the user can still move with F.
    $run = Get-RunningLauncher
    if ($run) {
        $rf = "$($run.family)"
        $tag = "$($run.id)|$rf"
        if ($script:HeatRun -ne $tag) {
            $script:HeatRun = $tag
            $at = -1
            for ($i = 0; $i -lt $fams.Count; $i++) { if ($fams[$i] -eq $rf) { $at = $i; break } }
            if ($at -ge 0) {
                $script:ExpFam = $at
                $script:ExpL = 0; $script:ExpE = 0
                $script:HeatImg = @{ Key = ''; Sel = ''; Base = $null; Out = $null }
            }
        }
    } else { $script:HeatRun = "" }
    if ($script:ExpFam -ge $fams.Count) { $script:ExpFam = 0 }
    if ($script:ExpFam -lt 0) { $script:ExpFam = 0 }
    $fam = $fams[$script:ExpFam]
    $file = Join-Path $Packs ($fam + "\expert-profile.txt")
    $d = Get-HeatProfile $file
    $title = Get-HeatTitle $fam
    if ($d.Model) { $title = "$($d.Model)" }
    if (-not $d.HasData) { return (Get-HeatEmptyView $lay $fam $title $d $file) }

    if ($script:ExpL -lt 0) { $script:ExpL = 0 }
    if ($script:ExpE -lt 0) { $script:ExpE = 0 }
    if ($script:ExpL -ge $d.Layers) { $script:ExpL = $d.Layers - 1 }
    if ($script:ExpE -ge $d.Experts) { $script:ExpE = $d.Experts - 1 }

    $key = "$($d.Key)|$($lay.W)|$($lay.H)|$($lay.Body)|$($lay.Inner)|$($script:Ansi)|$fam"
    $sel = "$($script:ExpL)|$($script:ExpE)"
    $hint = (Get-HeatHint)
    $titleText = "Heat Map"

    if ($script:HeatImg.Key -eq $key -and $script:HeatImg.Sel -eq $sel -and $script:HeatImg.Out) {
        return @{ Body = $script:HeatImg.Out; Hint = $hint; Title = $titleText; Heat = $script:HeatImg.Meta }
    }

    if ($script:HeatImg.Key -ne $key -or -not $script:HeatImg.Base) {
        $base = New-HeatImage $d $lay $title $fam
        $script:HeatImg = @{ Key = $key; Sel = ""; Base = $base; Out = $null; Meta = $base.Meta }
    }
    $base = $script:HeatImg.Base
    $gi = Find-HeatGroup $base.Meta.LayerGroups $script:ExpL
    $gj = Find-HeatGroup $base.Meta.ExpertGroups $script:ExpE
    $out = @($base.Out)
    $selText = (BG $script:Accent $base.Glyphs[$gi][$gj] $script:Bg)
    $out[$base.GridStart + $gi] = (New-HeatRowLine $base.Prefixes[$gi] $base.Cells[$gi] $gj $selText)
    $out[$base.CursorIndex] = New-HeatCursor $d $base.Meta $script:ExpL $script:ExpE ($lay.Inner - 2)
    $script:HeatImg.Out = $out
    $script:HeatImg.Sel = $sel
    return @{ Body = $out; Hint = $hint; Title = $titleText; Heat = $base.Meta }
}

function Handle-ExpertsKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $fams = @(Get-HeatFams)
    if ($kc -eq "F" -and $fams.Count -gt 0) {
        $script:ExpFam = ($script:ExpFam + 1) % $fams.Count
        $script:ExpL = 0; $script:ExpE = 0
        $script:HeatCache.At = [datetime]::MinValue
        $script:HeatImg = @{ Key = ''; Sel = ''; Base = $null; Out = $null }
        return $true
    }
    if ($kn -eq "UpArrow" -or $kc -eq "W") {
        if ($script:ExpL -gt 0) { $script:ExpL--; return $true }
        return $false
    }
    if ($kn -eq "DownArrow" -or $kc -eq "S") {
        $script:ExpL++
        return $true
    }
    if ($kn -eq "LeftArrow" -or $kc -eq "A") {
        if ($script:ExpE -gt 0) { $script:ExpE-- }
        return $true
    }
    if ($kn -eq "RightArrow" -or $kc -eq "D") {
        $script:ExpE++
        return $true
    }
    if ($kc -eq "R") {
        $script:HeatCache.At = [datetime]::MinValue
        $script:HeatImg = @{ Key = ''; Sel = ''; Base = $null; Out = $null }
        return $true
    }
    return $false
}
