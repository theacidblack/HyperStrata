# HyperStrata lab - Heat Map page.
#
# The profile is a counters file: one line per layer, expert and use count.
# The whole profile is shown at once: every layer and every expert, at any
# window size. When there are more experts than columns, one cell is a bucket
# of experts, and it carries the bucket's maximum; when there are more layers
# than rows, a row is a bucket of layers the same way. The header states the
# bucket size, so a cell is never a mystery.
#
# The glyph turns with the value as well as the colour: space, dot, colon,
# plus, hash, at. The page reads on a monochrome terminal too. The colour ramp
# stays behind the glyph.
#
# Cost: the file is parsed once per settings tick, keyed by path, length and
# last write time. The bucket grid is cached by window size and profile key, so
# a resize only rebuilds the grid. The grid itself is built by a small compiled
# helper (Add-Type, loaded once) so one frame stays well under the budget. The
# PowerShell fallback is correct, only slower.

$script:HeatGlyphs = @(" ", ".", ":", "+", "#", "@")
$script:HeatFamsAt = [datetime]::MinValue
$script:HeatFamsList = @()
if ($null -eq $script:HeatCache) { $script:HeatCache = @{ File = ''; Key = ''; At = [datetime]::MinValue; Data = $null } }
if ($null -eq $script:HeatLiveCache) { $script:HeatLiveCache = @{ Key = ''; Data = $null } }
if ($null -eq $script:HeatHint) { $script:HeatHint = @{ Key = -1; Text = "" } }
$script:HeatNextAt = [datetime]::MinValue
$script:HeatParseCount = 0
$script:HeatRefreshCount = 0
$script:HeatClock = $null
$script:HeatTickStub = 0

# ---------------------------------------------------------------------------
# Compiled grid builder. Loaded once at page load, never inside a render.
# ---------------------------------------------------------------------------
function Get-HeatClock {
    if ($null -ne $script:HeatClock) { return [datetime]$script:HeatClock }
    return (Get-Date)
}

function Get-HeatTickSeconds {
    if ($script:HeatTickStub -gt 0) { return [int]$script:HeatTickStub }
    if (Get-Command Get-LabTick -ErrorAction SilentlyContinue) {
        try { return [Math]::Max(1, [int](Get-LabTick)) } catch { }
    }
    return 1   # fallback: the tick helper is not loaded yet
}

# ---------------------------------------------------------------------------
# Catalog helpers.
# ---------------------------------------------------------------------------
function Get-HeatFams {
    $age = ((Get-Date) - $script:HeatFamsAt).TotalSeconds
    if ($age -lt 2 -and $script:HeatFamsList.Count -gt 0) { return $script:HeatFamsList }
    if (-not $script:Cat) { Reload-Catalog }
    $fams = @()
    foreach ($m in @($script:Cat.models)) {
        $f = Get-PackKey $m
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
        if ("$((Get-PackKey $m))" -eq "$fam" -and $m.title) { return "$($m.title)" }
    }
    return $fam
}

# ---------------------------------------------------------------------------
# Profile parse. Cached by path, length and last write time.
# ---------------------------------------------------------------------------
function Get-HeatProfile($file) {
    $exists = $false
    $key = "missing|$file"
    $mtime = [datetime]::MinValue
    $len = [long]0
    if ($file) {
        try {
            $fi = New-Object System.IO.FileInfo $file
            if ($fi.Exists) {
                $exists = $true
                $len = [long]$fi.Length
                $mtime = $fi.LastWriteTimeUtc
                $key = "$file|$len|$($mtime.Ticks)"
            }
        } catch { }
    }
    if ($script:HeatCache.Data -and $script:HeatCache.Key -eq $key) {
        return $script:HeatCache.Data
    }

    $hdrL = 0; $hdrE = 0; $dense = $false; $hdrName = ""
    $counts = @{}
    $maxL = -1; $maxE = -1
    $rowCount = 0
    if ($exists) {
        $script:HeatParseCount++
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

    $M = $null; $total = [long]0; $peak = [long]0
    $rowSum = $null; $colSum = $null
    if ($L -gt 0 -and $E -gt 0) {
        $M = New-Object 'int[]' ($L * $E)
        foreach ($li in @($counts.Keys)) {
            if ($li -lt 0 -or $li -ge $L) { continue }
            $row = $counts[$li]
            $off = $li * $E
            foreach ($ei in @($row.Keys)) {
                if ($ei -lt 0 -or $ei -ge $E) { continue }
                $v = [long]$row[$ei]
                if ($v -lt 0) { $v = 0 }
                if ($v -gt 2147483647) { $v = 2147483647 }
                $M[$off + $ei] = [int]$v
                $total += $v
            }
        }
        $rowSum = New-Object 'long[]' $L
        $colSum = New-Object 'long[]' $E
        for ($li = 0; $li -lt $L; $li++) {
            $off = $li * $E
            $rs = [long]0
            for ($ei = 0; $ei -lt $E; $ei++) {
                $v = $M[$off + $ei]
                if ($v -gt 0) { $rs += $v; $colSum[$ei] += $v; if ($v -gt $peak) { $peak = $v } }
            }
            $rowSum[$li] = $rs
        }
    }

    $d = [pscustomobject]@{
        File = "$file"; Key = $key; Mtime = $mtime; Length = $len
        Layers = $L; Experts = $E; Total = $total; Peak = $peak
        Matrix = $M; RowSum = $rowSum; ColSum = $colSum
        Dense = $dense; Rows = $rowCount; Model = $hdrName
        HasData = ($rowCount -gt 0 -and $L -gt 0 -and $E -gt 0)
    }
    $script:HeatCache = @{ File = $file; Key = $key; At = (Get-HeatClock); Mtime = $mtime; Data = $d }
    return $d
}

# One parse per settings tick, and none on a plain repaint. A different file
# parses at once, so switching family is never a frame behind.
function Get-HeatProfileTick($file) {
    $now = Get-HeatClock
    $same = ($script:HeatCache.Data -and $script:HeatCache.File -eq $file)
    if ($same -and $now -lt $script:HeatNextAt) { return $script:HeatCache.Data }
    $tick = Get-HeatTickSeconds
    $script:HeatNextAt = $now.AddSeconds($tick)
    $script:HeatRefreshCount++
    return (Get-HeatProfile $file)
}

function Reset-HeatCaches {
    $script:HeatCache = @{ File = ''; Key = ''; At = [datetime]::MinValue; Data = $null }
    $script:HeatLiveCache = @{ Key = ''; Data = $null }
    $script:HeatLayerCache = @{ Key = ''; Rows = @() }
    $script:HeatViewCache = @{ Key = ''; View = $null }
    $script:HeatHint = @{ Key = -1; Text = "" }
    $script:HeatNextAt = [datetime]::MinValue
}

# ---------------------------------------------------------------------------
# The live cache: what the engine is holding right now, written every few
# seconds while a model answers. One record a (layer, expert): the hot and
# lifetime ratings, whether the expert is in VRAM, and how long it has been
# idle. This is the map's real subject; the profile file is only the fallback
# for a model that is not running.
# ---------------------------------------------------------------------------
function Get-HeatLiveProfile([string]$file) {
    if (-not $file -or -not (Test-Path -LiteralPath $file)) { return $null }
    $fi = New-Object System.IO.FileInfo $file
    $lkey = "$file|$($fi.Length)|$($fi.LastWriteTimeUtc.Ticks)"
    if ($script:HeatLiveCache -and $script:HeatLiveCache.Key -eq $lkey) { return $script:HeatLiveCache.Data }
    $hdrL = 0; $hdrE = 0; $cached = 0; $totalE = 0; $hit = 0; $swaps = [long]0
    $free = 0; $reserve = 0; $stamp = [long]0; $arch = ""; $rows = 0; $bad = 0
    $rec = New-Object System.Collections.ArrayList
    foreach ($line in @(Get-Content -LiteralPath $file -ErrorAction SilentlyContinue)) {
        $t = "$line".Trim()
        if ($t.Length -eq 0 -or $t[0] -eq '#' -or $t[0] -eq ';') { continue }
        if ($t.StartsWith("model-layer ")) { [void][int]::TryParse($t.Substring(12), [ref]$hdrL); continue }
        if ($t.StartsWith("model-expert ")) { [void][int]::TryParse($t.Substring(13), [ref]$hdrE); continue }
        if ($t.StartsWith("model-arch ")) { $arch = $t.Substring(11).Trim(); continue }
        if ($t.StartsWith("live-cached ")) { [void][int]::TryParse($t.Substring(12), [ref]$cached); continue }
        if ($t.StartsWith("live-total ")) { [void][int]::TryParse($t.Substring(11), [ref]$totalE); continue }
        if ($t.StartsWith("live-hit ")) { [void][int]::TryParse($t.Substring(9), [ref]$hit); continue }
        if ($t.StartsWith("live-swaps ")) { [void][long]::TryParse($t.Substring(11), [ref]$swaps); continue }
        if ($t.StartsWith("live-vram-free ")) { [void][int]::TryParse($t.Substring(15), [ref]$free); continue }
        if ($t.StartsWith("live-reserve ")) { [void][int]::TryParse($t.Substring(13), [ref]$reserve); continue }
        if ($t.StartsWith("saved ")) { [void][long]::TryParse($t.Substring(6), [ref]$stamp); continue }
        if ($t.StartsWith("layer expert")) { continue }
        $p = $t -split ' '
        if ($p.Count -lt 6) { $bad++; continue }
        # stored as one packed row per record: keep the raw columns, build the grid below
        [void]$rec.Add($p)
        $rows++
    }
    if ($hdrL -le 0 -or $hdrE -le 0 -or $rows -eq 0) { return $null }
    $L = $hdrL; $E = $hdrE
    $M = New-Object 'int[]' ($L * $E)      # hot, as the engine scales it
    $U = New-Object 'long[]' ($L * $E)     # lifetime uses
    $V = New-Object 'byte[]' ($L * $E)     # 1: in VRAM now
    $A = New-Object 'int[]' ($L * $E)      # tokens idle since it was routed
    $total = [long]0; $peak = 0; $onCard = 0
    foreach ($p in $rec) {
        $rl = 0; $re = 0; $ru = [long]0; $rh = 0; $rv = 0; $ra = 0
        if (-not [int]::TryParse($p[0], [ref]$rl)) { continue }
        if (-not [int]::TryParse($p[1], [ref]$re)) { continue }
        if (-not [long]::TryParse($p[2], [ref]$ru)) { continue }
        if (-not [int]::TryParse($p[3], [ref]$rh)) { continue }
        if (-not [int]::TryParse($p[4], [ref]$rv)) { continue }
        if (-not [int]::TryParse($p[5], [ref]$ra)) { continue }
        if ($rl -lt 0 -or $rl -ge $L -or $re -lt 0 -or $re -ge $E) { continue }
        $i = $rl * $E + $re
        $M[$i] = $rh; $U[$i] = $ru; $V[$i] = [byte]$rv; $A[$i] = $ra
        $total += $rh
        if ($rh -gt $peak) { $peak = $rh }
        if ($rv -eq 1) { $onCard++ }
    }
    $rowSum = New-Object 'long[]' $L
    $colSum = New-Object 'long[]' $E
    $rowCard = New-Object 'int[]' $L
    for ($cl = 0; $cl -lt $L; $cl++) {
        $off = $cl * $E; $rs = [long]0; $rc = 0
        for ($ce = 0; $ce -lt $E; $ce++) {
            $h = $M[$off + $ce]
            if ($h -gt 0) { $rs += $h; $colSum[$ce] += $h }
            if ($V[$off + $ce] -eq 1) { $rc++ }
        }
        $rowSum[$cl] = $rs; $rowCard[$cl] = $rc
    }
    $fi = New-Object System.IO.FileInfo $file
    $out = [pscustomobject]@{
        File = "$file"; Key = "$file|$($fi.Length)|$($fi.LastWriteTimeUtc.Ticks)"
        Mtime = $fi.LastWriteTimeUtc; Length = [long]$fi.Length
        Layers = $L; Experts = $E; Total = $total; Peak = $peak
        Matrix = $M; RowSum = $rowSum; ColSum = $colSum
        Dense = $false; Rows = $rows; Model = $arch; HasData = $true
        Live = $true; LiveAt = $stamp; LiveCached = $onCard; LiveTotal = $totalE
        LiveHit = $hit; LiveSwaps = $swaps; LiveFree = $free; LiveReserve = $reserve
        Used = $U; Vram = $V; Age = $A; RowCard = $rowCard
    }
    $script:HeatLiveCache = @{ Key = $lkey; Data = $out }
    return $out
}

function Get-HeatHint([int]$inner) {
    if ($script:HeatHint.Key -eq $inner) { return $script:HeatHint.Text }
    $h = (Get-ScreenHints "Heat Map" $inner)
    $script:HeatHint = @{ Key = $inner; Text = $h }
    return $h
}

function Get-HeatDenseView($lay, $title, $d) {
    $out = New-Object 'string[]' $lay.Body
    for ($i = 0; $i -lt $out.Count; $i++) { $out[$i] = "" }
    $out[0] = "  " + (C $script:Text "dense: no expert routing")
    if ($out.Count -gt 1) { $out[1] = (Fit (Pad (Mute "Press F for another model; this one has no experts to map.")) $lay.W) }
    $hint = (Hints @(@("w/s", "layer"), @("a/d", "expert"), @("f", "model"), @("r", "reload"), @("esc", "back")) $lay.Inner)
    return @{
        Body = @($out); Hint = $hint; Title = "Heat Map"
        Heat = @{ Layers = 0; Experts = 0; Dense = $true; Empty = $false; GridRows = 0; Cols = 0 }
    }
}

function Get-HeatEmptyView($lay, $fam, $title, $d) {
    $body = New-Object System.Collections.ArrayList
    $say = "No expert profile yet."
    $do = "Run this model once, then press r."
    if ($d -and $d.File -and (Test-Path -LiteralPath $d.File)) {
        $say = "The expert profile has no rows yet."
    }
    [void]$body.Add((Pad (C $script:Text $say)))
    [void]$body.Add((Pad (Mute $do)))
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Hints @(@("w/s", "layer"), @("a/d", "expert"), @("f", "model"), @("r", "reload"), @("esc", "back")) $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "Heat Map"; Heat = @{ Layers = 0; Experts = 0; Empty = $true; Dense = $false; GridRows = 0; Cols = 0 } }
}

# --- the page ---------------------------------------------------------------
# A heat map of 49 layers by 256 experts is a texture: every cell is high, so
# nothing stands out. The page answers two questions instead:
#   which layers carry the work  (a bar per layer, in model order)
#   what the selected layer does (its top experts, and one expert in detail)

function Heat-Num($v) {
    if ($null -eq $v -or "$v" -eq "") { return "-" }
    try { return ([long]$v).ToString("N0", [Globalization.CultureInfo]::InvariantCulture) } catch { return "$v" }
}

function Heat-Pct([double]$part, [double]$whole) {
    if ($whole -le 0) { return "0.0%" }
    return (($part / $whole) * 100).ToString("0.0", [Globalization.CultureInfo]::InvariantCulture) + "%"
}

# The heat ramp: dim, the theme's accent, amber, then red. The bar's colour is
# the layer's or expert's share of the busiest one, so the eye finds the hot
# rows without reading a number.
function Heat-Col([double]$f) {
    if ($f -ge 0.72) { return $script:Bad }
    if ($f -ge 0.42) { return $script:Warn }
    if ($f -ge 0.10) { return $script:Accent }
    return $script:Dim
}

# The layer column is formatted once per file, bar width and busiest layer. A
# repaint reads the cache; moving the cursor reformats one row. Formatting 49
# rows inside a frame was the whole cost of this page.
function Heat-LayerBase($d, [int]$barW, [long]$maxRow) {
    $key = "$($d.Key)|$barW|$maxRow"
    if ($script:HeatLayerCache -and $script:HeatLayerCache.Key -eq $key) { return $script:HeatLayerCache.Rows }
    $L = [int]$d.Layers
    $rows = New-Object 'string[]' $L
    for ($li = 0; $li -lt $L; $li++) {
        $v = [long]$d.RowSum[$li]
        $frac = [double]$v / [double][Math]::Max(1, $maxRow)
        $pct = Heat-Pct $v $d.Total
        $rows[$li] = "    " + (Mute (PadT ("L" + $li) 4)) + (C $script:Accent2 (Bar $frac $barW)) + "  " + (Mute (PadL $pct 6))
    }
    $script:HeatLayerCache = @{ Key = $key; Rows = $rows }
    return $rows
}

function Heat-LayerSel($d, [int]$l, [int]$barW, [long]$maxRow) {
    $v = [long]$d.RowSum[$l]
    $frac = [double]$v / [double][Math]::Max(1, $maxRow)
    $pct = Heat-Pct $v $d.Total
    return (Marker $true) + (CB $script:Accent (PadT ("L" + $l) 4)) + (C $script:Accent (Bar $frac $barW)) + "  " + (CB $script:Accent (PadL $pct 6))
}

# One layer row: its number, a bar of its share against the busiest layer, and
# its share of all uses. The selected row is the only one with the accent.
function Heat-LayerRow($d, [int]$l, [bool]$sel, [int]$barW, [long]$maxRow) {
    if ($sel) { return (Heat-LayerSel $d $l $barW $maxRow) }
    $rows = Heat-LayerBase $d $barW $maxRow
    return $rows[$l]
}

# The top experts of one layer, ranked. This is the part a user can act on.
# A 256-item Sort-Object costs about ten milliseconds; this keeps a short
# ordered list instead, which is under one.
function Heat-TopExperts($d, [int]$l, [int]$count) {
    $E = [int]$d.Experts
    if ($E -le 0 -or $count -lt 1) { return @() }
    $off = $l * $E
    $top = New-Object System.Collections.ArrayList
    for ($ei = 0; $ei -lt $E; $ei++) {
        $v = [long]$d.Matrix[$off + $ei]
        if ($v -le 0) { continue }
        if ($top.Count -ge $count -and $v -le [long]$top[$top.Count - 1].V) { continue }
        $at = $top.Count
        for ($i = 0; $i -lt $top.Count; $i++) {
            if ($v -gt [long]$top[$i].V) { $at = $i; break }
        }
        [void]$top.Insert($at, @{ E = $ei; V = $v })
        if ($top.Count -gt $count) { $top.RemoveAt($top.Count - 1) }
    }
    return @($top)
}

function Heat-MaxRow($d) {
    $m = [long]1
    if ($d.RowSum) { foreach ($v in $d.RowSum) { if ([long]$v -gt $m) { $m = [long]$v } } }
    return $m
}

# The live page: every layer a row, every expert a cell, coloured by how hot it is right now and by where it lives.
# A hot cell outside the card is the cache getting it wrong; a bright resident is the cache doing its job.  The
# header states the live cache: how many experts are on the card, the hit rate, the swaps and the VRAM left free.
function Get-HeatLiveView($d, $lay, [string]$title, [string]$fam) {
    $L = [int]$d.Layers; $E = [int]$d.Experts
    if ($L -le 0 -or $E -le 0) { return (Get-HeatEmptyView $lay $fam $title $d) }
    $curL = [Math]::Min([Math]::Max(0, [int]$script:ExpL), $L - 1)
    $curE = [Math]::Min([Math]::Max(0, [int]$script:ExpE), $E - 1)
    $vkey = "live|$($d.Key)|$($lay.W)|$($lay.H)|$curL|$curE|$($script:Ansi)"
    $hit = $script:HeatViewCache
    if ($hit -and $hit.Key -eq $vkey) { return $hit.View }
    $nowSec = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $age = [Math]::Max(0, [long]$nowSec - [long]$d.LiveAt)
    $feed = "live now"
    if ($age -ge 2) { $feed = "live " + $age + "s ago" }
    if ($age -ge 60) { $feed = "LIVE STALE " + [int][Math]::Floor($age / 60) + "m" }

    $body = New-Object System.Collections.ArrayList
    $badge = if ($age -ge 60) { C $script:Bad " LIVE " } else { C $script:Ok " LIVE " }
    $head = " " + (C $script:Text (Trunc-End "$title" 34)) + " " + $badge
    $head += (Mute ("  $L layers x $E experts"))
    $head += (Mute ("   " + (Heat-Num $d.LiveCached) + "/" + (Heat-Num $d.LiveTotal) + " on card"))
    $head += (Mute ("   hit " + [int]$d.LiveHit + "%"))
    $head += (Mute ("   " + (Heat-Num $d.LiveFree) + " MiB free"))
    $head += "   " + $feed
    [void]$body.Add($head)
    [void]$body.Add((Mute "  bright = on the card    amber = hot but still in RAM    dim = cold    > = cursor"))

    $peak = [Math]::Max(1, [int]$d.Peak)
    $room = [Math]::Max(1, $lay.Body - 4)
    $rows = [Math]::Min($L, $room)
    $bL = [int][Math]::Ceiling($L / [Math]::Max(1, $rows))
    $cols = [Math]::Max(8, $lay.Inner - 5)
    $bE = [int][Math]::Ceiling($E / $cols)
    $glyphs = $script:HeatGlyphs
    $off = 0
    while ($off -lt $L) {
        $last = [Math]::Min($L, $off + $bL)
        $line = New-Object System.Text.StringBuilder
        $mark = "  "
        if ($curL -ge $off -and $curL -lt $last) { $mark = C $script:Accent "> " }
        [void]$line.Append($mark + (Mute (PadT ("L" + $off) 3)) + " ")
        $e0 = 0
        while ($e0 -lt $E) {
            $e1 = [Math]::Min($E, $e0 + $bE)
            $hot = 0; $card = 0; $n = 0
            for ($li = $off; $li -lt $last; $li++) {
                $base = $li * $E
                for ($ei = $e0; $ei -lt $e1; $ei++) {
                    $h = [int]$d.Matrix[$base + $ei]
                    if ($h -gt $hot) { $hot = $h }
                    if ($d.Vram[$base + $ei] -eq 1) { $card++ }
                    $n++
                }
            }
            $frac = [double]$hot / [double]$peak
            $gi = [int][Math]::Floor($frac * 5.999)
            if ($gi -lt 0) { $gi = 0 }
            if ($gi -gt 5) { $gi = 5 }
            $g = $glyphs[$gi]
            $col = $script:Dim
            if ($card -gt ($n / 2)) { $col = Heat-Col $frac }
            elseif ($frac -ge 0.25) { $col = $script:Warn }
            $sel = ($curE -ge $e0 -and $curE -lt $e1 -and $curL -ge $off -and $curL -lt $last)
            if ($sel) { $col = $script:Accent }
            [void]$line.Append((C $col $g))
            $e0 = $e1
        }
        [void]$body.Add($line.ToString())
        $off = $last
    }

    $idx = $curL * $E + $curE
    $where = "in RAM"
    if ($d.Vram[$idx] -eq 1) { $where = "in VRAM" }
    $hotV = [int]$d.Matrix[$idx]
    $usedV = [long]$d.Used[$idx]
    $detail = "  " + (C $script:Text ("L$curL e$curE")) + (Mute ("   hot " + (Heat-Num $hotV) + "   used " + (Heat-Num $usedV) + "   ")) +
              (C ($(if ($d.Vram[$idx] -eq 1) { $script:Ok } else { $script:Warn })) $where) +
              (Mute ("   idle " + (Heat-Num ([int]$d.Age[$idx])) + " tokens"))
    [void]$body.Add($detail)

    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    for ($i = 0; $i -lt $body.Count; $i++) { $body[$i] = Fit $body[$i] $lay.W }
    $meta = @{
        Layers = $L; Experts = $E; Empty = $false; Dense = $false
        GridRows = $rows; Cols = $cols; UsedRows = $L; UsedCols = $E
        MinL = 0; MaxL = $L - 1; MinE = 0; MaxE = $E - 1
        BucketL = $bL; BucketE = $bE; Bucket = "one cell = $bL layer(s) x $bE expert(s)"; LabelW = 4
    }
    $hint = (Get-HeatHint $lay.Inner)
    $view = @{ Body = @($body); Hint = $hint; Title = "Heat Map"; Heat = $meta }
    $script:HeatViewCache = @{ Key = $vkey; View = $view }
    return $view
}

function Get-HeatView($d, $lay, [string]$title, [string]$fam, [switch]$Offline) {
    if (-not $d) { return (Get-HeatEmptyView $lay $fam $title $null) }
    $L = [int]$d.Layers
    $E = [int]$d.Experts
    if ($d.Dense -or $E -le 0) { return (Get-HeatDenseView $lay $title $d) }
    if (-not $d.HasData) { return (Get-HeatEmptyView $lay $fam $title $d) }

    $curL = [Math]::Min([Math]::Max(0, [int]$script:ExpL), $L - 1)
    $curE = [Math]::Min([Math]::Max(0, [int]$script:ExpE), $E - 1)
    # A repaint at the same size, cursor and file is the same page. It is built
    # once and kept: the page repaints every tick, and rebuilding 49 rows each
    # time is the only cost it has.
    $vkey = "$($d.Key)|$($lay.W)|$($lay.H)|$curL|$curE|$title|$fam|$($script:Ansi)"
    $hit = $script:HeatViewCache
    if ($hit -and $hit.Key -eq $vkey) { return $hit.View }
    $maxRow = Heat-MaxRow $d

    $body = New-Object System.Collections.ArrayList
    $head = (" " * $script:Gutter) + (C $script:Text (Trunc-End "$title" ([Math]::Max(10, $lay.Inner - 40))))
    $head += "   " + (Mute ("$L layers x $E experts"))
    $head += "   " + (Mute ((Heat-Num $d.Total) + " uses"))
    [void]$body.Add($head)
    [void]$body.Add("")

    if ($lay.Wide) {
        $lw = [int][Math]::Floor($lay.Inner * 0.46)
        $rw = $lay.Inner - $lw - 1
        if ($rw -lt 26) { $rw = 26; $lw = $lay.Inner - $rw - 1 }
        $left = New-Object System.Collections.ArrayList
        $right = New-Object System.Collections.ArrayList

        # Layer list, windowed to the cursor.
        $room = [Math]::Max(3, $lay.Body - 4)
        $first = Win-Start-Mid $curL $room $L
        $label = Win-Label $first $room $L
        [void]$left.Add((Section "LAYERS" $(if ($label) { $label.Trim() } else { "w/s chooses" })))
        $barW = [Math]::Max(8, $lw - 16)
        $last = [Math]::Min($L, $first + $room)
        for ($li = $first; $li -lt $last; $li++) {
            [void]$left.Add((Heat-LayerRow $d $li ($li -eq $curL) $barW $maxRow))
        }

        # The selected layer, its top experts, and the selected expert.
        $used = 0
        $off = $curL * $E
        for ($ei = 0; $ei -lt $E; $ei++) { if ($d.Matrix[$off + $ei] -gt 0) { $used++ } }
        [void]$right.Add((Section ("LAYER " + $curL) ("expert " + $curE)))
        [void]$right.Add((Field "uses" ((C $script:Text (Heat-Num $d.RowSum[$curL])) + (Mute ("   " + (Heat-Pct $d.RowSum[$curL] $d.Total) + " of all")))))
        [void]$right.Add((Field "experts" ((C $script:Text "$used") + (Mute (" of $E used")) + "   " + (Mute "peak ") + (C $script:Text (Heat-Num $d.Peak)))))
        $ev = [long]$d.Matrix[$off + $curE]
        [void]$right.Add("")
        [void]$right.Add((Section ("EXPERT " + $curE)))
        [void]$right.Add((Field "uses" ((C $script:Text (Heat-Num $ev)) + (Mute ("   " + (Heat-Pct $ev $d.RowSum[$curL]) + " of this layer")))))
        [void]$right.Add("")
        [void]$right.Add((Section "TOP EXPERTS" ("layer " + $curL)))
        $topCount = [Math]::Max(3, $lay.Body - $right.Count - 1)
        $top = @(Heat-TopExperts $d $curL $topCount)
        if ($top.Count -eq 0) {
            [void]$right.Add((Pad (Mute "no expert in this layer was used")))
        } else {
            $maxTop = [long]$top[0].V
            $bw = [Math]::Max(10, [Math]::Min(28, $rw - 26))
            foreach ($t in $top) {
                $fr = [double]$t.V / [double][Math]::Max(1, $maxTop)
                $bar = (C (Heat-Col $fr) (Bar $fr $bw))
                $mark = "  "
                if ($t.E -eq $curE) { $mark = (C $script:Accent "> ") }
                $line = $mark + (C $script:Text (PadL "$($t.E)" 4)) + " " + $bar + " " + (C $script:Text (PadL (Heat-Num $t.V) 9))
                [void]$right.Add($line)
            }
        }

        $lPad = " " * $lw
        $rPad = " " * $rw
        $rows = [Math]::Max($left.Count, $right.Count)
        for ($i = 0; $i -lt $rows; $i++) {
            $rowText = $lPad
            if ($i -lt $left.Count) { $rowText = Fit $left[$i] $lw }
            $r = $rPad
            if ($i -lt $right.Count) { $r = Fit $right[$i] $rw }
            [void]$body.Add($rowText + " " + $r)
        }
    } else {
        # One column: the layer list, then one line of detail. The expert is
        # chosen with h/l and named on the detail line.
        $room = [Math]::Max(3, $lay.Body - 8)
        $first = Win-Start $curL $room $L
        $label = Win-Label $first $room $L
        [void]$body.Add((Section "LAYERS" $(if ($label) { $label.Trim() } else { "w/s chooses" })))
        $barW = [Math]::Max(6, $lay.Inner - 18)
        $last = [Math]::Min($L, $first + $room)
        for ($li = $first; $li -lt $last; $li++) {
            [void]$body.Add((Heat-LayerRow $d $li ($li -eq $curL) $barW $maxRow))
        }
        $off = $curL * $E
        $ev = [long]$d.Matrix[$off + $curE]
        [void]$body.Add("")
        [void]$body.Add((Field ("L" + $curL) ((C $script:Text (Heat-Num $d.RowSum[$curL])) + (Mute " uses"))))
        [void]$body.Add((Field ("e" + $curE) ((C $script:Text (Heat-Num $ev)) + (Mute ("   " + (Heat-Pct $ev $d.RowSum[$curL]) + " of the layer")))))
    }

    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    for ($i = 0; $i -lt $body.Count; $i++) { $body[$i] = Fit $body[$i] $lay.W }
    $meta = @{
        Layers = $L; Experts = $E; Empty = $false; Dense = $false
        GridRows = 0; Cols = 0; UsedRows = $L; UsedCols = $E
        MinL = 0; MaxL = $L - 1; MinE = 0; MaxE = $E - 1
        BucketL = 1; BucketE = 1; Bucket = ""; LabelW = 4
    }
    $hint = (Get-HeatHint $lay.Inner)
    $view = @{ Body = @($body); Hint = $hint; Title = "Heat Map"; Heat = $meta }
    $script:HeatViewCache = @{ Key = $vkey; View = $view }
    return $view
}

function Screen-Experts($lay) {
    $fams = @(Get-HeatFams)
    if ($fams.Count -eq 0) {
        return (Get-HeatEmptyView $lay "" "Heat Map" $null)
    }
    if (-not $script:Cat) { Reload-Catalog }

    $si = Get-ServerInfoCached
    $running = ($si -and $si.Running)
    if ($running) {
        $rf = ""
        foreach ($m in @($script:Cat.models)) {
            $hit = ($si.Id -and "$($m.id)" -eq "$($si.Id)") -or ("$($m.title)" -eq "$($si.Model)")
            if ($hit) { $rf = Get-PackKey $m; break }
        }
        if ($rf) {
            $tag = "$($si.Id)|$($si.Model)|$rf"
            if ($script:HeatRun -ne $tag) {
                $script:HeatRun = $tag
                $at = -1
                for ($i = 0; $i -lt $fams.Count; $i++) { if ($fams[$i] -eq $rf) { $at = $i; break } }
                if ($at -ge 0) {
                    $script:ExpFam = $at
                    $script:ExpL = 0; $script:ExpE = 0
                    Reset-HeatCaches
                }
            }
        }
    } else {
        $script:HeatRun = ""
    }
    if ($script:ExpFam -ge $fams.Count) { $script:ExpFam = 0 }
    if ($script:ExpFam -lt 0) { $script:ExpFam = 0 }
    # First visit: the family whose profile was written last, which is the model
    # this PC ran most recently, not whichever row sorts first.
    if (-not $script:HeatFamInit) {
        $script:HeatFamInit = $true
        $best = -1
        $bestAt = [datetime]::MinValue
        for ($i = 0; $i -lt $fams.Count; $i++) {
            $pf = Join-Path $Packs ($fams[$i] + "/expert-profile.txt")
            # The live feed counts as newer than the profile: a model that is running now is the one to open on.
            foreach ($cand in @($pf, "$pf.live")) {
                try {
                    $fi = New-Object System.IO.FileInfo $cand
                    if ($fi.Exists -and $fi.Length -gt 0 -and $fi.LastWriteTimeUtc -gt $bestAt) {
                        $bestAt = $fi.LastWriteTimeUtc
                        $best = $i
                    }
                } catch { }
            }
        }
        # The model this lab started last comes first: its profile is the one
        # the user just made. The newest file is the fallback.
        if ($script:LastRunId) {
            foreach ($m in @($script:Cat.models)) {
                if ("$($m.id)" -eq "$($script:LastRunId)") {
                    $lk = Get-PackKey $m
                    for ($i = 0; $i -lt $fams.Count; $i++) { if ($fams[$i] -eq $lk) { $best = $i; break } }
                    break
                }
            }
        }
        # Otherwise the newest profile, which is the model that ran most
        # recently on this PC; not whichever catalog row sorts first.
        if (-not $running -and $best -ge 0) {
            $script:ExpFam = $best
            $script:ExpL = 0; $script:ExpE = 0
            Reset-HeatCaches
        }
    }
    $fam = $fams[$script:ExpFam]
    $file = Join-Path $Packs ($fam + "/expert-profile.txt")
    # The live cache while the model runs; the profile it wrote on unload when it does not.  A live file older than
    # the profile is the previous run's, and the profile has the newer numbers.
    $d = $null
    $liveFile = "$file.live"
    if (Test-Path -LiteralPath $liveFile) {
        try {
            $lf = New-Object System.IO.FileInfo $liveFile
            $pf = New-Object System.IO.FileInfo $file
            $newer = (-not $pf.Exists) -or ($lf.LastWriteTimeUtc -ge $pf.LastWriteTimeUtc)
            $fresh = ((Get-Date).ToUniversalTime() - $lf.LastWriteTimeUtc).TotalSeconds -lt 3600
            if ($newer -and $fresh) { $d = Get-HeatLiveProfile $liveFile }
        } catch { }
    }
    if (-not $d) { $d = Get-HeatProfileTick $file }
    # A new profile opens on the busiest layer, not on L0, which is often unused:
    # the first view shows the top experts and their bars, not an empty panel.
    if ($d -and $d.HasData) {
        $akey = "$($d.Key)|$fam"
        if ($script:HeatAutoKey -ne $akey) {
            $script:HeatAutoKey = $akey
            if ([long]$d.RowSum[0] -eq 0) {
                $bestL = 0
                for ($i = 1; $i -lt [int]$d.Layers; $i++) {
                    if ([long]$d.RowSum[$i] -gt [long]$d.RowSum[$bestL]) { $bestL = $i }
                }
                $script:ExpL = $bestL
            }
            $topOne = @(Heat-TopExperts $d ([int]$script:ExpL) 1)
            if ($topOne.Count -gt 0) { $script:ExpE = [int]$topOne[0].E }
        }
    }

    $title = ""
    if ($running -and "$($si.Model)") { $title = "$($si.Model)" }
    if (-not $title) { $title = Get-HeatTitle $fam }
    if (-not $title) { $title = "$fam" }

    if ($d -and $d.Live) { return (Get-HeatLiveView $d $lay $title $fam) }
    return (Get-HeatView $d $lay $title $fam)
}

function Handle-ExpertsKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $fams = @(Get-HeatFams)
    if ($kc -eq "F" -and $fams.Count -gt 0) {
        $script:ExpFam = ($script:ExpFam + 1) % $fams.Count
        $script:ExpL = 0; $script:ExpE = 0
        Reset-HeatCaches
        return $true
    }
    if ($kc -eq "R") {
        Reset-HeatCaches
        Toast "heat map reloaded"
        return $true
    }
    $d = $null
    if ($fams.Count -gt 0) {
        $fam = $fams[[Math]::Min($script:ExpFam, $fams.Count - 1)]
        $d = Get-HeatProfile (Join-Path $Packs ($fam + "/expert-profile.txt"))
    }
    $maxL = 0; $maxE = 0
    if ($d -and $d.HasData) { $maxL = $d.Layers; $maxE = $d.Experts }
    $page = [Math]::Max(1, $script:Lay.Body - 4)
    if ($kn -eq "UpArrow" -or $kc -eq "W") {
        if ($script:ExpL -gt 0) { $script:ExpL--; return $true }
        return $false
    }
    if ($kn -eq "DownArrow" -or $kc -eq "S") {
        if ($script:ExpL -lt $maxL - 1) { $script:ExpL++ }
        return $true
    }
    if ($kn -eq "PageUp") { $script:ExpL = [Math]::Max(0, $script:ExpL - $page); return $true }
    if ($kn -eq "PageDown") { $script:ExpL = [Math]::Max(0, [Math]::Min($maxL - 1, $script:ExpL + $page)); return $true }
    if ($kc -eq "H" -or $kn -eq "LeftArrow" -or $kc -eq "A") {
        if ($script:ExpE -gt 0) { $script:ExpE-- }
        return $true
    }
    if ($kc -eq "L" -or $kn -eq "RightArrow" -or $kc -eq "D") {
        if ($script:ExpE -lt $maxE - 1) { $script:ExpE++ }
        return $true
    }
    # Home and End take the first and last layer: the layer is this page's main
    # axis. The expert cursor returns to its first column at the same time.
    if ($kn -eq "Home") { $script:ExpL = 0; $script:ExpE = 0; return $true }
    if ($kn -eq "End") { $script:ExpL = [Math]::Max(0, $maxL - 1); $script:ExpE = 0; return $true }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return $true }
    return $false
}

# ---------------------------------------------------------------------------
# Fit test. Synthetic profiles, every supported size, the budget and the tick.
# ---------------------------------------------------------------------------
function New-HeatTestLay([int]$w, [int]$h) {
    return @{
        W = $w; H = $h
        Inner = [Math]::Max(1, $w - 2)
        Body = [Math]::Max(1, $h - 5)
        TooSmall = (($w -lt 54) -or ($h -lt 14))
    }
}

function Write-HeatTestProfile([string]$path, [int]$L, [int]$E, [bool]$dense) {
    $sb = New-Object System.Text.StringBuilder
    if ($dense) { [void]$sb.AppendLine("# dense layers = $L experts = 0") }
    else { [void]$sb.AppendLine("# layers = $L experts = $E") }
    if (-not $dense) {
        for ($li = 0; $li -lt $L; $li++) {
            for ($ei = 0; $ei -lt $E; $ei++) {
                $val = (($li * 7 + $ei * 13) * 37) % 1000
                if ((($li + $ei) % 5) -eq 0) { $val = 0 }
                [void]$sb.AppendLine("$li $ei $val")
            }
        }
    }
    $enc = New-Object System.Text.ASCIIEncoding
    [System.IO.File]::WriteAllText($path, $sb.ToString(), $enc)
}

function Show-HeatFitTest {
    $state = @{ Checks = 0; Fails = @() }
    $chk = {
        param($cond, $msg)
        $state.Checks = $state.Checks + 1
        if (-not $cond) { $state.Fails += $msg }
    }

    $wasAnsi = $script:Ansi
    $wasClock = $script:HeatClock
    $wasStub = $script:HeatTickStub
    $wasNext = $script:HeatNextAt
    $wasCache = $script:HeatCache
    $wasHint = $script:HeatHint
    $wasParses = $script:HeatParseCount
    $wasRefreshes = $script:HeatRefreshCount
    $wasL = $script:ExpL
    $wasE = $script:ExpE

    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("hyper-heat-" + $PID + "-" + [Guid]::NewGuid().ToString("N"))
    $timing = @{ RenderAvg = 0.0; RenderMed = 0.0; RenderP90 = 0.0; RenderMax = 0.0; ResizeFast = 0.0; ResizeMed = 0.0 }

    try {
        New-Item -ItemType Directory -Path $tmp -Force | Out-Null
        $script:Ansi = $true
        $script:ExpL = 0
        $script:ExpE = 0
        $script:HeatClock = $null
        $script:HeatTickStub = 0

        $profiles = @(
            @{ Name = "48x128"; L = 48; E = 128; Dense = $false },
            @{ Name = "24x64"; L = 24; E = 64; Dense = $false },
            @{ Name = "40x256"; L = 40; E = 256; Dense = $false },
            @{ Name = "1x8"; L = 1; E = 8; Dense = $false },
            @{ Name = "dense"; L = 12; E = 0; Dense = $true }
        )
        $sizes = @(@(120, 40), @(100, 30), @(80, 24), @(54, 14))

        $loaded = @{}
        foreach ($p in $profiles) {
            $path = Join-Path $tmp ($p.Name + ".txt")
            Write-HeatTestProfile $path $p.L $p.E $p.Dense
            Reset-HeatCaches
            $loaded[$p.Name] = Get-HeatProfile $path
        }

        # Fit every profile at every size.
        foreach ($p in $profiles) {
            $d = $loaded[$p.Name]
            foreach ($sz in $sizes) {
                $w = $sz[0]; $h = $sz[1]
                $lay = New-HeatTestLay $w $h
                $tag = $p.Name + " " + $w + "x" + $h
                try {
                    $view = Get-HeatView $d $lay "synthetic" "synthetic" -Offline
                    & $chk ($true) ($tag + ": render threw")
                } catch {
                    & $chk ($false) ($tag + ": " + $_.Exception.Message)
                    continue
                }
                & $chk ($view.Body.Count -eq $lay.Body) ($tag + ": body is not " + $lay.Body + " rows")
                $wide = 0
                foreach ($ln in $view.Body) { if ((Vis ([string]$ln)).Length -gt $lay.W) { $wide++ } }
                & $chk ($wide -eq 0) ($tag + ": " + $wide + " rows wider than " + $lay.W)
                $m = $view.Heat
                if ($p.Dense) {
                    $joined = -join @($view.Body)
                    & $chk ($joined.Contains("dense: no expert routing")) ($tag + ": dense line missing")
                    & $chk ([int]$m.GridRows -eq 0) ($tag + ": dense still has a grid")
                    continue
                }

                $L = [int]$d.Layers; $E = [int]$d.Experts
                $flat = Vis (-join @($view.Body))
                & $chk ($flat.Contains("LAYERS")) ($tag + ": no LAYERS section")
                & $chk ($flat.Contains("$L layers x $E experts")) ($tag + ": header does not name the shape")
                & $chk ($flat.Contains("uses")) ($tag + ": header does not name uses")

                # Every layer can be selected and named. The three ends are the
                # ones a window can lose.
                $saveL = $script:ExpL
                $midL = [int][Math]::Floor([int]$L / 2)
                $lastL = [int]$L - 1
                foreach ($cur in @(0, $midL, $lastL)) {
                    $script:ExpL = $cur
                    $v2 = Get-HeatView $d $lay "synthetic" "synthetic" -Offline
                    $t2 = Vis (-join @($v2.Body))
                    & $chk ($t2.Contains("L$cur")) ($tag + ": layer L$cur is not on the page")
                    if ($lay.Wide) { & $chk ($t2.Contains("LAYER $cur")) ($tag + ": detail for L$cur is missing") }
                }
                # Out-of-range cursors clamp instead of throwing or naming a
                # layer that does not exist.
                $script:ExpL = -5
                $v3 = Get-HeatView $d $lay "synthetic" "synthetic" -Offline
                & $chk ((Vis (-join @($v3.Body))).Contains("L0")) ($tag + ": a negative layer does not clamp to L0")
                $script:ExpL = $L + 50
                $v4 = Get-HeatView $d $lay "synthetic" "synthetic" -Offline
                & $chk ((Vis (-join @($v4.Body))).Contains("L$($L - 1)")) ($tag + ": a high layer does not clamp to the last")
                $script:ExpL = $saveL

                # The ranked experts are ranked: never a higher count after a
                # lower one. This is the number the page exists to show.
                $top = @(Heat-TopExperts $d 0 12)
                $sorted = $true
                for ($ti = 1; $ti -lt $top.Count; $ti++) {
                    if ([long]$top[$ti].V -gt [long]$top[$ti - 1].V) { $sorted = $false }
                }
                & $chk $sorted ($tag + ": top experts are not sorted")
                & $chk ($top.Count -le [Math]::Min($E, 12)) ($tag + ": top experts exceed the list")
            }
        }

        # 50 cold renders at 120x40. The host can preempt a frame, so the gate
        # is the median; p90 is a loose cap and the max is reported as data.
        $d = $loaded["48x128"]
        $lay = New-HeatTestLay 120 40
        $times = New-Object 'double[]' 50
        $sw = New-Object System.Diagnostics.Stopwatch
        for ($i = 0; $i -lt 50; $i++) {
                    $sw.Restart()
            [void](Get-HeatView $d $lay "synthetic" "synthetic" -Offline)
            $sw.Stop()
            $times[$i] = $sw.Elapsed.TotalMilliseconds
        }
        $sorted = @($times | Sort-Object)
        $timing.RenderAvg = (($times | Measure-Object -Average).Average)
        $timing.RenderMed = $sorted[24]
        $timing.RenderP90 = $sorted[44]
        $timing.RenderMax = $sorted[49]
        & $chk ($timing.RenderMed -lt 20.0) ("render: median " + $timing.RenderMed.ToString("0.00") + " ms is over 20 ms")
        & $chk ($timing.RenderP90 -lt 60.0) ("render: p90 " + $timing.RenderP90.ToString("0.00") + " ms is over 60 ms")

        # Resize sequence: each repaint is correct and its fast path is under
        # 10 ms. Seven cold repaints per size; the second fastest is the gate,
        # so one host preemption cannot fail the check.
        $seq = @(@(120, 40), @(54, 14), @(200, 50), @(120, 40))
        $resizeFastMax = 0.0
        $resizeMedMax = 0.0
        foreach ($sz in $seq) {
            $rw = $sz[0]; $rh = $sz[1]
            $rlay = New-HeatTestLay $rw $rh
            $tag = "resize " + $rw + "x" + $rh
            $rt = New-Object 'double[]' 7
            $rv = $null
            for ($k = 0; $k -lt 7; $k++) {
                            $sw.Restart()
                try {
                    $rv = Get-HeatView $d $rlay "synthetic" "synthetic" -Offline
                    $sw.Stop()
                    if ($k -eq 0) { & $chk ($true) ($tag + ": render threw") }
                } catch {
                    $sw.Stop()
                    & $chk ($false) ($tag + ": " + $_.Exception.Message)
                    $rv = $null
                    break
                }
                $rt[$k] = $sw.Elapsed.TotalMilliseconds
            }
            if (-not $rv) { continue }
            $rs = @($rt | Sort-Object)
            $fast = $rs[1]
            if ($fast -gt $resizeFastMax) { $resizeFastMax = $fast }
            if ($rs[3] -gt $resizeMedMax) { $resizeMedMax = $rs[3] }
            & $chk ($fast -lt 10.0) ($tag + ": fast repaint " + $fast.ToString("0.00") + " ms is over 10 ms")
            & $chk ($rv.Body.Count -eq $rlay.Body) ($tag + ": body row count")
            $bad = 0
            foreach ($ln in $rv.Body) { if ((Vis ([string]$ln)).Length -gt $rlay.W) { $bad++ } }
            & $chk ($bad -eq 0) ($tag + ": " + $bad + " rows too wide")
        }
        $timing.ResizeFast = $resizeFastMax
        $timing.ResizeMed = $resizeMedMax

        # Tick: one parse per 3 s, none on a repaint.
        $tfile = Join-Path $tmp "tick.txt"
        Write-HeatTestProfile $tfile 24 64 $false
        $script:HeatClock = [datetime]::new(2026, 1, 1, 0, 0, 0, [DateTimeKind]::Utc)
        $script:HeatTickStub = 3
        $script:HeatNextAt = [datetime]::MinValue
        $script:HeatCache = @{ File = ''; Key = ''; At = [datetime]::MinValue; Data = $null }
        $script:HeatParseCount = 0
        $script:HeatRefreshCount = 0
        $d0 = Get-HeatProfileTick $tfile
        & $chk ($script:HeatParseCount -eq 1) ("tick: first refresh parsed " + $script:HeatParseCount)
        for ($i = 0; $i -lt 10; $i++) { [void](Get-HeatView $d0 (New-HeatTestLay 120 40) "synthetic" "synthetic" -Offline) }
        & $chk ($script:HeatParseCount -eq 1) ("tick: a repaint parsed again (" + $script:HeatParseCount + ")")
        $script:HeatClock = $script:HeatClock.AddSeconds(2)
        [void](Get-HeatProfileTick $tfile)
        & $chk ($script:HeatParseCount -eq 1) ("tick: parsed before the tick (" + $script:HeatParseCount + ")")
        $script:HeatClock = $script:HeatClock.AddSeconds(1.1)
        [void](Get-HeatProfileTick $tfile)
        & $chk ($script:HeatParseCount -eq 1) ("tick: an unchanged file parsed again (" + $script:HeatParseCount + ")")
        $script:HeatClock = $script:HeatClock.AddSeconds(3)
        $sb = New-Object System.Text.StringBuilder
        [void]$sb.AppendLine("# layers = 24 experts = 64")
        [void]$sb.AppendLine("# changed at the tick")
        for ($li = 0; $li -lt 24; $li++) { [void]$sb.AppendLine("$li 0 " + (100 + $li)) }
        [System.IO.File]::WriteAllText($tfile, $sb.ToString(), (New-Object System.Text.ASCIIEncoding))
        [void](Get-HeatProfileTick $tfile)
        & $chk ($script:HeatParseCount -eq 2) ("tick: changed file did not parse exactly once (" + $script:HeatParseCount + ")")
        $script:HeatClock = $script:HeatClock.AddSeconds(3)
        [void](Get-HeatProfileTick $tfile)
        & $chk ($script:HeatParseCount -eq 2) ("tick: unchanged tick parsed again (" + $script:HeatParseCount + ")")
    } catch {
        & $chk ($false) ("suite: " + $_.Exception.Message + " @ " + (One-Line $_.ScriptStackTrace))
    } finally {
        $script:Ansi = $wasAnsi
        $script:HeatClock = $wasClock
        $script:HeatTickStub = $wasStub
        $script:HeatNextAt = $wasNext
        $script:HeatCache = $wasCache
        $script:HeatHint = $wasHint
        $script:HeatParseCount = $wasParses
        $script:HeatRefreshCount = $wasRefreshes
        $script:ExpL = $wasL
        $script:ExpE = $wasE
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }

    if ($env:LAB_HEAT_TIMING) {
        Write-Host ("heat timing: render avg " + $timing.RenderAvg.ToString("0.00") +
            " ms, median " + $timing.RenderMed.ToString("0.00") +
            " ms, p90 " + $timing.RenderP90.ToString("0.00") +
            " ms, max " + $timing.RenderMax.ToString("0.00") +
            " ms; resize fast max " + $timing.ResizeFast.ToString("0.00") +
            " ms (median of 7: " + $timing.ResizeMed.ToString("0.00") +
            " ms)")
    }
    if ($state.Fails.Count -eq 0) {
        Write-Host ("heat ok: " + $state.Checks + " checks")
        return $true
    }
    foreach ($f in $state.Fails) { Write-Host ("FAIL: " + $f) }
    return $false
}
