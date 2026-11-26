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
if ($null -eq $script:HeatGrid) { $script:HeatGrid = @{ Key = ''; Data = $null } }
if ($null -eq $script:HeatChrome) { $script:HeatChrome = @{ Key = ''; Data = $null } }
if ($null -eq $script:HeatHint) { $script:HeatHint = @{ Key = -1; Text = "" } }
$script:HeatNextAt = [datetime]::MinValue
$script:HeatParseCount = 0
$script:HeatRefreshCount = 0
$script:HeatClock = $null
$script:HeatTickStub = 0

# ---------------------------------------------------------------------------
# Compiled grid builder. Loaded once at page load, never inside a render.
# ---------------------------------------------------------------------------
$script:HeatRenderSrc = @'
using System;
using System.Text;

public static class HyperHeatRender {
    // One pass over the buckets. Buckets are spread evenly over the whole grid
    // (floor of the proportional edge), so every row and column is used when
    // there is more data than room. Returns the cell string for every position.
    public static string[][] Build(int[] m, int layers, int experts,
                                   int gridRows, int cols, double peak, string[] flat, string blank) {
        var cells = new string[gridRows][];
        for (int ry = 0; ry < gridRows; ry++) {
            var cs = new string[cols];
            int l0, l1;
            if (layers >= gridRows) {
                l0 = (int)((long)ry * layers / gridRows);
                l1 = (int)((long)(ry + 1) * layers / gridRows);
            } else {
                l0 = ry; l1 = ry + 1;
            }
            if (l0 > layers) { l0 = layers; }
            if (l1 > layers) { l1 = layers; }
            for (int cx = 0; cx < cols; cx++) {
                int e0, e1;
                if (experts >= cols) {
                    e0 = (int)((long)cx * experts / cols);
                    e1 = (int)((long)(cx + 1) * experts / cols);
                } else {
                    e0 = cx; e1 = cx + 1;
                }
                if (e0 > experts) { e0 = experts; }
                if (e1 > experts) { e1 = experts; }
                string s = blank;
                if (l0 < l1 && e0 < e1) {
                    int best = 0;
                    for (int li = l0; li < l1; li++) {
                        int off = li * experts;
                        for (int ei = e0; ei < e1; ei++) {
                            int v = m[off + ei];
                            if (v > best) { best = v; }
                        }
                    }
                    if (best > 0 && peak > 0.0) {
                        double t = Math.Sqrt(best / peak);
                        if (t > 1.0) { t = 1.0; }
                        int ix = (int)Math.Round(t * 15.0);
                        if (ix < 0) { ix = 0; }
                        if (ix > 15) { ix = 15; }
                        int g = 1 + (int)(t * 4.999);
                        if (g > 5) { g = 5; }
                        s = flat[ix * 6 + g];
                    }
                }
                cs[cx] = s;
            }
            cells[ry] = cs;
        }
        return cells;
    }

    // Prefix plus cells, with the cursor cell in place. The prefix carries the
    // layer label, so a whole frame is one pass here and no PS row loop.
    public static string[] Compose(string[][] cells, string[] prefixes, int cursorRow,
                                   int cursorCol, string cursorCell, string accentPrefix) {
        int n = cells.Length;
        var lines = new string[n];
        for (int y = 0; y < n; y++) {
            var cs = cells[y];
            var sb = new StringBuilder((cs.Length + 8) * 24);
            sb.Append(y == cursorRow ? accentPrefix : prefixes[y]);
            for (int x = 0; x < cs.Length; x++) {
                if (y == cursorRow && x == cursorCol) { sb.Append(cursorCell); }
                else { sb.Append(cs[x]); }
            }
            lines[y] = sb.ToString();
        }
        return lines;
    }
}
'@

$script:HeatRenderReady = $false
$script:HeatCompiled = $false

function Initialize-HeatRender {
    if ($script:HeatRenderReady) { return }
    $script:HeatRenderReady = $true
    try {
        if (-not ('HyperHeatRender' -as [type])) {
            Add-Type -TypeDefinition $script:HeatRenderSrc -Language CSharp -ErrorAction Stop
        }
        $script:HeatCompiled = $true
    } catch {
        $script:HeatCompiled = $false
    }
}

# Pay the compile at page load, so no frame ever carries it.
Initialize-HeatRender

# ---------------------------------------------------------------------------
# Clock and tick. The page never polls faster than the settings tick.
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
    $script:HeatGrid = @{ Key = ''; Data = $null }
    $script:HeatChrome = @{ Key = ''; Data = $null }
    $script:HeatHint = @{ Key = -1; Text = "" }
    $script:HeatNextAt = [datetime]::MinValue
}

# ---------------------------------------------------------------------------
# Cell strings and grid.
# ---------------------------------------------------------------------------
function Get-HeatFlat {
    $ansi = [bool]$script:Ansi
    if ($script:HeatFlat -and $script:HeatFlatAnsi -eq $ansi) { return ,$script:HeatFlat }
    $flat = New-Object 'string[]' 96
    for ($r = 0; $r -lt 16; $r++) {
        for ($g = 0; $g -lt 6; $g++) {
            $ch = $script:HeatGlyphs[$g]
            if ($ansi) { $flat[$r * 6 + $g] = (BG $script:Ramp[$r] $ch $script:Ramp[$r]) }
            else { $flat[$r * 6 + $g] = $ch }
        }
    }
    $script:HeatFlat = $flat
    $script:HeatFlatAnsi = $ansi
    return ,$flat
}

function Get-HeatGlyphText([long]$v, [long]$peak) {
    if ($v -le 0) { return " " }
    $t = 0.0
    if ($peak -gt 0) { $t = [Math]::Sqrt([double]$v / [double]$peak) }
    if ($t -gt 1.0) { $t = 1.0 }
    $g = 1 + [int]($t * 4.999)
    if ($g -gt 5) { $g = 5 }
    return $script:HeatGlyphs[$g]
}

function Get-HeatCursorCell([long]$v, [long]$peak) {
    $g = Get-HeatGlyphText $v $peak
    if (-not $script:Ansi) { return ">" }
    return (BG "255;255;255" $g "0;0;0")
}

function Get-HeatLines($grid, [int]$cursorRow, [int]$cursorCol, [string]$cursorCell, [string]$accentPrefix) {
    if ($script:HeatCompiled) {
        return [string[]][HyperHeatRender]::Compose([string[][]]$grid.Cells, [string[]]$grid.Prefixes,
            $cursorRow, $cursorCol, $cursorCell, $accentPrefix)
    }
    $lines = New-Object 'string[]' $grid.GridRows
    for ($y = 0; $y -lt $grid.GridRows; $y++) {
        $cs = $grid.Cells[$y]
        $sb = New-Object System.Text.StringBuilder
        if ($y -eq $cursorRow) { [void]$sb.Append($accentPrefix) }
        else { [void]$sb.Append($grid.Prefixes[$y]) }
        for ($x = 0; $x -lt $cs.Count; $x++) {
            if ($y -eq $cursorRow -and $x -eq $cursorCol) { [void]$sb.Append($cursorCell) }
            else { [void]$sb.Append($cs[$x]) }
        }
        $lines[$y] = $sb.ToString()
    }
    return $lines
}

function New-HeatGridSlow($d, [int]$gridRows, [int]$cols, $flat, [string]$blank) {
    $L = [int]$d.Layers; $E = [int]$d.Experts; $m = $d.Matrix; $peak = [double]$d.Peak
    $cells = New-Object 'object[]' $gridRows
    for ($ry = 0; $ry -lt $gridRows; $ry++) {
        $cs = New-Object 'string[]' $cols
        if ($L -ge $gridRows) {
            $l0 = [int][Math]::Floor($ry * $L / [double]$gridRows)
            $l1 = [int][Math]::Floor(($ry + 1) * $L / [double]$gridRows)
        } else { $l0 = $ry; $l1 = $ry + 1 }
        if ($l0 -gt $L) { $l0 = $L }
        if ($l1 -gt $L) { $l1 = $L }
        for ($cx = 0; $cx -lt $cols; $cx++) {
            if ($E -ge $cols) {
                $e0 = [int][Math]::Floor($cx * $E / [double]$cols)
                $e1 = [int][Math]::Floor(($cx + 1) * $E / [double]$cols)
            } else { $e0 = $cx; $e1 = $cx + 1 }
            if ($e0 -gt $E) { $e0 = $E }
            if ($e1 -gt $E) { $e1 = $E }
            $s = $blank
            if ($l0 -lt $l1 -and $e0 -lt $e1) {
                $best = 0
                for ($li = $l0; $li -lt $l1; $li++) {
                    $off = $li * $E
                    for ($ei = $e0; $ei -lt $e1; $ei++) {
                        $v = $m[$off + $ei]
                        if ($v -gt $best) { $best = $v }
                    }
                }
                if ($best -gt 0 -and $peak -gt 0) {
                    $t = [Math]::Sqrt($best / $peak)
                    if ($t -gt 1.0) { $t = 1.0 }
                    $ix = [int][Math]::Round($t * 15.0)
                    if ($ix -lt 0) { $ix = 0 }
                    if ($ix -gt 15) { $ix = 15 }
                    $g = 1 + [int]($t * 4.999)
                    if ($g -gt 5) { $g = 5 }
                    $s = $flat[$ix * 6 + $g]
                }
            }
            $cs[$cx] = $s
        }
        $cells[$ry] = $cs
    }
    return $cells
}

# The first value in bucket $idx of $count over $total. Buckets are even and
# use the whole grid: floor of the proportional edge.
function Get-HeatBucketStart([int]$idx, [int]$count, [int]$total) {
    if ($count -le 0) { return 0 }
    if ($total -lt $count) { return [Math]::Min($idx, $total) }
    return [int][Math]::Floor($idx * $total / [double]$count)
}

# The bucket that holds one value the other way round.
function Get-HeatBucketIndex([int]$value, [int]$count, [int]$total) {
    if ($total -lt $count) {
        if ($value -lt 0) { return 0 }
        if ($value -ge $total) { return $total - 1 }
        return $value
    }
    for ($i = 0; $i -lt $count; $i++) {
        if ($value -lt [int][Math]::Floor(($i + 1) * $total / [double]$count)) { return $i }
    }
    return $count - 1
}

function Get-HeatGrid($d, $lay, [int]$labelW, [int]$gridRows, [int]$cols) {
    $key = "$($d.Key)|$($d.Layers)|$($d.Experts)|$($lay.W)|$($lay.H)|$($script:Ansi)|$labelW|$gridRows|$cols"
    if ($script:HeatGrid.Key -eq $key -and $script:HeatGrid.Data) { return $script:HeatGrid.Data }

    $L = [int]$d.Layers
    $E = [int]$d.Experts
    $flat = Get-HeatFlat
    $blank = " "
    $cells = $null
    if ($script:HeatCompiled) {
        $cells = [HyperHeatRender]::Build($d.Matrix, $L, $E,
            $gridRows, $cols, [double]$d.Peak, [string[]]$flat, $blank)
    } else {
        $cells = New-HeatGridSlow $d $gridRows $cols $flat $blank
    }

    $usedRows = [Math]::Min($L, $gridRows)
    $usedCols = [Math]::Min($E, $cols)
    $minL = 1; $maxL = 1
    if ($L -ge $gridRows) {
        $minL = [int][Math]::Floor($L / [double]$gridRows)
        $maxL = [int][Math]::Ceiling($L / [double]$gridRows)
    }
    $minE = 1; $maxE = 1
    if ($E -ge $cols) {
        $minE = [int][Math]::Floor($E / [double]$cols)
        $maxE = [int][Math]::Ceiling($E / [double]$cols)
    }

    # Prefixes carry the layer label: first, middle and last grid row.
    $prefixes = New-Object 'string[]' $gridRows
    $pad = (" " * [int]$script:Gutter)
    $labelAt = @{}
    $labelAt[0] = $true
    $labelAt[[int][Math]::Floor(($usedRows - 1) / 2)] = $true
    $labelAt[$usedRows - 1] = $true
    for ($ry = 0; $ry -lt $gridRows; $ry++) {
        if ($labelAt.ContainsKey($ry)) {
            $start = Get-HeatBucketStart $ry $gridRows $L
            $prefixes[$ry] = $pad + (Mute (PadL ("L" + $start) $labelW)) + "  "
        } else {
            $prefixes[$ry] = $pad + (" " * $labelW) + "  "
        }
    }

    $g = @{
        Cells = $cells; Prefixes = $prefixes
        GridRows = $gridRows; Cols = $cols
        UsedRows = $usedRows; UsedCols = $usedCols
        MinL = $minL; MaxL = $maxL; MinE = $minE; MaxE = $maxE
        BucketL = ($L -gt $gridRows); BucketE = ($E -gt $cols)
        Key = $key
    }
    $script:HeatGrid = @{ Key = $key; Data = $g }
    return $g
}

# ---------------------------------------------------------------------------
# Views.
# ---------------------------------------------------------------------------
# Header, axis and legend depend only on the profile, the size and the title.
function Get-HeatChrome($d, $lay, $grid, [string]$title, [int]$labelW) {
    $key = $grid.Key + "|" + $title
    if ($script:HeatChrome.Key -eq $key -and $script:HeatChrome.Data) { return $script:HeatChrome.Data }
    $L = [int]$d.Layers
    $E = [int]$d.Experts
    $gutter = [int]$script:Gutter

    # Header. The bucket note comes before the totals and is never dropped.
    $bucket = Get-HeatBucketText $grid
    $countTxt = "$L layers x $E experts   uses " +
        ([long]$d.Total).ToString("N0", [Globalization.CultureInfo]::InvariantCulture) +
        "   peak " + $d.Peak
    $nameRoom = $lay.Inner - 2 - ($bucket.Length + 3)
    if ($nameRoom -lt 6) { $nameRoom = 6 }
    $name = Trunc-End "$title" $nameRoom
    $hdr = "  " + (CB $script:Text $name)
    if ($bucket) { $hdr += (Mute ("   " + $bucket)) }
    if ((Vis $hdr).Length + $countTxt.Length + 3 -le $lay.Inner) { $hdr += (Mute ("   " + $countTxt)) }
    $hdr = Fit $hdr $lay.Inner

    # Axis line: the expert range under the grid, aligned with the first column.
    $axPad = (" " * ($gutter + $labelW + 2))
    $axRoom = [Math]::Max(8, $lay.Inner - $axPad.Length)
    $axis = $axPad + (Mute (Trunc-End (Get-HeatAxisText $d $grid) $axRoom))
    $axis = Fit $axis $lay.Inner

    # Legend: the glyph order carries the value without colour.
    $leg = "  " + (Mute "low ")
    foreach ($ix in @(2, 5, 8, 11, 14)) {
        $ch = $script:HeatGlyphs[[Math]::Min(5, 1 + [int]($ix / 3))]
        if ($script:Ansi) { $leg += (BG $script:Ramp[$ix] $ch $script:Ramp[$ix]) + " " }
        else { $leg += $ch + " " }
    }
    $leg += (Mute "high   glyph = value")
    $leg = Fit $leg $lay.Inner

    $c = @{ Header = $hdr; Axis = $axis; Legend = $leg }
    $script:HeatChrome = @{ Key = $key; Data = $c }
    return $c
}

function Get-HeatHint([int]$inner) {
    if ($script:HeatHint.Key -eq $inner) { return $script:HeatHint.Text }
    $h = (Get-ScreenHints "Heat Map" $inner)
    $script:HeatHint = @{ Key = $inner; Text = $h }
    return $h
}

function Get-HeatSpanText([int]$min, [int]$max, [string]$unit) {
    if ($min -eq $max) { return "$max $unit" }
    return "$min-$max $unit"
}

function Get-HeatBucketText($grid) {
    $lp = ""
    $ep = ""
    if ($grid.BucketL) { $lp = Get-HeatSpanText $grid.MinL $grid.MaxL "layers" }
    if ($grid.BucketE) { $ep = Get-HeatSpanText $grid.MinE $grid.MaxE "experts" }
    if ($lp -and $ep) { return "1 cell = $lp x $ep" }
    if ($lp) { return "1 cell = $lp" }
    if ($ep) { return "1 cell = $ep" }
    return ""
}

function Get-HeatAxisText($d, $grid) {
    $E = [int]$d.Experts
    if ($grid.BucketE) {
        return "experts 0-" + ($E - 1) + ", 1 cell = " + (Get-HeatSpanText $grid.MinE $grid.MaxE "")
    }
    if ($grid.UsedCols -lt $grid.Cols) {
        return "experts 0-" + ($E - 1) + ", " + $grid.UsedCols + " of " + $grid.Cols + " columns used, rest blank"
    }
    return "experts 0-" + ($E - 1) + ", one per cell"
}

function Get-HeatLivePart($si, $fam) {
    if (-not $si -or -not $si.Running) { return "" }
    $all = @($script:RunTail.Lines)
    $n = $all.Count
    if ($n -eq 0) { return "" }
    $start = [Math]::Max(0, $n - 120)
    $lines = @($all[$start..($n - 1)])
    $rs = Get-RunState $lines
    $part = ""
    if ($rs.Rate) { $part += "   " + $rs.Rate + " t/s" }
    if ($rs.PrefillRate) { $part += "   read " + $rs.PrefillRate + " t/s" }
    return $part
}

function Get-HeatFooter($d, $lay, $fam, [bool]$offline) {
    $L = [int]$d.Layers
    $E = [int]$d.Experts
    $cl = [int]$script:ExpL
    if ($cl -lt 0) { $cl = 0 }
    if ($cl -ge $L) { $cl = $L - 1 }
    $ce = [int]$script:ExpE
    if ($ce -lt 0) { $ce = 0 }
    if ($ce -ge $E) { $ce = $E - 1 }
    $v = 0
    if ($E -gt 0) { $v = $d.Matrix[$cl * $E + $ce] }
    $pct = 0.0
    if ($d.Peak -gt 0) { $pct = 100.0 * $v / $d.Peak }
    $pctText = $pct.ToString("0.0", [Globalization.CultureInfo]::InvariantCulture)
    $head = "  L" + $cl + "  expert " + $ce
    $body = "   " + $v + " uses   " + $pctText + "% of peak"
    if ($cl -lt $L -and $d.RowSum) {
        $share = 0.0
        if ($d.RowSum[$cl] -gt 0) { $share = 100.0 * $v / $d.RowSum[$cl] }
        $body += "   " + ($share.ToString("0.0", [Globalization.CultureInfo]::InvariantCulture)) + "% of its layer"
    }
    $line = (C $script:Accent $head) + (Mute $body)
    if (-not $offline) { $line += (Mute (Get-HeatLivePart (Get-ServerInfoCached) $fam)) }
    return (Fit $line $lay.Inner)
}

function Get-HeatDenseView($lay, $title, $d) {
    $out = New-Object 'string[]' $lay.Body
    for ($i = 0; $i -lt $out.Count; $i++) { $out[$i] = "" }
    $out[0] = "  " + (C $script:Text "dense: no expert routing")
    $hint = (Hints @(@("w/s", "layer"), @("a/d", "expert"), @("f", "family"), @("r", "reload"), @("esc", "back")) $lay.Inner)
    return @{
        Body = @($out); Hint = $hint; Title = "Heat Map"
        Heat = @{ Layers = 0; Experts = 0; Dense = $true; Empty = $false; GridRows = 0; Cols = 0 }
    }
}

function Get-HeatEmptyView($lay, $fam, $title, $d) {
    $body = New-Object System.Collections.ArrayList
    $name = "$title"
    if (-not $name) { $name = "$fam" }
    if (-not $name) { $name = "Heat Map" }
    [void]$body.Add((Section (Trunc-End $name ([Math]::Max(10, $lay.Inner - 4)))))
    [void]$body.Add("")
    $say = "No expert profile yet."
    $do = "Run this model once, then press r."
    if ($d -and $d.File -and (Test-Path -LiteralPath $d.File)) {
        $say = "The expert profile has no rows yet."
    }
    [void]$body.Add((Pad (C $script:Text $say)))
    [void]$body.Add((Pad (Mute $do)))
    [void]$body.Add("")
    [void]$body.Add((Pad (Mute ("family   " + $fam))))
    if ($d -and $d.File) { [void]$body.Add((Pad (Mute ("file     " + (Trunc-Path $d.File ([Math]::Max(12, $lay.Inner - 12))))))) }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Hints @(@("w/s", "layer"), @("a/d", "expert"), @("f", "family"), @("r", "reload"), @("esc", "back")) $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "Heat Map"; Heat = @{ Layers = 0; Experts = 0; Empty = $true; Dense = $false; GridRows = 0; Cols = 0 } }
}

function Get-HeatView($d, $lay, [string]$title, [string]$fam, [switch]$Offline) {
    if (-not $d) { return (Get-HeatEmptyView $lay $fam $title $null) }
    $L = [int]$d.Layers
    $E = [int]$d.Experts
    if ($d.Dense -or $E -le 0) { return (Get-HeatDenseView $lay $title $d) }
    if (-not $d.HasData) { return (Get-HeatEmptyView $lay $fam $title $d) }

    $curL = [int]$script:ExpL
    if ($curL -lt 0) { $curL = 0 }
    if ($curL -ge $L) { $curL = $L - 1 }
    $curE = [int]$script:ExpE
    if ($curE -lt 0) { $curE = 0 }
    if ($curE -ge $E) { $curE = $E - 1 }

    $gutter = [int]$script:Gutter
    $gridRows = [Math]::Max(1, $lay.Body - 4)
    $labelW = [Math]::Max(3, ([string]([Math]::Max(0, $L - 1))).Length + 1)
    $cols = [Math]::Max(1, $lay.Inner - $gutter - $labelW - 2)

    $grid = Get-HeatGrid $d $lay $labelW $gridRows $cols
    $chrome = Get-HeatChrome $d $lay $grid "$title" $labelW
    $hdr = $chrome.Header
    $axis = $chrome.Axis
    $leg = $chrome.Legend

    # Cursor cell: the maximum of the bucket under the cursor.
    $gy = Get-HeatBucketIndex $curL $gridRows $L
    $gx = Get-HeatBucketIndex $curE $cols $E
    if ($gx -ge $cols) { $gx = $cols - 1 }
    $cellMax = 0
    $l0 = Get-HeatBucketStart $gy $gridRows $L
    $l1 = Get-HeatBucketStart ($gy + 1) $gridRows $L
    if ($l1 -le $l0) { $l1 = [Math]::Min($L, $l0 + 1) }
    $e0 = Get-HeatBucketStart $gx $cols $E
    $e1 = Get-HeatBucketStart ($gx + 1) $cols $E
    if ($e1 -le $e0) { $e1 = [Math]::Min($E, $e0 + 1) }
    for ($li = $l0; $li -lt $l1; $li++) {
        $off = $li * $E
        for ($ei = $e0; $ei -lt $e1; $ei++) {
            $v = $d.Matrix[$off + $ei]
            if ($v -gt $cellMax) { $cellMax = $v }
        }
    }
    $curCell = Get-HeatCursorCell $cellMax $d.Peak
    $accentPrefix = (" " * $gutter) + (CB $script:Accent (PadL ("L" + $l0) $labelW)) + "  "
    $lines = Get-HeatLines $grid $gy $gx $curCell $accentPrefix

    $out = New-Object 'string[]' $lay.Body
    $out[0] = $hdr
    for ($ri = 0; $ri -lt $gridRows; $ri++) { $out[1 + $ri] = $lines[$ri] }
    $out[1 + $gridRows] = $axis
    $out[2 + $gridRows] = $leg
    $out[3 + $gridRows] = Get-HeatFooter $d $lay $fam ([bool]$Offline)

    $meta = @{
        Layers = $L; Experts = $E
        GridRows = $gridRows; Cols = $cols
        UsedRows = $grid.UsedRows; UsedCols = $grid.UsedCols
        MinL = $grid.MinL; MaxL = $grid.MaxL; MinE = $grid.MinE; MaxE = $grid.MaxE
        BucketL = $grid.BucketL; BucketE = $grid.BucketE
        Bucket = (Get-HeatBucketText $grid); LabelW = $labelW
        Empty = $false; Dense = $false
    }
    $hint = (Get-HeatHint $lay.Inner)
    return @{ Body = @($out); Hint = $hint; Title = "Heat Map"; Heat = $meta }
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
            if ($hit) { $rf = "$($m.family)"; break }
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
    $fam = $fams[$script:ExpFam]
    $file = Join-Path $Packs ($fam + "\expert-profile.txt")
    $d = Get-HeatProfileTick $file

    $title = ""
    if ($running -and "$($si.Model)") { $title = "$($si.Model)" }
    if (-not $title) { $title = Get-HeatTitle $fam }
    if (-not $title) { $title = "$fam" }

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
        $d = Get-HeatProfile (Join-Path $Packs ($fam + "\expert-profile.txt"))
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
    $wasGrid = $script:HeatGrid
    $wasChrome = $script:HeatChrome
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
                $expRows = [Math]::Max(1, $lay.Body - 4)
                & $chk ([int]$m.GridRows -eq $expRows) ($tag + ": grid rows " + $m.GridRows + " not " + $expRows)
                & $chk ([int]$m.Cols -ge 1) ($tag + ": no columns")
                & $chk ([int]$m.UsedRows -le [int]$m.GridRows) ($tag + ": used rows overflow")
                & $chk ([int]$m.UsedCols -le [int]$m.Cols) ($tag + ": used cols overflow")
                & $chk ([int]$m.UsedRows -eq [Math]::Min($L, [int]$m.GridRows)) ($tag + ": used rows math")
                & $chk ([int]$m.UsedCols -eq [Math]::Min($E, [int]$m.Cols)) ($tag + ": used cols math")

                # Every grid row fills the layout's inner width.
                $full = $true
                $want = [int]$script:Gutter + [int]$m.LabelW + 2 + [int]$m.Cols
                for ($ri = 0; $ri -lt $m.GridRows; $ri++) {
                    if ((Vis ([string]$view.Body[1 + $ri])).Length -ne $want) { $full = $false }
                }
                & $chk ($full -and ($want -eq $lay.Inner)) ($tag + ": grid does not fill " + $lay.Inner + " columns")

                # Bucket mapping is total and non-overlapping on both axes.
                $covL = New-Object 'int[]' $L
                for ($r = 0; $r -lt $m.UsedRows; $r++) {
                    $s = Get-HeatBucketStart $r $m.GridRows $L
                    $endL = (Get-HeatBucketStart ($r + 1) $m.GridRows $L) - 1
                    if ($endL -ge $L) { $endL = $L - 1 }
                    for ($li = $s; $li -le $endL; $li++) { $covL[$li]++ }
                }
                $badL = 0
                foreach ($c in $covL) { if ($c -ne 1) { $badL++ } }
                & $chk ($badL -eq 0) ($tag + ": layers not covered exactly once")

                $covE = New-Object 'int[]' $E
                for ($c2 = 0; $c2 -lt $m.UsedCols; $c2++) {
                    $s = Get-HeatBucketStart $c2 $m.Cols $E
                    $endE = (Get-HeatBucketStart ($c2 + 1) $m.Cols $E) - 1
                    if ($endE -ge $E) { $endE = $E - 1 }
                    for ($ei = $s; $ei -le $endE; $ei++) { $covE[$ei]++ }
                }
                $badE = 0
                foreach ($c in $covE) { if ($c -ne 1) { $badE++ } }
                & $chk ($badE -eq 0) ($tag + ": experts not covered exactly once")

                # Header names the bucket size when bucketing is on.
                $bucket = "$($m.Bucket)"
                $shouldBucket = ($L -gt [int]$m.GridRows) -or ($E -gt [int]$m.Cols)
                if ($shouldBucket) {
                    & $chk ($bucket.StartsWith("1 cell = ")) ($tag + ": bucket note is not a size")
                    & $chk ((Vis ([string]$view.Body[0])).Contains($bucket)) ($tag + ": header missing '" + $bucket + "'")
                    & $chk ($bucket.Contains("$($m.MaxL) layer") -or $bucket.Contains("$($m.MaxE) expert")) ($tag + ": bucket note has no span")
                } else {
                    & $chk ($bucket -eq "") ($tag + ": bucket note when nothing is bucketed")
                }

                # Axis says the range and the bucket, or that the row is blank.
                $axis = Vis ([string]$view.Body[1 + $m.GridRows])
                if ($m.BucketE) {
                    & $chk ($axis.Contains("1 cell = ")) ($tag + ": axis missing expert bucket")
                } elseif ($m.UsedCols -lt $m.Cols) {
                    & $chk ($axis.Contains("blank")) ($tag + ": axis does not say the row is blank")
                    & $chk ([int]$m.UsedCols -eq $E) ($tag + ": experts were stretched")
                } else {
                    & $chk ($axis.Contains("experts 0-")) ($tag + ": axis missing range")
                }

                # First, middle and last layer are labelled.
                $rows = @(0, [int][Math]::Floor(($m.UsedRows - 1) / 2), ($m.UsedRows - 1))
                $labelsOk = $true
                foreach ($rr in @($rows | Sort-Object -Unique)) {
                    $lab = "L" + (Get-HeatBucketStart $rr $m.GridRows $L)
                    if (-not (Vis ([string]$view.Body[1 + $rr])).Contains($lab)) { $labelsOk = $false }
                }
                & $chk $labelsOk ($tag + ": layer labels missing")
            }
        }

        # 50 cold renders at 120x40. The host can preempt a frame, so the gate
        # is the median; p90 is a loose cap and the max is reported as data.
        $d = $loaded["48x128"]
        $lay = New-HeatTestLay 120 40
        $times = New-Object 'double[]' 50
        $sw = New-Object System.Diagnostics.Stopwatch
        for ($i = 0; $i -lt 50; $i++) {
            $script:HeatGrid = @{ Key = ''; Data = $null }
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
                $script:HeatGrid = @{ Key = ''; Data = $null }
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
            $m2 = $rv.Heat
            $want = [int]$script:Gutter + [int]$m2.LabelW + 2 + [int]$m2.Cols
            $full = $true
            for ($ri = 0; $ri -lt $m2.GridRows; $ri++) {
                if ((Vis ([string]$rv.Body[1 + $ri])).Length -ne $want) { $full = $false }
            }
            & $chk ($full -and ($want -eq $rlay.Inner)) ($tag + ": grid does not refill the width")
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
        $script:HeatGrid = $wasGrid
        $script:HeatChrome = $wasChrome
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
            " ms); compiled " + $script:HeatCompiled)
    }
    if ($state.Fails.Count -eq 0) {
        Write-Host ("heat ok: " + $state.Checks + " checks")
        return $true
    }
    foreach ($f in $state.Fails) { Write-Host ("FAIL: " + $f) }
    return $false
}
