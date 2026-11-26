# HyperStrata lab - boot show. HYPERSTRATA in one line of block letters.
# Any key skips it and the show ends by itself, so nothing ever waits for a key.
#
# The letters come from a 5-row table of "." and "#" so this file stays pure
# ASCII. A "#" is drawn as a full block when the console can, and as "#" when it
# cannot.
#
# Everything is one centered group, in this order: the word, the tag, the three
# checks on one line, and the bar. The group is centered as a whole, so the
# pieces never drift apart at a different window size. The rows rise under a
# soft wipe, a beam runs across the word, then the check marks settle.

$script:Glyph = @{
    H = @("#...#", "#...#", "#####", "#...#", "#...#")
    Y = @("#...#", "#...#", ".#.#.", "..#..", "..#..")
    P = @("####.", "#...#", "####.", "#....", "#....")
    E = @("#####", "#....", "####.", "#....", "#####")
    R = @("####.", "#...#", "####.", "#..#.", "#...#")
    S = @(".####", "#....", ".###.", "....#", "####.")
    T = @("#####", "..#..", "..#..", "..#..", "..#..")
    A = @(".###.", "#...#", "#####", "#...#", "#...#")
}

# One word as five rows: each letter is five cells wide, one space apart.
function New-BootLogo([string]$word) {
    $rows = @("", "", "", "", "")
    for ($i = 0; $i -lt $word.Length; $i++) {
        $g = $script:Glyph["$($word.Substring($i, 1))"]
        if (-not $g) { continue }
        for ($r = 0; $r -lt 5; $r++) {
            if ($i -gt 0) { $rows[$r] += " " }
            $rows[$r] += "$($g[$r])"
        }
    }
    return @($rows)
}

$script:BootSpinner = @("|", "/", "-", "\")

# Every boot row is exactly W cells. A short row is padded and a wide row is
# trimmed, so Start-Boot can never wrap the terminal and desync the frame.
function Format-BootRows($rows, [int]$W) {
    for ($i = 0; $i -lt $rows.Count; $i++) {
        if ((Vis $rows[$i]).Length -ne $W) { $rows[$i] = Fit $rows[$i] $W }
    }
    return @($rows)
}

# One frame of the show at elapsed milliseconds, as exactly H rows of W cells.
function Get-BootLines([double]$el, [int]$W, [int]$H) {
    $word = "HYPERSTRATA"
    $tag = "PRIVATE MODELS ON THIS PC"
    $logo = @(New-BootLogo $word)
    $logoW = 0
    foreach ($row in $logo) { if ($row.Length -gt $logoW) { $logoW = $row.Length } }
    $narrow = ($W -lt ($logoW + 4) -or $H -lt 14)

    $rows = New-Object System.Collections.ArrayList
    for ($i = 0; $i -lt $H; $i++) { [void]$rows.Add("") }

    # The block, top to bottom: logo 5, blank, tag, blank, checks, blank, bar.
    # It is ten rows of content, centered as one group, so the space above the
    # logo equals the space under the bar.
    $groupH = 10
    if ($narrow) { $groupH = 1 }
    $G = [Math]::Max(0, [int][Math]::Floor(($H - $groupH) / 2))

    if ($narrow) {
        # One text row, centered. No block is possible in this window.
        $pad = [Math]::Max(0, [int][Math]::Floor(($W - $word.Length) / 2))
        $line = ""
        $lit = 0
        for ($x = 0; $x -lt $word.Length; $x++) {
            $at = 30 + $x * 30
            if ($el -lt $at) { $line += " " }
            else {
                $lit++
                $idx = ($x * 2 + [int]($el / 60)) % 64
                $line += (C $script:Pal[$idx] $word.Substring($x, 1))
            }
        }
        $rows[[Math]::Min($H - 1, $G)] = (" " * $pad) + $line
        return (Format-BootRows $rows $W)
    }

    # --- the word -----------------------------------------------------------
    # A soft wipe: whole rows are lit, and the row under the edge is dim, so the
    # reveal has no hard step between frames.
    $left = [Math]::Max(0, [int][Math]::Floor(($W - $logoW) / 2))
    $wipe = ($el - 40) / 60.0
    if ($wipe -lt 0) { $wipe = 0 }
    # A beam crosses the word once, on a smoothly changing position.
    $beam = -1e9
    if ($el -ge 330) { $beam = -7 + ($el - 330) / 7.5 }
    for ($r = 0; $r -lt 5; $r++) {
        if ($wipe -le $r) { continue }
        $frac = $wipe - $r
        if ($frac -gt 1) { $frac = 1 }
        $row = $logo[$r]
        $line = " " * $left
        for ($x = 0; $x -lt $row.Length; $x++) {
            $ch = $row.Substring($x, 1)
            if ($ch -ne "#") { $line += " "; continue }
            if ($frac -lt 0.6) {
                # the leading edge of the wipe, dim
                $line += (Mute $script:Block)
                continue
            }
            $d = [Math]::Abs($x - $beam)
            if ($d -le 0.9) { $line += (CB $script:Text $script:Block) }
            elseif ($d -le 2.6) { $line += (CB $script:Ok $script:Block) }
            elseif ($d -le 5.0) { $line += (C $script:Pal[($x + 20) % 64] $script:Block) }
            else {
                $idx = ($x + [int]($el / 70)) % 64
                $line += (C $script:Pal[$idx] $script:Block)
            }
        }
        $rows[[Math]::Min($H - 1, $G + $r)] = $line
    }

    # --- the tag, typed from the middle -------------------------------------
    if ($el -ge 260) {
        $n = [int](($el - 260) / 12)
        if ($n -gt $tag.Length) { $n = $tag.Length }
        $pad = [Math]::Max(0, [int][Math]::Floor(($W - $tag.Length) / 2))
        $typed = $tag.Substring(0, $n)
        $mark = ""
        if ($n -lt $tag.Length -and ([int]($el / 140) % 2) -eq 0) { $mark = "_" }
        $rows[[Math]::Min($H - 1, $G + 6)] = (" " * $pad) + (C $script:Muted $typed) + (C $script:Accent $mark)
    }

    # --- the checks, on one line, centered as a unit ------------------------
    if ($el -ge 520) {
        $items = @(
            @("engine", (Test-Path $script:Engine), 520),
            @("models", (@(Get-ReadyModels $script:CatalogForBoot).Count -gt 0), 640),
            @("data", (Test-Path $LabHome), 760)
        )
        $cell = 10
        $total = ($items.Count * $cell) + (($items.Count - 1) * 3)
        $pad = [Math]::Max(0, [int][Math]::Floor(($W - $total) / 2))
        $line = " " * $pad
        $k = 0
        foreach ($it in $items) {
            if ($k -gt 0) { $line += "   " }
            $line += (Mute ($it[0].PadRight(6))) + "  "
            if ($el -lt $it[2]) { $line += "  " }
            elseif ($el -lt ($it[2] + 160)) {
                $spin = $script:BootSpinner[[int](($el - $it[2]) / 40) % 4]
                $line += (C $script:Warn $spin) + " "
            } elseif ($it[1]) { $line += (C $script:Ok "ok") }
            else { $line += (C $script:Bad "--") }
            $k++
        }
        $rows[[Math]::Min($H - 1, $G + 7)] = $line
    }

    # --- the bar, eased so it arrives instead of jumping --------------------
    if ($el -ge 900) {
        $cells = 36
        $p = ($el - 900) / 1100.0
        if ($p -gt 1) { $p = 1 }
        $p = [Math]::Sqrt($p)
        $filled = $p * $cells
        $whole = [int][Math]::Floor($filled)
        if ($whole -gt $cells) { $whole = $cells }
        $part = $filled - $whole
        $mid = ""
        if ($part -gt 0.5 -and $whole -lt $cells) { $mid = (Mute $script:Block) }
        $rest = "-" * [Math]::Max(0, $cells - $whole - $(if ($part -gt 0.5) { 1 } else { 0 }))
        $line = (C $script:Accent ($script:Block * $whole)) + $mid + (Mute $rest)
        $pad = [Math]::Max(0, [int][Math]::Floor(($W - $cells - 2) / 2))
        $rows[[Math]::Min($H - 1, $G + 9)] = (" " * $pad) + (C $script:Muted "[") + $line + (C $script:Muted "]")
    }

    return (Format-BootRows $rows $W)
}

function Start-Boot {
    if (-not $script:Ansi) { return }
    if ([Console]::IsInputRedirected) { return }
    $lay = Get-Layout
    $W = $lay.W; $H = $lay.H
    $start = Get-Date
    [Console]::Out.Write("$script:E[?25l")
    while ($true) {
        $el = ((Get-Date) - $start).TotalMilliseconds
        # Any key leaves at once. The key is used for nothing else.
        if ([Console]::KeyAvailable) { [void][Console]::ReadKey($true); break }
        if ($el -gt 2100) { break }
        $rows = @(Get-BootLines $el $W $H)
        $sb = New-Object System.Text.StringBuilder
        [void]$sb.Append("$script:E[H")
        for ($i = 0; $i -lt $rows.Count; $i++) {
            [void]$sb.Append($rows[$i])
            [void]$sb.Append("$script:E[K")
            if ($i -lt $rows.Count - 1) { [void]$sb.Append("`n") }
        }
        [Console]::Out.Write($sb.ToString())
        [Console]::Out.Flush()
        # 16 ms a frame: smooth on a normal terminal, and no flicker.
        Start-Sleep -Milliseconds 16
    }
    $script:Prev = @()
    $script:PrevW = 0
    $script:PrevH = 0
}
