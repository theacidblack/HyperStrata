# HyperStrata lab - boot show. HYPERSTRATA in one line of block letters.
# Any key skips it and the show ends by itself, so nothing ever waits for a key.
#
# The letters come from a 5-row table of "." and "#" so this file stays pure
# ASCII. A "#" is drawn as a full block when the console can, and as "#" when it
# cannot.
#
# The motion is restrained on purpose: the word is written left to right under
# one warm edge, a hairline opens under it, the tag types, three state words
# settle, and a single progress rule fills. No rainbow, no beam that bounces, no
# spinner, and no green. Every row is exactly the window width, so a resize in
# the middle of the show cannot desync the frame.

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

    # The block, top to bottom: logo 5, rule, tag, states, blank, progress.
    # Ten rows, centered as one group, so the space above the word equals the
    # space under the bar.
    $groupH = 10
    if ($narrow) { $groupH = 1 }
    $G = [Math]::Max(0, [int][Math]::Floor(($H - $groupH) / 2))

    if ($narrow) {
        # One text row, centered. The word is written once, slowly, left to
        # right, with the newest letter in the warm edge colour.
        $pad = [Math]::Max(0, [int][Math]::Floor(($W - $word.Length) / 2))
        $edge = [int][Math]::Floor(($el - 140) / 45)
        $line = ""
        for ($x = 0; $x -lt $word.Length; $x++) {
            if ($edge -lt $x) { $line += " " }
            elseif ($edge -eq $x) { $line += (C $script:Accent $word.Substring($x, 1)) }
            else { $line += (C $script:Text $word.Substring($x, 1)) }
        }
        $rows[[Math]::Min($H - 1, $G)] = (" " * $pad) + $line
        return (Format-BootRows $rows $W)
    }

    $left = [Math]::Max(0, [int][Math]::Floor(($W - $logoW) / 2))

    # --- the word -----------------------------------------------------------
    # One diagonal edge, eased, moving left to right. A cell behind the edge is
    # settled text, the edge itself is warm, and a cell past it is not drawn.
    for ($r = 0; $r -lt 5; $r++) {
        $lead = ($el - 120 - $r * 18) / 11.0
        if ($lead -lt 0) { continue }
        $row = $logo[$r]
        $line = " " * $left
        for ($x = 0; $x -lt $row.Length; $x++) {
            $ch = $row.Substring($x, 1)
            if ($ch -ne "#") { $line += " "; continue }
            $d = $lead - $x
            if ($d -lt 0) { $line += " " }
            elseif ($d -lt 2.4) { $line += (C $script:Accent $script:Block) }
            elseif ($d -lt 7.0) { $line += (C $script:Muted $script:Block) }
            else { $line += (C $script:Text $script:Block) }
        }
        $rows[[Math]::Min($H - 1, $G + $r)] = $line
    }

    # --- the hairline under the word ---------------------------------------
    if ($el -ge 480) {
        $p = ($el - 480) / 420.0
        if ($p -gt 1) { $p = 1 }
        $p = 1 - [Math]::Pow(1 - $p, 3)
        $len = [int][Math]::Round($logoW * $p)
        if ($len -gt 0) {
            $pad = [Math]::Max(0, [int][Math]::Floor(($W - $len) / 2))
            $rows[[Math]::Min($H - 1, $G + 5)] = (" " * $pad) + (C $script:RuleLine ("-" * $len))
        }
    }

    # --- the tag, typed from the middle -------------------------------------
    if ($el -ge 560) {
        $n = [int](($el - 560) / 18)
        if ($n -gt $tag.Length) { $n = $tag.Length }
        $pad = [Math]::Max(0, [int][Math]::Floor(($W - $tag.Length) / 2))
        $typed = $tag.Substring(0, $n)
        $mark = ""
        if ($n -lt $tag.Length) { $mark = "_" }
        $rows[[Math]::Min($H - 1, $G + 6)] = (" " * $pad) + (C $script:Muted $typed) + (C $script:Accent $mark)
    }

    # --- the states, on one line, centered as a unit ------------------------
    # A state word is a label and a word. Pending shows a quiet dot pair; then
    # the word settles. Colour is never the only signal.
    if ($el -ge 700) {
        $items = @(
            @("engine", (Test-Path $script:Engine), 760),
            @("models", (@(Get-ReadyModels $script:CatalogForBoot).Count -gt 0), 860),
            @("data", (Test-Path $LabHome), 960)
        )
        $cell = 10
        $total = ($items.Count * $cell) + (($items.Count - 1) * 3)
        $pad = [Math]::Max(0, [int][Math]::Floor(($W - $total) / 2))
        $line = " " * $pad
        $k = 0
        foreach ($it in $items) {
            if ($k -gt 0) { $line += "   " }
            $line += (Mute ($it[0].PadRight(6))) + "  "
            if ($el -lt $it[2]) { $line += (Mute "..") + " " }
            elseif ($el -lt ($it[2] + 140)) { $line += (C $script:Muted ".") + "  " }
            elseif ($it[1]) { $line += (C $script:Text "ok") }
            else { $line += (C $script:Bad "--") }
            $k++
        }
        $rows[[Math]::Min($H - 1, $G + 7)] = $line
    }

    # --- the progress rule, eased so it arrives instead of jumping ----------
    if ($el -ge 1060) {
        $cells = 36
        $p = ($el - 1060) / 820.0
        if ($p -gt 1) { $p = 1 }
        $p = 1 - [Math]::Pow(1 - $p, 3)
        $filled = [int][Math]::Round($p * $cells)
        if ($filled -gt $cells) { $filled = $cells }
        $line = (C $script:Accent ("-" * $filled)) + (C $script:RuleLine ("." * ($cells - $filled)))
        $pad = [Math]::Max(0, [int][Math]::Floor(($W - $cells) / 2))
        $rows[[Math]::Min($H - 1, $G + 9)] = (" " * $pad) + $line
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
        if ($el -gt 2000) { break }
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
