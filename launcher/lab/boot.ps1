# HyperStrata lab - boot show. Any key skips; two seconds maximum.

$script:Logo = @(
    "#...#  #...#  ####.  #####  ####.",
    "#...#  #...#  #...#  #      #...#",
    "#####   #.#   ####.  ####.  ####.",
    "#...#   .#.   #      #      #..#.",
    "#...#   .#.   #      #####  #...#",
    "",
    ".####  #####  ####.  .###.  #####  .###.",
    "#      ..#..  #...#  #...#  ..#..  #...#",
    ".###.  ..#..  ####.  #####  ..#..  #####",
    "....#  ..#..  #..#.  #...#  ..#..  #...#",
    "####.  ..#..  #...#  #...#  ..#..  #...#"
)

function Start-Boot {
    if (-not $script:Ansi) { return }
    if ([Console]::IsInputRedirected) { return }
    $lay = Get-Layout
    $W = $lay.W; $H = $lay.H
    $start = Get-Date
    [Console]::Out.Write("$script:E[?25l")
    while ($true) {
        $el = ((Get-Date) - $start).TotalMilliseconds
        if ([Console]::KeyAvailable) { [void][Console]::ReadKey($true); break }
        if ($el -gt 2600) { break }
        $sb = New-Object System.Text.StringBuilder
        [void]$sb.Append("$script:E[H")
        $rows = New-Object System.Collections.ArrayList
        for ($i = 0; $i -lt $H; $i++) { [void]$rows.Add("") }

        if ($W -lt 70 -or $H -lt 24) {
            $name = "HYPERSTRATA"
            $pad = [Math]::Max(0, [int](($W - $name.Length) / 2))
            $line = ""
            for ($x = 0; $x -lt $name.Length; $x++) {
                $idx = ($x * 2 + [int]($el / 60)) % 64
                $line += (C $script:Pal[$idx] $name.Substring($x, 1))
            }
            $rows[[int]($H / 2) - 1] = (" " * $pad) + $line
        } else {
            $reveal = [int]([Math]::Floor($el / 30))
            if ($reveal -gt 11) { $reveal = 11 }
            $top = [int](($H - 13) / 2)
            $logoW = 0
            foreach ($row in $script:Logo) { if ($row.Length -gt $logoW) { $logoW = $row.Length } }
            $left = [Math]::Max(0, [int](($W - $logoW) / 2))
            $shine = [int]($el / 6) - 20
            for ($r = 0; $r -lt $reveal; $r++) {
                $row = $script:Logo[$r]
                $line = " " * $left
                for ($x = 0; $x -lt $row.Length; $x++) {
                    $ch = $row.Substring($x, 1)
                    if ($ch -eq "#") {
                        if ($shine -ge 0 -and $shine -le 3 -and ($x % 9) -lt 2) {
                            $line += (CB $script:Text $script:Block)
                        } else {
                            $idx = ($x + [int]($el / 50)) % 64
                            $line += (C $script:Pal[$idx] $script:Block)
                        }
                    } else {
                        $line += " "
                    }
                }
                $rows[$top + $r] = $line
            }
        }

        $tag = "PRIVATE MODELS ON THIS PC"
        if ($el -gt 420) {
            $n = [int](($el - 420) / 15)
            if ($n -gt $tag.Length) { $n = $tag.Length }
            $pad = [Math]::Max(0, [int](($W - $tag.Length) / 2))
            $rows[[Math]::Min($H - 7, [int]($H / 2) + 7)] = (" " * $pad) + (C $script:Muted $tag.Substring(0, $n))
        }
        if ($el -gt 560) {
            $items = @(
                @("engine", (Test-Path $script:Engine)),
                @("models", (@(Get-ReadyModels $script:CatalogForBoot).Count -gt 0)),
                @("data", (Test-Path $LabHome))
            )
            $base = [Math]::Min($H - 6, [int]($H / 2) + 9)
            $k = 0
            foreach ($it in $items) {
                $at = 560 + $k * 160
                if ($el -ge $at) {
                    $okAt = $at + 120
                    if ($el -ge $okAt) {
                        if ($it[1]) { $mark = (C $script:Ok "ok") } else { $mark = (C $script:Bad "no") }
                    } else { $mark = (C $script:Warn "..") }
                    $pad = [Math]::Max(0, [int](($W - 24) / 2))
                    $rows[[Math]::Min($H - 2, $base + $k)] = (" " * $pad) + (Mute ($it[0].PadRight(10))) + "  " + $mark
                }
                $k++
            }
        }
        if ($el -gt 1250 -and ([int]($el / 250) % 2) -eq 0) {
            $txt = "PRESS ANY KEY TO CONTINUE"
            $pad = [Math]::Max(0, [int](($W - $txt.Length) / 2))
            $rows[[Math]::Min($H - 1, $H - 3)] = (" " * $pad) + (CB $script:Accent $txt)
        }
        if ($el -gt 1500 -and $el -lt 1600) {
            $rows[[int]($H / 2)] = (" " * [Math]::Max(0, [int](($W - 12) / 2))) + (C $script:Accent ("  " + ("-" * 24) + "  "))
        }
        for ($i = 0; $i -lt $H; $i++) {
            [void]$sb.Append($rows[$i])
            [void]$sb.Append("$script:E[K")
            if ($i -lt $H - 1) { [void]$sb.Append("`n") }
        }
        [Console]::Out.Write($sb.ToString())
        [Console]::Out.Flush()
        if ($el -ge 1600) { Start-Sleep -Milliseconds 100 } else { Start-Sleep -Milliseconds 40 }
    }
    $script:Prev = @()
    $script:PrevW = 0
    $script:PrevH = 0
}
