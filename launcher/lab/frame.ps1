# HyperStrata lab - terminal size, frame assembly, header and diff paint.

function Get-Term {
    $w = 100; $h = 44
    if (-not [Console]::IsOutputRedirected) {
        try { $w = [Console]::WindowWidth; $h = [Console]::WindowHeight } catch { }
    }
    if ($null -eq $w -or $w -lt 1) { $w = 100 }
    if ($null -eq $h -or $h -lt 1) { $h = 44 }
    return @{ W = $w; H = $h }
}

function Get-Layout {
    $t = Get-Term
    $lay = @{
        W = $t.W; H = $t.H; Inner = [Math]::Max(1, $t.W - 2)
        Body = [Math]::Max(1, $t.H - 7)
        TooSmall = (($t.W -lt 54) -or ($t.H -lt 14))
    }
    $lay.Wide = ($t.W -ge 118)
    $lay.Compact = ($t.W -lt 94)
    return $lay
}

function Border-Line([int]$w, [string]$left, [string]$right, [string]$fill, [int]$phase) {
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append($left)
    $n = $w - 2
    if ($n -lt 0) { $n = 0 }
    if ($script:Ansi) {
        $seg = 4
        $i = 0
        while ($i -lt $n) {
            $len = [Math]::Min($seg, $n - $i)
            $idx = ($i + $phase) % 64
            [void]$sb.Append("$script:E[38;2;$($script:Pal[$idx])m")
            [void]$sb.Append($fill * $len)
            $i += $seg
        }
        [void]$sb.Append("$script:E[0m")
    } else {
        [void]$sb.Append($fill * $n)
    }
    [void]$sb.Append($right)
    return $sb.ToString()
}

function Get-StatusPill {
    $t = $script:Task
    if ($t -and -not $t.Done) {
        $el = [Math]::Round(((Get-Date) - $t.Started).TotalSeconds)
        $title = "$($t.Title)"
        if ($title.Length -gt 22) { $title = $title.Substring(0, 21) + "~" }
        return (BG "122;74;10" " WORKING " "255;240;214") + (C $script:Muted (" " + $title + "  " + $el + " s"))
    }
    $info = Get-ServerInfoCached
    if ($info.Running) {
        $el = ((Get-Date) - $script:T0).TotalSeconds
        $p = [int](83 + 21 * [Math]::Sin($el * 2.5))
        if ($p -lt 62) { $p = 62 }
        if ($p -gt 104) { $p = 104 }
        $bg = "10;$p;62"
        $m = "$($info.Model)"
        if ([string]::IsNullOrWhiteSpace($m)) { $m = "loading" }
        if ($m.Length -gt 26) { $m = $m.Substring(0, 25) + "~" }
        return (BG $bg " RUNNING " "236;250;240") + (C $script:Muted (" " + $m + " :" + $info.Port))
    }
    return (BG "40;38;34" " STANDBY " "176;168;154")
}

function Get-Signal {
    if (-not (Get-ServerInfoCached).Running) { return "" }
    $el = ((Get-Date) - $script:T0).TotalSeconds
    $s = ""
    for ($i = 0; $i -lt 4; $i++) {
        $lvl = [int](2 + 2 * (1 + [Math]::Sin($el * 4 + $i * 0.9)))
        if ($lvl -lt 1) { $lvl = 1 }
        if ($lvl -gt 4) { $lvl = 4 }
        $c = $script:SparkChars[$lvl + 3]
        $s += $c
    }
    return (" " + (C $script:Ok $s))
}

function Get-Header($lay, [string]$title) {
    $left = (CB $script:Text " HYPERSTRATA")
    if (-not $lay.Compact) { $left += (C $script:Dim "  /  ") + (C $script:Accent $title) }
    $right = (Get-Signal) + " " + (Get-StatusPill)
    $gap = $lay.Inner - (Vis $left).Length - (Vis $right).Length
    if ($gap -lt 1) { return (Fit $left $lay.Inner) }
    return $left + (" " * $gap) + $right
}

function Get-TabBar($lay) {
    $names = $script:Tabs
    if ($lay.Compact) { $names = $script:TabShort }
    $e = $script:E
    $parts = ""
    for ($i = 0; $i -lt $names.Count; $i++) {
        $t = $names[$i]
        if ($script:Tabs[$i] -eq $script:Tab) {
            $tabBg = $script:Accent
            if ($script:Focus -eq "tabs") { $tabBg = $script:Accent2 }
            if ($script:Ansi) { $parts += "$e[1m$e[48;2;${tabBg}m$e[38;2;26;14;4m " + $t + " $e[0m" }
            else { $parts += "[" + $t + "]" }
        } else {
            $parts += (C $script:Muted (" " + $t + " "))
        }
        if ($i -lt $names.Count - 1) { $parts += " " }
    }
    return (Fit $parts $lay.Inner)
}

function Build-Lines($lay, $view) {
    if ($lay.TooSmall) {
        return @("Window too small: need 54 x 14, now " + $lay.W + " x " + $lay.H)
    }
    $b = $script:B
    $v = [string]$b.V
    $h = [string]$b.H
    $phase = [int](((Get-Date) - $script:T0).TotalMilliseconds / 120)
    $lines = New-Object System.Collections.ArrayList
    [void]$lines.Add((Border-Line $lay.W ([string]$b.TL) ([string]$b.TR) $h $phase))
    $title = $view.Title
    if (-not $title) { $title = $script:Tab }
    [void]$lines.Add($v + (Fit (Get-Header $lay $title) $lay.Inner) + $v)
    [void]$lines.Add($v + (Get-TabBar $lay) + $v)
    [void]$lines.Add($v + (C $script:Dim ($h * $lay.Inner)) + $v)

    $body = @($view.Body)
    if ($body.Count -gt $lay.Body) { $body = @($body[0..($lay.Body - 1)]) }
    while ($body.Count -lt $lay.Body) { $body += "" }
    foreach ($line in $body) { [void]$lines.Add($v + (Fit $line $lay.Inner) + $v) }

    [void]$lines.Add($v + (C $script:Dim ($h * $lay.Inner)) + $v)
    [void]$lines.Add($v + (Fit $view.Hint $lay.Inner) + $v)
    [void]$lines.Add((Border-Line $lay.W ([string]$b.BL) ([string]$b.BR) $h $phase))
    return @($lines)
}

function Paint($lay, $view) {
    $lines = @(Build-Lines $lay $view)
    if (-not $script:Ansi) {
        foreach ($l in $lines) { Write-Output $l }
        return
    }
    $e = $script:E
    $sb = New-Object System.Text.StringBuilder
    $force = ($script:Prev.Count -eq 0 -or $script:PrevW -ne $lay.W -or $script:PrevH -ne $lay.H)
    if ($force) { [void]$sb.Append("$e[2J") }
    $changed = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = $lines[$i]
        if ($force -or $i -ge $script:Prev.Count -or $script:Prev[$i] -ne $line) {
            [void]$sb.Append("$e[" + ($i + 1) + ";1H")
            [void]$sb.Append($line)
            [void]$sb.Append("$e[K")
            $changed = $true
        }
    }
    if ($changed) {
        [Console]::Out.Write($sb.ToString())
        [Console]::Out.Flush()
    }
    $script:Prev = $lines
    $script:PrevW = $lay.W
    $script:PrevH = $lay.H
}
