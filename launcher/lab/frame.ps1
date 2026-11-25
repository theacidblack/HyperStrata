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
        [void]$sb.Append("$script:E[38;2;$($script:Dim)m")
        [void]$sb.Append($fill * $n)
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
        if ($title.Length -gt 22) { $title = Trunc-End $title 22 }
        return (C $script:Text (" building " + $el + "s ")) + (C $script:Muted ("  " + $title))
    }
    $info = Get-ServerInfoCached
    if ($info.Running) {
        $m = "$($info.Model)"
        if ([string]::IsNullOrWhiteSpace($m)) { $m = "loading" }
        return (C $script:Text " running ") + (C $script:Muted ($m + "  :" + $info.Port))
    }
    return (C $script:Muted " stopped ")
}

function Get-Signal {
    if (-not (Get-ServerInfoCached).Running) { return "" }
    return (" " + (C $script:Muted "|"))
}

function Get-Header($lay, [string]$title) {
    $left = (CB $script:Text " HYPERSTRATA")
    if (-not $lay.Compact) { $left += (C $script:Dim "  /  ") + (C $script:Muted $title) }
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
            if ($script:Focus -eq "tabs") {
                $parts += (BG $script:SelBg (" " + $t + " ") $script:Accent)
            } else {
                $parts += (CB $script:Accent (" " + $t + " "))
            }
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
    $h = "-"
    if ($script:B -and $script:B.H) { $h = [string]$script:B.H }
    $lines = New-Object System.Collections.ArrayList
    $title = $view.Title
    if (-not $title) { $title = $script:Tab }
    [void]$lines.Add((Fit (Get-Header $lay $title) $lay.W))
    [void]$lines.Add((Fit (Get-TabBar $lay) $lay.W))
    [void]$lines.Add((C $script:Dim ($h * $lay.W)))

    $body = @($view.Body)
    if ($body.Count -gt $lay.Body) { $body = @($body[0..($lay.Body - 1)]) }
    while ($body.Count -lt $lay.Body) { $body += "" }
    foreach ($line in $body) { [void]$lines.Add((Fit $line $lay.W)) }

    [void]$lines.Add((C $script:Dim ($h * $lay.W)))
    $status = ""
    if ((Toast-Fresh) -and $script:Toast) {
        $t = "$($script:Toast.Text)"
        if (($t.Length + 4) -gt $lay.W) { $t = Trunc-End $t ($lay.W - 6) }
        $status = "  " + (C $script:Muted "! ") + (C $script:Text $t)
    }
    [void]$lines.Add((Fit $status $lay.W))
    $hint = @(Split-Hint $view.Hint $lay.W)
    [void]$lines.Add((Fit $hint[0] $lay.W))
    if ($hint.Count -gt 1) { [void]$lines.Add((Fit $hint[1] $lay.W)) }
    while ($lines.Count -lt $lay.H) { [void]$lines.Add((" " * $lay.W)) }
    if ($lines.Count -gt $lay.H) { $lines.RemoveRange($lay.H, $lines.Count - $lay.H) }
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
    if ($force) {
        [void]$sb.Append("$e[48;2;$($script:Bg)m$e[H")
    }
    $changed = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = $lines[$i]
        if ($force -or $i -ge $script:Prev.Count -or $script:Prev[$i] -ne $line) {
            [void]$sb.Append("$e[" + ($i + 1) + ";1H")
            [void]$sb.Append((OnCanvas $line))
            [void]$sb.Append("$e[K")
            $changed = $true
        }
    }
    if ($force) { [void]$sb.Append("$e[J") }
    if ($changed) {
        [Console]::Out.Write($sb.ToString())
        [Console]::Out.Flush()
    }
    $script:Prev = $lines
    $script:PrevW = $lay.W
    $script:PrevH = $lay.H
}
