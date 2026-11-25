# HyperStrata lab - task screen.

function Get-TaskStage($t) {
    $stage = "-"
    for ($i = $t.Lines.Count - 1; $i -ge 0; $i--) {
        $line = "$($t.Lines[$i])"
        if ($line -match '^\s*\[stage\]\s*(.+)$') { $stage = $Matches[1].Trim(); break }
    }
    if ($stage -eq "-") {
        try { $stage = "$($t.Stages[$t.Index].Name)" } catch { }
    }
    if ($t.Done -and $t.Ok) { $stage = "finished" }
    return $stage
}

function Get-TaskLine($line) {
    $s = "$line"
    if ($s -match '^\s*\[stage\]') { return (CB $script:Text $s) }
    if ($s -match '^\s*\[WARN\]') { return (C $script:Warn $s) }
    if ($s -match '(?i)\berror\b|fatal error') { return (C $script:Bad $s) }
    return (C $script:Log $s)
}

function Screen-Task($lay) {
    $t = $script:Task
    $body = New-Object System.Collections.ArrayList
    if (-not $t) { [void]$body.Add("No task."); return @{ Body = @($body); Hint = ""; Title = "Task" } }

    $spin = "|/-\"
    $idx = [int](((Get-Date) - $t.Started).TotalMilliseconds / 100) % 4
    $elapsed = (Get-Date) - $t.Started
    $status = "working"
    $col = $script:Accent
    if ($t.Cancelled) { $status = "cancelled"; $col = $script:Warn }
    elseif ($t.Done -and $t.Ok) { $status = "done"; $col = $script:Ok }
    elseif ($t.Done) { $status = "failed"; $col = $script:Bad }

    [void]$body.Add("")
    [void]$body.Add("  " + (C $col ([string]$spin[$idx])) + "  " + (CB $script:Text $t.Title) + (Mute ("   " + [Math]::Round($elapsed.TotalSeconds, 1) + " s   " + $status)))
    $what = ""
    if ($t.Title -match '(?i)build') { $what = "Compiling the engine for this PC. The first build is the slow one; you can leave this screen." }
    elseif ($t.Title -match '(?i)start|load|model') { $what = "Reading the model and preparing its tokenizer. Wait for the next stage." }
    if ($what) { [void]$body.Add("  " + (Mute $what)) }

    $n = [Math]::Max(2, $lay.Body - 5)
    $total = $t.Lines.Count
    $maxOff = [Math]::Max(0, $total - $n)
    if ($script:TaskFollow) { $script:TaskOff = 0 }
    if ($script:TaskOff -gt $maxOff) { $script:TaskOff = $maxOff }
    if ($script:TaskOff -lt 0) { $script:TaskOff = 0 }
    $end = $total - $script:TaskOff
    $start = [Math]::Max(0, $end - $n)
    $pct = 100
    if ($total -gt 0) { $pct = [Math]::Round(100 * $end / $total) }
    $pos = "log  " + $total + " lines"
    if ($script:TaskOff -gt 0) { $pos += "   " + $pct + "%   paused   end to follow" } else { $pos += "   follow" }
    [void]$body.Add("  " + (Mute "stage  ") + (C $script:Text (Get-TaskStage $t)) + (Mute ("     " + $pos)))

    $barW = [Math]::Max(10, $lay.Inner - 8)
    if ($t.Done) {
        $fill = 0
        if ($t.Ok) { $fill = $barW }
        [void]$body.Add("  " + (C $col (Bar ($fill / [double]$barW) $barW)))
    } else {
        $posn = [int](((Get-Date) - $t.Started).TotalMilliseconds / 90) % ($barW + 8)
        $plain = ("." * $barW)
        $head = [Math]::Min($barW - 1, [Math]::Max(0, $posn))
        $plain = $plain.Substring(0, $head) + $script:Block + $plain.Substring([Math]::Min($barW, $head + 1))
        [void]$body.Add("  " + (C $script:Accent $plain))
    }
    [void]$body.Add("")

    if ($total -eq 0) {
        [void]$body.Add("  " + (Mute "Waiting for the engine to report. It is working."))
    } else {
        for ($i = $start; $i -lt $end; $i++) {
            if ($body.Count -ge $lay.Body) { break }
            [void]$body.Add("  " + (Get-TaskLine $t.Lines[$i]))
        }
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }

    if ($t.Done -and -not $t.Ok -and $body.Count -gt 0) {
        $msg = "The task failed. The last error is above. Enter goes back."
        $joined = [string]::Join(" ", @($t.Lines))
        if ($joined -match "usage:\s*hyper") { $msg = "The engine rejected its arguments. The line above names the one it refused. Enter goes back." }
        $body[$body.Count - 1] = "  " + (C $script:Bad $msg)
    }
    if ($t.Done) {
        $hint = (Hints @(@("w/s", "scroll"), @("tab", "tabs"), @("enter", "return")))
    } else {
        $hint = (Hints @(@("w/s", "scroll"), @("tab", "tabs"), @("esc", "leave running"), @("x", "cancel")))
    }
    return @{ Body = @($body); Hint = $hint; Title = $t.Title }
}

function Handle-TaskKey($k) {
    $t = $script:Task
    if (-not $t) { $script:Mode = "tab"; return }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    # Leaving this view never stops the run. Tabs, F-keys and the bar keys work
    # from here, so a running model does not trap the whole app.
    if ($kn -eq "Tab" -or $kn -eq "LeftArrow" -or $kn -eq "RightArrow" -or $kc -eq "[" -or $kc -eq "]" -or $kn -match '^F[1-6]$') {
        $script:Mode = "tab"
        $script:Focus = "body"
        Handle-Key $k
        return
    }
    $n = [Math]::Max(2, $script:Lay.Body - 5)
    $maxOff = [Math]::Max(0, $t.Lines.Count - $n)
    if ($kn -eq "UpArrow" -or $kc -eq "W") {
        $script:TaskOff++
        if ($script:TaskOff -gt $maxOff) { $script:TaskOff = $maxOff }
        $script:TaskFollow = $false
        return
    }
    if ($kn -eq "DownArrow" -or $kc -eq "S") {
        $script:TaskOff--
        if ($script:TaskOff -le 0) { $script:TaskOff = 0; $script:TaskFollow = $true }
        return
    }
    if ($kn -eq "PageUp") {
        $script:TaskOff += $n
        if ($script:TaskOff -gt $maxOff) { $script:TaskOff = $maxOff }
        $script:TaskFollow = $false
        return
    }
    if ($kn -eq "PageDown") {
        $script:TaskOff -= $n
        if ($script:TaskOff -le 0) { $script:TaskOff = 0; $script:TaskFollow = $true }
        return
    }
    if ($kn -eq "Home") {
        $script:TaskOff = $maxOff
        $script:TaskFollow = $false
        return
    }
    if ($kn -eq "End") {
        $script:TaskOff = 0
        $script:TaskFollow = $true
        return
    }
    if ($kn -eq "Escape") {
        if ($t.Done) {
            $script:Task = $null
            $script:Mode = "tab"
            Reload-Catalog
            return
        }
        # Leave the screen; the task keeps running. X cancels it.
        $script:Mode = "tab"
        Toast "the task keeps running; press B on the Build tab to return"
        return
    }
    if ($kc -eq "X" -and -not $t.Done) {
        $script:Confirm = @{ Text = "cancel this task? work already done is kept"; Kind = "cancel-task" }
        return
    }
    if ($kn -eq "Enter" -and $t.Done) {
        $script:Task = $null
        $script:Mode = "tab"
        Reload-Catalog
        return
    }
}
