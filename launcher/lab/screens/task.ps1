# HyperStrata lab - task screen.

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
    $stage = "-"
    try { $stage = "$($t.Stages[$t.Index].Name)" } catch { }
    [void]$body.Add("  " + (Mute "stage  ") + (C $script:Text $stage))
    $barW = [Math]::Max(10, $lay.Inner - 8)
    if ($t.Done) {
        $fill = 0
        if ($t.Ok) { $fill = $barW }
        [void]$body.Add("  " + (C $col (Bar ($fill / [double]$barW) $barW)))
    } else {
        $pos = [int](((Get-Date) - $t.Started).TotalMilliseconds / 90) % ($barW + 8)
        $plain = ("." * $barW)
        $head = [Math]::Min($barW - 1, [Math]::Max(0, $pos))
        $plain = $plain.Substring(0, $head) + $script:Block + $plain.Substring([Math]::Min($barW, $head + 1))
        [void]$body.Add("  " + (C $script:Accent $plain))
    }
    [void]$body.Add("")
    $n = [Math]::Max(2, $lay.Body - 8)
    $lines = @($t.Lines)
    if ($lines.Count -gt $n) { $lines = @($lines | Select-Object -Last $n) }
    foreach ($line in $lines) { [void]$body.Add("  " + (C $script:Dim $line)) }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = ""
    if ($t.Done) { $hint = (Hints @(@("enter", "return"))) }
    else { $hint = (Hints @(@("esc", "cancel"))) }
    return @{ Body = @($body); Hint = $hint; Title = $t.Title }
}

function Handle-TaskKey($k) {
    $t = $script:Task
    if (-not $t) { $script:Mode = "tab"; return }
    $kn = $k.Key.ToString()
    if ($kn -eq "Escape") {
        if (-not $t.Done) { Kill-Task }
        return
    }
    if ($kn -eq "Enter" -and $t.Done) {
        $script:Task = $null
        $script:Mode = "tab"
        Reload-Catalog
        return
    }
}
