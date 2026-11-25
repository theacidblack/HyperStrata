# HyperStrata lab - log viewer.

function Screen-LogView($lay) {
    $lv = $script:LogView
    $all = @($lv.Lines)
    $view = [Math]::Max(3, $lay.Body - 2)
    $off = [int]$lv.Off
    if ($off -gt ($all.Count - $view)) { $off = [Math]::Max(0, $all.Count - $view) }
    if ($off -lt 0) { $off = 0 }
    $lv.Off = $off
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add("")
    $end = [Math]::Min($all.Count, $off + $view)
    if ($all.Count -eq 0) { [void]$body.Add("  " + (Mute "the log is empty")) }
    for ($i = $off; $i -lt $end; $i++) {
        $t = "$($all[$i])"
        [void]$body.Add("  " + (C $script:Text ($t.Replace("`t", "    "))))
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $pct = 100
    if ($all.Count -gt $view) { $pct = [math]::Round(100 * $end / $all.Count) }
    return @{ Body = @($body); Hint = (Hints @(@("w/s", "scroll"), @("pgup/pgdn", "page"), @("home/end", "ends"), @("r", "reload"), @("esc", "back"))); Title = ((Split-Path -Leaf $lv.File) + "   " + $pct + "%") }
}

function Handle-LogViewKey($k) {
    $lv = $script:LogView
    if (-not $lv) { $script:Mode = "tab"; return }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $view = [Math]::Max(3, $script:Lay.Body - 2)
    if ($kn -eq "Escape") { $script:Mode = "tab"; $script:Tab = "Logs"; return }
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($lv.Off -gt 0) { $lv.Off-- }; return }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($lv.Off -lt ($lv.Lines.Count - $view)) { $lv.Off++ }; return }
    if ($kn -eq "PageUp") { $lv.Off = [Math]::Max(0, $lv.Off - $view); return }
    if ($kn -eq "PageDown") { $lv.Off = [Math]::Min([Math]::Max(0, $lv.Lines.Count - $view), $lv.Off + $view); return }
    if ($kn -eq "Home") { $lv.Off = 0; return }
    if ($kn -eq "End") { $lv.Off = [Math]::Max(0, $lv.Lines.Count - $view); return }
    if ($kc -eq "R") { $lv.Lines = @(Get-Content $lv.File -ErrorAction SilentlyContinue); $lv.Off = [Math]::Max(0, $lv.Lines.Count - $view); return }
}
