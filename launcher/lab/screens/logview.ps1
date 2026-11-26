# HyperStrata lab - full log viewer.

function Screen-LogView($lay) {
    $lv = $script:LogView
    $all = @($lv.Lines)
    $view = [Math]::Max(3, $lay.Body - 1)
    $off = [int]$lv.Off
    if ($off -gt ($all.Count - $view)) { $off = [Math]::Max(0, $all.Count - $view) }
    if ($off -lt 0) { $off = 0 }
    $lv.Off = $off
    $body = New-Object System.Collections.ArrayList
    $pct = 100
    if ($all.Count -gt 0) { $pct = [Math]::Min(100, [math]::Round(100 * ($off + $view) / $all.Count)) }
    $name = Split-Path -Leaf $lv.File
    $head = (C $script:Text (Trunc-End $name ([Math]::Max(10, $lay.Inner - 30)))) +
        (Mute ("   " + $all.Count + " lines   " + $pct + "%" + $(if ($off + $view -ge $all.Count) { "   end" } else { "" })))
    [void]$body.Add((Pad $head))
    $end = [Math]::Min($all.Count, $off + $view)
    if ($all.Count -eq 0) { [void]$body.Add((Pad (Mute "the log is empty"))) }
    for ($i = $off; $i -lt $end; $i++) {
        $t = "$($all[$i])".Replace("`t", "    ")
        [void]$body.Add("  " + (C $script:Text (Trunc-End $t ([Math]::Max(8, $lay.Inner - 2)))))
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    $hint = (Get-ScreenHints "LogView" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "Log: " + $name }
}

function Handle-LogViewKey($k) {
    $lv = $script:LogView
    if (-not $lv) { $script:Mode = "tab"; return }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $view = [Math]::Max(3, $script:Lay.Body - 1)
    if ($kn -eq "Escape" -or $kn -eq "Backspace") {
        $back = "$($script:LogViewBack)"
        if (-not $back) { $back = $script:Tab }
        $script:Mode = "tab"
        $script:Tab = $back
        $script:LogViewBack = $null
        return
    }
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($lv.Off -gt 0) { $lv.Off-- }; return }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($lv.Off -lt ($lv.Lines.Count - $view)) { $lv.Off++ }; return }
    if ($kn -eq "PageUp") { $lv.Off = [Math]::Max(0, $lv.Off - $view); return }
    if ($kn -eq "PageDown") { $lv.Off = [Math]::Min([Math]::Max(0, $lv.Lines.Count - $view), $lv.Off + $view); return }
    if ($kn -eq "Home") { $lv.Off = 0; return }
    if ($kn -eq "End") { $lv.Off = [Math]::Max(0, $lv.Lines.Count - $view); return }
    if ($kc -eq "R") {
        $lv.Lines = @(Get-Content $lv.File -ErrorAction SilentlyContinue)
        $lv.Off = [Math]::Max(0, $lv.Lines.Count - $view)
        Toast "reloaded"
        return
    }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return }
}
