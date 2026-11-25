# HyperStrata lab - Logs tab.

function Get-LogFiles {
    $now = Get-Date
    if (($now - $script:LogsAt).TotalSeconds -lt 2) { return $script:LogFiles }
    $script:LogFiles = @(Get-ChildItem $Logs -Filter *.log -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending)
    $script:LogsAt = $now
    return $script:LogFiles
}

function Screen-Logs($lay) {
    $files = @(Get-LogFiles)
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add("")
    if ($files.Count -eq 0) {
        [void]$body.Add("  " + (C $script:Warn "No log yet.  Start a launcher from the Launchers tab."))
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        return @{ Body = @($body); Hint = (Hints @(@("esc", "back"))); Title = "Logs" }
    }
    if ($script:LogSel -ge $files.Count) { $script:LogSel = $files.Count - 1 }
    if ($script:LogSel -lt 0) { $script:LogSel = 0 }
    $nw = [Math]::Max(16, $lay.Inner - 32)
    [void]$body.Add("  " + (Mute "The engine and server write one log per model."))
    [void]$body.Add("")
    [void]$body.Add("    " + (Mute ("FILE".PadRight($nw) + "  " + "SIZE".PadLeft(8) + "  MODIFIED")))
    $i = 0
    foreach ($f in $files) {
        if ($body.Count -ge ($lay.Body - 1)) { break }
        $name = $f.Name
        if ($name.Length -gt $nw) { $name = $name.Substring(0, [Math]::Max(1, $nw - 3)) + "..." }
        $size = ([math]::Round($f.Length / 1KB, 0)).ToString() + " KB"
        if ($i -eq $script:LogSel) {
            $plain = "  > " + $name.PadRight($nw) + "  " + $size.PadLeft(8) + "  " + $f.LastWriteTime.ToString("dd MMM HH:mm:ss")
            [void]$body.Add((Row-Sel $plain $lay.Inner))
        } else {
            [void]$body.Add("    " + (C $script:Text $name.PadRight($nw)) + "  " + (Mute $size.PadLeft(8)) + "  " + (Mute $f.LastWriteTime.ToString("dd MMM HH:mm:ss")))
        }
        $i++
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    return @{ Body = @($body); Hint = (Hints @(@("w/s", "select"), @("enter", "open"), @("esc", "back"))); Title = "Logs" }
}

function Handle-LogsKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $files = @(Get-LogFiles)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:LogSel -gt 0) { $script:LogSel--; return $true }; return $false }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:LogSel -lt $files.Count - 1) { $script:LogSel++ }; return $true }
    if ($kn -eq "Enter" -and $files.Count -gt 0) {
        $file = $files[$script:LogSel].FullName
        $script:LogView = @{ File = $file; Lines = @(Get-Content $file -ErrorAction SilentlyContinue); Off = 0 }
        $view = [Math]::Max(3, (Get-Layout).Body - 2)
        $script:LogView.Off = [Math]::Max(0, $script:LogView.Lines.Count - $view)
        $script:Mode = "logview"
        return $true
    }
    return $false
}
