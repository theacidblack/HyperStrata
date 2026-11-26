# HyperStrata lab - Logs page: the one place a log is read.
#
# Every run and every build writes a file here. This page opens one of them,
# full width, wrapped so no line is cut, and follows the end unless you scroll
# back. A/D switch files. There is no second viewer.

function Get-LogFiles {
    $now = Get-Date
    if (($now - $script:LogsAt).TotalSeconds -lt 2) { return $script:LogFiles }
    $script:LogFiles = @(Get-ChildItem $Logs -Filter *.log -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending)
    $script:LogsAt = $now
    return $script:LogFiles
}

function Get-LogPreview($file) {
    # The last 64 KB, never the whole file: a 200 MB log costs the same as a
    # 64 KB one. The window starts on a line boundary when it can, and the first
    # part line is dropped when it cannot.
    if (-not $file) { return @() }
    $key = ""
    try { $key = "$($file.FullName)|$($file.LastWriteTimeUtc.Ticks)|$($file.Length)" } catch { return @() }
    if ($script:LogPreview -and $script:LogPreview.Key -eq $key) { return $script:LogPreview.Lines }
    $lines = @()
    $take = 65536
    $buf = $null
    $got = 0
    $start = [long]0
    $fs = $null
    try {
        $fs = [IO.File]::Open($file.FullName, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        $len = $fs.Length
        $start = [long][Math]::Max(0, $len - $take)
        [void]$fs.Seek($start, [IO.SeekOrigin]::Begin)
        $n = [int]($len - $start)
        if ($n -gt 0) {
            $buf = New-Object byte[] $n
            while ($got -lt $n) {
                $r = $fs.Read($buf, $got, $n - $got)
                if ($r -le 0) { break }
                $got += $r
            }
        }
    } catch {
        return @()
    } finally {
        if ($fs) { $fs.Close() }
    }
    if ($got -gt 0) {
        $txt = [Text.Encoding]::UTF8.GetString($buf, 0, $got)
        $parts = @($txt -split "`r?`n")
        if ($start -gt 0 -and $parts.Count -gt 1) { $parts = @($parts | Select-Object -Skip 1) }
        if ($parts.Count -gt 400) { $parts = @($parts | Select-Object -Last 400) }
        $lines = $parts
    }
    $script:LogPreview = @{ Key = $key; Lines = $lines }
    return $lines
}

# One sentence, wrapped to the page width: what a log holds and what it never
# holds. It is the only privacy line on the page.
function Get-LogsNote([int]$width) {
    $t = "Logs stay on this PC. They hold engine and server lines, model and folder paths, and request counts. They hold no prompts or answers."
    return @(Wrap-Words $t $width)
}

# Break one log line into rows of exactly `w` cells. Logs are tabular, so a cut
# is safer than a word wrap: the columns stay where the file put them.
function Split-WidthRow([string]$s, [int]$w) {
    if ($w -lt 4) { $w = 4 }
    $t = "$s".Replace("`t", "    ").TrimEnd()
    if ($t.Length -eq 0) { return @("") }
    $out = New-Object System.Collections.ArrayList
    $i = 0
    while ($i -lt $t.Length) {
        $n = [Math]::Min($w, $t.Length - $i)
        [void]$out.Add($t.Substring($i, $n))
        $i += $n
    }
    return @($out)
}

function Get-LogRows($file, [int]$w) {
    # The preview, wrapped to the pane and coloured by line kind. Cached against
    # the file's stamp and the width, so a repaint costs nothing.
    if (-not $file) { return @() }
    $key = ""
    try { $key = "$($file.FullName)|$($file.Length)|$($file.LastWriteTimeUtc.Ticks)|$w" } catch { return @() }
    if ($script:LogRowsCache -and $script:LogRowsCache.Key -eq $key) { return $script:LogRowsCache.Rows }
    $rows = New-Object System.Collections.ArrayList
    foreach ($l in @(Get-LogPreview $file)) {
        $col = $script:Log
        if ("$l" -match '(?i)\bfatal\b|\berror\b|\bfailed\b|out of memory|cannot ') { $col = $script:Bad }
        elseif ("$l" -match '^\s*\[WARN\]') { $col = $script:Warn }
        elseif ("$l" -match '^\s*\[stage\]') { $col = $script:Accent }
        foreach ($p in @(Split-WidthRow "$l" $w)) { [void]$rows.Add(@{ Text = "$p"; Col = $col }) }
    }
    $script:LogRowsCache = @{ Key = $key; Rows = @($rows) }
    return @($rows)
}

function Request-ClearLogs {
    $act = {
        $n = 0
        foreach ($f in @(Get-LogFiles)) {
            try { Remove-Item -LiteralPath $f.FullName -Force; $n++ } catch { }
        }
        $script:LogsAt = [datetime]::MinValue
        $script:LogPreview = $null
        $script:LogRowsCache = $null
        $script:LogSel = 0
        $script:LogRowsOff = 0
        Toast ("removed " + $n + " log files")
    }.GetNewClosure()
    $script:Confirm = @{ Text = "remove every log file in the lab folder?"; Yes = $act }
}

function Request-RemoveLog($file) {
    if (-not $file) { return }
    $name = $file.Name
    $path = $file.FullName
    $act = {
        try { Remove-Item -LiteralPath $path -Force } catch { }
        $script:LogsAt = [datetime]::MinValue
        $script:LogPreview = $null
        $script:LogRowsCache = $null
        Toast ("removed " + $name)
    }.GetNewClosure()
    $script:Confirm = @{ Text = ("remove " + $name + "?"); Yes = $act }
}

function Screen-Logs($lay) {
    $files = @(Get-LogFiles)
    $body = New-Object System.Collections.ArrayList
    if ($files.Count -eq 0) {
        [void]$body.Add((Section "LOGS"))
        [void]$body.Add("")
        [void]$body.Add((Pad (C $script:Text "No log yet.")))
        [void]$body.Add((Pad (Mute "Start a model from Launchers. Every run and build writes a log here.")))
        foreach ($n in @(Get-LogsNote $lay.Inner)) { [void]$body.Add((Pad (Mute $n))) }
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        return @{ Body = @($body); Hint = (Get-ScreenHints "Logs" $lay.Inner); Title = "Logs" }
    }
    if ($script:LogSel -ge $files.Count) { $script:LogSel = $files.Count - 1 }
    if ($script:LogSel -lt 0) { $script:LogSel = 0 }
    $f = $files[$script:LogSel]

    # Header: position in the list, the file, its size and time, and where the
    # window sits. One line, so the log gets the height.
    $head = Section "LOGS" ("$($script:LogSel + 1) of $($files.Count)")
    $head += "   " + (C $script:Text (Trunc-End $f.Name ([Math]::Max(10, $lay.Inner - 52))))
    $size = ([Math]::Round($f.Length / 1KB, 0)).ToString() + " KB"
    $head += "   " + (Mute ($size + "   " + $f.LastWriteTime.ToString("dd MMM HH:mm:ss")))
    [void]$body.Add($head)

    $room = [Math]::Max(3, $lay.Body - 3)
    $rows = @(Get-LogRows $f ($lay.Inner - 2))
    $off = [int]$script:LogRowsOff
    if ($off -gt ($rows.Count - 1)) { $off = [Math]::Max(0, $rows.Count - 1) }
    if ($off -lt 0) { $off = 0 }
    $script:LogRowsOff = $off
    $end = $rows.Count - $off
    $start = [Math]::Max(0, $end - $room)
    $script:LogRowsShown = [Math]::Max(1, $end - $start)

    [void]$body.Add("")
    for ($i = $start; $i -lt $end; $i++) {
        [void]$body.Add("  " + (C $rows[$i].Col $rows[$i].Text))
    }
    if ($rows.Count -eq 0) { [void]$body.Add((Pad (Mute "The file is empty."))) }

    # The last line is the position, and only when it is not the end. The hint
    # line below carries the keys.
    if ($off -gt 0) {
        [void]$body.Add((Pad ((C $script:Warn "paused") + (Mute ("   " + $off + " rows back   end follows")))))
    }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Get-ScreenHints "Logs" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "Logs" }
}

function Handle-LogsKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $files = @(Get-LogFiles)
    $room = [Math]::Max(1, [int]$script:LogRowsShown)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { $script:LogRowsOff++; return $true }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:LogRowsOff -gt 0) { $script:LogRowsOff-- }; return $true }
    if ($kn -eq "PageUp") { $script:LogRowsOff += $room; return $true }
    if ($kn -eq "PageDown") { $script:LogRowsOff = [Math]::Max(0, $script:LogRowsOff - $room); return $true }
    if ($kn -eq "Home") { $script:LogRowsOff = 9999; return $true }
    if ($kn -eq "End") { $script:LogRowsOff = 0; return $true }
    if ($kc -eq "A") { if ($script:LogSel -gt 0) { $script:LogSel--; $script:LogRowsOff = 0 }; return $true }
    if ($kc -eq "D") { if ($script:LogSel -lt ($files.Count - 1)) { $script:LogSel++; $script:LogRowsOff = 0 }; return $true }
    if ($kn -eq "Enter") { $script:LogRowsOff = 0; return $true }
    if ($kc -eq "R") { $script:LogsAt = [datetime]::MinValue; $script:LogPreview = $null; $script:LogRowsCache = $null; Toast "logs reloaded"; return $true }
    if ($kc -eq "C") { Request-ClearLogs; return $true }
    if ($kn -eq "Delete") {
        if ($files.Count -gt 0) {
            $at = [Math]::Min([Math]::Max(0, $script:LogSel), $files.Count - 1)
            Request-RemoveLog $files[$at]
        } else { Toast "this screen has nothing to remove" }
        return $true
    }
    return $false
}
