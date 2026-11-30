# HyperStrata lab - Logs page: the list of runs, and the one log viewer.
#
# Run logs are opt-in (Settings, L). When they are on, this page lists every
# run and build log newest first, with the best prefill and decode the run saw,
# so a past run can be compared at a glance. Enter opens one, full width and
# wrapped; Esc goes back to the list. Delete removes one, C clears them all,
# Y copies a whole log, X exports it to a folder the user picks.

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

# Break one log line into rows at word boundaries; wide rows are never cut
# mid-word. Kept for callers that still ask by width.
function Get-LogRows($file, [int]$w) {
    # The preview, wrapped to the pane and coloured by line kind. Cached against
    # the file's stamp and the width, so a repaint costs nothing.
    if (-not $file) { return @() }
    $key = ""
    try { $key = "$($file.FullName)|$($file.Length)|$($file.LastWriteTimeUtc.Ticks)|$w" } catch { return @() }
    if ($script:LogRowsCache -and $script:LogRowsCache.Key -eq $key) { return $script:LogRowsCache.Rows }
    $rows = New-Object System.Collections.ArrayList
    foreach ($l in @(Get-LogPreview $file)) {
        $col = Get-LogLineCol "$l"
        foreach ($p in @(Split-LogText "$l" $w)) { [void]$rows.Add(@{ Text = "$p"; Col = $col }) }
    }
    $script:LogRowsCache = @{ Key = $key; Rows = @($rows) }
    return @($rows)
}

function ConvertTo-PeakNumber($s) {
    $t = "$s"
    if (-not $t -or $t -eq "-") { return $null }
    $d = 0.0
    if ([double]::TryParse(($t -replace ',', ''), [ref]$d)) { return $d }
    return $null
}

# The best prefill and decode a run wrote, read once per file version. The head
# and the tail are both read: a long run's best numbers are usually early, and
# the file can be large.
function Get-LogPeaks($file) {
    $peaks = @{ Prefill = $null; Decode = $null }
    if (-not $file) { return $peaks }
    $key = ""
    try { $key = "$($file.FullName)|$($file.Length)|$($file.LastWriteTimeUtc.Ticks)" } catch { return $peaks }
    $hit = $script:LogStatCache[$key]
    if ($hit) { return $hit }
    $chunks = @()
    $fs = $null
    try {
        $fs = [IO.File]::Open($file.FullName, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        $len = $fs.Length
        $take = [long](8 * 1024 * 1024)
        if ($len -le ($take * 2)) {
            $n = [int]$len
            $buf = New-Object byte[] $n
            $got = 0
            while ($got -lt $n) { $r = $fs.Read($buf, $got, $n - $got); if ($r -le 0) { break }; $got += $r }
            $chunks += [Text.Encoding]::UTF8.GetString($buf, 0, $got)
        } else {
            $n = [int]$take
            $buf = New-Object byte[] $n
            $got = 0
            while ($got -lt $n) { $r = $fs.Read($buf, $got, $n - $got); if ($r -le 0) { break }; $got += $r }
            $chunks += [Text.Encoding]::UTF8.GetString($buf, 0, $got)
            [void]$fs.Seek(($len - $take), [IO.SeekOrigin]::Begin)
            $got = 0
            while ($got -lt $n) { $r = $fs.Read($buf, $got, $n - $got); if ($r -le 0) { break }; $got += $r }
            $chunks += [Text.Encoding]::UTF8.GetString($buf, 0, $got)
        }
    } catch {
        $peaks = @{ Prefill = $null; Decode = $null }
    } finally {
        if ($fs) { $fs.Close() }
    }
    foreach ($txt in $chunks) {
        foreach ($l in @($txt -split "`r?`n")) {
            $p = $null; $d = $null
            if ($l -match '^\s*req\s+[\d,]+\s+[\d,]+\s+[\d,]+ ms\s+([\d.,]+|-)\s+tok/s\s+([\d.,]+|-)\s+tok/s') {
                $p = ConvertTo-PeakNumber $Matches[1]
                $d = ConvertTo-PeakNumber $Matches[2]
            } elseif ($l -match 'prefill ([\d.]+) tok/s decode ([\d.]+) tok/s') {
                $p = ConvertTo-PeakNumber $Matches[1]
                $d = ConvertTo-PeakNumber $Matches[2]
            } elseif ($l -match '^\s*read\s+[\d,]+\s+/\s+[\d,]+\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s') {
                $p = ConvertTo-PeakNumber $Matches[1]
            } elseif ($l -match '^\s*(?:think|answer|write)\s+[\d,]+\s+/\s+[\d,]+\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s') {
                $d = ConvertTo-PeakNumber $Matches[1]
            }
            if ($p -and ($null -eq $peaks.Prefill -or $p -gt $peaks.Prefill)) { $peaks.Prefill = $p }
            if ($d -and ($null -eq $peaks.Decode -or $d -gt $peaks.Decode)) { $peaks.Decode = $d }
        }
    }
    $script:LogStatCache[$key] = $peaks
    return $peaks
}

function Get-LogModelTitle([string]$id) {
    if (-not $id -or -not $script:Cat) { return "" }
    foreach ($m in @($script:Cat.models)) { if ("$($m.id)" -eq $id) { return "$($m.title)" } }
    return ""
}

# One row per log file: what it is, the model, and the two peaks. The list is
# newest first, the same order Get-LogFiles returns.
function Get-LogList {
    $out = New-Object System.Collections.ArrayList
    foreach ($f in @(Get-LogFiles)) {
        $name = "$($f.Name)"
        $kind = "run"
        $id = ""
        $title = ""
        if ($name -like "*.engine.log") {
            $id = $name.Substring(0, $name.Length - 11)
            $kind = "engine"
        } elseif ($name -like "*.previous.log") {
            $id = $name.Substring(0, $name.Length - 13)
            $kind = "previous"
        } elseif ($name -like "build-*") {
            $kind = "build"
        } else {
            $id = [IO.Path]::GetFileNameWithoutExtension($name)
        }
        $title = Get-LogModelTitle $id
        if (-not $title) { $title = $id }
        if (-not $title) { $title = [IO.Path]::GetFileNameWithoutExtension($name) }
        if ($kind -eq "engine") { $title += "  engine" }
        elseif ($kind -eq "previous") { $title += "  previous" }
        elseif ($kind -eq "build") { $title = $name }
        [void]$out.Add(@{ File = $f; Title = $title; Kind = $kind; Id = $id })
    }
    return @($out)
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
        $script:LogOpen = $false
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
        $script:LogOpen = $false
        if ($script:LogSel -gt 0) { $script:LogSel-- }
        Toast ("removed " + $name)
    }.GetNewClosure()
    $script:Confirm = @{ Text = ("remove " + $name + "?"); Yes = $act }
}

function Get-LogSelectedFile {
    $files = @(Get-LogFiles)
    if ($files.Count -eq 0) { return $null }
    $at = [int]$script:LogSel
    if ($at -lt 0) { $at = 0 }
    if ($at -ge $files.Count) { $at = $files.Count - 1 }
    return $files[$at]
}

# Copy the whole file, not the window the viewer shows. Set-Clipboard is the
# normal path; clip.exe is the fallback on a host where the cmdlet is missing.
function Copy-LogToClipboard($file) {
    if (-not $file) { Toast "nothing is selected"; return }
    $what = "$($file.Name)"
    try {
        $text = Get-Content -LiteralPath $file.FullName -Raw -ErrorAction Stop
        if (Get-Command Set-Clipboard -ErrorAction SilentlyContinue) { Set-Clipboard -Value $text }
        else { $text | clip.exe }
        Toast ("copied " + $what + " to the clipboard")
    } catch {
        Toast ("the copy failed: " + (One-Line $_.Exception.Message))
    }
}

# Export writes the log where the user picks, never into the lab's own folder.
function Export-LogTo([string]$path, [string]$dir) {
    if (-not $path -or -not (Test-Path -LiteralPath $path -PathType Leaf)) { Toast "that log is gone"; return }
    if (-not $dir -or -not (Test-Path -LiteralPath $dir -PathType Container)) { Toast "no folder chosen"; return }
    $name = Split-Path -Leaf $path
    $dest = Join-Path $dir $name
    if (Test-Path -LiteralPath $dest) {
        $base = [IO.Path]::GetFileNameWithoutExtension($name)
        $ext = [IO.Path]::GetExtension($name)
        $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
        $dest = Join-Path $dir ($base + "-" + $stamp + $ext)
    }
    try {
        Copy-Item -LiteralPath $path -Destination $dest -Force
        Toast ("exported to " + $dest)
    } catch {
        Toast ("the export failed: " + (One-Line $_.Exception.Message))
    }
}

function Export-LogFile($file) {
    if (-not $file) { Toast "nothing is selected"; return }
    $r = Select-FolderDialog (Split-Path -Parent $file.FullName)
    if (-not $r -or -not $r.Ok) {
        # No desktop dialog: the folder is typed, as on the other path prompts.
        $script:Edit = @{ Prompt = "folder to export into"; Value = ""; Kind = "export-dir"; Key = ""; Model = @{ Path = "$($file.FullName)" } }
        return
    }
    Export-LogTo "$($file.FullName)" "$($r.Path)"
}

function Fmt-Peak($v) {
    if ($null -eq $v) { return "-" }
    $d = [double]$v
    if ($d -ge 1000) { return ([Math]::Round($d)).ToString("N0", [Globalization.CultureInfo]::InvariantCulture) }
    return $d.ToString("0.0", [Globalization.CultureInfo]::InvariantCulture)
}

function Screen-LogList($lay) {
    $body = New-Object System.Collections.ArrayList
    $items = @(Get-LogList)
    if ($items.Count -eq 0) {
        [void]$body.Add((Pad (C $script:Text "No log yet.")))
        [void]$body.Add((Pad (Mute "Start a model from Launchers; a run writes one log.")))
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        return @{ Body = @($body); Hint = (Get-ScreenHints "Logs" $lay.Inner); Title = "Logs" }
    }
    if ($script:LogSel -ge $items.Count) { $script:LogSel = $items.Count - 1 }
    if ($script:LogSel -lt 0) { $script:LogSel = 0 }

    # Columns: the model, then the best prefill and decode, then when it ran.
    $w = $lay.Inner
    $whenW = 12
    $peakW = 8
    $kindW = 8
    $titleW = [Math]::Max(12, $w - $peakW - $peakW - $kindW - $whenW - 8)
    $hdr = "  " + (Mute ((PadT "MODEL" $titleW) + " " + (PadT "KIND" $kindW) +
                          " " + (PadL "PREFILL" $peakW) + " " + (PadL "DECODE" $peakW) + "  WHEN"))
    [void]$body.Add($hdr)
    $room = [Math]::Max(1, $lay.Body - 1)
    $first = Win-Start $script:LogSel $room $items.Count
    $last = [Math]::Min($items.Count, $first + $room)
    $script:LogListShown = [Math]::Max(1, $last - $first)
    for ($i = $first; $i -lt $last; $i++) {
        $it = $items[$i]
        $peaks = Get-LogPeaks $it.File
        $title = Trunc-End "$($it.Title)" $titleW
        $plain = (PadT $title $titleW) + " " + (PadT "$($it.Kind)" $kindW) +
                 " " + (PadL (Fmt-Peak $peaks.Prefill) $peakW) + " " + (PadL (Fmt-Peak $peaks.Decode) $peakW) +
                 "  " + $it.File.LastWriteTime.ToString("dd MMM HH:mm")
        if ($i -eq $script:LogSel) { [void]$body.Add((Row-Sel $plain $w)) }
        else { [void]$body.Add("  " + (C $script:Text $plain)) }
    }
    if ($items.Count -gt $room) { [void]$body.Add((Pad (Mute (Win-Label $first $room $items.Count)))) }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    return @{ Body = @($body); Hint = (Get-ScreenHints "Logs" $lay.Inner); Title = "Logs" }
}

function Screen-LogView($lay) {
    $body = New-Object System.Collections.ArrayList
    $files = @(Get-LogFiles)
    if ($script:LogSel -ge $files.Count) { $script:LogSel = $files.Count - 1 }
    if ($script:LogSel -lt 0) { $script:LogSel = 0 }
    $f = $files[$script:LogSel]
    $title = Get-LogModelTitle ([IO.Path]::GetFileNameWithoutExtension($f.Name))
    if (-not $title) { $title = $f.Name }

    # Header: position, name, size and time, and where the window sits. One
    # line, so the log gets the height.
    $head = (" " * $script:Gutter) + (C $script:Text "$($script:LogSel + 1) of $($files.Count)")
    $head += "   " + (C $script:Text (Trunc-End "$title" ([Math]::Max(10, $lay.Inner - 52))))
    $size = ([Math]::Round($f.Length / 1KB, 0)).ToString() + " KB"
    $head += "   " + (Mute ($size + "   " + $f.LastWriteTime.ToString("dd MMM HH:mm:ss")))
    [void]$body.Add($head)

    $room = [Math]::Max(1, $lay.Body - 1)
    $rows = @(Get-LogRows $f ($lay.Inner - 2))
    $off = [int]$script:LogRowsOff
    if ($off -gt ($rows.Count - 1)) { $off = [Math]::Max(0, $rows.Count - 1) }
    if ($off -lt 0) { $off = 0 }
    $script:LogRowsOff = $off
    $end = $rows.Count - $off
    $start = [Math]::Max(0, $end - $room)
    $script:LogRowsShown = [Math]::Max(1, $end - $start)
    for ($i = $start; $i -lt $end; $i++) { [void]$body.Add("  " + (Style-LogText $rows[$i].Text $rows[$i].Col)) }
    if ($rows.Count -eq 0) { [void]$body.Add((Pad (Mute "The file is empty."))) }
    if ($off -gt 0) { [void]$body.Add((Pad ((C $script:Warn "paused") + (Mute ("   " + $off + " rows back   end follows"))))) }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    return @{ Body = @($body); Hint = (Get-ScreenHints "Logs" $lay.Inner); Title = "Log" }
}

function Screen-Logs($lay) {
    if ($script:LogOpen) { return (Screen-LogView $lay) }
    return (Screen-LogList $lay)
}

function Handle-LogsKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $files = @(Get-LogFiles)

    # The viewer: scroll, and Esc goes back to the list. Delete still removes
    # the file it is showing; copy and export name the whole file.
    if ($script:LogOpen) {
        $room = [Math]::Max(1, [int]$script:LogRowsShown)
        if ($kn -eq "Escape" -or $kn -eq "Backspace") { $script:LogOpen = $false; $script:LogRowsOff = 0; return $true }
        if ($kn -eq "UpArrow" -or $kc -eq "W") { $script:LogRowsOff++; return $true }
        if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:LogRowsOff -gt 0) { $script:LogRowsOff-- }; return $true }
        if ($kn -eq "PageUp") { $script:LogRowsOff += $room; return $true }
        if ($kn -eq "PageDown") { $script:LogRowsOff = [Math]::Max(0, $script:LogRowsOff - $room); return $true }
        if ($kn -eq "Home") { $script:LogRowsOff = 9999; return $true }
        if ($kn -eq "End") { $script:LogRowsOff = 0; return $true }
        if ($kc -eq "H") { if ($script:LogSel -gt 0) { $script:LogSel--; $script:LogRowsOff = 0 }; return $true }
        if ($kc -eq "L") { if ($script:LogSel -lt ($files.Count - 1)) { $script:LogSel++; $script:LogRowsOff = 0 }; return $true }
        if ($kn -eq "Enter") { $script:LogRowsOff = 0; return $true }
        if ($kc -eq "R") { $script:LogsAt = [datetime]::MinValue; $script:LogPreview = $null; $script:LogRowsCache = $null; Toast "logs reloaded"; return $true }
        if ($kc -eq "Y") { Copy-LogToClipboard (Get-LogSelectedFile); return $true }
        if ($kc -eq "X") { Export-LogFile (Get-LogSelectedFile); return $true }
        if ($kn -eq "Delete") {
            if ($files.Count -gt 0) { Request-RemoveLog (Get-LogSelectedFile) }
            else { Toast "this screen has nothing to remove" }
            return $true
        }
        return $false
    }

    # The list.
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:LogSel -gt 0) { $script:LogSel-- }; return $true }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:LogSel -lt ($files.Count - 1)) { $script:LogSel++ }; return $true }
    $page = [Math]::Max(1, [int]$script:LogListShown)
    if ($kn -eq "PageUp") { $script:LogSel = [Math]::Max(0, $script:LogSel - $page); return $true }
    if ($kn -eq "PageDown") { $script:LogSel = [Math]::Min([Math]::Max(0, $files.Count - 1), $script:LogSel + $page); return $true }
    if ($kn -eq "Home") { $script:LogSel = 0; return $true }
    if ($kn -eq "End") { $script:LogSel = [Math]::Max(0, $files.Count - 1); return $true }
    if ($kn -eq "Enter") {
        if ($files.Count -gt 0) { $script:LogOpen = $true; $script:LogRowsOff = 0 } else { Toast "there is nothing to open" }
        return $true
    }
    if ($kc -eq "R") { $script:LogsAt = [datetime]::MinValue; $script:LogPreview = $null; $script:LogRowsCache = $null; Toast "logs reloaded"; return $true }
    if ($kc -eq "Y") { Copy-LogToClipboard (Get-LogSelectedFile); return $true }
    if ($kc -eq "X") { Export-LogFile (Get-LogSelectedFile); return $true }
    if ($kc -eq "C") { Request-ClearLogs; return $true }
    if ($kn -eq "Delete") {
        if ($files.Count -gt 0) { Request-RemoveLog (Get-LogSelectedFile) }
        else { Toast "this screen has nothing to remove" }
        return $true
    }
    return $false
}
