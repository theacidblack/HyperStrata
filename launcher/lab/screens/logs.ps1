# HyperStrata lab - Logs page: one log per run, one per build, with a preview.

function Get-LogFiles {
    $now = Get-Date
    if (($now - $script:LogsAt).TotalSeconds -lt 2) { return $script:LogFiles }
    $script:LogFiles = @(Get-ChildItem $Logs -Filter *.log -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending)
    $script:LogsAt = $now
    return $script:LogFiles
}

function Get-LogPreview($file) {
    # The last 64 KB, never the whole file: a 200 MB log costs the same as a
    # 64 KB one. Rest is not needed because the window starts on a line
    # boundary when it can, and the first part line is dropped when it cannot.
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
        if ($parts.Count -gt 80) { $parts = @($parts | Select-Object -Last 80) }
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

# Clear deletes the log files only. While a model runs its log is open, so the
# clear is refused with one sentence instead of deleting a live file.
function Request-ClearLogs {
    $info = Get-ServerInfoCached
    if ($info.Running) { Toast "a model is running, so its log is open; stop the model first"; return }
    $files = @(Get-LogFiles)
    if ($files.Count -eq 0) { Toast "no log to delete"; return }
    $n = $files.Count
    $act = {
        $gone = 0
        $bad = ""
        foreach ($f in @(Get-LogFiles)) {
            try { Remove-Item -LiteralPath $f.FullName -Force -ErrorAction Stop; $gone++ }
            catch { if (-not $bad) { $bad = $_.Exception.Message } }
        }
        $script:LogsAt = [datetime]::MinValue
        $script:LogFiles = @()
        $script:LogPreview = $null
        $script:LogSel = 0
        if ($bad) { Toast ("deleted " + $gone + " of " + $n + " logs; " + (One-Line $bad)) }
        else { Toast ("deleted " + $gone + " log files; the model list and the settings stay") }
    }.GetNewClosure()
    $script:Confirm = @{ Text = ("delete " + $n + " log files? the model list and the settings stay."); Yes = $act }
}

# Remove one log file, always behind the same confirm. A running model keeps
# its log open, so the delete is refused with one sentence.
function Request-RemoveLog($file) {
    if (-not $file) { Toast "this screen has nothing to remove"; return }
    $info = Get-ServerInfoCached
    if ($info.Running) { Toast "a model is running, so its log is open; stop the model first"; return }
    $path = "$($file.FullName)"
    $name = "$($file.Name)"
    $act = {
        try {
            Remove-Item -LiteralPath $path -Force -ErrorAction Stop
            $script:LogsAt = [datetime]::MinValue
            $script:LogFiles = @()
            $script:LogPreview = $null
            $script:LogSel = [Math]::Max(0, $script:LogSel - 1)
            Toast ("deleted " + $name)
        } catch {
            Toast ("not deleted: " + (One-Line $_.Exception.Message))
        }
    }.GetNewClosure()
    $script:Confirm = @{ Text = ("delete log " + $name + "? the model list and the settings stay."); Yes = $act }
}

function Screen-Logs($lay) {
    $files = @(Get-LogFiles)
    $note = @(Get-LogsNote $lay.Inner)
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add((Section "LOGS" ("$($files.Count) files")))
    if ($files.Count -eq 0) {
        [void]$body.Add("")
        [void]$body.Add((Pad (C $script:Text "No log yet.")))
        [void]$body.Add((Pad (Mute "Start a model from Launchers. Every run and build writes a log here.")))
        foreach ($n in $note) { [void]$body.Add((Pad (Mute $n))) }
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        # The empty page names the same movement keys as a full one: a first-run
        # user with no logs still needs to know how to move.
        return @{ Body = @($body); Hint = (Get-ScreenHints "Logs" $lay.Inner); Title = "Logs" }
    }
    if ($script:LogSel -ge $files.Count) { $script:LogSel = $files.Count - 1 }
    if ($script:LogSel -lt 0) { $script:LogSel = 0 }

    $break = $lay.Wide
    if ($break) {
        $lw = [int][Math]::Floor($lay.Inner * 0.46)
        $rw = $lay.Inner - $lw - 3
        $rows = $lay.Body - $note.Count
        if ($rows -lt 2) { $rows = 2 }
        $room = $rows - 1
        $first = Win-Start $script:LogSel $room $files.Count
        $win = Win-Label $first $room $files.Count
        $left = New-Object System.Collections.ArrayList
        $nameW = [Math]::Max(10, $lw - 18)
        if ($win) {
            [void]$left.Add("    " + (Mute (PadT "FILE" $nameW)) + " " + (Mute $win))
        } else {
            [void]$left.Add("    " + (Mute (PadT "FILE" ([Math]::Max(10, $lw - 18)))))
        }
        $i = $first
        while ($i -lt $files.Count -and $left.Count -lt $room) {
            $f = $files[$i]
            $name = Trunc-End $f.Name ([Math]::Max(10, $lw - 18))
            if ($i -eq $script:LogSel) {
                [void]$left.Add((Row-Sel ("  > " + (PadT $name ([Math]::Max(10, $lw - 18))) + "  " + (PadL (([math]::Round($f.Length / 1KB, 0)).ToString() + "K") 6)) $lw))
            } else {
                [void]$left.Add("    " + (C $script:Text (PadT $name ([Math]::Max(10, $lw - 18)))) + "  " + (Mute (PadL (([math]::Round($f.Length / 1KB, 0)).ToString() + "K") 6)))
            }
            $i++
        }
        $sel = $files[$script:LogSel]
        $preview = @(Get-LogPreview $sel)
        $right = New-Object System.Collections.ArrayList
        [void]$right.Add((Mute (Trunc-End $sel.Name ([Math]::Max(8, $rw - 4)))))
        [void]$right.Add((Mute ($sel.LastWriteTime.ToString("dd MMM HH:mm:ss"))))
        $show = [Math]::Max(3, $room - 4)
        $start = [Math]::Max(0, $preview.Count - $show)
        for ($j = $start; $j -lt $preview.Count; $j++) {
            $t = "$($preview[$j])".Replace("`t", "    ")
            if ($t.Length -gt $rw) { $t = $t.Substring(0, $rw) }
            [void]$right.Add((C $script:Log $t))
        }
        for ($i = 0; $i -lt $rows; $i++) {
            $l = ""
            if ($i -lt $left.Count) { $l = $left[$i] }
            $r = ""
            if ($i -lt $right.Count) { $r = $right[$i] }
            [void]$body.Add((Fit $l $lw) + "   " + (Fit $r $rw))
        }
        foreach ($n in $note) { [void]$body.Add((Pad (Mute $n))) }
    } else {
        $listRows = $lay.Body - $note.Count
        if ($listRows -lt 2) { $listRows = 2 }
        $room = $listRows - 2
        $first = Win-Start $script:LogSel $room $files.Count
        $win = Win-Label $first $room $files.Count
        $nw = [Math]::Max(12, $lay.Inner - 24)
        $head = "    " + (Mute (PadT "FILE" $nw)) + "  " + (Mute (PadL "SIZE" 7))
        if ($win) { $head += "  " + (Mute $win) }
        [void]$body.Add($head)
        $i = $first
        while ($i -lt $files.Count -and $body.Count -lt $listRows) {
            $f = $files[$i]
            $name = Trunc-End $f.Name $nw
            $size = (([math]::Round($f.Length / 1KB, 0)).ToString() + " KB")
            if ($i -eq $script:LogSel) {
                [void]$body.Add((Row-Sel ("  > " + (PadT $name $nw) + "  " + (PadL $size 7)) $lay.Inner))
            } else {
                [void]$body.Add("    " + (C $script:Text (PadT $name $nw)) + "  " + (Mute (PadL $size 7)))
            }
            $i++
        }
        foreach ($n in $note) { [void]$body.Add((Pad (Mute $n))) }
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    $hint = (Get-ScreenHints "Logs" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "Logs" }
}

function Handle-LogsKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $files = @(Get-LogFiles)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:LogSel -gt 0) { $script:LogSel--; return $true }; return $false }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { Move-Sel ([ref]$script:LogSel) 1 $files.Count; return $true }
    $page = [Math]::Max(1, $script:Lay.Body - 4)
    if ($kn -eq "PageUp") { $script:LogSel = [Math]::Max(0, $script:LogSel - $page); return $true }
    if ($kn -eq "PageDown") { Move-Sel ([ref]$script:LogSel) $page $files.Count; return $true }
    if ($kn -eq "Home") { $script:LogSel = 0; return $true }
    if ($kn -eq "End") { $script:LogSel = [Math]::Max(0, $files.Count - 1); return $true }
    if ($kc -eq "R") { $script:LogsAt = [datetime]::MinValue; $script:LogPreview = $null; Toast "logs reloaded"; return $true }
    if ($kc -eq "C") { Request-ClearLogs; return $true }
    if ($kn -eq "Delete") {
        if ($files.Count -gt 0) {
            $at = [Math]::Min([Math]::Max(0, $script:LogSel), $files.Count - 1)
            Request-RemoveLog $files[$at]
        } else { Toast "this screen has nothing to remove" }
        return $true
    }
    if ($kn -eq "Enter" -and $files.Count -gt 0) {
        $file = $files[$script:LogSel].FullName
        $script:LogViewBack = $script:Tab
        $script:LogView = @{ File = $file; Lines = @(Get-Content $file -ErrorAction SilentlyContinue); Off = 0 }
        $view = [Math]::Max(3, (Get-Layout).Body - 2)
        $script:LogView.Off = [Math]::Max(0, $script:LogView.Lines.Count - $view)
        $script:Mode = "logview"
        return $true
    }
    return $false
}
