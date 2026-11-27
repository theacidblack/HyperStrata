# HyperStrata lab - task screen.

# One plain sentence for the common build failures. The raw log stays above it;
# this line says what to install or press, so a first build does not end on a
# wall of CMake text.
function Get-BuildFailHint($t) {
    $s = [string]::Join(" ", @($t.Lines))
    if ($s -match 'C1004') {
        return "The CL variable broke the CUDA compiler. Close the lab, open it again, and build."
    }
    if ($s -match 'CMAKE_CUDA_COMPILER|nvcc.*not found|cuda.*not found|CUDA Toolkit') {
        return "The CUDA compiler is missing. Install the NVIDIA CUDA Toolkit 13.x, then build."
    }
    if ($s -match 'CMAKE_CXX_COMPILER|CMAKE_GENERATOR|Visual Studio|vswhere|MSBuild') {
        return "The C++ compiler is missing. Install Visual Studio 2022 Build Tools with the C++ workload."
    }
    if ($s -match 'LNK1136|LNK1107|LNK1181') {
        return "A build file is broken. On Build, press N to clean, then B to build again."
    }
    if ($s -match 'FetchContent|Could not resolve|SSL|download|timed out') {
        return "The first build could not download llama.cpp. Check the network, then press B."
    }
    if ($s -match 'No space left|not enough space|disk is full') {
        return "The disk is full. Free about 10 GB, then press B to build again."
    }
    return "The last line above is the reason. Fix it, then press Enter to build again."
}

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
    if ($s -match '^\s*\[stage\]') { return (C $script:Text $s) }
    if ($s -match '^\s*\[WARN\]') { return (C $script:Warn $s) }
    if ($s -match '(?i)\berror\b|fatal error') { return (C $script:Bad $s) }
    return (C $script:Log $s)
}

function Fmt-Duration($span) {
    # A finished task keeps the time it took. A live clock on a done task read as
    # a 20-minute build when the build had taken five.
    if ($null -eq $span) { return "0.0 s" }
    $s = $span.TotalSeconds
    if ($s -lt 60) { return (([Math]::Round($s, 1)).ToString("0.0", [Globalization.CultureInfo]::InvariantCulture) + " s") }
    $m = [int][Math]::Floor($s / 60)
    $r = [int][Math]::Round($s - ($m * 60))
    if ($r -ge 60) { $m++; $r -= 60 }
    return ("$m min $r s")
}

function Get-StageShort([string]$n) {
    if ($n -match '^configure engine') { return 'configure' }
    if ($n -match '^build engine') { return 'build' }
    if ($n -match '(?i)pictures') { return 'pictures' }
    if ($n -match '(?i)projector') { return 'projector' }
    if ($n -match '(?i)install') { return 'install' }
    if ($n -match '(?i)c\+\+ environment') { return 'tools' }
    return $n
}

function Screen-Task($lay) {
    $t = $script:Task
    $body = New-Object System.Collections.ArrayList
    if (-not $t) {
        [void]$body.Add((Pad (C $script:Text "No task is running.")))
        [void]$body.Add((Pad (Mute "B on Build starts a build; this screen shows it.")))
        return @{ Body = @($body); Hint = ""; Title = "Task" }
    }

    $spin = "|/-\"
    $span = (Get-Date) - $t.Started
    if ($t.Done -and $t.Ended) { $span = $t.Ended - $t.Started }
    $idx = [int]($span.TotalMilliseconds / 100) % 4
    $elapsed = $span
    $status = "working"
    $col = $script:Accent
    if ($t.Cancelled) { $status = "cancelled"; $col = $script:Warn }
    elseif ($t.Done -and $t.Ok) { $status = "done"; $col = $script:Ok }
    elseif ($t.Done) { $status = "failed"; $col = $script:Bad }

    [void]$body.Add((Pad ((C $col ([string]$spin[$idx])) + "  " + (CB $script:Text $status) + (Mute ("   " + (Fmt-Duration $elapsed))))))
    $what = ""
    if ($t.Title -match '(?i)build') { $what = "Compiling the engine for this PC. The first build is the slow one; you can leave this screen." }
    elseif ($t.Title -match '(?i)start|load|model') { $what = "Reading the model and preparing its tokenizer. Wait for the next stage." }
    if ($t.Note) { $what = "Nothing was started. The reason is below." }
    if ($what) { [void]$body.Add((Pad (Mute $what))) }

    # The sentence comes after the log, never on top of it: the engine's own
    # reason was the line this used to overwrite.
    $failMsg = ""
    if ($t.Done -and -not $t.Ok) {
        if ($t.Note) { $failMsg = "$($t.Note)" }
        elseif ("$($t.Title)" -match '(?i)build') { $failMsg = Get-BuildFailHint $t }
        else {
            $joined = [string]::Join(" ", @($t.Lines))
            if ($joined -match "usage:\s*hyper") { $failMsg = "The engine rejected its arguments. The line above names the one it refused. Enter goes back." }
            else { $failMsg = "The task failed. The last line above is the reason. Enter goes back." }
        }
    }
    $room = $lay.Body
    if ($failMsg) { $room = [Math]::Max(4, $lay.Body - 2) }
    # The header above the log is a fixed height: title, the note (when shown),
    # stage, the stage times, bar, the restart row, blank. Counting it exactly
    # matters: one line short dropped the engine's reason, which is the last line
    # of a failed run.
    $showStages = ($null -ne $t.Marks -and @($t.Marks).Count -gt 0)
    $showRestart = ($t.Done -and $t.Ok -and $t.Build -and (Get-ServerInfoCached).Running)
    $hdr = 4
    if ($what) { $hdr = 5 }
    if ($showStages) { $hdr++ }
    if ($showRestart) { $hdr++ }
    $n = [Math]::Max(2, $room - $hdr)
    # The key handler pages by this exact room, so PageDown paints the next
    # screen and never skips a line.
    $script:TaskPage = $n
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
    [void]$body.Add((Field "stage" ((CB $script:Text (Get-TaskStage $t)) + (Mute ("     " + $pos)))))

    # The stage marks, with the time each one took. Two stages with the same
    # short name are one stage here: the picture encoder appears as a configure
    # and a build, but it is one wait.
    $marks = @($t.Marks)
    if ($showStages) {
        $endT = (Get-Date)
        if ($t.Done -and $t.Ended) { $endT = $t.Ended }
        $short = @()
        foreach ($mk in $marks) {
            if ($null -eq $mk) { continue }
            $nm = Get-StageShort "$($mk.Name)"
            if ($short.Count -gt 0 -and $short[$short.Count - 1].Name -eq $nm) { continue }
            $short += @{ Name = $nm; At = [datetime]$mk.At }
        }
        $parts = @()
        for ($i = 0; $i -lt $short.Count; $i++) {
            $to = $endT
            if ($i + 1 -lt $short.Count) { $to = $short[$i + 1].At }
            $secs = ($to - $short[$i].At).TotalSeconds
            if ($secs -lt 0) { $secs = 0 }
            $txt = $short[$i].Name + " " + (Fmt-Duration ([TimeSpan]::FromSeconds($secs)))
            if ($i -eq $short.Count - 1 -and -not $t.Done) { $txt += " ..." }
            $parts += $txt
        }
        [void]$body.Add((Field "stages" (Mute ($parts -join "   "))))
    }

    $barW = [Math]::Max(10, $lay.Inner - 2)
    if ($t.Done) {
        $fill = 0
        if ($t.Ok) { $fill = $barW }
        [void]$body.Add((Pad (C $col (Bar ($fill / [double]$barW) $barW))))
    } else {
        $posn = [int](((Get-Date) - $t.Started).TotalMilliseconds / 90) % ($barW + 8)
        $plain = ("." * $barW)
        $head = [Math]::Min($barW - 1, [Math]::Max(0, $posn))
        $plain = $plain.Substring(0, $head) + $script:Block + $plain.Substring([Math]::Min($barW, $head + 1))
        [void]$body.Add((Pad (C $script:Accent $plain)))
    }
    # A build changes the engine on disk; the running server still holds the old
    # one. One key applies it, and it keeps the model's own config.
    if ($showRestart) {
        [void]$body.Add((Pad ((KC "r") + (C $script:Text " restart the model") + (Mute "   it loads this engine and keeps its config"))))
    }
    [void]$body.Add("")

    if ($total -eq 0) {
        [void]$body.Add((Pad (Mute "Waiting for the engine to report. It is working.")))
    } else {
        for ($i = $start; $i -lt $end; $i++) {
            if ($body.Count -ge $room) { break }
            [void]$body.Add("    " + (Get-TaskLine $t.Lines[$i]))
        }
    }
    while ($body.Count -lt $room) { [void]$body.Add("") }

    if ($failMsg) {
        [void]$body.Add((Pad (C $script:Bad $failMsg)))
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    }
    $hint = (Get-ScreenHints "Task" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = $t.Title }
}

function Handle-TaskKey($k) {
    $t = $script:Task
    if (-not $t) { $script:Mode = "tab"; return }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    # Leaving this view never stops the run. Tab is the one tab key and the
    # dispatcher closes this page before it moves; the function keys are not
    # bound anywhere in the lab.
    # One height for the paint and the page: the room the screen stored, so
    # PageUp/PageDown move by exactly the lines on screen.
    $n = 0
    if ($null -ne $script:TaskPage) { $n = [int]$script:TaskPage }
    if ($n -lt 2) { $n = [Math]::Max(2, $script:Lay.Body - 5) }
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
    if ($kn -eq "Escape" -or $kn -eq "Backspace") {
        if ($t.Done) {
            if (-not $t.Ok -and $script:Onboard) {
                $script:Mode = "onboard"
                $script:Onboard.Step = "engine"
                return
            }
            $script:Mode = "tab"
            $kind = ""
            try { $kind = "$($t.Stages[$t.Index].Kind)" } catch { }
            if ($t.Ok -and $kind -eq "server") { $script:Tab = "Server" }
            elseif ($t.Ok) { $script:Tab = "Launchers" }
            Reload-Catalog
            return
        }
        # Leave the screen; the task keeps running. X cancels it.
        $script:Mode = "tab"
        Toast "the task keeps running; B returns to it"
        return
    }
    if ($kc -eq "R" -and $t.Done -and $t.Ok -and $t.Build) {
        [void](Restart-RunningModel)
        return
    }
    if ($kc -eq "X" -and -not $t.Done) {
        $script:Confirm = @{ Text = "cancel this task? work already done is kept"; Kind = "cancel-task" }
        return
    }
    if ($kn -eq "Enter" -and $t.Done) {
        $kind = ""
        try { $kind = "$($t.Stages[$t.Index].Kind)" } catch { }
        if (-not $t.Ok -and $script:Onboard) {
            # Back to the engine step; the error stays on screen until then.
            $script:Mode = "onboard"
            $script:Onboard.Step = "engine"
            return
        }
        $script:Mode = "tab"
        if ($t.Ok -and $kind -eq "server") {
            # The run stays loaded: open its live page, keep the log one key away.
            $script:Tab = "Server"
        } elseif ($t.Ok) {
            $script:Onboard = $null
            $script:Tab = "Launchers"
            Toast "engine ready: Enter starts the selected model"
        } else {
            $script:Task = $null
        }
        Reload-Catalog
        return
    }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return }
}
