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
    if ($t.Load) { return (Screen-Load $lay) }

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
    # X only exists while the task runs; R only after a successful build that
    # left a model running. The bar never offers a key that does nothing.
    $hide = @()
    if ($t.Done) { $hide += "x" }
    if (-not ($t.Done -and $t.Ok -and $t.Build)) { $hide += "r" }
    $hint = (Get-ScreenHints "Task" $lay.Inner @() $hide)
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
        if ($t.Preparing -and -not $t.Done) {
            # The launch has not started yet: the cancellation is complete.
            $script:LaunchPrep = $null
            $script:Task = $null
            $script:Mode = "tab"
            $script:Tab = "Launchers"
            Toast "launch cancelled"
            return
        }
        if ($t.Done) {
            if (-not $t.Ok -and $script:Onboard) {
                $script:Mode = "onboard"
                $script:Onboard.Step = "engine"
                return
            }
            if ($t.Ok -and $t.Setup -and $script:Onboard) {
                # The setup task's post already moved the step; the first start
                # continues where it was.
                $script:Mode = "onboard"
                return
            }
            if ($t.Ok -and $t.Setup) {
                $script:Mode = "tab"
                $script:Tab = "Launchers"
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
        if ($t.Ok -and $t.Setup -and $script:Onboard) {
            # The private Python is ready; the first start continues at the build.
            $script:Mode = "onboard"
            return
        }
        $script:Mode = "tab"
        if ($t.Ok -and $kind -eq "server") {
            # The run stays loaded: open its live page, keep the log one key away.
            $script:Tab = "Server"
        } elseif ($t.Ok) {
            if ($script:Onboard) {
                # The first start continues: the build is done, so go to the model
                # folder instead of dropping the user on an empty Launchers page.
                $script:Onboard = $null
                Start-Setup
                return
            }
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

# --- model load and unload ---------------------------------------------------
#
# A model start is not a build log: it is one wait with a beginning, a few
# phases and an end. The screen names the model, shows the phase it is in, and
# never fakes a percentage the engine did not report. A new GGUF gets the extra
# tokenizer-and-template phase, because that is the time it really spends.

function Center-Row([string]$s, [int]$w) {
    $n = $w - (Vis $s).Length
    if ($n -le 0) { return (Fit $s $w) }
    return ((" " * [int][Math]::Floor($n / 2)) + $s)
}

# A flowing equaliser: two sines, one slow and one fast, in the block ramp.
# The engine writes its own progress to <id>.engine.log, not to the server's
# stdout. The load screen tails that file too, so the bar has the engine's own
# percentage and the one line under it is the engine's, not a copied one.
function Update-LoadEngineLines($t) {
    if (-not $t.Load -or -not $t.Load.Id) { return }
    if ($t.Swap) { $t.LoadLines = @(); return }   # the old run's lines are not this load's
    $f = Join-Path $Logs ("$($t.Load.Id).engine.log")
    $st = $script:LoadTail
    if (-not $st -or "$($st.File)" -ne "$f") {
        $st = @{ File = "$f"; Len = [long]0; Lines = @(); At = [datetime]::MinValue }
        $script:LoadTail = $st
    }
    $now = Get-Date
    if (($now - $st.At).TotalSeconds -lt 0.3) { $t.LoadLines = @($st.Lines); return }
    $st.At = $now
    if (-not (Test-Path -LiteralPath $f)) { $t.LoadLines = @(); return }
    $fs = $null
    try {
        $fs = [IO.File]::Open($f, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        $len = $fs.Length
        if ($len -lt $st.Len) { $st.Len = [long]0; $st.Lines = @() }
        if ($len -gt $st.Len) {
            [void]$fs.Seek($st.Len, [IO.SeekOrigin]::Begin)
            $n = [int][Math]::Min([int64]1048576, $len - $st.Len)
            $buf = New-Object byte[] $n
            $read = $fs.Read($buf, 0, $n)
            $st.Len += $read
            $txt = [Text.Encoding]::UTF8.GetString($buf, 0, $read)
            $lines = @($st.Lines)
            foreach ($l in ($txt -split "`n")) {
                $x = $l.TrimEnd("`r")
                if ($x.Trim()) { $lines += $x }
            }
            if ($lines.Count -gt 300) { $lines = @($lines | Select-Object -Last 300) }
            $st.Lines = $lines
        }
    } catch {
    } finally {
        if ($fs) { $fs.Close() }
    }
    $t.LoadLines = @($st.Lines)
}

function Get-LoadWave([int]$w, [double]$t, [double]$speed = 1.0) {
    $chars = @($script:SparkChars)
    $s = ""
    for ($i = 0; $i -lt $w; $i++) {
        $v = [Math]::Sin(($i - ($t * 16 * $speed)) * 0.23) + ([Math]::Sin(($i * 0.071) + ($t * 2.7)) * 0.8)
        $k = [int][Math]::Round((($v + 1.8) / 3.6) * 7)
        if ($k -lt 0) { $k = 0 }
        if ($k -gt 7) { $k = 7 }
        $s += $chars[$k]
    }
    return $s
}

function Get-LoadSpinner([double]$t) {
    if ("$($script:Block)" -eq "#") {
        $f = @("|", "/", "-", "\")
        return $f[[int]([Math]::Floor($t * 8)) % 4]
    }
    $f = @([char]0x280B, [char]0x2819, [char]0x2839, [char]0x2838,
           [char]0x283C, [char]0x2834, [char]0x2826, [char]0x2827,
           [char]0x2807, [char]0x280F)
    return [string]$f[[int]([Math]::Floor($t * 12)) % 10]
}

# The percentage the engine last wrote, or -1, and which pass it was.
function Get-LoadPercent($t) {
    $all = @($t.Lines) + @($t.LoadLines)
    for ($i = $all.Count - 1; $i -ge 0 -and $i -ge ($all.Count - 120); $i--) {
        if ("$($all[$i])" -match 'load:\s*(\d+)%\s*\((\w+)\)') {
            return @{ Percent = [int]$Matches[1]; Kind = "$($Matches[2])" }
        }
    }
    return @{ Percent = -1; Kind = "" }
}

function Get-LoadPhase($t) {
    # A swap has no engine yet: the old one is still going down. Its own screen
    # keeps the animation moving and names the wait, so the pause is visible work
    # rather than a frozen page.
    if ($t.Swap) {
        return @{ Names = @("stopping the previous model", "weights", "warm", "server"); At = 0
                  Detail = "stopping the previous model and freeing the card"; Percent = -1 }
    }
    $all = @($t.Lines) + @($t.LoadLines)
    $joined = [string]::Join("`n", @($all | Select-Object -Last 60))
    $names = @()
    if ($t.Load -and $t.Load.First) { $names += "tokenizer + template" }
    $iW = $names.Count; $names += "weights"
    $iR = $names.Count; $names += "warm"
    $iS = $names.Count; $names += "server"
    $at = $iW
    $detail = "preparing the run"
    if ($t.Load -and $t.Load.First -and $t.Index -eq 0 -and -not $t.Done) {
        $at = 0
        $detail = "reading the GGUF vocabulary and its chat template"
    } else {
        $detail = "reading the weights into VRAM and RAM"
        if ($joined -match 'warming .* into RAM') { $at = $iR; $detail = "warming the experts into RAM" }
        if ($joined -match 'loaded in') { $at = $iS; $detail = "starting the server" }
        if ($joined -match 'ready:\s+http') { $detail = "the server is up" }
    }
    if ($t.Done -and $t.Ok) { $at = $names.Count; $detail = "ready" }
    if ($t.Done -and -not $t.Ok) { $detail = "the start failed" }
    $lp = Get-LoadPercent $t
    $pct = [int]$lp.Percent
    if ($pct -ge 0 -and -not ($t.Done -and $t.Ok)) {
        if ("$($lp.Kind)" -eq "warm") {
            $detail = "warming the experts in RAM"
            $at = $iR
        } else {
            $detail = "reading the weights into VRAM and RAM"
            $at = $iW
        }
    }
    return @{ Names = $names; At = $at; Detail = $detail; Percent = $pct }
}

function Screen-Load($lay) {
    $t = $script:Task
    $body = New-Object System.Collections.ArrayList
    Update-LoadEngineLines $t
    $info = Get-LoadPhase $t
    $now = Get-Date
    $span = $now - $t.Started
    if ($t.Done -and $t.Ended) { $span = $t.Ended - $t.Started }
    $secs = $span.TotalSeconds
    $title = "the model"
    if ($t.Load) { $title = "$($t.Load.Title)" }
    $inner = $lay.Inner
    $waveW = [Math]::Min([Math]::Max(20, $inner - 12), 76)
    $ok = ($t.Done -and $t.Ok)
    $bad = ($t.Done -and -not $t.Ok)
    $col = $script:Accent
    if ($ok) { $col = $script:Ok }
    if ($bad) { $col = $script:Bad }
    if ($t.Cancelled) { $col = $script:Warn }

    $lead = [Math]::Max(1, [int][Math]::Floor(($lay.Body - 15) / 2))
    for ($i = 0; $i -lt $lead; $i++) { [void]$body.Add("") }
    [void]$body.Add((Center-Row (C $col (Get-LoadWave $waveW $secs)) $inner))
    [void]$body.Add((Center-Row (C $script:Muted (Get-LoadWave $waveW ($secs + 1.7) 0.7)) $inner))
    [void]$body.Add("")
    [void]$body.Add((Center-Row (CB $script:Text (Trunc-End $title ([Math]::Max(12, $inner - 8)))) $inner))
    $sub = "Qwen3.6"
    if ($t.Load) {
        $sub = "$($t.Load.Family)"
        if ("$($t.Load.Arch)" -and "$($t.Load.Arch)" -ne "$($t.Load.Family)") { $sub += "   " + "$($t.Load.Arch)" }
        if ($t.Load.Context) { $sub += "   " + ("{0:N0}" -f [int]$t.Load.Context) + " context" }
    }
    [void]$body.Add((Center-Row (Mute $sub) $inner))
    [void]$body.Add("")

    $spin = Get-LoadSpinner $secs
    $line = (C $col $spin) + "  " + (C $script:Text $info.Detail)
    [void]$body.Add((Center-Row $line $inner))

    # The bar: the engine's own percentage when it has written one, else a
    # sweeping head over a dim track. Never a number the engine did not report.
    $barW = [Math]::Min([Math]::Max(16, $inner - 16), 62)
    if ($ok) {
        $barText = (C $script:Ok (Bar 1.0 $barW)) + (Mute "  100%")
    } elseif ($bad) {
        $barText = (C $script:Bad (Bar 1.0 $barW)) + (Mute "  stopped")
    } elseif ($info.Percent -ge 0) {
        $barText = (C $script:Accent (Bar ($info.Percent / 100.0) $barW)) + (Mute ("  " + $info.Percent + "%"))
    } else {
        $posn = [int](($secs * 1000 / 55) % ($barW * 2))
        if ($posn -ge $barW) { $posn = ($barW * 2) - 1 - $posn }
        $plain = ("." * $barW)
        $head = [Math]::Min($barW - 1, [Math]::Max(0, $posn))
        $plain = $plain.Substring(0, $head) + $script:Block + $plain.Substring([Math]::Min($barW, $head + 1))
        $barText = (C $script:Accent $plain)
    }
    [void]$body.Add((Center-Row $barText $inner))
    [void]$body.Add("")

    # The phase list: done, current, waiting.
    $parts = @()
    for ($i = 0; $i -lt $info.Names.Count; $i++) {
        $nm = "$($info.Names[$i])"
        if ($i -lt $info.At) { $parts += (C $script:Ok ("+" )) + " " + (Mute $nm) }
        elseif ($i -eq $info.At) { $parts += (C $script:Accent $script:Block) + " " + (C $script:Text $nm) }
        else { $parts += (Mute ("- " + $nm)) }
    }
    $list = $parts -join (Mute "     ")
    [void]$body.Add((Center-Row $list $inner))
    [void]$body.Add((Center-Row (Mute ((Fmt-Duration $span) + " elapsed")) $inner))

    # The last engine line, one row, so the screen is honest about the work.
    $last = ""
    $all = @($t.Lines) + @($t.LoadLines)
    for ($i = $all.Count - 1; $i -ge 0; $i--) {
        $l = "$($all[$i])"
        if ($l -match '^hyper:') { $last = $l.Trim(); break }
    }
    if (-not $last) {
        for ($i = $all.Count - 1; $i -ge 0; $i--) {
            $l = "$($all[$i])"
            if ($l.Trim()) { $last = $l.Trim(); break }
        }
    }
    if ($last) {
        [void]$body.Add("")
        $room = [Math]::Max(10, $inner - 6)
        [void]$body.Add((Center-Row (Mute (Trunc-End $last $room)) $inner))
    }

    if ($bad) {
        [void]$body.Add("")
        $why = "the start failed"
        if ($t.Note) { $why = "$($t.Note)" }
        elseif ("$($last)" -match 'hyper:\s*(.+)$') { $why = "$($Matches[1])" }
        [void]$body.Add((Center-Row (C $script:Bad (Trunc-End $why ([Math]::Max(12, $inner - 8)))) $inner))
        [void]$body.Add((Center-Row (Mute "enter goes back; the full log is on the Server page and in Logs") $inner))
    } elseif ($ok) {
        [void]$body.Add((Center-Row (C $script:Ok "ready: opening the Server page") $inner))
    }

    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    $hintPairs = @()
    if (-not $t.Done) {
        $hintPairs += , @("x", "cancel (asks)")
        $hintPairs += , @("esc", "leave in the background")
    } else {
        $hintPairs += , @("enter", "back")
    }
    $hintPairs += , @("?", "keys")
    return @{ Body = @($body); Hint = (Hints @($hintPairs) $lay.Inner); Title = "Loading" }
}

function Screen-Unloading($lay) {
    $u = $script:Unloading
    $body = New-Object System.Collections.ArrayList
    $span = (Get-Date) - $u.At
    $secs = $span.TotalSeconds
    $inner = $lay.Inner
    $waveW = [Math]::Min([Math]::Max(20, $inner - 12), 76)
    $name = "$($u.Title)"
    $lead = [Math]::Max(1, [int][Math]::Floor(($lay.Body - 14) / 2))
    for ($i = 0; $i -lt $lead; $i++) { [void]$body.Add("") }
    [void]$body.Add((Center-Row (C $script:Warn (Get-LoadWave $waveW $secs 0.8)) $inner))
    [void]$body.Add((Center-Row (C $script:Muted (Get-LoadWave $waveW ($secs + 1.3) 1.2)) $inner))
    [void]$body.Add("")
    [void]$body.Add((Center-Row (CB $script:Text ("unloading " + $name)) $inner))
    [void]$body.Add((Center-Row (Mute "closing the engine and giving VRAM and RAM back") $inner))
    [void]$body.Add("")
    [void]$body.Add((Center-Row ((C $script:Warn (Get-LoadSpinner $secs)) + "  " + (C $script:Text "stopping the process tree")) $inner))
    [void]$body.Add("")
    $barW = [Math]::Min([Math]::Max(16, $inner - 16), 62)
    $posn = [int](($secs * 1000 / 55) % ($barW * 2))
    if ($posn -ge $barW) { $posn = ($barW * 2) - 1 - $posn }
    $plain = ("." * $barW)
    $head = [Math]::Min($barW - 1, [Math]::Max(0, $posn))
    $plain = $plain.Substring(0, $head) + $script:Block + $plain.Substring([Math]::Min($barW, $head + 1))
    [void]$body.Add((Center-Row (C $script:Warn $plain) $inner))
    [void]$body.Add((Center-Row (Mute ((Fmt-Duration $span) + " elapsed")) $inner))
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    return @{ Body = @($body); Hint = (Hints @(@("esc", "leave it stopping"), @("?", "keys")) $lay.Inner); Title = "Unloading" }
}
