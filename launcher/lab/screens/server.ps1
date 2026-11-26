# HyperStrata lab - Server tab: the live engine log and rolling rates.
# One sample is recorded per live tick. The block above the log reads from that
# one ring, so the rates and the sparkline can never disagree.

$script:ServerOff = 0
$script:ServerLogShown = 1

# The ring keeps the last 60 ticks. It is cleared by Update-Live when the run
# changes or the tick changes, so an average never spans two runs or cadences.
function Ensure-RateRing {
    if ($null -eq $script:RateRing) { $script:RateRing = @() }
}

function Add-RateSample {
    Ensure-RateRing
    $now = Get-Date
    # The live number is a fallback only: the engine log carries the decode rate.
    $tok = $null
    if ($script:Live) {
        $v = Val $script:Live "live.tok_s" $null
        if ($null -ne $v) { try { $tok = [double]$v } catch { } }
    }
    $pre = $null
    $dec = $null
    $lines = @($script:RunTail.Lines)
    if ($lines.Count -gt 0) {
        $st = Get-RunState $lines
        if ("$($st.PrefillRate)") { try { $pre = [double]$st.PrefillRate } catch { } }
        if ("$($st.Rate)") { try { $dec = [double]$st.Rate } catch { } }
        # An in-progress read has no finished request line yet. Get-LastRequest
        # computes that rate from the "reading the prompt" line.
        if ($null -eq $pre -or $null -eq $dec) {
            $lr = Get-LastRequest $lines
            if ($lr) {
                if ($null -eq $pre -and [double]$lr.Prefill -gt 0) { $pre = [double]$lr.Prefill }
                if ($null -eq $dec -and $null -ne $lr.Decode -and [double]$lr.Decode -gt 0) { $dec = [double]$lr.Decode }
            }
        }
    }
    if ($null -eq $dec -and $null -ne $tok -and $tok -gt 0) { $dec = $tok }
    $script:RateRing += @{ T = $now; Pre = $pre; Dec = $dec; Tok = $tok }
    if ($script:RateRing.Count -gt 60) {
        $script:RateRing = @($script:RateRing | Select-Object -Last 60)
    }
}

# The newest positive number for one field, or $null. A finished request leaves
# a zero behind; a zero is never shown as a rate.
function Get-RingLast([string]$field) {
    Ensure-RateRing
    for ($i = $script:RateRing.Count - 1; $i -ge 0; $i--) {
        $v = $script:RateRing[$i][$field]
        if ($null -eq $v) { continue }
        if ([double]$v -gt 0) { return [double]$v }
    }
    return $null
}

# The mean of the positive values inside the 3 s window. When the window holds
# one sample, the mean is that sample. A ring with no value at all is $null.
function Get-RingAvg([string]$field, [double]$seconds) {
    Ensure-RateRing
    if ($script:RateRing.Count -eq 0) { return $null }
    $cut = (Get-Date).AddSeconds(-$seconds)
    $xs = @($script:RateRing | Where-Object { $_.T -ge $cut })
    if ($xs.Count -eq 0) { $xs = @($script:RateRing | Select-Object -Last 1) }
    $sum = 0.0
    $n = 0
    foreach ($x in $xs) {
        $v = $x[$field]
        if ($null -eq $v) { continue }
        $d = [double]$v
        if ($d -le 0) { continue }
        $sum += $d
        $n++
    }
    if ($n -eq 0) { return $null }
    return ($sum / $n)
}

function Fmt-Rate([double]$v) {
    if ($v -ge 1000) { return ("{0:0}" -f $v) }
    return ([Math]::Round($v, 1)).ToString("0.0", [Globalization.CultureInfo]::InvariantCulture)
}

# One number cell: no decimal at 1000 and above, one decimal below. The text is
# right-aligned inside a fixed width, so the column never moves as digits change.
function Fmt-RateNum($v) {
    if ($null -eq $v) { return "-" }
    $d = [double]$v
    if ($d -ge 1000) { return ([Math]::Round($d)).ToString("N0", [Globalization.CultureInfo]::InvariantCulture) }
    return $d.ToString("0.0", [Globalization.CultureInfo]::InvariantCulture)
}

function Format-RateRow([string]$label, $now, $avg) {
    $w = 8
    return (Pad ((Mute (PadT $label 5)) +
        (C $script:Text (PadL (Fmt-RateNum $now) $w)) +
        (Mute " tok/s") +
        (Mute "   avg ") +
        (C $script:Muted (PadL (Fmt-RateNum $avg) $w)) +
        (Mute " over 3 s")))
}

function Grid-Rate([string]$rate) {
    # The rate cell is nine cells wide on every row. A four-digit prefill keeps
    # one digit less, and a six-digit read becomes thousands, so the time cell
    # never moves. Values under 1000 keep their decimal.
    $r = "$rate"
    if (-not $r) { return "" }
    if ($r -match '^\d+(\.\d+)?$') {
        $v = [double]$r
        if ($v -ge 100000) { $r = ([Math]::Round($v / 1000.0)).ToString("0", [Globalization.CultureInfo]::InvariantCulture) + "k" }
        elseif ($v -ge 1000) { $r = ([Math]::Round($v)).ToString("0", [Globalization.CultureInfo]::InvariantCulture) }
    }
    return "$r t/s"
}

function Grid-What([string]$what, [int]$w) {
    # A prompt count can hold six digits on each side of the slash. The moving
    # count is the useful half, so the fixed total gives way instead of the grid.
    $t = "$what"
    if ($t.Length -le $w) { return $t }
    if ($t -match '^(\d+)/(\d+)$') { return "$($Matches[1])" }
    return $t.Substring(0, $w)
}

function Grid-Time([string]$time) {
    # Six cells on every row. A decimal second keeps its tenths below 100 s and
    # loses them above, so the time column never shifts by one cell.
    $t = "$time"
    if (-not $t) { return (" " * 6) }
    if ($t.Length -le 6) { return $t }
    if ($t -match '^([\d.]+) s$') {
        $v = [double]$Matches[1]
        if ($v -lt 1000) {
            return (([Math]::Round($v)).ToString("0", [Globalization.CultureInfo]::InvariantCulture) + " s")
        }
        $m = [Math]::Floor($v / 60.0)
        $s = [Math]::Round($v - ($m * 60.0))
        return ($m.ToString("0", [Globalization.CultureInfo]::InvariantCulture) + "m" + $s.ToString("00", [Globalization.CultureInfo]::InvariantCulture))
    }
    return $t.Substring(0, 6)
}

function LogRow([string]$tag, [string]$what, [string]$rate, [string]$time, [string]$extra, [string]$col) {
    # Four fixed cells, the same on every row type: tag, what, rate, time.
    # The eye reads straight down the rate column and the time column without
    # the digits shifting left or right between row kinds.
    $r = Grid-Rate $rate
    $t = (PadT $tag 8) + "  " + ("{0,11}" -f (Grid-What $what 11)) + " " + ("{0,9}" -f $r) + " " + ("{0,6}" -f (Grid-Time $time))
    if ($extra) { $t += "   " + $extra }
    return @{ Text = $t; Col = $col }
}

function Convert-LogLine($raw) {
    # One engine line, shaped for reading. Colours stay in the six tokens.
    # The stamp and the server tag are dropped here; the pane paints one tag
    # column in front of every row instead.
    $s = "$raw".TrimEnd().TrimStart([char]0xFEFF)
    $s = $s -replace '^\[hyper\]\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+', ''
    $s = $s -replace '^\[hyper\]\s+', ''

    if ($s -match '(?i)\b(error|failed|cannot|fatal|out of memory)\b') {
        return @{ Text = $s; Col = $script:Bad }
    }

    if ($s -match '^(thinking|answering):\s*(\d+) of (?:budget \d+ \(max (\d+)\)|max (\d+)) tokens,\s*([\d.]+) tok/s,\s*(\d+) s') {
        $name = "$($Matches[1])"
        if ($name -eq 'answering') { $name = 'reply' }
        $max = "$($Matches[3])"
        if (-not $max) { $max = "$($Matches[4])" }
        $col = $script:Accent2
        if ($name -eq 'reply') { $col = $script:Text }
        return (LogRow $name ("$($Matches[2])/$max") "$($Matches[5])" ("$($Matches[6]) s") "" $col)
    }
    if ($s -match '^reading the prompt:\s*([\d,]+)(?: of ([\d,]+))? tokens,\s*(\d+) s so far') {
        $n = "$($Matches[1])" -replace ',', ''
        $m = "$($Matches[2])" -replace ',', ''
        $sec = [double]"$($Matches[3])"
        $what = "$n"
        if ($m) { $what = "$n/$m" }
        $rate = ""
        if ($sec -gt 0) { $rate = (Fmt-Rate ([double]$n / $sec)) }
        return (LogRow 'read' $what $rate ("$($Matches[3]) s") "" $script:Text)
    }
    if ($s -match '^done:\s*(\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\)') {
        $n = "$($Matches[1])"
        $secs = "$($Matches[2])"
        $rate = "$($Matches[3])"
        $extra = ""
        if ($s -match 'expert cache ([\d.]+)% hit') { $extra = "cache " + $Matches[1] + "%" }
        if ($s -match 'drafts accepted (\d+) of (\d+)') {
            if ($extra) { $extra += "   " }
            $extra += "drafts " + $Matches[1] + "/" + $Matches[2]
        }
        return (LogRow 'done' ("$n tok") $rate ("$secs s") $extra $script:Text)
    }
    if ($s -match '^request prompt\s+(\d+)\s+cached\s+(\d+)\s+output\s+(\d+)\s+prompt_read\s+([\d.]+)\s+ms(?:\s+total\s+[\d.]+\s+ms)?\s+prefill\s+([\d.]+)\s+tok/s\s+decode\s+([\d.]+)\s+tok/s(?:,\s*drafts accepted (\d+) of (\d+))?') {
        $sec = ([double]$Matches[4] / 1000.0).ToString("0.0", [Globalization.CultureInfo]::InvariantCulture)
        $new = [int]$Matches[1] - [int]$Matches[2]
        $extra = "out " + $Matches[3] + " (" + $Matches[6] + " t/s)"
        if ($new -ne [int]$Matches[1]) { $extra = "new $new   " + $extra }
        if ($Matches[7]) { $extra += "   drafts " + $Matches[7] + "/" + $Matches[8] }
        return (LogRow 'request' ("$($Matches[1]) tok") "$($Matches[5])" ("$sec s") $extra $script:Text)
    }
    if ($s -match '^(.*?)strata serve: prompt\s+(\d+)\s+tokens\s+=.*?(\d+)\s+read in\s+(\d+)\s+ms\s+\(([\d.]+)\s+tok/s\)[,;]\s+(\d+)\s+generated in\s+(\d+)\s+ms\s+\(([\d.]+)\s+tok/s\)(?:,\s+drafts accepted\s+(\d+)\s+of\s+(\d+))?') {
        $sec = ([double]$Matches[4] / 1000.0).ToString("0.0", [Globalization.CultureInfo]::InvariantCulture)
        $extra = "out " + $Matches[6] + " (" + $Matches[8] + " t/s)"
        if ($Matches[9]) { $extra += "   drafts " + $Matches[9] + "/" + $Matches[10] }
        return (LogRow 'request' ("$($Matches[2]) tok") "$($Matches[5])" ("$sec s") $extra $script:Text)
    }
    if ($s -match '^(?:(\d{2}:\d{2}:\d{2})\s+)?engine started:\s*(.+)$') {
        $ts = "$($Matches[1])"
        $cmd = "$($Matches[2])"
        $exePart = $cmd
        $cutAt = $cmd.IndexOf(' --')
        if ($cutAt -gt 0) { $exePart = $cmd.Substring(0, $cutAt) }
        $exe = [IO.Path]::GetFileName($exePart.Trim().Trim('"'))
        $model = ""
        if ($cmd -match '--model\s+"?([^"\s]+)"?') { $model = [IO.Path]::GetFileName($Matches[1]) }
        $text = $ts
        if ($text) { $text += "  " }
        $text += "engine started   " + $exe
        if ($model) { $text += "   " + $model }
        return @{ Text = $text; Col = $script:Muted }
    }
    if ($s.StartsWith("hyper: ")) {
        $rest = $s.Substring(7)
        if ($rest -match '^loaded in ([\d.]+) s;\s*(\d+) of (\d+) routed experts in VRAM \(([^)]+)\)') {
            return @{ Text = ("loaded in " + $Matches[1] + " s   " + $Matches[2] + "/" + $Matches[3] + " experts in VRAM (" + $Matches[4] + ")"); Col = $script:Text }
        }
        return @{ Text = $rest; Col = $script:Muted }
    }
    return @{ Text = $s; Col = $script:Log }
}

# Every painted log row starts with the same tag, so the column reads as one
# engine feed. The tag is dim: it is a marker, not content.
$script:LogTag = "[hyper]"
$script:LogTagW = 9

function LogPrefix { return (C $script:Dim $script:LogTag) + "  " }

function Select-LogTicks($lines) {
    # The engine reports once a second. One tick every three seconds is what a
    # person can read, and it is the same window the DECODE average uses. Every
    # other line (read, done, request, errors) is kept as it comes.
    $all = @($lines)
    if ($all.Count -eq 0) { return @() }
    $keep = New-Object 'bool[]' $all.Count
    $lastTag = ""
    $lastKept = 0
    for ($i = 0; $i -lt $all.Count; $i++) {
        $l = "$($all[$i])"
        $tag = ""
        $sec = 0
        if ($l -match '(thinking|answering):\s*\d+ of .*?tokens,\s*[\d.]+ tok/s,\s*(\d+) s') {
            $tag = $Matches[1]; $sec = [int]$Matches[2]
        } elseif ($l -match 'reading the prompt:.*?,\s*(\d+) s so far') {
            $tag = "read"; $sec = [int]$Matches[1]
        }
        if (-not $tag) { $keep[$i] = $true; continue }
        if ($tag -ne $lastTag) { $keep[$i] = $true; $lastTag = $tag; $lastKept = $sec; continue }
        if (($sec - $lastKept) -ge 3) { $keep[$i] = $true; $lastKept = $sec }
    }
    $out = New-Object System.Collections.ArrayList
    for ($i = 0; $i -lt $all.Count; $i++) { if ($keep[$i]) { [void]$out.Add($all[$i]) } }
    return @($out)
}

function Get-LastRequest($lines) {
    # The newest finished request carries the engine's own prefill and decode
    # numbers. They outlive the 3 s window by design: a prefill lasts a second
    # or two, a decode lasts a minute. Before the first request finishes, the
    # newest read line answers instead.
    $all = @($lines)
    for ($i = $all.Count - 1; $i -ge 0; $i--) {
        if ("$($all[$i])" -match 'request prompt (\d+) cached (\d+) output (\d+) prompt_read ([\d.]+) ms(?:\s+total\s+[\d.]+\s+ms)?\s+prefill ([\d.]+) tok/s decode ([\d.]+) tok/s') {
            $p = [int]$Matches[1]
            $c = [int]$Matches[2]
            return @{
                Prompt = $p
                New = $p - $c
                Output = [int]$Matches[3]
                Ms = [double]$Matches[4]
                Prefill = [double]$Matches[5]
                Decode = [double]$Matches[6]
            }
        }
    }
    for ($i = $all.Count - 1; $i -ge 0; $i--) {
        if ("$($all[$i])" -match 'reading the prompt:\s*([\d,]+)(?: of ([\d,]+))? tokens,\s*(\d+) s so far') {
            $n = [int]("$($Matches[1])" -replace ',', '')
            $p = $n
            if ("$($Matches[2])") { $p = [int]("$($Matches[2])" -replace ',', '') }
            $sec = [double]$Matches[3]
            if ($sec -le 0) { break }
            return @{ Prompt = $p; New = $n; Output = 0; Ms = $sec * 1000.0; Prefill = [double]$n / $sec; Decode = $null }
        }
    }
    return $null
}

function Split-LogText([string]$t, [int]$w) {
    # Break at spaces. A single token wider than the row is cut, nothing else.
    $out = @()
    $s = "$t"
    while ($s.Length -gt $w) {
        $cut = $s.LastIndexOf(' ', [Math]::Min($w, $s.Length - 1))
        if ($cut -lt [int]($w / 2)) { $cut = $w }
        $out += $s.Substring(0, $cut).TrimEnd()
        $s = $s.Substring($cut).TrimStart()
    }
    if ($s.Length -gt 0) { $out += $s }
    return @($out)
}

# The rows the log gets, counted the same way Screen-Server draws the block
# above it. The page keys page by this number, never by a guessed constant.
function Get-ServerLogRoom($lay) {
    if (-not $lay) { return 1 }
    $si = Get-ServerInfoCached
    $n = 6
    if ($si.Running -and $null -ne $si.Loaded -and -not [bool]$si.Loaded) { $n++ }
    $vals = 0
    foreach ($x in @($script:RateRing)) {
        if ($null -ne $x.Dec -and [double]$x.Dec -gt 0) { $vals++ }
    }
    if ([Math]::Min(48, $lay.Inner - 10) -ge 10 -and $vals -ge 2) { $n++ }
    $readNow = Get-RingLast "Pre"
    $writeNow = Get-RingLast "Dec"
    if (-not $si.Running -or $script:LiveWaiting -or ($null -eq $readNow -and $null -eq $writeNow)) { $n++ }
    # One blank line and the LOG section row sit between the block and the log.
    return [Math]::Max(0, $lay.Body - $n - 2)
}

function Screen-Server($lay) {
    # One page, one gutter, one label column. Sections are separated by exactly
    # one blank line; nothing else in the body is padded vertically.
    $body = New-Object System.Collections.ArrayList
    $si = Get-ServerInfoCached
    $lines = @($script:RunTail.Lines)
    $engineDead = ($si.Running -and $null -ne $si.Loaded -and -not [bool]$si.Loaded)
    $head = Section "SERVER"
    if ($si.Running) {
        if ($engineDead) { $head += "   " + (C $script:Bad "engine stopped") }
        else { $head += "   " + (C $script:Ok "running") }
        $head += "   " + (Mute ("$($si.Model)   :$($si.Port)"))
    } else {
        $head += "   " + (Mute "stopped")
    }
    if ($script:StopPending) { $head += "   " + (C $script:Warn "stopping ...") }
    [void]$body.Add($head)
    if ($si.Running) {
        [void]$body.Add((Pad ((KC "x") + (Mute "  stop the server and unload the model") + "     " + (Mute ("http://127.0.0.1:" + $si.Port + "/v1")))))
    } else {
        [void]$body.Add((Pad (Mute "Start a model from Launchers. The run appears here.")))
    }
    if ($engineDead) {
        # The server answers, the engine behind it does not. Say both facts,
        # and the newest error the engine wrote, so the screen is not lying.
        $err = "$($script:RunError)"
        if (-not $err) { $err = "not loaded; press X to stop the server, then start the model again" }
        [void]$body.Add((Pad ((C $script:Bad "the engine is not loaded") + (Mute ("   " + (Trunc-End $err ([Math]::Max(12, $lay.Inner - 28))))))))
    }

    # The block above the log. Both rows use the same ring and the same 3 s
    # window, and every number sits in the same right-aligned cell.
    $readNow = Get-RingLast "Pre"
    $readAvg = Get-RingAvg "Pre" 3
    $writeNow = Get-RingLast "Dec"
    $writeAvg = Get-RingAvg "Dec" 3

    [void]$body.Add("")
    [void]$body.Add((Section "RATE"))
    [void]$body.Add((Format-RateRow "read" $readNow $readAvg))
    [void]$body.Add((Format-RateRow "write" $writeNow $writeAvg))
    # The sparkline is the decode series of the same ring. Shorter windows show
    # fewer cells; a narrow screen drops it rather than cut a row.
    $sparkVals = @()
    foreach ($x in @($script:RateRing)) {
        if ($null -ne $x.Dec -and [double]$x.Dec -gt 0) { $sparkVals += [double]$x.Dec }
    }
    $sparkW = [Math]::Min(48, $lay.Inner - 10)
    if ($sparkW -ge 10 -and $sparkVals.Count -ge 2) {
        [void]$body.Add((Pad ((Mute "decode  ") + (C $script:Accent (Spark $sparkVals $sparkW)))))
    }
    if (-not $si.Running) {
        [void]$body.Add((Pad (Mute "The model is unloaded. Its last run stays below.")))
    } elseif ($script:LiveWaiting) {
        # Three failed /metrics polls in a row: the ring's numbers are old, so
        # the block says so instead of showing them as current. The next good
        # reply clears it.
        [void]$body.Add((Pad (Mute "waiting for the engine")))
    } elseif ($null -eq $readNow -and $null -eq $writeNow) {
        [void]$body.Add((Pad (Mute "waiting for the engine")))
    }

    [void]$body.Add("")
    $ticks = @(Select-LogTicks $lines)
    $room = Get-ServerLogRoom $lay
    $script:ServerLogShown = 1
    $maxOff = [Math]::Max(0, $ticks.Count - $room)
    if ($script:ServerOff -gt $maxOff) { $script:ServerOff = $maxOff }
    if ($script:ServerOff -lt 0) { $script:ServerOff = 0 }
    $lbl = "$($ticks.Count) lines"
    if ($script:ServerOff -gt 0) { $lbl = "$($ticks.Count) lines   paused   end follows" }
    [void]$body.Add((Section "LOG" $lbl))
    if ($room -le 0) {
        # No row left for the log. The frame still fits a full body.
    } elseif ($ticks.Count -eq 0) {
        [void]$body.Add((Pad (Mute "No engine output yet. Start a launcher and it appears here.")))
    } else {
        $avail = [Math]::Max(12, $lay.W - 4 - $script:LogTagW)
        $ready = New-Object System.Collections.ArrayList
        $end = $ticks.Count - $script:ServerOff
        $i = $end - 1
        while ($i -ge 0 -and $ready.Count -lt $room) {
            $f = Convert-LogLine "$($ticks[$i])"
            $pieces = @(Split-LogText $f.Text $avail)
            if (($ready.Count + $pieces.Count) -gt $room) { break }
            $block = @()
            foreach ($pc in $pieces) { $block += @{ Text = $pc; Col = $f.Col } }
            [void]$ready.Insert(0, [object]$block)
            $i--
        }
        foreach ($entry in $ready) {
            foreach ($pc in $entry) { [void]$body.Add("  " + (LogPrefix) + (C $pc.Col $pc.Text)) }
        }
        # Page by what was actually painted: one long line wraps to more than one
        # row, so the row count is not the tick count.
        $script:ServerLogShown = [Math]::Max(1, $ready.Count)
    }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Get-ScreenHints "Server" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "Server" }
}

function Handle-ServerKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $lines = @($script:RunTail.Lines)
    $ticks = @(Select-LogTicks $lines)
    $room = [Math]::Max(1, (Get-ServerLogRoom $script:Lay))
    $step = [int]$script:ServerLogShown
    if ($step -lt 1) { $step = $room }
    if ($kn -eq "UpArrow" -or $kc -eq "W") { $script:ServerOff++; return $true }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:ServerOff -gt 0) { $script:ServerOff-- }; return $true }
    if ($kn -eq "PageUp") { $script:ServerOff += $step; return $true }
    if ($kn -eq "PageDown") { $script:ServerOff = [Math]::Max(0, $script:ServerOff - $step); return $true }
    if ($kn -eq "Home") { $script:ServerOff = [Math]::Max(0, $ticks.Count - $step); return $true }
    if ($kn -eq "End") { $script:ServerOff = 0; return $true }
    if ($kc -eq "R") { $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }; $script:LiveAt = [datetime]::MinValue; Toast "refreshed"; return $true }
    if ($kn -eq "Enter") {
        $file = ""
        $si = Get-ServerInfoCached
        if ($si.Running) { $file = Get-RunLogPath $si }
        if (-not $file) {
            $files = @(Get-LogFiles)
            if ($files.Count -gt 0) { $file = $files[0].FullName }
        }
        if ($file -and (Test-Path -LiteralPath $file)) {
            $script:LogView = @{ File = $file; Lines = @(Get-Content $file -ErrorAction SilentlyContinue); Off = 0 }
            $view = [Math]::Max(3, $script:Lay.Body - 2)
            $script:LogView.Off = [Math]::Max(0, $script:LogView.Lines.Count - $view)
            $script:Mode = "logview"
        } else { Toast "no log yet" }
        return $true
    }
    if ($kc -eq "X") { Request-Stop; return $true }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return $true }
    return $false
}
