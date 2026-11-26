# HyperStrata lab - Server tab: what the model is doing right now.
#
# One number, one source. Live work (read, thinking, answer, tool call) comes
# from the newest progress line. Finished work comes from the request summary.
# There is no log on this page: the Logs tab is the one place a log is read.

# The ring keeps the last 60 ticks. It is cleared by Update-Live when the run
# changes or the cadence changes, so an average never spans two runs.
function Ensure-RateRing {
    if ($null -eq $script:RateRing) { $script:RateRing = @() }
}

function Add-RateSample {
    Ensure-RateRing
    $now = Get-Date
    # The live number is a fallback only: the engine's own line is preferred.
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
        if ($null -eq $pre -or $null -eq $dec) {
            $lr = Get-LastRequest $lines
            if ($lr) {
                # A cached request's prefill number covers its few new tokens, so
                # it is not a prompt read and never becomes one here.
                if ($null -eq $pre -and [int]$lr.Cached -eq 0 -and [double]$lr.Prefill -gt 0) { $pre = [double]$lr.Prefill }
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

# The mean of the positive values inside the window. A ring with no value at
# all is $null, never zero.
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

# One number cell: no decimal at 1000 and above, one decimal below.
function Fmt-RateNum($v) {
    if ($null -eq $v) { return "-" }
    $d = [double]$v
    if ($d -ge 1000) { return ([Math]::Round($d)).ToString("N0", [Globalization.CultureInfo]::InvariantCulture) }
    return $d.ToString("0.0", [Globalization.CultureInfo]::InvariantCulture)
}

function Srv-Num($v) {
    $s = "$v"
    if (-not $s) { return "-" }
    $n = 0
    if ([int]::TryParse($s, [ref]$n)) { return $n.ToString("N0", [Globalization.CultureInfo]::InvariantCulture) }
    return $s
}

function Srv-PhaseWord($st) {
    switch ("$($st.Phase)") {
        "prefill"   { return "reading the prompt" }
        "thinking"  { return "thinking" }
        "answering" { return "answering" }
        "tool"      { if ("$($st.Tool)") { return ("writing a tool call: " + $st.Tool) } return "writing a tool call" }
        "loading"   { return "loading the model" }
        "starting"  { return "starting" }
        "ready"     { return "ready" }
        "idle"      { return "no server" }
        "error"     { return "the engine reported an error" }
        default     { return "no request" }
    }
}

function Srv-Tokens($st) {
    $n = "$($st.N)"
    if (-not $n) { $n = "$($st.Tokens)" }
    if (-not $n) { return "-" }
    $m = "$($st.M)"
    if (-not $m) { $m = "$($st.Max)" }
    $a = Srv-Num $n
    if ($m) { return ($a + " / " + (Srv-Num $m) + " tokens") }
    return ($a + " tokens")
}

function Srv-Elapsed($st) {
    if ("$($st.Sec)") { return ("   " + $st.Sec + " s") }
    return ""
}

function Get-LastRequest($lines) {
    # The newest finished request carries the engine's own prefill and decode
    # numbers. They outlive the 3 s window by design: a prefill lasts a second
    # or two, a decode lasts a minute. Before the first request finishes, the
    # newest read line answers instead.
    # The tail only grows or is trimmed to 400 lines, so its line count and last
    # line identify it; a tick asks this twice and must not walk it twice.
    $all = @($lines)
    $last = ""
    if ($all.Count -gt 0) { $last = "$($all[$all.Count - 1])" }
    $key = "$($all.Count)|$last"
    $hit = $script:LastRequestCache
    if ($hit -and $hit.Key -eq $key) { return $hit.Value }
    # One backward walk: the newest line wins. A read in progress must not be
    # answered with the request before it.
    for ($i = $all.Count - 1; $i -ge 0; $i--) {
        $l = "$($all[$i])"
        if ($l -match 'request prompt (\d+) cached (\d+) output (\d+) prompt_read ([\d.]+) ms(?:\s+total\s+[\d.]+\s+ms)?\s+prefill ([\d.]+) tok/s decode ([\d.]+) tok/s') {
            $p = [int]$Matches[1]
            $c = [int]$Matches[2]
            $r = @{
                Kind = 'summary'
                Prompt = $p
                New = $p - $c
                Cached = $c
                Output = [int]$Matches[3]
                Ms = [double]$Matches[4]
                Prefill = [double]$Matches[5]
                Decode = [double]$Matches[6]
            }
            $script:LastRequestCache = @{ Key = $key; Value = $r }
            return $r
        }
        if ($l -match 'reading the prompt:\s*([\d,]+)(?: of ([\d,]+))? tokens,\s*(?:([\d,.]+) tok/s,\s*)?(\d+) s so far') {
            $n = [int]("$($Matches[1])" -replace ',', '')
            $p = $n
            if ("$($Matches[2])") { $p = [int]("$($Matches[2])" -replace ',', '') }
            $sec = [double]$Matches[4]
            # Only the rate the line carries is a read rate. A count divided by
            # its elapsed time says how far the read is, not how fast.
            $rate = $null
            if ("$($Matches[3])") { $rate = [double]("$($Matches[3])" -replace ',', '') }
            $r = @{ Kind = 'read'; Prompt = $p; New = $n; Cached = 0; Output = 0; Ms = $sec * 1000.0; Prefill = $rate; Decode = $null }
            $script:LastRequestCache = @{ Key = $key; Value = $r }
            return $r
        }
    }
    $script:LastRequestCache = @{ Key = $key; Value = $null }
    return $null
}

function Get-LastSummary($lines) {
    # The newest finished request, whatever is running now. The NOW block reads
    # the newest progress line; this block answers "how did the last one go".
    $all = @($lines)
    $last = ""
    if ($all.Count -gt 0) { $last = "$($all[$all.Count - 1])" }
    $key = "$($all.Count)|$last"
    $hit = $script:LastSummaryCache
    if ($hit -and $hit.Key -eq $key) { return $hit.Value }
    $r = $null
    for ($i = $all.Count - 1; $i -ge 0; $i--) {
        $l = "$($all[$i])"
        if ($l -match 'request prompt (\d+) cached (\d+) output (\d+) prompt_read ([\d.]+) ms(?:\s+total\s+[\d.]+\s+ms)?\s+prefill ([\d.]+) tok/s decode ([\d.]+) tok/s(?:, drafts accepted (\d+) of (\d+))?') {
            $p = [int]$Matches[1]
            $c = [int]$Matches[2]
            $r = @{
                Prompt = $p
                New = $p - $c
                Cached = $c
                Output = [int]$Matches[3]
                Ms = [double]$Matches[4]
                Prefill = [double]$Matches[5]
                Decode = [double]$Matches[6]
                Drafts = ""
                Cache = ""
            }
            if ("$($Matches[7])") { $r.Drafts = "$($Matches[7])/$($Matches[8])" }
            # The cache hit lives on the done line just before the summary.
            for ($j = $i - 1; $j -ge 0 -and $j -ge ($i - 3); $j--) {
                if ("$($all[$j])" -match 'done:.*expert cache ([\d.]+)% hit') { $r.Cache = "$($Matches[1])%"; break }
            }
            break
        }
    }
    $script:LastSummaryCache = @{ Key = $key; Value = $r }
    return $r
}

function Get-LiveNow($lines) {
    # The newest progress line, and only that line: what the model is doing at
    # this moment. A read, a thinking tick, a tool call or an answer tick, each
    # with its own count, rate and elapsed seconds. Cached like the rest.
    $all = @($lines)
    $last = ""
    if ($all.Count -gt 0) { $last = "$($all[$all.Count - 1])" }
    $key = "$($all.Count)|$last"
    $hit = $script:LiveNowCache
    if ($hit -and $hit.Key -eq $key) { return $hit.Value }
    $r = @{ Phase = ""; Tool = ""; N = ""; M = ""; Rate = ""; Sec = "" }
    for ($i = $all.Count - 1; $i -ge 0; $i--) {
        $l = "$($all[$i])"
        if ($l -match 'reading the prompt:\s*([\d,]+) of ([\d,]+) tokens(?:,\s*([\d,.]+) tok/s,\s*(\d+) s so far|\s*(\d+) s so far)') {
            $r.Phase = "prefill"
            $r.N = ("$($Matches[1])" -replace ',', '')
            $r.M = ("$($Matches[2])" -replace ',', '')
            if ("$($Matches[3])") { $r.Rate = ("$($Matches[3])" -replace ',', '') } else { $r.Rate = "" }
            if ("$($Matches[4])") { $r.Sec = "$($Matches[4])" } else { $r.Sec = "$($Matches[5])" }
            break
        }
        if ($l -match 'writing a tool call:\s*([^:]+):\s*(\d+) of max (\d+) tokens,\s*([\d.]+) tok/s,\s*(\d+) s') {
            $r.Phase = "tool"
            $r.Tool = "$($Matches[1])".Trim()
            $r.N = "$($Matches[2])"
            $r.M = "$($Matches[3])"
            $r.Rate = "$($Matches[4])"
            $r.Sec = "$($Matches[5])"
            break
        }
        if ($l -match '(thinking|answering):\s*(\d+) of (?:budget \d+ \(max (\d+)\)|max (\d+)) tokens,\s*([\d.]+) tok/s,\s*(\d+) s') {
            $r.Phase = "$($Matches[1])"
            $r.N = "$($Matches[2])"
            if ("$($Matches[3])") { $r.M = "$($Matches[3])" } else { $r.M = "$($Matches[4])" }
            $r.Rate = "$($Matches[5])"
            $r.Sec = "$($Matches[6])"
            break
        }
        if ($l -match '^\[hyper\] done:') { $r.Phase = "done"; break }
        if ($l -match 'ready:\s+http') { $r.Phase = "ready"; break }
        if ($l -match 'loading the model|reading the model') { $r.Phase = "loading"; break }
        if ($l -match '(?i)fatal|error:|out of memory') { $r.Phase = "error"; break }
    }
    $script:LiveNowCache = @{ Key = $key; Value = $r }
    return $r
}

function Screen-Server($lay) {
    # One page, one gutter, one label column. Sections are separated by exactly
    # one blank line. Nothing here is a log line.
    $body = New-Object System.Collections.ArrayList
    $si = Get-ServerInfoCached
    $lines = @($script:RunTail.Lines)
    $engineDead = ($si.Running -and $null -ne $si.Loaded -and -not [bool]$si.Loaded)
    $head = Section "SERVER"
    if ($si.Running) {
        if ($engineDead) { $head += "   " + (C $script:Bad "engine stopped") }
        else { $head += "   " + (C $script:Ok "running") }
        $head += "   " + (Mute ("$($si.Model)   :$($si.Port)"))
        if (-not $script:RunProcId) { $head += "   " + (Mute "before this lab") }
    } else {
        $head += "   " + (Mute "stopped")
    }
    if ($script:StopPending) { $head += "   " + (C $script:Warn "stopping ...") }
    [void]$body.Add($head)
    if ($si.Running) {
        [void]$body.Add((Pad ((KC "x") + (Mute "  stop the server and unload the model") + "     " + (Mute ("http://127.0.0.1:" + $si.Port + "/v1")))))
    } else {
        [void]$body.Add((Pad (Mute "Start a model from Launchers. Enter reads the logs.")))
    }
    if ($engineDead) {
        # The server answers, the engine behind it does not. Say both facts,
        # and the newest error the engine wrote, so the screen is not lying.
        $err = "$($script:RunError)"
        if (-not $err) { $err = "not loaded; press X to stop the server, then start the model again" }
        [void]$body.Add((Pad ((C $script:Bad "the engine is not loaded") + (Mute ("   " + (Trunc-End $err ([Math]::Max(12, $lay.Inner - 28))))))))
    }

    $now = Get-LiveNow $lines
    $last = Get-LastSummary $lines
    $phase = "$($now.Phase)"

    [void]$body.Add("")
    [void]$body.Add((Section "NOW"))
    [void]$body.Add((Field "phase" (C (Get-PhaseColor $phase) (Srv-PhaseWord $now))))
    if ($phase -eq "prefill") {
        [void]$body.Add((Field "prompt" ((C $script:Text (Srv-Tokens $now)) + (Mute (Srv-Elapsed $now)))))
        if ("$($now.Rate)") {
            [void]$body.Add((Field "read" ((C $script:Text ((Fmt-RateNum $now.Rate) + " tok/s")) + (Mute "   the read's own rate"))))
        } else {
            # An older server line carries no rate. Say the position, not a
            # number invented from it.
            [void]$body.Add((Field "read" (Mute "no rate in this line")))
        }
    } elseif ($phase -eq "thinking" -or $phase -eq "answering" -or $phase -eq "tool") {
        [void]$body.Add((Field "tokens" ((C $script:Text (Srv-Tokens $now)) + (Mute (Srv-Elapsed $now)))))
        if ("$($now.Rate)") {
            $avg = Get-RingAvg "Dec" 3
            $cell = (C $script:Text (Fmt-RateNum $now.Rate)) + (Mute " tok/s")
            if ($null -ne $avg) { $cell += (Mute ("   avg " + (Fmt-RateNum $avg) + " (3 s)")) }
            [void]$body.Add((Field "write" $cell))
        }
    } else {
        [void]$body.Add((Field "prompt" (Mute "nothing is being generated")))
    }

    [void]$body.Add("")
    [void]$body.Add((Section "LAST REQUEST"))
    if ($last) {
        $line1 = (C $script:Text (Srv-Num $last.Prompt)) + (Mute "   cached ") + (C $script:Text (Srv-Num $last.Cached)) +
                 (Mute "   new ") + (C $script:Text (Srv-Num $last.New))
        [void]$body.Add((Field "prompt" $line1))
        $line2 = (C $script:Text (Srv-Num $last.Output)) + (Mute " tokens   decode ") + (C $script:Text ((Fmt-RateNum $last.Decode) + " tok/s"))
        [void]$body.Add((Field "output" $line2))
        $secs = ([Math]::Round($last.Ms / 1000.0, 1)).ToString("0.0", [Globalization.CultureInfo]::InvariantCulture)
        if ([int]$last.Cached -eq 0) {
            $cell = (C $script:Text ((Fmt-RateNum $last.Prefill) + " tok/s")) + (Mute ("   read, " + $secs + " s"))
        } else {
            $cell = (Mute "from cache") + (Mute ("   " + $secs + " s to append the new tokens"))
        }
        [void]$body.Add((Field "read" $cell))
        $tail = @()
        if ("$($last.Cache)") { $tail += ((C $script:Text $last.Cache) + (Mute " cache hit")) }
        if ("$($last.Drafts)") { $tail += (Mute ("drafts " + $last.Drafts)) }
        if ($tail.Count -gt 0) { [void]$body.Add((Field "health" ($tail -join (Mute "   ")))) }
    } else {
        [void]$body.Add((Pad (Mute "No request has finished yet.")))
    }

    # The sparkline is the decode series of the ring, and nothing else reads it.
    $sparkVals = @()
    foreach ($x in @($script:RateRing)) {
        if ($null -ne $x.Dec -and [double]$x.Dec -gt 0) { $sparkVals += [double]$x.Dec }
    }
    $sparkW = [Math]::Min(48, $lay.Inner - 24)
    if ($sparkW -ge 10 -and $sparkVals.Count -ge 8) {
        [void]$body.Add("")
        [void]$body.Add((Section "DECODE"))
        [void]$body.Add((Pad ((C $script:Accent (Spark $sparkVals $sparkW)) + (Mute "   last 60 ticks"))))
    }
    if ($script:LiveWaiting) {
        [void]$body.Add((Pad (Mute "waiting for the engine")))
    }
    if (-not $si.Running) {
        [void]$body.Add((Pad (Mute "The model is unloaded.")))
    }

    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Get-ScreenHints "Server" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "Server" }
}

function Open-RunLog {
    # The one log view is the Logs tab. Enter here opens it on this run's file.
    $file = ""
    $si = Get-ServerInfoCached
    if ($si.Running) { $file = Get-RunLogPath $si }
    $files = @(Get-LogFiles)
    if (-not $file -and $files.Count -gt 0) { $file = $files[0].FullName }
    $at = 0
    for ($j = 0; $j -lt $files.Count; $j++) {
        if ("$($files[$j].FullName)" -eq "$file") { $at = $j; break }
    }
    $script:LogSel = $at
    $script:LogRowsOff = 0
    $script:Tab = "Logs"
}

function Handle-ServerKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    if ($kc -eq "R") { $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }; $script:LiveAt = [datetime]::MinValue; Toast "refreshed"; return $true }
    if ($kn -eq "Enter") { Open-RunLog; return $true }
    if ($kc -eq "X") { Request-Stop; return $true }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return $true }
    return $false
}
