# HyperStrata lab - Server tab: the model's live page.
#
# One state model, one source per number. The state word comes from
# Get-RunStatus (the service and the task), the numbers from the engine's own
# log line, and the log below is the run's own file. Nothing is derived twice.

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
        # The server's own summary: prompt, cache, read time, then the engine's two rates.
        if ($l -match '^\s*req\s+([\d,]+)\s+([\d,]+)\s+([\d,]+) ms\s+([\d.,]+|-)\s+tok/s\s+([\d.,]+|-)\s+tok/s') {
            $p = [int](($Matches[1]) -replace ',', '')
            $c = [int](($Matches[2]) -replace ',', '')
            $r = @{
                Prompt = $p
                New = $p - $c
                Cached = $c
                Output = 0
                Ms = [double](($Matches[3]) -replace ',', '')
                Prefill = $null
                Decode = $null
                Drafts = ""
                Cache = ""
            }
            if ("$($Matches[4])" -and "$($Matches[4])" -ne '-') { $r.Prefill = [double](($Matches[4]) -replace ',', '') }
            if ("$($Matches[5])" -and "$($Matches[5])" -ne '-') { $r.Decode = [double](($Matches[5]) -replace ',', '') }
            # The reply's size, the cache hit and the draft rate live on the done line above it.
            for ($j = $i - 1; $j -ge 0 -and $j -ge ($i - 4); $j--) {
                if ("$($all[$j])" -match '^\s*done\s+([\d,]+)\s+([\d.]+) s') { $r.Output = [int](($Matches[1]) -replace ',', '') }
                if ("$($all[$j])" -match 'cache\s+([\d.]+)%') { $r.Cache = "$($Matches[1])%" }
                if ("$($all[$j])" -match 'drafts\s+(\d+)%') { $r.Drafts = "$($Matches[1])%" }
            }
            break
        }
        # An older run's machine line, kept so a log from before this change still reads.
        if ($l -match 'request prompt (\d+) cached (\d+) output (\d+) prompt_read ([\d.]+) ms(?:\s+total\s+[\d.]+\s+ms)?\s+prefill ([\d.]+) tok/s decode ([\d.]+) tok/s(?:, drafts accepted (\d+) of (\d+))?') {
            $p = [int]$Matches[1]
            $c = [int]$Matches[2]
            $r = @{ Prompt = $p; New = $p - $c; Cached = $c; Output = [int]$Matches[3]; Ms = [double]$Matches[4]
                    Prefill = [double]$Matches[5]; Decode = [double]$Matches[6]; Drafts = ""; Cache = "" }
            if ("$($Matches[7])") { $r.Drafts = "$($Matches[7])/$($Matches[8])" }
            for ($j = $i - 1; $j -ge 0 -and $j -ge ($i - 3); $j--) {
                if ("$($all[$j])" -match 'expert cache ([\d.]+)% hit') { $r.Cache = "$($Matches[1])%"; break }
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
        # The designed line: tag, then the one grid (count, total, time, rate, note).
        if ($l -match '^\s*read\s+([\d,]+)\s+/\s+([\d,]+)\s+([\d.]+) s\s+([\d.,]+|-)\s+tok/s') {
            $r.Phase = "prefill"
            $r.N = ("$($Matches[1])" -replace ',', '')
            $r.M = ("$($Matches[2])" -replace ',', '')
            $r.Sec = "$($Matches[3])"
            $r.Rate = $(if ("$($Matches[4])" -ne '-') { "$($Matches[4])" -replace ',', '' } else { "" })
            break
        }
        if ($l -match '^\s*write\s+([\d,]+)\s+/\s+([\d,]+)\s+([\d.]+) s\s+([\d.,]+|-)\s+tok/s\s+(\S.*)$') {
            $r.Phase = "tool"
            $r.Tool = "$($Matches[5])".Trim()
            $r.N = "$($Matches[1])" -replace ',', ''
            $r.M = "$($Matches[2])" -replace ',', ''
            $r.Sec = "$($Matches[3])"
            $r.Rate = $(if ("$($Matches[4])" -ne '-') { "$($Matches[4])" -replace ',', '' } else { "" })
            break
        }
        if ($l -match '^\s*(think|answer)\s+([\d,]+)\s+/\s+([\d,]+)\s+([\d.]+) s\s+([\d.,]+|-)\s+tok/s') {
            $r.Phase = $(if ($Matches[1] -eq 'think') { "thinking" } else { "answering" })
            $r.N = "$($Matches[2])" -replace ',', ''
            $r.M = "$($Matches[3])" -replace ',', ''
            $r.Sec = "$($Matches[4])"
            $r.Rate = $(if ("$($Matches[5])" -ne '-') { "$($Matches[5])" -replace ',', '' } else { "" })
            break
        }
        if ($l -match '^\s*done\s') { $r.Phase = "done"; break }
        if ($l -match '^\s*ready\s') { $r.Phase = "ready"; break }
        if ($l -match '^\s*load\s|loading the model|reading the model') { $r.Phase = "loading"; break }
        if ($l -match '(?i)fatal|error:|out of memory') { $r.Phase = "error"; break }
        # A log from before the designed lines.
        if ($l -match 'reading the prompt:\s*([\d,]+) of ([\d,]+) tokens(?:,\s*([\d,.]+) tok/s,\s*(\d+) s so far|\s*(\d+) s so far)') {
            $r.Phase = "prefill"
            $r.N = ("$($Matches[1])" -replace ',', '')
            $r.M = ("$($Matches[2])" -replace ',', '')
            if ("$($Matches[3])") { $r.Rate = ("$($Matches[3])" -replace ',', '') }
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
    }
    $script:LiveNowCache = @{ Key = $key; Value = $r }
    return $r
}

function Get-RunLogRows([int]$w, [int]$max) {
    # The run's own lines. Before the server has a log, the launch task's own
    # output stands in, so the page is never blank while the model loads.
    $src = @()
    if (@($script:RunTail.Lines).Count -gt 0) { $src = @($script:RunTail.Lines) }
    else {
        $t = $script:Task
        if ($t -and @($t.Lines).Count -gt 0) { $src = @($t.Lines) }
    }
    if ($src.Count -eq 0 -or $w -lt 8) { return @() }
    $lastLine = "$($src[$src.Count - 1])"
    $key = "$($src.Count)|$w|$lastLine"
    $hit = $script:SrvRowsCache
    if ($hit -and $hit.Key -eq $key) { return $hit.Rows }
    $rows = New-Object System.Collections.ArrayList
    foreach ($l in $src) {
        $col = Get-LogLineCol "$l"
        foreach ($p in @(Split-LogText "$l" $w)) { [void]$rows.Add((Style-LogText $p $col)) }
    }
    if ($rows.Count -gt $max) { $rows = @($rows | Select-Object -Last $max) }
    $script:SrvRowsCache = @{ Key = $key; Rows = @($rows) }
    return @($rows)
}

# The server serves its own chat page at the root of the same port. The lab never
# opens a browser on launch, so this key is the one place the page is offered.
function Open-ChatPage {
    $r = Get-RunStatus
    $port = 0
    if ($r.Info -and $r.Info.Port) { $port = [int]$r.Info.Port }
    if ($port -lt 1) { Toast "start a model first"; return }
    $url = "http://127.0.0.1:" + $port + "/"
    try {
        Start-Process $url | Out-Null
        Toast ("opened " + $url + " in your browser")
    } catch {
        Toast ("the browser did not open; type " + $url + " yourself")
    }
}

function Screen-Server($lay) {
    # Three bands, one label column, one blank line between them: state, this
    # request, the log. The log is the model's own log, so the page that shows
    # the model is also the page that shows what it is doing.
    $body = New-Object System.Collections.ArrayList
    $r = Get-RunStatus
    $si = $r.Info
    $lines = @($script:RunTail.Lines)

    $head = (" " * $script:Gutter) + (C $r.Col $r.Word)
    if ($si -and $si.Running -and $si.Port) { $head += "   " + (Mute (":" + $si.Port)) }
    [void]$body.Add($head)
    if ($si -and $si.Running -and $si.Port) {
        $url = "http://127.0.0.1:" + $si.Port + "/"
        [void]$body.Add((Field "chat" ((C $script:Accent $url) + (Mute "   B opens it"))))
    }
    if ($r.Kind -eq "failed" -and "$($r.Detail)") {
        [void]$body.Add((Field "reason" (C $script:Bad (Trunc-End $r.Detail (Field-Room $lay.Inner)))))
    }

    $now = Get-LiveNow $lines
    $last = Get-LastSummary $lines
    $phase = "$($now.Phase)"
    if ($r.Kind -eq "off") {
        [void]$body.Add("")
        [void]$body.Add((Pad (C $script:Text "No model is loaded.")))
        [void]$body.Add((Pad (Mute "Enter on Launchers loads the selected model.")))
        $hint = (Get-ScreenHints "Server" $lay.Inner)
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        return @{ Body = @($body); Hint = $hint; Title = "Server" }
    }

    # Fixed label rows, one number per row, right-aligned so a digit never
    # shifts its neighbour. The header says the broad state; this row says the
    # detail, once.
    [void]$body.Add("")
    if ($phase -eq "prefill") {
        [void]$body.Add((Field "now" (C $script:Accent "reading the prompt")))
        $toks = (PadL (Srv-Num $now.N) 7) + (Mute " / ") + (PadL (Srv-Num $now.M) 7)
        $cell = (C $script:Text $toks) + (Mute " tokens")
        if ("$($now.Sec)") { $cell += (Mute ("   " + (PadL ("$($now.Sec) s") 6))) }
        [void]$body.Add((Field "prompt" $cell))
        if ("$($now.Rate)") { [void]$body.Add((Field "rate" ((C $script:Text (PadL (Fmt-RateNum $now.Rate) 6)) + (Mute " tok/s")))) }
    } elseif ($phase -in @("thinking", "answering", "tool")) {
        $what = "$($now.Phase)"
        if ($what -eq "tool") { $what = "writing a tool call" }
        [void]$body.Add((Field "now" (C $script:Accent $what)))
        $toks = (PadL (Srv-Num $now.N) 7) + (Mute " / ") + (PadL (Srv-Num $now.M) 7)
        $cell = (C $script:Text $toks) + (Mute " tokens")
        if ("$($now.Sec)") { $cell += (Mute ("   " + (PadL ("$($now.Sec) s") 6))) }
        [void]$body.Add((Field "tokens" $cell))
        if ("$($now.Rate)") { [void]$body.Add((Field "rate" ((C $script:Text (PadL (Fmt-RateNum $now.Rate) 6)) + (Mute " tok/s")))) }
    } elseif ($r.Kind -eq "loading" -or $r.Kind -eq "starting") {
        $secs = Get-RunSeconds $r
        $wait = "reading the model"
        if ($r.Kind -eq "starting") { $wait = "waiting for the server" }
        $cell = (C $r.Col (Get-RunDot $r)) + " " + (Mute $wait)
        if ($secs -ge 1) { $cell += (Mute ("   " + (PadL ("$secs s") 6))) }
        [void]$body.Add((Field "now" $cell))
    }

    if ($last) {
        [void]$body.Add("")
        [void]$body.Add((Section "LAST REQUEST"))
        $line1 = (C $script:Text (PadL (Srv-Num $last.Prompt) 8)) + (Mute " prompt   ") +
                 (C $script:Text (PadL (Srv-Num $last.Cached) 8)) + (Mute " cached   ") +
                 (C $script:Text (PadL (Srv-Num $last.New) 6)) + (Mute " new")
        [void]$body.Add((Field "tokens" $line1))
        $line2 = (C $script:Text (PadL (Srv-Num $last.Output) 6)) + (Mute " out   ") +
                 (C $script:Text (PadL (Fmt-RateNum $last.Decode) 6)) + (Mute " tok/s decode")
        if ("$($last.Cache)") { $line2 += (Mute "   ") + (C $script:Text $last.Cache) + (Mute " cache") }
        [void]$body.Add((Field "output" $line2))
        $secs = ([Math]::Round($last.Ms / 1000.0, 1)).ToString("0.0", [Globalization.CultureInfo]::InvariantCulture)
        if ([int]$last.Cached -eq 0) {
            [void]$body.Add((Field "read" ((C $script:Text (PadL (Fmt-RateNum $last.Prefill) 6)) + (Mute (" tok/s   " + $secs + " s")))))
        } else {
            [void]$body.Add((Field "read" ((Mute "from cache   ") + (Mute ($secs + " s to append the new tokens")))))
        }
    }

    # The log fills what is left. It follows the end until the user scrolls up;
    # Enter opens the full Logs page for history and search.
    [void]$body.Add("")
    $room = [Math]::Max(0, $lay.Body - $body.Count - 1)
    $rows = @(Get-RunLogRows ($lay.Inner - 2) 4000)
    $maxOff = [Math]::Max(0, $rows.Count - $room)
    $off = 0
    if ($null -ne $script:SrvOff) { $off = [int]$script:SrvOff }
    if ($off -gt $maxOff) { $off = $maxOff }
    if ($off -lt 0) { $off = 0 }
    $script:SrvOff = $off
    $script:SrvPage = $room
    $meta = "following"
    $file = ""
    if ($si -and $si.Running) { $file = Get-RunLogPath $si }
    if ($file) { $meta = "following   " + (Split-Path -Leaf $file) }
    if ($off -gt 0) { $meta = "paused " + $off + " from the end   end follows   " + (Split-Path -Leaf $file) }
    [void]$body.Add((Section "LOG" $meta))
    if ($rows.Count -eq 0) {
        [void]$body.Add((Pad (Mute "The log appears here while the model starts.")))
    } else {
        $end = $rows.Count - $off
        $start = [Math]::Max(0, $end - $room)
        for ($i = $start; $i -lt $end; $i++) { [void]$body.Add("  " + $rows[$i]) }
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

# Entering Logs starts on the running model's own log, at the end. The newest
# file is a build or an engine log more often than the run the user wants.
function Focus-RunLog {
    $script:LogRowsOff = 0
    $si = $null
    try { $si = Get-ServerInfoCached } catch { }
    if (-not $si -or -not $si.Running) { return }
    $file = ""
    try { $file = Get-RunLogPath $si } catch { }
    if (-not $file) { return }
    $files = @(Get-LogFiles)
    for ($j = 0; $j -lt $files.Count; $j++) {
        if ("$($files[$j].FullName)" -eq "$file") { $script:LogSel = $j; return }
    }
}

function Handle-ServerKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    if ($kc -eq "R") { $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }; $script:LiveAt = [datetime]::MinValue; Toast "refreshed"; return $true }
    if ($kc -eq "B") { Open-ChatPage; return $true }
    if ($kn -eq "Enter") { Open-RunLog; return $true }
    if ($kc -eq "X") { Request-Stop; return $true }
    # The log is this page's one list: scroll it in place, the end follows.
    $page = 0
    if ($null -ne $script:SrvPage) { $page = [int]$script:SrvPage }
    if ($page -lt 1) { $page = [Math]::Max(1, $script:Lay.Body - 8) }
    $off = 0
    if ($null -ne $script:SrvOff) { $off = [int]$script:SrvOff }
    if ($kn -eq "UpArrow" -or $kc -eq "W") { $script:SrvOff = $off + 1; return $true }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { $script:SrvOff = [Math]::Max(0, $off - 1); return $true }
    if ($kn -eq "PageUp") { $script:SrvOff = $off + $page; return $true }
    if ($kn -eq "PageDown") { $script:SrvOff = [Math]::Max(0, $off - $page); return $true }
    if ($kn -eq "Home") { $script:SrvOff = 1000000000; return $true }
    if ($kn -eq "End") { $script:SrvOff = 0; return $true }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return $true }
    return $false
}
