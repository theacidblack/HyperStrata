# HyperStrata lab - one /metrics poll per tick (1-5 s, Settings). No GPU calls
# from the lab.

function Get-RunLogPath($info) {
    if (-not $info -or -not $info.Running) { return "" }
    # The log belongs to the model that config names. A port is shared by every
    # launcher, so it cannot pick the file: that tailed an empty Flint log while
    # Qwen was answering, and the Server tab looked frozen.
    if ($info.Id) {
        $p = Get-RunLogFile "$($info.Id)"
        if (Test-Path -LiteralPath $p) { return $p }
    }
    # A kept log lives in the logs folder. With run logs off there is nothing
    # there for this run, and the temp file above is the only one.
    if (-not (Test-RunLogsOn)) { return "" }
    $f = Get-ChildItem -LiteralPath $Logs -Filter "*.log" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notlike "build-*" } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($f) { return $f.FullName }
    return ""
}

function Read-RunTail([string]$path) {
    $st = $script:RunTail
    if ($st.File -ne $path) { $st.File = $path; $st.Len = [long]0; $st.Rest = ""; $st.Lines = @() }
    if (-not $path -or -not (Test-Path -LiteralPath $path)) { return }
    $fs = $null
    try {
        $fs = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        $len = $fs.Length
        if ($len -lt $st.Len) { $st.Len = [long]0; $st.Rest = ""; $st.Lines = @() }
        if ($len -le $st.Len) { return }
        [void]$fs.Seek($st.Len, [IO.SeekOrigin]::Begin)
        $n = [int]($len - $st.Len)
        $buf = New-Object byte[] $n
        $read = $fs.Read($buf, 0, $n)
        $st.Len = $len
        if ($read -le 0) { return }
        $txt = $st.Rest + [Text.Encoding]::UTF8.GetString($buf, 0, $read)
        $parts = $txt -split "`n"
        $st.Rest = $parts[$parts.Count - 1]
        $keep = @($st.Lines)
        for ($i = 0; $i -lt $parts.Count - 1; $i++) {
            $l = $parts[$i].TrimEnd("`r")
            if ($l.Trim().Length -gt 0) { $keep += $l }
        }
        if ($keep.Count -gt 400) { $keep = @($keep | Select-Object -Last 400) }
        $st.Lines = $keep
    } catch {
    } finally {
        if ($fs) { $fs.Close() }
    }
}

function Update-RunTail {
    $now = Get-Date
    # A live model writes a line a few times a second while it answers. The
    # Server page is the live page, so its file is read at 5 Hz; the metrics
    # poll keeps the Settings tick (1-5 s).
    if (($now - $script:RunTailAt).TotalSeconds -lt 0.2) { return }
    $script:RunTailAt = $now
    $info = Get-ServerInfoCached
    if (-not $info.Running) { return }
    $path = Get-RunLogPath $info
    if ($path) { Read-RunTail $path }
}

function Get-RunStatus {
    $si = @{ Running = $false; Port = $null; Model = ""; Loaded = $null }
    try { $si = Get-ServerInfoCached } catch { }
    $t = $script:Task
    $phase = ""
    $lines = @($script:RunTail.Lines)
    if ($lines.Count -gt 0) {
        try { $phase = "$((Get-RunState $lines).Phase)" } catch { }
    }
    $r = @{ Kind = "off"; Word = "no model"; Col = $script:Muted; Detail = ""; Info = $si; Phase = $phase; Model = "" }
    $live = $script:Live
    $state = ""
    if ($live) { try { $state = "$($live.live.state)" } catch { } }
    if ($script:StopPending) {
        $r.Kind = "stopping"; $r.Word = "stopping"; $r.Col = $script:Warn
        $r.Detail = "waiting for the port to clear"
    } elseif ($si -and $si.Running) {
        $r.Model = "$($si.Model)"
        if ($state -eq "unloaded") {
            $r.Kind = "loading"; $r.Word = "loading"; $r.Col = $script:Accent
            $r.Detail = "reading the model"
        } elseif ($state -eq "idle") {
            $r.Kind = "ready"; $r.Word = "ready"; $r.Col = $script:Ok
            $r.Detail = "http://127.0.0.1:" + $si.Port + "/v1"
        } elseif ($state -eq "reading") {
            $r.Kind = "working"; $r.Word = "working"; $r.Col = $script:Accent
            $r.Detail = "reading the prompt"
        } elseif ($state -eq "generating") {
            $r.Kind = "working"; $r.Word = "working"; $r.Col = $script:Accent
            $d = ""
            try { $d = "$($live.live.phase)" } catch { }
            if (-not $d) { $d = "answering" }
            $r.Detail = $d
        } elseif ($state -eq "queued") {
            $r.Kind = "working"; $r.Word = "working"; $r.Col = $script:Accent
            $r.Detail = "waiting for a slot"
        } elseif ($phase -eq "error") {
            $r.Kind = "failed"; $r.Word = "failed"; $r.Col = $script:Bad
            $r.Detail = "$($script:RunError)"
        } elseif ($si.Loaded -eq $true -and -not $script:LiveWaiting) {
            $r.Kind = "ready"; $r.Word = "ready"; $r.Col = $script:Ok
            $r.Detail = "http://127.0.0.1:" + $si.Port + "/v1"
        } else {
            # The process is up and the engine has not answered yet. That is one
            # thing, and it is called loading.
            $r.Kind = "loading"; $r.Word = "loading"; $r.Col = $script:Accent
            $r.Detail = "reading the model"
        }
    } elseif ($t -and -not $t.Done) {
        $kind = ""
        try { $kind = "$($t.Stages[$t.Index].Kind)" } catch { }
        if ($t.Build) {
            $r.Kind = "busy"; $r.Word = "building"; $r.Col = $script:Accent
            $r.Detail = "$($t.Title)"
        } elseif ($kind -eq "server") {
            $r.Kind = "starting"; $r.Word = "starting"; $r.Col = $script:Accent
            $r.Detail = "waiting for the server"
        } else {
            $r.Kind = "starting"; $r.Word = "starting"; $r.Col = $script:Accent
            $r.Detail = "preparing the tokenizer"
        }
    } elseif ("$($script:RunError)") {
        $r.Kind = "failed"; $r.Word = "failed"; $r.Col = $script:Bad
        $r.Detail = "$($script:RunError)"
    }
    return $r
}

# A dot that moves only while something is in motion. A still screen looks
# still: no animation is paid for when nothing is happening.
function Get-RunDot($r) {
    $moving = ($r.Kind -in @("starting", "loading", "stopping")) -or
              ($r.Kind -in @("prefill", "thinking", "answering", "tool"))
    if ($script:Task -and -not $script:Task.Done) { $moving = $true }
    if ($moving) {
        $f = @("|", "/", "-", "\")
        $i = [int](((Get-Date).Milliseconds) / 120) % 4
        return $f[$i]
    }
    if ($r.Kind -eq "failed") { return "!" }
    if ($r.Kind -eq "ready") { return "#" }
    return "o"
}

# Seconds since the thing started. The launch task owns the clock; a steady
# server has no clock to show.
function Get-RunSeconds($r) {
    $t = $script:Task
    if ($t -and -not $t.Done -and $t.Started) {
        return [int](((Get-Date) - $t.Started).TotalSeconds)
    }
    return 0
}

function Get-RunState($lines) {
    # The tail is append-only and trimmed to 400 lines, so a line count plus the
    # last line identifies its content. The run bar, the task page, the daemon
    # and every rate sample ask the same question on one tick; they share one
    # answer instead of each walking all 400 lines backwards.
    $all = @($lines)
    $last = ""
    if ($all.Count -gt 0) { $last = "$($all[$all.Count - 1])" }
    $key = "$($all.Count)|$last"
    $hit = $script:RunStateCache
    if ($hit -and $hit.Key -eq $key) { return $hit.Value }
    $st = @{ Phase = "starting"; Prefill = ""; PrefillRate = ""; Rate = ""; Tokens = ""; Drafts = ""; Cache = ""; Last = "" }
    if ($all.Count -eq 0) { $st.Phase = "idle"; $script:RunStateCache = @{ Key = $key; Value = $st }; return $st }
    $st.Last = $last
    $phaseSet = $false
    $rateSet = $false
    $prefSet = $false
    $cacheSet = $false
    for ($i = $all.Count - 1; $i -ge 0; $i--) {
        $l = "$($all[$i])"
        $sm = [regex]::Match($l, 'strata serve: prompt (\d+) tokens = .*?read in \d+ ms \(([\d.]+) tok/s\), (\d+) generated in \d+ ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)')
        if ($sm.Success) {
            if (-not $prefSet) {
                $st.Prefill = "$($sm.Groups[1].Value) tok"
                $st.PrefillRate = $sm.Groups[2].Value
                $prefSet = $true
            }
            if (-not $rateSet) {
                $st.Tokens = "$($sm.Groups[3].Value)"
                $st.Rate = $sm.Groups[4].Value
                $rateSet = $true
            }
            if (-not $cacheSet) { $st.Drafts = "$($sm.Groups[5].Value)/$($sm.Groups[6].Value)" }
            if (-not $phaseSet) { $st.Phase = "done"; $phaseSet = $true }
            continue
        }
        # The designed lines: a tag, then fixed columns. One line per event, so the state
        # comes from the newest of them.
        if (-not $prefSet -and $l -match '^\s*read\s+([\d,]+)\s+/\s+([\d,]+)\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s') {
            $st.Prefill = (($Matches[1] -replace ',', '') + " / " + ($Matches[2] -replace ',', ''))
            if ("$($Matches[3])" -ne '-') { $st.PrefillRate = ("$($Matches[3])" -replace ',', '') }
            $prefSet = $true
            if (-not $phaseSet) { $st.Phase = "prefill"; $phaseSet = $true }
            continue
        }
        if (-not $phaseSet -and $l -match '^\s*write\s+([\d,]+)\s+/\s+([\d,]+)\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s') {
            $st.Phase = "tool"
            $st.Tokens = "$($Matches[1])" -replace ',', ''
            if ("$($Matches[3])" -ne '-') { $st.Rate = "$($Matches[3])" -replace ',', '' }
            $phaseSet = $true
            $rateSet = $true
            continue
        }
        if (-not $rateSet -and $l -match '^\s*(think|answer)\s+([\d,]+)\s+/\s+([\d,]+)\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s') {
            if ("$($Matches[4])" -ne '-') { $st.Rate = "$($Matches[4])" -replace ',', '' }
            $st.Tokens = "$($Matches[2])" -replace ',', ''
            $rateSet = $true
            if (-not $phaseSet) {
                $st.Phase = $(if ($Matches[1] -eq 'think') { "thinking" } else { "answering" })
                $phaseSet = $true
            }
            continue
        }
        if (-not $cacheSet -and $l -match '^\s*done\s+([\d,]+)\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s(?:.*drafts\s+(\d+)%)?(?:.*cache\s+([\d.]+)%)?') {
            if ("$($Matches[4])") { $st.Cache = "$($Matches[4])%" }
            if ("$($Matches[3])") { $st.Drafts = "$($Matches[3])%" }
            if (-not $rateSet) {
                $st.Tokens = "$($Matches[1])" -replace ',', ''
                if ("$($Matches[2])" -ne '-') { $st.Rate = "$($Matches[2])" -replace ',', '' }
                $rateSet = $true
            }
            $cacheSet = $true
            if (-not $phaseSet) { $st.Phase = "done"; $phaseSet = $true }
            continue
        }
        if (-not $prefSet -and $l -match '^\s*req\s+([\d,]+)\s+([\d,]+)\s+[\d,]+ ms\s+([\d.,]+|-)\s+tok/s\s+([\d.,]+|-)\s+tok/s') {
            $st.Prefill = "$($Matches[1]) tok"
            if ("$($Matches[3])" -ne '-') { $st.PrefillRate = "$($Matches[3])" -replace ',', '' }
            # The done line just above carries the reply's token count, so it sets Rate and
            # Tokens together; this branch only fills them in when that line is missing.
            if (-not $rateSet -and "$($Matches[4])" -ne '-') { $st.Rate = "$($Matches[4])" -replace ',', '' }
            $prefSet = $true
            if (-not $phaseSet) { $st.Phase = "done"; $phaseSet = $true }
            continue
        }
        if (-not $rateSet -and $l -match 'request prompt (\d+) cached (\d+) output (\d+) .*?prefill ([\d.]+) tok/s decode ([\d.]+) tok/s(?:, drafts accepted (\d+) of (\d+))?') {
            $st.Prefill = "$($Matches[1]) tok"
            # The prefill number of a cached request covers its new tokens only.
            # It is not a prompt read rate, so the read row stays empty.
            if ([int]$Matches[2] -eq 0) { $st.PrefillRate = "$($Matches[4])" }
            $st.Rate = "$($Matches[5])"
            $st.Tokens = "$($Matches[3])"
            if ($Matches[7]) { $st.Drafts = "$($Matches[6])/$($Matches[7])" }
            $rateSet = $true
            $prefSet = $true
            if (-not $phaseSet) { $st.Phase = "done"; $phaseSet = $true }
            continue
        }
        if (-not $phaseSet -and $l -match 'writing a tool call:\s*([^:]+):\s*(\d+) of max (\d+) tokens,\s*([\d.]+) tok/s,\s*(\d+) s') {
            $st.Phase = "tool"
            $st.Tokens = "$($Matches[2])"
            $st.Rate = "$($Matches[4])"
            $phaseSet = $true
            $rateSet = $true
            continue
        }
        if (-not $cacheSet -and $l -match 'done:\s*(\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\).*expert cache ([\d.]+)% hit, drafts accepted (\d+) of (\d+)') {
            $st.Drafts = "$($Matches[5])/$($Matches[6])"
            $st.Cache = "$($Matches[4])%"
            if (-not $rateSet) {
                $st.Tokens = "$($Matches[1])"
                $st.Rate = "$($Matches[3])"
                $rateSet = $true
            }
            $cacheSet = $true
            if (-not $phaseSet) { $st.Phase = "done"; $phaseSet = $true }
            continue
        }
        if (-not $rateSet -and $l -match '(thinking|answering):\s*(\d+) of (?:budget \d+ \(max (\d+)\)|max (\d+)) tokens,\s*([\d.]+) tok/s,\s*(\d+) s') {
            $st.Rate = "$($Matches[5])"
            $st.Tokens = "$($Matches[2])"
            $rateSet = $true
            if (-not $phaseSet) { $st.Phase = $Matches[1]; $phaseSet = $true }
            continue
        }
        if (-not $prefSet -and $l -match 'reading the prompt:\s*([\d,]+) of ([\d,]+) tokens(?:,\s*([\d,.]+) tok/s,\s*(\d+) s so far|\s*(\d+) s so far)') {
            $st.Prefill = (($Matches[1] -replace ',', '') + " / " + ($Matches[2] -replace ',', ''))
            if ("$($Matches[3])") { $st.PrefillRate = ("$($Matches[3])" -replace ',', '') }
            $prefSet = $true
            if (-not $phaseSet) { $st.Phase = "prefill"; $phaseSet = $true }
            continue
        }
        if (-not $phaseSet -and $l -match '^\s*ready\s|ready:\s+http') { $st.Phase = "ready"; $phaseSet = $true; continue }
        if (-not $phaseSet -and $l -match '^\s*load\s|loading the model|reading the model') { $st.Phase = "loading"; $phaseSet = $true; continue }
        if (-not $phaseSet -and $l -match '^\[hyper\] done:') { $st.Phase = "done"; $phaseSet = $true; continue }
        if (-not $phaseSet -and $l -match '(?i)fatal|error:|out of memory') { $st.Phase = "error"; $phaseSet = $true; continue }
    }
    $script:RunStateCache = @{ Key = $key; Value = $st }
    return $st
}

function Get-NewestEngineError($lines) {
    # The last line that names a failure, so a stopped engine shows a reason
    # instead of only the word stopped.
    $all = @($lines)
    for ($i = $all.Count - 1; $i -ge 0; $i--) {
        $l = "$($all[$i])"
        if ($l -match '(?i)\bfatal\b|\berror\b|out of memory|failed to|could not load') { return $l.Trim() }
    }
    return ""
}

# One HTTP GET in flight, finished by a later tick. The request's own Timeout
# and ReadWriteTimeout are ignored by GetResponseAsync, so the budget is kept
# here: 1.5 s from the start, then Abort. A reply that arrives after the abort
# is never read, because the slot is already gone.
function Start-LabGet([string]$url) {
    try {
        $req = [Net.HttpWebRequest]::Create($url)
        $req.Proxy = $null
        $req.Timeout = 1500
        $req.ReadWriteTimeout = 1500
        $task = $req.GetResponseAsync()
        return @{ Req = $req; Task = $task; At = (Get-Date); Text = "" }
    } catch { return $null }
}

function Complete-LabGet($slot) {
    # "waiting": still inside its budget. "ok": Text holds the body.
    # "failed" or "timeout": the slot is dead and the caller counts one failure.
    if (-not $slot) { return "failed" }
    if (-not $slot.Task.IsCompleted) {
        if (((Get-Date) - $slot.At).TotalSeconds -lt 1.5) { return "waiting" }
        try { $slot.Req.Abort() } catch { }
        return "timeout"
    }
    $resp = $null
    try {
        $resp = $slot.Task.Result
        $sr = New-Object IO.StreamReader($resp.GetResponseStream())
        $slot.Text = $sr.ReadToEnd()
        $sr.Close()
        return "ok"
    } catch {
        return "failed"
    } finally {
        if ($resp) { try { $resp.Close() } catch { } }
    }
}

function Update-Live {
    $now = Get-Date
    $info = Get-ServerInfoCached
    if (-not $info.Running) {
        $script:Live = $null
        $script:LiveReq = $null
        $script:HealthReq = $null
        $script:LiveFail = 0
        $script:LiveWaiting = $false
        $script:RunError = ""
        $script:EngineHealthAt = [datetime]::MinValue
        return
    }

    $tick = Get-LabTick
    # A tick change takes effect on this poll. The poll timer starts again from
    # now, and the sample ring restarts so one average never mixes two cadences.
    if ($null -eq $script:RateTick -or [int]$script:RateTick -ne [int]$tick) {
        $script:RateTick = [int]$tick
        $script:LiveAt = [datetime]::MinValue
    }
    # A new run owns a new log. The key includes the server process start time,
    # so a second run of the same launcher is a new run and never inherits old
    # log lines. The tail starts at offset zero, so its first read takes the
    # file once and never repeats a line.
    $key = "$($info.Id)|$($info.Port)|$($info.Model)|$($info.Start)"
    if ("$($script:RunKey)" -ne $key) {
        $script:RunKey = $key
        $script:RunTail = @{ File = ""; Len = [long]0; Rest = ""; Lines = @() }
        $script:LiveFail = 0
        $script:LiveWaiting = $false
        # A new run has a new log: the parsed answers must start from nothing.
        $script:RunStateCache = $null
        $script:LastRequestCache = $null
        $script:LastSummaryCache = $null
        $script:LiveNowCache = $null
    }

    # Finish or abandon the request in flight. The keyboard is never blocked
    # waiting for /metrics: a busy engine answers when it can, and one that
    # never answers loses its slot after 1.5 s and is tried again next tick.
    if ($script:LiveReq) {
        $state = Complete-LabGet $script:LiveReq
        if ($state -eq "ok") {
            $slot = $script:LiveReq
            $script:LiveReq = $null
            try {
                $mt = $slot.Text | ConvertFrom-Json
                $script:Live = $mt
                $tok = 0.0
                try { $tok = [double]$mt.live.tok_s } catch { }
                if ($tok -gt 0) {
                    $script:HistTok += $tok
                    if ($script:HistTok.Count -gt 60) { $script:HistTok = @($script:HistTok | Select-Object -Last 60) }
                }
                $gpu = 0.0
                try { $gpu = [double]$mt.hardware.gpu_util } catch { }
                $script:HistGpu += $gpu
                if ($script:HistGpu.Count -gt 60) { $script:HistGpu = @($script:HistGpu | Select-Object -Last 60) }
                $script:LiveFail = 0
                $script:LiveWaiting = $false
            } catch {
                $script:LiveFail = 1 + [int]$script:LiveFail
                if ($script:LiveFail -ge 3) { $script:LiveWaiting = $true }
            }
        } elseif ($state -eq "waiting") {
            # Still inside its budget. The loop keeps moving.
        } else {
            # Timeout or fault: drop the slot and count it. Polling never stops.
            $script:LiveReq = $null
            $script:LiveFail = 1 + [int]$script:LiveFail
            if ($script:LiveFail -ge 3) { $script:LiveWaiting = $true }
        }
    }

    if (($now - $script:LiveAt).TotalSeconds -lt $tick) { return }
    $script:LiveAt = $now

    # /health answers the one question the process scan cannot: is the engine
    # loaded? A live server with a dead engine reads loaded=false.
    if ($script:HealthReq) {
        $hs = Complete-LabGet $script:HealthReq
        if ($hs -eq "ok") {
            $slot = $script:HealthReq
            $script:HealthReq = $null
            try {
                $h = $slot.Text | ConvertFrom-Json
                $info.Loaded = [bool]$h.loaded
            } catch { }
        } elseif ($hs -eq "waiting") {
            # keep it
        } else {
            $script:HealthReq = $null
        }
    }
    if (-not $script:HealthReq -and ($now - $script:EngineHealthAt).TotalSeconds -ge 2) {
        $script:EngineHealthAt = $now
        $script:HealthReq = Start-LabGet ("http://127.0.0.1:" + $info.Port + "/health")
    }

    # The newest engine error from the run's own log, for the stopped state.
    $script:RunError = Get-NewestEngineError $script:RunTail.Lines

    if (-not $script:LiveReq) {
        $script:LiveReq = Start-LabGet ("http://127.0.0.1:" + $info.Port + "/metrics")
    }
}

if ($null -eq $script:LiveFail) { $script:LiveFail = 0 }
if ($null -eq $script:LiveWaiting) { $script:LiveWaiting = $false }
if ($null -eq $script:RunError) { $script:RunError = "" }
if ($null -eq $script:EngineHealthAt) { $script:EngineHealthAt = [datetime]::MinValue }

