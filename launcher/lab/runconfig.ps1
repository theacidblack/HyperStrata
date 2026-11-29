# HyperStrata lab - the run config the server is started with.


function Get-RunConfigPath($m) {
    $dir = Join-Path $LabHome "run"
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    return (Join-Path $dir ($m.id + ".json"))
}


function New-RunConfig($m, $tokenizer, $profile, $out) {
    $dir = Split-Path -Parent $out
    if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    # The pin list is the Settings choice, or the default last-N cores when no
    # settings file exists.  Cores mode pins one primary thread per chosen
    # physical core, never an SMT sibling.  Threads mode pins the chosen logical
    # processors, siblings included.  Measured 2026-11-26, same binary and
    # 2,886-token prompt, prefill: 6 threads 444.7 and 549.7 (two runs), 8
    # threads 561.5, 11 threads 563.6, 16 threads 561.7.  Six threads cost a few
    # percent on average; one early 263.8 reading was an outlier, not a thread
    # cliff.  An explicit row value still wins for --threads; the pin list always
    # comes from Settings.
    $lab = Get-LabSettings
    $pinned = ($lab.Available -ne $false)
    $isThreads = ($pinned -and ("$($lab.Mode)" -eq "threads"))
    if (-not $pinned) {
        $pin = @()
    } elseif ($isThreads) {
        $pin = @($lab.Threads | Sort-Object)
    } else {
        $pin = @($lab.Cores | Sort-Object)
    }
    $argsMap = Convert-ArgsToMap $m
    if ($null -eq $argsMap -or $argsMap.Count -eq 0) { [void](Initialize-ModelArgs $m); $argsMap = Convert-ArgsToMap $m }
    if ($null -eq $argsMap) { $argsMap = [ordered]@{} }
    # The per-model KV-whole switch is written from its field, so an older row
    # that never carried the key still runs the value the editor shows. A row
    # with no field falls back to the args value, then to off.
    $kvWhole = "off"
    $kvField = Get-RowField $m "kv_whole"
    if ($null -ne $kvField) {
        if (Test-RowOn $kvField) { $kvWhole = "on" }
    } elseif ($argsMap.Contains("--kv-whole") -and "$($argsMap["--kv-whole"])" -eq "on") {
        $kvWhole = "on"
    }
    $argsMap["--kv-whole"] = $kvWhole
    # The KV-rotate switch is written the same way: the field is what the editor
    # shows and what the next run uses, so an older row that never carried the
    # key still runs the value on screen, and a stale args value is replaced.
    $kvRotate = "off"
    $rotField = Get-RowField $m "kv_rotate"
    if ($null -ne $rotField) {
        if (Test-RowOn $rotField) { $kvRotate = "on" }
    } elseif ($argsMap.Contains("--kv-rotate") -and "$($argsMap["--kv-rotate"])" -eq "on") {
        $kvRotate = "on"
    }
    $argsMap["--kv-rotate"] = $kvRotate
    Set-ModelArgs $m $argsMap
    $threads = ""
    if ($null -ne $argsMap -and $argsMap.Contains("--threads")) { $threads = "$($argsMap["--threads"])" }
    if (-not $threads) { $threads = "$($m.threads)" }
    if (-not $threads -or $threads -eq "auto") {
        if ($pin.Count -gt 0) {
            $threads = "$($pin.Count)"
        } else {
            # Pinning unavailable: plain --threads, same 80% / 2-core rule.
            $specs = Get-SpecsCached
            $cores = [int]$specs.Cores
            $threads = "$([Math]::Max(1, [Math]::Min([int][Math]::Floor($cores * 0.8), $cores - 2)))"
        }
    } elseif ($pin.Count -gt 0 -and $threads -match '^\d+$' -and [int]$threads -gt $pin.Count) {
        # An explicit thread count never exceeds the cores the run may use.
        $threads = "$($pin.Count)"
    }
    # The model's args map is the whole launcher configuration. It is already in
    # registry order; --threads is stored as "auto" and resolved here. The pin
    # list comes from Settings, not the model, so it is appended after the map
    # and never duplicated. --model always comes first.
    $ea = @(Get-ModelEngineArgs $m)
    $have = @{}
    foreach ($x in $ea) { if ("$x".StartsWith("--")) { $have["$x"] = $true } }
    $ti = -1
    for ($i = 0; $i -lt ($ea.Count - 1); $i++) { if ("$($ea[$i])" -eq "--threads") { $ti = $i; break } }
    if ($ti -ge 0) { $ea[$ti + 1] = $threads } else { $ea += @("--threads", $threads) }
    if ($pin.Count -gt 0) {
        $pflag = "--cpu-cores"
        if ($isThreads) { $pflag = "--cpu-threads" }
        $spec = ($pin -join ",")
        # A bare number reads as a count to the engine (the last N cores) and as
        # one index to the server. One core above 0 is written as a range, which
        # both read as that core.
        if (-not $isThreads -and $pin.Count -eq 1 -and [int]$pin[0] -gt 0) {
            $spec = "$($pin[0])-$($pin[0])"
        }
        if (-not $have.ContainsKey($pflag)) { $ea += @($pflag, $spec) }
    }
    # A missing profile file is normal: the engine creates it on its first
    # save. The folder is made best effort here too, so a config written by a
    # caller other than Launch-Task still names a folder that can exist.
    if ($profile) {
        $pdir = Split-Path -Parent $profile
        if ($pdir -and -not (Test-Path -LiteralPath $pdir)) {
            try { New-Item -ItemType Directory -Path $pdir -Force -ErrorAction Stop | Out-Null } catch { }
        }
    }
    # The per-model pack path is authoritative. A stale row value from an older
    # lab is replaced, never appended twice, so the config and the PROFILE line
    # on the Launchers page always name the same file.
    if ($profile) {
        $pi = -1
        for ($i = 0; $i -lt $ea.Count; $i++) { if ("$($ea[$i])" -eq "--expert-profile") { $pi = $i; break } }
        if ($pi -ge 0 -and ($pi + 1) -lt $ea.Count) { $ea[$pi + 1] = $profile }
        elseif ($pi -ge 0) { $ea += $profile }
        else { $ea += @("--expert-profile", $profile) }
    }
    $eargs = @("--model", $m.gguf) + $ea
    # Sampling comes from the same map the argv is built from, so one launcher
    # cannot carry two configurations. A blank args value falls back to the
    # legacy field, which is the display twin.
    $sTemp = "$($m.temp)"
    if ($null -ne $argsMap -and $argsMap.Contains("--temperature") -and "$($argsMap["--temperature"])" -ne "") { $sTemp = "$($argsMap["--temperature"])" }
    $sTopK = "$($m.top_k)"
    if ($null -ne $argsMap -and $argsMap.Contains("--top-k") -and "$($argsMap["--top-k"])" -ne "") { $sTopK = "$($argsMap["--top-k"])" }
    $sTopP = "$($m.top_p)"
    if ($null -ne $argsMap -and $argsMap.Contains("--top-p") -and "$($argsMap["--top-p"])" -ne "") { $sTopP = "$($argsMap["--top-p"])" }
    $sMinP = "$($m.min_p)"
    if ($null -ne $argsMap -and $argsMap.Contains("--min-p") -and "$($argsMap["--min-p"])" -ne "") { $sMinP = "$($argsMap["--min-p"])" }
    # The engine log goes wherever this run's logs go: the lab's logs folder
    # when run logs are on, the temp run folder when they are off.
    $logDir = Get-RunLogDir
    if (-not (Test-Path -LiteralPath $logDir)) {
        try { New-Item -ItemType Directory -Path $logDir -Force -ErrorAction Stop | Out-Null } catch { }
    }
    $cfg = [ordered]@{
        exe          = $script:Engine
        launcher_id  = $m.id
        args         = $eargs
        cwd          = $Root
        tokenizer    = $tokenizer
        model_name   = $m.name
        display_name = $m.title
        log          = (Get-EngineLogFile $m.id)
        port         = [int]$m.port
        # The lab is the window. A page that opened on every launch covered it.
        # The key also overrides --open from an older launcher (server.py reads
        # it), so no run can open a browser by accident.
        open_browser = $false
        sampling     = [ordered]@{
            temperature      = [double]$sTemp
            top_p            = [double]$sTopP
            top_k            = [int]$sTopK
            min_p            = [double]$sMinP
            presence_penalty = [double]$m.presence
        }
    }
    # This engine reads --expert-profile and writes it on a clean exit. It has no
    # --expert-profile-save flag, so the server must not add one.
    if ($m.arch) { $cfg.arch = $m.arch }
    # The record Qwen build ran the prompt through the chunked GDN MMA path; without
    # this the prefill takes the slower generic kernel. Decode is unchanged.
    $archRow = Get-ArchRow "$($m.family)"
    if ($archRow -and $archRow.GdnMma) {
        $cfg.env = [ordered]@{ STRATA_GDN_MMA = "1" }
    }
    # Only a family whose chat template has the switch can keep an earlier
    # turn's thinking. The server reads "preserve_thinking" from the config and
    # defaults it off, so the key is written only when the launcher asks for it.
    # Only a family whose chat template has the switch can keep an earlier
    # turn's thinking. The server reads "preserve_thinking" from the config and
    # defaults it off, so the key is written when the arch keeps it and the row
    # has not turned it off. Flint's template replays reasoning_content, and
    # dropping it costs multi-turn coherence.
    if ($archRow -and $archRow.PreserveThinking) {
        $keepThinking = Get-RowField $m "preserve_thinking"
        if ($null -eq $keepThinking -or (Test-RowOn $keepThinking)) {
            $cfg.preserve_thinking = $true
        }
    }
    # A family with a long thinking budget can repeat whole passages until the cap
    # ends it. The server looks for that every 512 tokens, but only when this key
    # is set. "stop" ends the reply there; "recover" would instead splice the
    # low-effort sentence, which only a template that carries it can use.
    $cfg.reasoning_loop_recovery = "stop"
    # A family that reasons for thousands of tokens before its first tool call
    # gets a ceiling here. The server reads it from the config; there is no
    # launcher field for it yet, so the arch row is the one place it is set.
    if ($archRow -and $archRow.ThinkingBudget) {
        $cfg.reasoning_budget_tokens = [int]$archRow.ThinkingBudget
    }
    if ($m.vision -and $m.mmproj -and (Test-ArchVision "$($m.arch)") -and (Test-Path $script:VisionExe)) {
        # The image encoder always runs on the CPU, in RAM, never on the GPU: no "gpu" key is written.
        $cfg.vision = [ordered]@{
            exe     = $script:VisionExe
            mmproj  = $m.mmproj
            model   = $m.gguf
            elastic = $true
        }
    }
    Write-TextFileAtomic $out ($cfg | ConvertTo-Json -Depth 8)
}


# --- expert profile, read only ---------------------------------------------
#
# The engine owns this file. The lab never writes, truncates or deletes it: it
# reads the file's own size and time, the first header lines, and the newest
# profile line in the run's engine log. A missing file is a normal first run.

function Format-ProfileSize([long]$bytes) {
    $c = [Globalization.CultureInfo]::InvariantCulture
    if ($bytes -ge 1048576) { return (([Math]::Round($bytes / 1048576.0, 1)).ToString("0.0", $c) + " MiB") }
    if ($bytes -ge 1024) { return (([Math]::Round($bytes / 1024.0, 1)).ToString("0.0", $c) + " KiB") }
    return ("$bytes" + " bytes")
}


function Format-ProfileAge([datetime]$t) {
    if ($t -eq [datetime]::MinValue) { return "" }
    $d = (Get-Date) - $t
    if ($d.TotalSeconds -lt 0) { $d = [TimeSpan]::Zero }
    if ($d.TotalMinutes -lt 1) { return "just now" }
    if ($d.TotalHours -lt 1) { return ([int][Math]::Floor($d.TotalMinutes)).ToString() + " min ago" }
    if ($d.TotalDays -lt 1) { return ([int][Math]::Floor($d.TotalHours)).ToString() + " h ago" }
    return ([int][Math]::Floor($d.TotalDays)).ToString() + " d ago"
}


# Read only the binding lines at the top of the profile: model-bytes and
# model-sample. The body is never parsed here; the Heat Map owns that. The scan
# stops at the first body header (a line starting "layer ") or after 24 lines.
function Read-ProfileHeader($info) {
    if (-not $info -or -not $info.Exists) { return $info }
    $fs = $null
    try {
        $fs = [IO.File]::Open("$($info.Path)", [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        $n = [int][Math]::Min([long]4096, [long]$fs.Length)
        if ($n -le 0) { return $info }
        $buf = New-Object byte[] $n
        $read = $fs.Read($buf, 0, $n)
        if ($read -le 0) { return $info }
        $txt = [Text.Encoding]::UTF8.GetString($buf, 0, $read)
        $seen = 0
        foreach ($line in @($txt -split "`n")) {
            $t = "$line".Trim()
            if (-not $t) { continue }
            $seen++
            if ($seen -gt 24) { break }
            $low = $t.ToLowerInvariant()
            if ($low.StartsWith("model-bytes")) {
                $v = $t.Substring(11).Trim()
                $b = [long]0
                if ([long]::TryParse($v, [ref]$b) -and $b -gt 0) {
                    $info.ModelBytes = $b
                    $info.HasHeader = $true
                }
            } elseif ($low.StartsWith("layer ")) { break }
        }
    } catch {
    } finally {
        if ($fs) { $fs.Close() }
    }
    return $info
}


# Everything the page shows about one model's profile. GgufKnown and GgufBytes
# let the page compare the profile's binding with the file on disk. A profile
# from format 1 has no model-bytes line: HasHeader stays false, and the page
# makes no claim about which model it belongs to.
function Get-ExpertProfileInfo($m) {
    $path = ""
    if ($m) { $path = Get-ExpertProfilePath $m }
    $info = [pscustomobject]@{
        Path = $path; Exists = $false; Length = [long]0
        Modified = [datetime]::MinValue; ModelBytes = [long]0
        HasHeader = $false; DifferentModel = $false
        GgufBytes = [long]0; GgufKnown = $false
    }
    if (-not $path) { return $info }
    if ($m -and "$($m.gguf)") {
        try {
            $gi = Get-Item -LiteralPath "$($m.gguf)" -ErrorAction Stop
            $info.GgufBytes = [long]$gi.Length
            $info.GgufKnown = $true
        } catch { }
    }
    try {
        $fi = New-Object System.IO.FileInfo $path
        if ($fi.Exists) {
            $info.Exists = $true
            $info.Length = [long]$fi.Length
            $info.Modified = $fi.LastWriteTime
            Read-ProfileHeader $info | Out-Null
            if ($info.HasHeader -and $info.GgufKnown -and $info.ModelBytes -gt 0) {
                $info.DifferentModel = ($info.ModelBytes -ne $info.GgufBytes)
            }
        }
    } catch { }
    return $info
}


# One engine line becomes one fact: matched, mismatch, cold or unreadable. An
# empty answer means the line says nothing about the profile, so the page does
# not invent a verdict. A mismatch is tested before a match, because the word
# "mismatch" contains "match".
function Get-ProfileLineKind([string]$line) {
    if (-not $line) { return "" }
    $low = "$line".ToLowerInvariant()
    if ($low.IndexOf("profile") -lt 0) { return "" }
    if ($low -match 'profile.*(mismatch|unmatched|does not match|did not match|no match|not match|not matched|other build|another build|other model|another model|different model|identity (changed|differs))') { return "mismatch" }
    if ($low -match 'profile.*(unreadable|cannot be read|could not be read|partial|truncated|ignored)') { return "unreadable" }
    if ($low -match 'profile.*(cold start|no seed|empty)') { return "cold" }
    if ($low -match 'profile.*(match|matched|bound|identity (ok|match))') { return "matched" }
    return ""
}


$script:ProfileRunCache = @{ Key = ""; Value = $null }

# The newest profile line in this model's engine log, which is append only and
# therefore holds every run in order. Only the last 64 KiB is read, so a log
# that has grown for hours costs nothing. No file, or an empty one, is "no run
# yet"; a log with no profile line says so instead of a made-up answer.
function Get-ProfileRunState($m) {
    $off = @{ Text = "no run yet"; Col = $script:Muted }
    if (-not $m) { return $off }
    $id = "$($m.id)"
    if (-not $id) { return $off }
    $file = Get-EngineLogFile $id
    $len = [long]0
    $key = "missing|$file"
    try {
        $fi = New-Object System.IO.FileInfo $file
        if ($fi.Exists) {
            $len = [long]$fi.Length
            $key = "$file|$len|$($fi.LastWriteTimeUtc.Ticks)"
        }
    } catch { }
    if ($script:ProfileRunCache.Key -eq $key -and $null -ne $script:ProfileRunCache.Value) {
        return $script:ProfileRunCache.Value
    }
    $kind = ""
    if ($len -gt 0) {
        $fs = $null
        try {
            $fs = [IO.File]::Open($file, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
            $n = [int][Math]::Min([long]65536, $len)
            [void]$fs.Seek(($len - $n), [IO.SeekOrigin]::Begin)
            $buf = New-Object byte[] $n
            $read = $fs.Read($buf, 0, $n)
            if ($read -gt 0) {
                $txt = [Text.Encoding]::UTF8.GetString($buf, 0, $read)
                $lines = @($txt -split "`n")
                # A seek can land mid line: the first fragment is not a line.
                $start = 0
                if ($n -lt $len) { $start = 1 }
                for ($i = $lines.Count - 1; $i -ge $start; $i--) {
                    $k = Get-ProfileLineKind "$($lines[$i])"
                    if ($k) { $kind = $k; break }
                }
            }
        } catch {
        } finally {
            if ($fs) { $fs.Close() }
        }
    }
    $result = $off
    if ($len -gt 0) {
        if ($kind -eq "matched") { $result = @{ Text = "matched"; Col = $script:Ok } }
        elseif ($kind -eq "mismatch") { $result = @{ Text = "another build, ignored"; Col = $script:Warn } }
        elseif ($kind -eq "unreadable") { $result = @{ Text = "not readable, cold start"; Col = $script:Warn } }
        elseif ($kind -eq "cold") { $result = @{ Text = "cold start"; Col = $script:Muted } }
        else { $result = @{ Text = "the log has no profile line"; Col = $script:Muted } }
    }
    $script:ProfileRunCache = @{ Key = $key; Value = $result }
    return $result
}


# SelfTest: the path, the header read and the line classifier. No real pack is
# touched; the fixtures live in %TEMP% and are removed again.
function Show-ProfileCheck {
    function CheckP([string]$what, [bool]$ok) {
        $script:ProfileChecks = 1 + [int]$script:ProfileChecks
        if (-not $ok) { Write-Host ("FAIL " + $what); $script:ProfileBad = 1 + [int]$script:ProfileBad }
    }
    $script:ProfileChecks = 0
    $script:ProfileBad = 0

    $row = [pscustomobject]@{ id = "profile-check"; gguf = "" }
    $path = Get-ExpertProfilePath $row
    CheckP "the profile path is packs\<model>\expert-profile.txt" ($path -eq (Join-Path (Get-PacksRoot) "profile-check\expert-profile.txt"))

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("hyper-profile-" + [Guid]::NewGuid().ToString("N") + ".txt")
    $gguf = Join-Path ([IO.Path]::GetTempPath()) ("hyper-profile-" + [Guid]::NewGuid().ToString("N") + ".gguf")
    try {
        $body = @(
            "strata-expert-profile 2",
            "model-bytes 4096",
            "model-arch flint",
            "model-sample " + ("a" * 64),
            "saved 1700000000",
            "layer expert used hot",
            "0 0 12 3",
            "0 1 7 1"
        )
        Set-Content -LiteralPath $tmp -Value $body -Encoding ASCII
        [IO.File]::WriteAllBytes($gguf, (New-Object byte[] 4096))
        # The fixture is read directly: Get-ExpertProfileInfo resolves the real
        # pack path, and a test must not look inside the owner's folder.
        $info = [pscustomobject]@{
            Path = $tmp; Exists = $true; Length = [long]0
            Modified = [datetime]::MinValue; ModelBytes = [long]0
            HasHeader = $false; DifferentModel = $false
            GgufBytes = [long]4096; GgufKnown = $true
        }
        Read-ProfileHeader $info | Out-Null
        CheckP "the header returns model-bytes" ($info.HasHeader -and $info.ModelBytes -eq 4096)
        $info.DifferentModel = ($info.ModelBytes -ne $info.GgufBytes)
        CheckP "an equal model size is not another build" (-not $info.DifferentModel)
        $info.GgufBytes = [long]8192
        $info.DifferentModel = ($info.ModelBytes -ne $info.GgufBytes)
        CheckP "a different model size is another build" ($info.DifferentModel)

        CheckP "matched line reads matched" ((Get-ProfileLineKind "expert profile: identity matched, 120 slots from hot") -eq "matched")
        CheckP "mismatch line reads mismatch" ((Get-ProfileLineKind "expert profile mismatch: the file is for another build") -eq "mismatch")
        CheckP "cold line reads cold" ((Get-ProfileLineKind "expert profile: cold start, no seed") -eq "cold")
        CheckP "an unrelated line reads nothing" ((Get-ProfileLineKind "loaded in 7.2 s; 64 layers") -eq "")
    } catch {
        CheckP ("profile fixture error: " + $_.Exception.Message) $false
    } finally {
        foreach ($f in @($tmp, $gguf)) {
            try { if ($f -and (Test-Path -LiteralPath $f)) { Remove-Item -LiteralPath $f -Force } } catch { }
        }
    }
    Write-Host ("profile: " + $script:ProfileChecks + " checks, " + $script:ProfileBad + " failed")
    return ($script:ProfileBad -eq 0)
}
