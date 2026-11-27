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
    if ($profile -and -not $have.ContainsKey("--expert-profile")) { $ea += @("--expert-profile", $profile) }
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
    $cfg = [ordered]@{
        exe          = $script:Engine
        launcher_id  = $m.id
        args         = $eargs
        cwd          = $Root
        tokenizer    = $tokenizer
        model_name   = $m.name
        display_name = $m.title
        log          = (Join-Path $Logs ($m.id + ".engine.log"))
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
