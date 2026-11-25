# HyperStrata lab - one /metrics poll per second. No GPU calls from the lab.

function Get-RunLogPath($info) {
    if (-not $info -or -not $info.Running) { return "" }
    $id = ""
    foreach ($m in @($script:Cat.models)) {
        if ([int]$m.port -eq [int]$info.Port) { $id = "$($m.id)"; break }
    }
    if ($id) {
        $p = Join-Path $Logs ($id + ".log")
        if (Test-Path -LiteralPath $p) { return $p }
    }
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
    if (($now - $script:RunTailAt).TotalSeconds -lt 0.5) { return }
    $script:RunTailAt = $now
    $info = Get-ServerInfoCached
    if (-not $info.Running) { return }
    $path = Get-RunLogPath $info
    if ($path) { Read-RunTail $path }
}

function Get-PhaseColor($p) {
    if ($p -eq "done" -or $p -eq "ready") { return $script:Ok }
    if ($p -eq "error") { return $script:Bad }
    if ($p -eq "thinking" -or $p -eq "answering") { return $script:Accent2 }
    if ($p -eq "prefill" -or $p -eq "loading") { return $script:Accent }
    return $script:Muted
}

function Get-RunState($lines) {
    $st = @{ Phase = "starting"; Prefill = ""; PrefillRate = ""; Rate = ""; Tokens = ""; Drafts = ""; Cache = ""; Last = "" }
    $all = @($lines)
    if ($all.Count -eq 0) { $st.Phase = "idle"; return $st }
    $st.Last = "$($all[$all.Count - 1])"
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
        if (-not $rateSet -and $l -match '(thinking|answering):\s*(\d+) of .*?tokens,\s*([\d.]+) tok/s') {
            $st.Rate = "$($Matches[3])"
            $st.Tokens = "$($Matches[2])"
            $rateSet = $true
            if (-not $phaseSet) { $st.Phase = $Matches[1]; $phaseSet = $true }
            continue
        }
        if (-not $prefSet -and $l -match 'reading the prompt:\s*([\d,]+) of ([\d,]+) tokens') {
            $st.Prefill = (($Matches[1] -replace ',', '') + " / " + ($Matches[2] -replace ',', ''))
            $prefSet = $true
            if (-not $phaseSet) { $st.Phase = "prefill"; $phaseSet = $true }
            continue
        }
        if (-not $phaseSet -and $l -match 'ready:\s+http') { $st.Phase = "ready"; $phaseSet = $true; continue }
        if (-not $phaseSet -and $l -match 'loading the model|reading the model') { $st.Phase = "loading"; $phaseSet = $true; continue }
        if (-not $phaseSet -and $l -match '^\[hyper\] done:') { $st.Phase = "done"; $phaseSet = $true; continue }
        if (-not $phaseSet -and $l -match '(?i)fatal|error:|out of memory') { $st.Phase = "error"; $phaseSet = $true; continue }
    }
    return $st
}

function Update-Live {
    $now = Get-Date
    $info = Get-ServerInfoCached
    if (-not $info.Running) { $script:Live = $null; $script:LiveReq = $null; return }

    # One request in flight, finished by a later tick. The keyboard is never
    # blocked waiting for /metrics: a busy engine answers when it can.
    if ($script:LiveReq) {
        if (-not $script:LiveReq.IsCompleted) { return }
        $req = $script:LiveReq
        $script:LiveReq = $null
        try {
            $resp = $req.GetResponse()
            $sr = New-Object IO.StreamReader($resp.GetResponseStream())
            $txt = $sr.ReadToEnd()
            $sr.Close()
            $resp.Close()
            $mt = $txt | ConvertFrom-Json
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
            Add-RateSample
        } catch {
            $script:Live = $null
        }
        return
    }

    if (($now - $script:LiveAt).TotalSeconds -lt 1) { return }
    $script:LiveAt = $now
    try {
        $req = [Net.HttpWebRequest]::Create("http://127.0.0.1:" + $info.Port + "/metrics")
        $req.Proxy = $null
        $req.Timeout = 1500
        $req.ReadWriteTimeout = 1500
        $script:LiveReq = $req.GetResponseAsync()
    } catch {
        $script:LiveReq = $null
    }
}
