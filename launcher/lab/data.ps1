# HyperStrata lab - catalog, hardware, build settings, server state and discovery.

function Get-Heat($file) {
    $counts = @{}
    $layers = 0
    $experts = 0
    $total = [long]0
    if (-not $file -or -not (Test-Path $file)) { return @{ Counts = $counts; Layers = 0; Experts = 0; Total = 0 } }
    foreach ($line in Get-Content $file) {
        $p = $line -split '\s+'
        if ($p.Count -lt 3) { continue }
        $l = 0; $e = 0; $c = [long]0
        if (-not [int]::TryParse($p[0], [ref]$l)) { continue }
        if (-not [int]::TryParse($p[1], [ref]$e)) { continue }
        if (-not [long]::TryParse($p[2], [ref]$c)) { continue }
        if (-not $counts.ContainsKey($l)) { $counts[$l] = @{} }
        $counts[$l][$e] = $c
        if ($l + 1 -gt $layers) { $layers = $l + 1 }
        if ($e + 1 -gt $experts) { $experts = $e + 1 }
        $total += $c
    }
    return @{ Counts = $counts; Layers = $layers; Experts = $experts; Total = $total }
}

function Get-HeatColor($v) {
    $p = [math]::Min(1.0, [math]::Max(0.0, $v))
    if ($p -le 0.35) { $r = [int](180 * ($p / 0.35)); $g = [int](90 * ($p / 0.35)); $b = [int](10 * ($p / 0.35)) }
    elseif ($p -le 0.7) { $q = ($p - 0.35) / 0.35; $r = [int](180 + 60 * $q); $g = [int](90 + 110 * $q); $b = [int](10 + 20 * $q) }
    else { $q = ($p - 0.7) / 0.3; $r = [int](240 + 15 * $q); $g = [int](200 + 30 * $q); $b = [int](30 + 40 * $q) }
    return "$r;$g;$b"
}

function Read-JsonArray($path) {
    if (-not (Test-Path $path)) { return @() }
    try {
        $raw = Get-Content $path -Raw
        if ([string]::IsNullOrWhiteSpace($raw)) { return @() }
        $j = $raw | ConvertFrom-Json
        if ($null -eq $j) { return @() }
        if ($j.PSObject.Properties.Name -contains "models") { return @($j.models) }
        return @($j)
    } catch {
        return @()
    }
}

function Merge-Catalog($defaults, $user) {
    $byId = @{}
    foreach ($m in $defaults) { $byId[$m.id] = $m }
    foreach ($u in $user) {
        if ($byId.ContainsKey($u.id)) {
            $base = $byId[$u.id]
            foreach ($p in $u.PSObject.Properties) { $base | Add-Member -NotePropertyName $p.Name -NotePropertyValue $p.Value -Force }
            $byId[$u.id] = $base
        } else {
            $byId[$u.id] = $u
        }
    }
    $order = @()
    foreach ($m in $defaults) { if ($byId.ContainsKey($m.id)) { $order += $byId[$m.id]; [void]$byId.Remove($m.id) } }
    foreach ($k in $byId.Keys) { $order += $byId[$k] }
    return [ordered]@{ models = $order }
}

function Get-Catalog {
    if (-not (Test-Path $UserCatalog)) {
        $defaults = Read-JsonArray $CatalogDefaults
        $seed = [ordered]@{ models = @($defaults) }
        $seed | ConvertTo-Json -Depth 10 | Set-Content $UserCatalog -Encoding UTF8
        $script:FirstRun = $true
        return $seed
    }
    # The lab's copy is authoritative once seeded: a model removed in the lab stays removed.
    return [ordered]@{ models = @(Read-JsonArray $UserCatalog) }
}

function Save-Catalog($cat) {
    [ordered]@{ models = @($cat.models) } | ConvertTo-Json -Depth 10 | Set-Content $UserCatalog -Encoding UTF8
}

function Reload-Catalog {
    $script:Cat = Get-Catalog
    $script:ReadyAt = [datetime]::MinValue
}

function Get-RunConfigPath($m) {
    $dir = Join-Path $LabHome "run"
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    return (Join-Path $dir ($m.id + ".json"))
}

function Get-Specs {
    $gpu = $null; $cc = $null; $vendor = "none"
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $line = (& nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
        if ($line -and ($line -notmatch "not supported")) {
            $gpu = ($line -split ",")[0].Trim(); $cc = ($line -split ",")[1].Trim(); $vendor = "nvidia"
        }
        if (-not $gpu) {
            $gpu = (& nvidia-smi --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1)
            if ($gpu) { $gpu = $gpu.Trim(); $vendor = "nvidia" }
        }
    }
    if (-not $gpu) {
        $vc = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue |
              Where-Object { $_.Name -notmatch 'Basic|Remote|Microsoft' } | Select-Object -First 1
        if ($vc) {
            $gpu = $vc.Name
            if ($gpu -match 'AMD|Radeon') { $vendor = "amd" }
            elseif ($gpu -match 'Intel|Arc') { $vendor = "intel" }
            else { $vendor = "other" }
        }
    }
    if (-not $cc -and $gpu -and $vendor -eq "nvidia") {
        if ($gpu -match "RTX\s*50|B[0-9]{3}") { $cc = "12.0" }
        elseif ($gpu -match "RTX\s*40|L4[0-9]|A[0-9]{2}") { $cc = "8.9" }
        elseif ($gpu -match "RTX\s*30|A[0-9]{1,2}") { $cc = "8.6" }
        elseif ($gpu -match "RTX\s*20|T[0-9]{3}") { $cc = "7.5" }
    }
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
    $ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 0)
    $arch = ""
    switch ($cc) {
        "7.5" { $arch = "75" } "8.0" { $arch = "80" } "8.6" { $arch = "86" }
        "8.9" { $arch = "89" } "9.0" { $arch = "90" } "12.0" { $arch = "120" }
    }
    $recThreads = [math]::Max(1, [math]::Floor($cpu.NumberOfCores * 0.75))
    $archReal = $arch
    if ($arch) { $archReal = "$arch-real" }
    return [ordered]@{
        GPU = $gpu; CC = $cc; Arch = $arch; ArchReal = $archReal; Vendor = $vendor
        CPU = $cpu.Name.Trim(); Cores = $cpu.NumberOfCores; Threads = $cpu.NumberOfLogicalProcessors
        RAM = $ram; RecThreads = $recThreads
    }
}

function Get-SpecsCached {
    if (-not $script:Specs) { $script:Specs = Get-Specs }
    return $script:Specs
}

function Get-BuildConfig($specs) {
    if (Test-Path $BuildCfg) {
        try {
            $c = Get-Content $BuildCfg -Raw | ConvertFrom-Json
            return [ordered]@{ Arch = "$($c.arch)"; Jobs = "$($c.jobs)"; Dir = "$($c.dir)"; Vision = "$($c.vision)" }
        } catch { }
    }
    $jobs = [math]::Max(2, $specs.Cores - 1)
    $arch = $specs.ArchReal
    if (-not $arch) { $arch = $specs.Arch }
    return [ordered]@{ Arch = $arch; Jobs = "$jobs"; Dir = "build-hyper"; Vision = "1" }
}

function Get-TunedBuild($specs) {
    $arch = $specs.ArchReal
    if (-not $arch) { $arch = $specs.Arch }
    $jobs = [math]::Max(2, $specs.Cores - 1)
    return @{ Arch = $arch; Jobs = "$jobs" }
}

function Save-BuildConfig($b) {
    @{ arch = $b.Arch; jobs = $b.Jobs; dir = $b.Dir; vision = $b.Vision } |
        ConvertTo-Json | Set-Content $BuildCfg -Encoding UTF8
}

function Get-BuildCached {
    if (-not $script:Build) { $script:Build = Get-BuildConfig (Get-SpecsCached) }
    return $script:Build
}

function Get-BuildBlockers($specs) {
    $missing = @()
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { $missing += "cmake is not on PATH" }
    if ($specs.Vendor -ne "nvidia") {
        $missing += "no NVIDIA GPU: this engine runs CUDA only (found: " + $specs.GPU + ")"
    }
    if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) { $missing += "nvcc is not on PATH (install the CUDA Toolkit)" }
    return $missing
}

function Get-BuildArgs($b) {
    $abs = Join-Path $Root $b.Dir
    return @{
        Configure = @("-S", $Root, "-B", $abs, "-G", "Visual Studio 17 2022", "-A", "x64",
                      "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON",
                      "-DGGML_NATIVE=ON", "-DSTRATA_PORTABLE=OFF",
                      "-DCMAKE_CUDA_ARCHITECTURES=$($b.Arch)")
        Build = @("--build", $abs, "--config", "Release", "--target", "hyper", "--parallel", $b.Jobs)
        Exe = (Join-Path $abs "Release\hyper.exe")
        ExeAlt = (Join-Path $abs "hyper.exe")
        Dir = $abs
    }
}

function Get-PortState($port) {
    try {
        $c = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($c) { return [int]$c.OwningProcess }
    } catch { }
    return $null
}

function Get-ServerProcs {
    return @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -match 'serve[\\/]server\.py' })
}

function Get-RunningModel($port) {
    try {
        $h = Invoke-RestMethod -Uri ("http://127.0.0.1:" + $port + "/health") -TimeoutSec 1
        if ($h.model) { return "$($h.model)" }
        return "server up"
    } catch { return $null }
}

function Get-ServerInfo {
    $procs = Get-ServerProcs
    if ($procs.Count -eq 0) { return @{ Running = $false; Port = $null; Model = $null } }
    $port = 8080
    $mm = [regex]::Match($procs[0].CommandLine, '--port\s+(\d+)')
    if ($mm.Success) { $port = [int]$mm.Groups[1].Value }
    $model = Get-RunningModel $port
    if (-not $model) { $model = "starting" }
    return @{ Running = $true; Port = $port; Model = $model }
}

function Get-ServerInfoCached {
    # A process scan is a CIM query: at most one every 5 s.
    $age = ((Get-Date) - $script:ServerCache.At).TotalSeconds
    if ($script:ServerCache.Info -and $age -lt 5) { return $script:ServerCache.Info }
    $info = Get-ServerInfo
    $script:ServerCache = @{ At = (Get-Date); Info = $info }
    return $info
}

function Stop-Server($port) {
    $killed = 0
    foreach ($p in (Get-ServerProcs)) {
        if ($port -and $p.CommandLine -notmatch ("--port\s+" + $port + "(\s|$)")) { continue }
        & taskkill /PID $p.ProcessId /T /F 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { $killed++ }
    }
    if ($killed -eq 0 -and $port) {
        $procId = Get-PortState $port
        if ($procId) {
            $p = Get-CimInstance Win32_Process -Filter ("ProcessId=" + $procId) -ErrorAction SilentlyContinue
            if ($p -and $p.CommandLine -match 'serve[\\/]server\.py') {
                & taskkill /PID $procId /T /F 2>$null | Out-Null
                $killed++
            }
        }
    }
    $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
    return $killed
}

function Get-ReadyModels($cat) {
    return @($cat.models | Where-Object {
        (-not [string]::IsNullOrWhiteSpace($_.gguf)) -and (Test-Path $_.gguf)
    })
}

function Get-ReadyMap {
    $age = ((Get-Date) - $script:ReadyAt).TotalSeconds
    if ($age -lt 5) { return $script:ReadyMap }
    $map = @{}
    if ($script:Cat) {
        foreach ($m in @($script:Cat.models)) {
            $ok = $false
            if ($m.gguf -and (Test-Path "$($m.gguf)")) { $ok = $true }
            $map["$($m.id)"] = $ok
        }
    }
    $script:ReadyMap = $map
    $script:ReadyAt = Get-Date
    return $map
}

function Get-ModelProblem($m) {
    if (-not (Get-Command python -ErrorAction SilentlyContinue)) { return "Python 3 is not on PATH; the lab needs it to serve a model" }
    if ([string]::IsNullOrWhiteSpace($m.gguf)) { return "set the GGUF path first (Models tab)" }
    if (-not (Test-Path $m.gguf)) { return ("the model file does not exist: " + $m.gguf) }
    if ([int]$m.top_k -lt 1 -or [int]$m.top_k -gt 64) { return "top_k must be 1..64" }
    if ([double]$m.top_p -le 0 -or [double]$m.top_p -gt 1) { return "top_p must be above 0 and at most 1" }
    if ($m.family -eq "inkling2" -and $m.kv -ne "q4_0") { return "Inkling 2 uses q4_0 KV only" }
    if ($m.vision) {
        if ([string]::IsNullOrWhiteSpace($m.mmproj)) { return "vision is on, so the mmproj path is needed" }
        if (-not (Test-Path $m.mmproj)) { return ("the mmproj file does not exist: " + $m.mmproj) }
        if (-not (Test-Path $script:VisionExe)) { return "no picture encoder: build with vision on in the Build tab" }
    }
    return ""
}

function Get-SearchRoots {
    $roots = @()
    if ($env:HYPER_MODELS) { $roots += ($env:HYPER_MODELS -split ';') }
    $roots += @(
        (Join-Path $Root "models"),
        (Join-Path $env:USERPROFILE "Downloads"),
        (Join-Path $env:USERPROFILE "Desktop"),
        (Join-Path $env:USERPROFILE "Documents")
    )
    return @($roots | Where-Object { $_ -and (Test-Path $_) } | Select-Object -Unique)
}

function Get-FamilyGuess($name) {
    if ($name -match '(?i)inkling') { return "inkling2" }
    if ($name -match '(?i)flint') { return "flint" }
    if ($name -match '(?i)tiel') { return "tiel36" }
    if ($name -match '(?i)qwen3\.6|qwen36|kat-coder|kat-agent') { return "qwen36" }
    return ""
}

function Find-Ggufs([string[]]$Roots) {
    $scan = @(Get-SearchRoots)
    if ($Roots -and $Roots.Count -gt 0) { $scan = @($Roots) }
    $found = @()
    foreach ($r in $scan) {
        if (-not $r -or -not (Test-Path -LiteralPath $r)) { continue }
        $files = Get-ChildItem -LiteralPath $r -Recurse -Filter *.gguf -File -ErrorAction SilentlyContinue -Depth 3
        foreach ($f in $files) { $found += $f }
    }
    return @($found | Sort-Object FullName -Unique)
}

function Find-Mmproj($gguf) {
    $dir = Split-Path -Parent $gguf
    $c = @(Get-ChildItem $dir -Filter "*mmproj*.gguf" -File -ErrorAction SilentlyContinue)
    if ($c.Count -eq 1) { return $c[0].FullName }
    if ($c.Count -gt 1) {
        $base = (Split-Path -Leaf $gguf) -replace '(?i)(-UD-|-MTP-|\.gguf).*$', ''
        foreach ($x in $c) { if ($x.Name -match [regex]::Escape($base)) { return $x.FullName } }
        return $c[0].FullName
    }
    # Unsloth keeps the mmproj beside the model folder, not inside it.
    $parent = Split-Path -Parent $dir
    if (-not $parent -or -not (Test-Path -LiteralPath $parent)) { return "" }
    $pool = @(Get-ChildItem -LiteralPath $parent -Filter "*mmproj*.gguf" -File -ErrorAction SilentlyContinue)
    foreach ($sub in @(Get-ChildItem -LiteralPath $parent -Directory -ErrorAction SilentlyContinue)) {
        $pool += @(Get-ChildItem -LiteralPath $sub.FullName -Filter "*mmproj*.gguf" -File -ErrorAction SilentlyContinue)
    }
    if ($pool.Count -eq 0) { return "" }
    $tokens = @((Split-Path -Leaf $gguf).ToLowerInvariant() -split '[^a-z0-9.]+' |
        Where-Object { $_.Length -ge 3 -and $_ -notmatch '^(gguf|mtp|ud|q[0-9]|of)$' })
    $best = $null
    $bestScore = 0
    foreach ($x in $pool) {
        $n = $x.Name.ToLowerInvariant()
        $sc = 0
        foreach ($t in $tokens) { if ($n.Contains($t)) { $sc++ } }
        if ($sc -gt $bestScore) { $bestScore = $sc; $best = $x }
    }
    if ($best -and $bestScore -gt 0) { return $best.FullName }
    if ($pool.Count -eq 1) { return $pool[0].FullName }
    return ""
}

function Get-Discovered([string[]]$Roots) {
    $models = @()
    foreach ($f in (Find-Ggufs $Roots)) {
        if ($f.Name -match '(?i)dspark|^mmproj|mmproj-') { continue }
        if ($f.Name -match '(?i)-0000[0-9]-of-|\.part$') { continue }
        if ($f.Length -lt 200MB) { continue }
        $fam = Get-FamilyGuess $f.Name
        $models += [pscustomobject]@{
            Path = $f.FullName; Name = $f.Name; Family = $fam
            GB = [math]::Round($f.Length / 1GB, 2)
            Mmproj = (Find-Mmproj $f.FullName)
        }
    }
    return @($models | Sort-Object Family, Name)
}

function New-RunConfig($m, $tokenizer, $profile, $out) {
    $dir = Split-Path -Parent $out
    if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    # "auto": 70% of the logical CPUs, the same share the old engine chose. The vision
    # worker keeps about 6 of them, so a fixed 6 starved the expert copies.
    $threads = "$($m.threads)"
    if (-not $threads -or $threads -eq "auto") {
        $threads = "$([Math]::Max(2, [int][Math]::Round([Environment]::ProcessorCount * 0.7)))"
    }
    $eargs = @("--model", $m.gguf, "--max-context", "$($m.ctx)", "--threads", $threads,
               "--prompt-batch", "$($m.batch)", "--kv", $m.kv)
    if ($m.window)       { $eargs += @("--window", "$($m.window)") }
    if ($m.tail_skip)    { $eargs += @("--tail-skip", "$($m.tail_skip)") }
    if ($m.swaps)        { $eargs += @("--expert-swaps", "$($m.swaps)") }
    if ($m.vram_reserve) { $eargs += @("--vram-reserve-mib", "$($m.vram_reserve)") }
    if ($m.ram_experts)  { $eargs += @("--ram-experts-mib", "$($m.ram_experts)") }
    if ($profile)        { $eargs += @("--expert-profile", $profile) }
    if ($m.extra)        { $eargs += ($m.extra.Trim() -split '\s+') }
    $cfg = [ordered]@{
        exe          = $script:Engine
        args         = $eargs
        cwd          = $Root
        tokenizer    = $tokenizer
        model_name   = $m.name
        display_name = $m.title
        log          = (Join-Path $Logs ($m.id + ".log"))
        port         = [int]$m.port
        sampling     = [ordered]@{
            temperature      = [double]$m.temp
            top_p            = [double]$m.top_p
            top_k            = [int]$m.top_k
            min_p            = [double]$m.min_p
            presence_penalty = [double]$m.presence
        }
    }
    if ($m.arch) { $cfg.arch = $m.arch }
    # The record Qwen build ran the prompt through the chunked GDN MMA path; without
    # this the prefill takes the slower generic kernel. Decode is unchanged.
    if ($m.family -eq "qwen36" -or $m.family -eq "tiel36") {
        $cfg.env = [ordered]@{ STRATA_GDN_MMA = "1" }
    }
    if ($m.vision -and $m.mmproj -and (Test-Path $script:VisionExe)) {
        $cfg.vision = [ordered]@{
            exe     = $script:VisionExe
            mmproj  = $m.mmproj
            model   = $m.gguf
            gpu     = $false
            elastic = $true
        }
    }
    $cfg | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $out -Encoding UTF8
}
