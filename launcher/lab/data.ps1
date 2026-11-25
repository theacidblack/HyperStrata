function Select-FileDialog([string]$start, [string]$filter, [string]$title) {
    try {
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        $d = New-Object System.Windows.Forms.OpenFileDialog
        $d.Title = $title
        $d.Filter = $filter
        $d.CheckFileExists = $true
        $d.RestoreDirectory = $true
        if ($start) {
            $dir = Split-Path -Parent $start
            if ($dir -and (Test-Path -LiteralPath $dir)) { $d.InitialDirectory = $dir }
        }
        if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { return $d.FileName }
    } catch { }
    return ""
}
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

function Read-JsonArray($path) {    if (-not (Test-Path $path)) { return @() }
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
    # The shipped rows are presets, never models. A fresh lab starts with an
    # empty list: nothing appears until a file exists for it.
    if (-not (Test-Path $UserCatalog)) {
        Set-Content $UserCatalog '{"models":[]}' -Encoding UTF8
        $script:FirstRun = $true
        return [ordered]@{ models = @() }
    }
    $models = @(Read-JsonArray $UserCatalog)
    # A preset id with no file is a leftover seed from an older build. Drop it,
    # but keep a row the user made in the editor, which has its own id.
    $preset = @{}
    foreach ($t in @(Read-JsonArray $CatalogDefaults)) {
        if ($t.id) { $preset["$($t.id)".ToLowerInvariant()] = $true }
    }
    $keep = @($models | Where-Object { $_.gguf -or -not $preset.ContainsKey("$($_.id)".ToLowerInvariant()) })
    if ($keep.Count -ne $models.Count) {
        $tmp = [ordered]@{ models = @($keep) } | ConvertTo-Json -Depth 10
        Set-Content $UserCatalog $tmp -Encoding UTF8
    }
    return [ordered]@{ models = @($keep) }
}

function Save-Catalog($cat) {
    [ordered]@{ models = @($cat.models) } | ConvertTo-Json -Depth 10 | Set-Content $UserCatalog -Encoding UTF8
}

# One row per file the engine can actually run, using the arch from that file's
# own header. Presets are templates, never rows: nothing is listed until a file
# exists for it.
function Sync-CatalogFromFiles($files) {
    if (-not $script:Cat) { Reload-Catalog }
    $tpl = @(Read-JsonArray $CatalogDefaults)
    $byArch = @{}
    foreach ($t in $tpl) {
        $a = "$($t.arch)"
        if ($a -and -not $byArch.ContainsKey($a)) { $byArch[$a] = $t }
    }
    # Rows without a file are presets, not models: drop them at scan time.
    $models = @($script:Cat.models | Where-Object { $_.gguf -and (Test-Path -LiteralPath $_.gguf) })
    $have = @{}
    foreach ($m in $models) { if ($m.gguf) { $have["$($m.gguf)".ToLowerInvariant()] = $true } }
    foreach ($f in @($files)) {
        $a = "$($f.Arch)"
        if ($a -notin @("qwen35moe", "clover_moe", "flint", "inkling2", "inkling2_loop")) { continue }
        $tplm = $null
        if ($byArch.ContainsKey($a)) { $tplm = $byArch[$a] }
        else {
            $famWanted = "qwen36"
            if ($a -eq "flint") { $famWanted = "flint" }
            if ($a -like "inkling2*") { $famWanted = "inkling2" }
            $tplm = @($tpl | Where-Object { $_.family -eq $famWanted })[0]
            if (-not $tplm) { $tplm = $tpl[0] }
        }
        if (-not $tplm) { continue }
        $key = "$($f.Path)".ToLowerInvariant()
        if ($have.ContainsKey($key)) { continue }
        $m = $tplm.PSObject.Copy()
        $leaf = [IO.Path]::GetFileNameWithoutExtension($f.Name)
        $m.id = $a + "-" + ([Math]::Abs($leaf.GetHashCode()).ToString("x8"))
        $m.name = $leaf
        $m.title = $leaf
        $m.family = "qwen36"
        if ($a -eq "flint") { $m.family = "flint" }
        if ($a -eq "inkling2" -or $a -eq "inkling2_loop") { $m.family = "inkling2" }
        $m.arch = $a
        $dp = Get-DefaultPreset "$($m.family)"
        if ($dp) { Apply-Preset $m $dp }
        $m.gguf = $f.Path
        $m.mmproj = ""
        $m.vision = $false
        if ($f.Mmproj) { $m.mmproj = $f.Mmproj; $m.vision = $true }
        $models += $m
        $have[$key] = $true
    }
    return @($models)
}

# Presets are the tuning half of a launcher: context, sampling, batch, cache.
# They are read from presets.json and keyed by family, so a new file and a new
# hand-made row both get the same choices. The file path, name, title, arch and
# port are never part of a preset.
function Get-PresetFile {
    if ($PresetsDefaults) { return $PresetsDefaults }
    if ($CatalogDefaults) { return (Join-Path (Split-Path -Parent $CatalogDefaults) "presets.json") }
    return ""
}

function Get-PresetList([string]$family) {
    $file = Get-PresetFile
    if (-not $file) { return @() }
    $all = @(Read-JsonArray $file)
    if (-not $family) { return @() }
    return @($all | Where-Object { "$($_.family)" -eq $family })
}

function Get-DefaultPreset([string]$family) {
    $list = @(Get-PresetList $family)
    if ($list.Count -eq 0) { return $null }
    return $list[0]
}

function Apply-Preset($m, $p) {
    if (-not $m -or -not $p) { return }
    foreach ($pr in $p.fields.PSObject.Properties) {
        $m | Add-Member -NotePropertyName $pr.Name -NotePropertyValue $pr.Value -Force
    }
    $m | Add-Member -NotePropertyName "preset" -NotePropertyValue "$($p.name)" -Force
}

function Get-RunningLauncher {
    $si = Get-ServerInfoCached
    if (-not $si -or -not $si.Running) { return $null }
    foreach ($m in @($script:Cat.models)) {
        if ([int]$m.port -eq [int]$si.Port) { return $m }
    }
    return $null
}

function Get-EngineFlags {
    # The engine's own usage text is the list of flags it takes. Cached by exe
    # mtime, so a launch cannot pass a flag this engine build does not know.
    $key = ""
    try {
        $fi = Get-Item -LiteralPath $script:Engine
        $key = "$($fi.Length)|$($fi.LastWriteTimeUtc.Ticks)"
    } catch { return @{} }
    if ($script:EngineFlagCache -and $script:EngineFlagCache.Key -eq $key) { return $script:EngineFlagCache.Flags }
    $flags = @{}
    try {
        $txt = (& $script:Engine --help 2>&1 | Out-String)
        foreach ($m in [regex]::Matches($txt, '(--[a-z0-9-]+)')) { $flags[$m.Groups[1].Value] = $true }
    } catch { }
    $script:EngineFlagCache = @{ Key = $key; Flags = $flags }
    return $flags
}

function Get-UnknownEngineArgs($list) {
    $known = Get-EngineFlags
    if ($known.Count -eq 0) { return @() }
    return @(@($list) | Where-Object { "$_".StartsWith('--') -and -not $known.ContainsKey("$_") })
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
    # Only python runs the server. Filtering in WMI beats scanning every process.
    return @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -match 'serve[\\/]server\.py' })
}

function Get-ServerInfo {
    $procs = Get-ServerProcs
    if ($procs.Count -eq 0) { return @{ Running = $false; Port = $null; Model = $null } }
    $port = 8080
    $mm = [regex]::Match($procs[0].CommandLine, '--port\s+(\d+)')
    if ($mm.Success) { $port = [int]$mm.Groups[1].Value }
    $model = $null
    foreach ($m in @($script:Cat.models)) {
        if ([int]$m.port -eq $port) { $model = "$($m.title)"; break }
    }
    if (-not $model) { $model = "server" }
    return @{ Running = $true; Port = $port; Model = $model }
}

function Get-ServerInfoCached {
    # A process scan is a CIM query, so it is cached. Start and stop reset it.
    $age = ((Get-Date) - $script:ServerCache.At).TotalSeconds
    if ($script:ServerCache.Info -and $age -lt 15) { return $script:ServerCache.Info }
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
    }
    return ""
}

function Get-ModelFolders {
    $f = Join-Path $LabHome "folders.txt"
    if (-not (Test-Path -LiteralPath $f)) { return @() }
    $out = @()
    foreach ($l in @(Get-Content -LiteralPath $f -ErrorAction SilentlyContinue)) {
        $t = "$l".Trim()
        if (-not $t) { continue }
        $out += $t
    }
    return @($out | Select-Object -Unique)
}

function Save-ModelFolders([string[]]$folders) {
    $f = Join-Path $LabHome "folders.txt"
    if (-not (Test-Path $LabHome)) { New-Item -ItemType Directory -Path $LabHome -Force | Out-Null }
    $lines = @($folders | Where-Object { $_ } | Select-Object -Unique)
    Set-Content -LiteralPath $f -Value $lines -Encoding UTF8
    return $lines
}

function Add-ModelFolder([string]$path) {
    if (-not $path) { return @(Get-ModelFolders) }
    $list = @(Get-ModelFolders)
    if (-not ($list | Where-Object { $_ -eq $path })) { $list += $path }
    return @(Save-ModelFolders $list)
}

function Remove-ModelFolder([string]$path) {
    $list = @(Get-ModelFolders | Where-Object { $_ -ne $path })
    return @(Save-ModelFolders $list)
}

function Get-SearchRoots {
    # Only folders the user pointed at. No guessed locations, ever.
    $roots = @()
    if ($env:HYPER_MODELS) { $roots += ($env:HYPER_MODELS -split ';') }
    return @($roots | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -Unique)
}

function Skip-GgufValue($br, [int]$type) {
    switch ($type) {
        0 { [void]$br.ReadByte() }
        1 { [void]$br.ReadSByte() }
        2 { [void]$br.ReadUInt16() }
        3 { [void]$br.ReadInt16() }
        4 { [void]$br.ReadUInt32() }
        5 { [void]$br.ReadInt32() }
        6 { [void]$br.ReadSingle() }
        7 { [void]$br.ReadByte() }
        8 { $l = $br.ReadUInt64(); [void]$br.ReadBytes([int]$l) }
        9 {
            $at = [int]$br.ReadUInt32()
            $n = [int]$br.ReadUInt64()
            for ($j = 0; $j -lt $n; $j++) { Skip-GgufValue $br $at }
        }
        10 { [void]$br.ReadUInt64() }
        11 { [void]$br.ReadInt64() }
        12 { [void]$br.ReadDouble() }
    }
}

# Reads general.architecture from the file's own header. The engine dispatches on
# this same key, so a fine-tune of a known architecture needs no new launcher; an
# unknown one is named, never guessed.
function Read-GgufArch([string]$path) {
    try {
        $fs = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        try {
            $br = New-Object IO.BinaryReader($fs)
            if ([Text.Encoding]::ASCII.GetString($br.ReadBytes(4)) -ne "GGUF") { return "" }
            [void]$br.ReadUInt32()
            [void]$br.ReadUInt64()
            $kvs = $br.ReadUInt64()
            $limit = [int][Math]::Min($kvs, 300)
            for ($i = 0; $i -lt $limit; $i++) {
                $klen = [int]$br.ReadUInt64()
                $key = [Text.Encoding]::UTF8.GetString($br.ReadBytes($klen))
                $type = [int]$br.ReadUInt32()
                if ($key -eq "general.architecture") {
                    if ($type -eq 8) {
                        $l = [int]$br.ReadUInt64()
                        return [Text.Encoding]::UTF8.GetString($br.ReadBytes($l))
                    }
                    return ""
                }
                Skip-GgufValue $br $type
            }
            return ""
        } finally { $fs.Dispose() }
    } catch { return "" }
}

function Get-FamilyForArch([string]$arch) {
    switch ($arch) {
        "qwen35moe" { return "qwen36" }
        "clover_moe" { return "qwen36" }
        "flint" { return "flint" }
        "inkling2" { return "inkling2" }
        "inkling2_loop" { return "inkling2" }
        default { return "" }
    }
}

function Test-ArchFamily([string]$arch, [string]$family) {
    if (-not $arch) { return $true }
    $fam = Get-FamilyForArch $arch
    if (-not $fam) { return $false }
    if ($fam -eq $family) { return $true }
    if ($fam -eq "qwen36" -and $family -eq "tiel36") { return $true }
    return $false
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
            Arch = (Read-GgufArch $f.FullName)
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
        log          = (Join-Path $Logs ($m.id + ".engine.log"))
        port         = [int]$m.port
        sampling     = [ordered]@{
            temperature      = [double]$m.temp
            top_p            = [double]$m.top_p
            top_k            = [int]$m.top_k
            min_p            = [double]$m.min_p
            presence_penalty = [double]$m.presence
        }
    }
    # This engine reads --expert-profile and writes it on a clean exit. It has no
    # --expert-profile-save flag, so the server must not add one.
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
