param(
    [switch]$SelfTest,
    [switch]$ConfigTest,
    [switch]$HomeTest,
    [switch]$HeatTest,
    [switch]$DiscoverTest
)

$ErrorActionPreference = "Stop"
$Root        = Split-Path -Parent $PSScriptRoot
$CatalogDefaults = Join-Path $PSScriptRoot "models.json"

# Everything the lab writes at run time lives OUTSIDE the source tree:
#   <parent of the source>\hyper-lab\{models,logs,run,packs,backup,build.json}
# Override with the LAB_HOME environment variable.
$LabHome = $env:LAB_HOME
if ([string]::IsNullOrWhiteSpace($LabHome)) { $LabHome = Join-Path (Split-Path -Parent $Root) "hyper-lab" }
if (-not (Test-Path $LabHome)) { New-Item -ItemType Directory -Path $LabHome -Force | Out-Null }
$UserCatalog = Join-Path $LabHome "models.json"
$BuildCfg    = Join-Path $LabHome "build.json"
$Logs        = Join-Path $LabHome "logs"
$Packs       = Join-Path $LabHome "packs"
$BackupDir   = Join-Path $LabHome "backup"
$EngineOut   = Join-Path $Root "build\hyper.exe"
$Engine      = $EngineOut
$LegacyEngine = Join-Path $Root "build-hyper\Release\hyper.exe"
if (-not (Test-Path $Engine) -and (Test-Path $LegacyEngine)) { $Engine = $LegacyEngine }
$VisionExe   = Join-Path $Root "build\hyper-vision.exe"
$VisionLegacy = Join-Path $Root "build\strata-vision.exe"
if (-not (Test-Path $VisionExe) -and (Test-Path $VisionLegacy)) { $VisionExe = $VisionLegacy }

# truecolor in this console: turn on VT processing.
try {
    Add-Type -Namespace Lab32 -Name Con -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern IntPtr GetStdHandle(int n);
[DllImport("kernel32.dll")] public static extern bool GetConsoleMode(IntPtr h, out uint m);
[DllImport("kernel32.dll")] public static extern bool SetConsoleMode(IntPtr h, uint m);
"@ -ErrorAction Stop
    $h = [Lab32.Con]::GetStdHandle(-11)
    $m = [uint32]0
    if ([Lab32.Con]::GetConsoleMode($h, [ref]$m)) { [void][Lab32.Con]::SetConsoleMode($h, $m -bor 0x4) }
} catch { }

function Write-Bar($text) {
    Write-Host ""
    Write-Host ("=" * 78) -ForegroundColor DarkCyan
    Write-Host ("  " + $text) -ForegroundColor Cyan
    Write-Host ("=" * 78) -ForegroundColor DarkCyan
}
function Write-Key($key, $text) { Write-Host ("  [" + $key + "] ") -ForegroundColor Yellow -NoNewline; Write-Host $text }
function Pause-Any { Write-Host ""; Write-Host "  press any key" -ForegroundColor DarkGray; [void][Console]::ReadKey($true) }
function Ask($prompt, $current) {
    if ($null -eq $current) { $current = "" }
    Write-Host ("  " + $prompt + " [" + $current + "]: ") -NoNewline -ForegroundColor Gray
    $v = Read-Host
    if ([string]::IsNullOrWhiteSpace($v)) { return $current }
    return $v.Trim()
}
function AskYes($prompt) {
    Write-Host ("  " + $prompt + " [y/N]: ") -NoNewline -ForegroundColor Gray
    $v = Read-Host
    return ($v -match '^(y|yes)$')
}

# ---------------------------------------------------------------------------
# Catalog: launcher\models.json holds the defaults (no local paths).
# The lab keeps the working copy in <lab home>\models.json, so a GGUF path
# never lands in the source tree.
# ---------------------------------------------------------------------------
function New-EmptyCatalog { return @{ models = @() } }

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
        Write-Host ("  [WARN] could not read " + $path + ": " + $_.Exception.Message) -ForegroundColor Yellow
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
        return $seed
    }
    # The lab's copy is authoritative once seeded: a model removed in the lab stays removed.
    return [ordered]@{ models = @(Read-JsonArray $UserCatalog) }
}
function Save-Catalog($cat) {
    [ordered]@{ models = @($cat.models) } | ConvertTo-Json -Depth 10 | Set-Content $UserCatalog -Encoding UTF8
}
function Get-RunConfigPath($m) {
    $dir = Join-Path $LabHome "run"
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    return (Join-Path $dir ($m.id + ".json"))
}

# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------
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
    return [ordered]@{
        GPU = $gpu; CC = $cc; Arch = $arch; Vendor = $vendor
        CPU = $cpu.Name.Trim(); Cores = $cpu.NumberOfCores; Threads = $cpu.NumberOfLogicalProcessors
        RAM = $ram; RecThreads = $recThreads
    }
}

function Get-BuildConfig($specs) {
    if (Test-Path $BuildCfg) {
        try {
            $c = Get-Content $BuildCfg -Raw | ConvertFrom-Json
            return [ordered]@{ Arch = "$($c.arch)"; Jobs = "$($c.jobs)"; Dir = "$($c.dir)"; Vision = "$($c.vision)" }
        } catch { }
    }
    $jobs = [math]::Max(2, [math]::Floor($specs.Cores / 2))
    return [ordered]@{ Arch = $specs.Arch; Jobs = "$jobs"; Dir = "build-hyper"; Vision = "1" }
}
function Save-BuildConfig($b) {
    @{ arch = $b.Arch; jobs = $b.Jobs; dir = $b.Dir; vision = $b.Vision } |
        ConvertTo-Json | Set-Content $BuildCfg -Encoding UTF8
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

# ---------------------------------------------------------------------------
# Engine and server state
# ---------------------------------------------------------------------------
function Show-EngineStatus {
    if (Test-Path $Engine) {
        $e = Get-Item $Engine
        Write-Host ("  engine: " + $e.FullName) -ForegroundColor Green
        Write-Host ("          " + [math]::Round($e.Length / 1MB, 1) + " MB, built " + $e.LastWriteTime) -ForegroundColor DarkGray
    } else {
        Write-Host "  engine: not built yet" -ForegroundColor Red
    }
    if (Test-Path $VisionExe) { Write-Host "  pictures: encoder built" -ForegroundColor Green }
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

function Stop-Server($port) {
    $killed = 0
    foreach ($p in (Get-ServerProcs)) {
        if ($port -and $p.CommandLine -notmatch ("--port\s+" + $port + "(\s|$)")) { continue }
        & taskkill /PID $p.ProcessId /T /F 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { $killed++ }
    }
    if ($killed -eq 0 -and $port) {
        $pid = Get-PortState $port
        if ($pid) { & taskkill /PID $pid /T /F 2>$null | Out-Null; $killed++ }
    }
    return $killed
}

function Get-ReadyModels($cat) {
    return @($cat.models | Where-Object {
        (-not [string]::IsNullOrWhiteSpace($_.gguf)) -and (Test-Path $_.gguf)
    })
}

# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------
function Get-SearchRoots {
    $roots = @()
    if ($env:HYPER_MODELS) { $roots += ($env:HYPER_MODELS -split ';') }
    $p1 = Split-Path -Parent $Root
    $p2 = Split-Path -Parent $p1
    $p3 = Split-Path -Parent $p2
    $roots += @(
        (Join-Path $p1 "models"), (Join-Path $p1 "LLM Models"),
        (Join-Path $p2 "LLM Models"), (Join-Path $p2 "models"),
        (Join-Path $p3 "LLM Models"), (Join-Path $p3 "models"),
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
    if ($name -match '(?i)qwen3\.6|qwen36|tiel|kat-coder|kat-agent') { return "qwen36" }
    return ""
}

function Find-Ggufs {
    $found = @()
    foreach ($r in (Get-SearchRoots)) {
        $files = Get-ChildItem $r -Recurse -Filter *.gguf -File -ErrorAction SilentlyContinue -Depth 3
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
    return ""
}

function Get-Discovered {
    $models = @()
    foreach ($f in (Find-Ggufs)) {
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

function Show-PickGguf($m) {
    $list = Get-Discovered
    if ($list.Count -eq 0) {
        Write-Host "  no .gguf found in the usual folders." -ForegroundColor Yellow
        Write-Host ("  set HYPER_MODELS to your models folder, or type the path below.") -ForegroundColor DarkGray
        return (Ask "GGUF path" $m.gguf)
    }
    Write-Bar "Pick a GGUF"
    $i = 0
    foreach ($x in $list) {
        $i++
        $tag = "  (" + $x.GB + " GB)"
        Write-Host ("  [" + $i + "] ") -ForegroundColor Yellow -NoNewline
        Write-Host ($x.Name.PadRight(62)) -NoNewline
        Write-Host ($x.Family + $tag) -ForegroundColor DarkGray
    }
    Write-Host ""
    Write-Host "  [number] use it   [M] type a path   [Esc] keep current" -ForegroundColor Yellow
    $k = [Console]::ReadKey($true)
    if ($k.Key -eq "Escape") { return $m.gguf }
    if ($k.Key -eq "M") { return (Ask "GGUF path" $m.gguf) }
    $n = 0
    if ([int]::TryParse([string]$k.KeyChar, [ref]$n) -and $n -ge 1 -and $n -le $list.Count) {
        $pick = $list[$n - 1]
        if ($pick.Family) { $m.family = $pick.Family }
        if ($pick.Mmproj) { $m.mmproj = $pick.Mmproj }
        return $pick.Path
    }
    return $m.gguf
}

# ---------------------------------------------------------------------------
# Home
# ---------------------------------------------------------------------------
function Show-Home($cat) {
    Clear-Host
    Write-Bar "HyperStrata"
    $specs = Get-Specs
    Write-Host ("  GPU: " + $specs.GPU + "  (" + $specs.CC + ")    CPU: " + $specs.Cores + " cores    RAM: " + $specs.RAM + " GB") -ForegroundColor DarkGray
    Show-EngineStatus
    Write-Host ("  data: " + $LabHome) -ForegroundColor DarkGray

    $running = $null; $rport = $null
    $procs = Get-ServerProcs
    if ($procs.Count -gt 0) {
        $rport = 8080
        $mm = [regex]::Match($procs[0].CommandLine, '--port\s+(\d+)')
        if ($mm.Success) { $rport = [int]$mm.Groups[1].Value }
        $running = Get-RunningModel $rport
        if (-not $running) { $running = "starting" }
        Write-Host ("  server: port " + $rport + "  " + $running) -ForegroundColor Green
    } else {
        Write-Host "  server: stopped" -ForegroundColor DarkGray
    }

    Write-Host ""
    $ready = Get-ReadyModels $cat
    if ($ready.Count -gt 0) {
        Write-Host "  Launch a model - press its number:" -ForegroundColor Gray
        $i = 0
        foreach ($m in $ready) {
            $i++
            $tag = ""
            if ($m.vision) { $tag = "  pics" }
            Write-Host ("   [" + $i + "] ") -ForegroundColor Yellow -NoNewline
            Write-Host ($m.title.PadRight(44)) -NoNewline
            Write-Host (" " + $m.ctx + " ctx, " + $m.kv + $tag) -ForegroundColor DarkGray
        }
    } elseif (Test-Path $Engine) {
        Write-Host "  no model is set up yet." -ForegroundColor Yellow
        Write-Host "  open Models, press P to pick a GGUF from disk, then run it here." -ForegroundColor DarkGray
    } else {
        Write-Host "  the engine is not built yet." -ForegroundColor Yellow
    }
    Write-Host ""
    Write-Key "M" "Models: pick a GGUF, set context, KV, sampling, flags"
    if (Test-Path $Engine) { Write-Key "B" "Rebuild the engine" } else { Write-Key "B" "Build the engine for this PC   <-- start here" }
    Write-Key "E" "Experts heat map"
    Write-Key "L" "Logs"
    if ($running) { Write-Key "S" "Stop the server" }
    Write-Key "U" "Update the engine source, roll back"
    Write-Key "Q" "Quit"
    Write-Host ""
}

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
function Show-Build($specs) {
    Clear-Host
    Write-Bar "Build the engine"
    $b = Get-BuildConfig $specs
    Write-Host ("  detected GPU: " + $specs.GPU + "  compute " + $specs.CC)
    Write-Host ("  detected CPU: " + $specs.CPU + "  " + $specs.Cores + " cores")
    $blockers = Get-BuildBlockers $specs
    if ($blockers.Count -gt 0) {
        Write-Host ""
        foreach ($x in $blockers) { Write-Host ("  [STOP] " + $x) -ForegroundColor Red }
    }
    Write-Host ""
    Write-Host "  Presets (NVIDIA):" -ForegroundColor Gray
    Write-Host "    1  RTX 20 (Turing)    arch 75"
    Write-Host "    2  RTX 30 (Ampere)    arch 86"
    Write-Host "    3  RTX 40 (Ada)       arch 89"
    Write-Host "    4  RTX 50 (Blackwell) arch 120"
    Write-Host "    5  several cards      arch 75;86;89;120"
    Write-Host "    6  this PC's card     arch $($specs.Arch)"
    Write-Host ""
    Write-Host "  Build settings:" -ForegroundColor Gray
    Write-Host ("    arch   " + $b.Arch + "      [A] change")
    Write-Host ("    jobs   " + $b.Jobs + "      [J] change (half the physical cores is safe)")
    Write-Host ("    dir    " + $b.Dir + "      [D] change")
    Write-Host ("    vision " + $b.Vision + "      [V] toggle the picture encoder")
    Write-Host ""
    $ba = Get-BuildArgs $b
    Write-Host "  It runs these two commands:" -ForegroundColor Gray
    Write-Host ("    cmake " + ($ba.Configure -join " ")) -ForegroundColor DarkGray
    Write-Host ("    cmake " + ($ba.Build -join " ")) -ForegroundColor DarkGray
    Write-Host ""
    Write-Host "  Native build (GGML_NATIVE=ON, STRATA_PORTABLE=OFF)." -ForegroundColor DarkGray
    Write-Host ""
    Write-Key "B" "Build now (writes build\hyper.exe)"
    Write-Key "X" "Delete this build folder and start clean"
    Write-Key "Esc" "back"
    Write-Host ""
    $k = [Console]::ReadKey($true)
    switch ($k.Key) {
        "D1" { $b.Arch = "75"; Save-BuildConfig $b; return Show-Build $specs }
        "D2" { $b.Arch = "86"; Save-BuildConfig $b; return Show-Build $specs }
        "D3" { $b.Arch = "89"; Save-BuildConfig $b; return Show-Build $specs }
        "D4" { $b.Arch = "120"; Save-BuildConfig $b; return Show-Build $specs }
        "D5" { $b.Arch = "75;86;89;120"; Save-BuildConfig $b; return Show-Build $specs }
        "D6" { $b.Arch = $specs.Arch; Save-BuildConfig $b; return Show-Build $specs }
        "A"  { $b.Arch = Ask "CUDA arch (e.g. 86 or 75;86;89;120)" $b.Arch; Save-BuildConfig $b; return Show-Build $specs }
        "J"  { $b.Jobs = Ask "parallel jobs" $b.Jobs; Save-BuildConfig $b; return Show-Build $specs }
        "D"  { $b.Dir = Ask "build folder" $b.Dir; Save-BuildConfig $b; return Show-Build $specs }
        "V"  { if ($b.Vision -eq "1") { $b.Vision = "0" } else { $b.Vision = "1" }; Save-BuildConfig $b; return Show-Build $specs }
        "B"  { Invoke-Build $b; Pause-Any; return }
        "X"  {
            $ba2 = Get-BuildArgs $b
            if (-not (Test-Path $ba2.Dir)) { Write-Host "  nothing to clean: the folder does not exist." -ForegroundColor Yellow; Pause-Any; return Show-Build $specs }
            if (-not (Test-Path (Join-Path $ba2.Dir "CMakeCache.txt"))) {
                Write-Host "  that folder is not a cmake build folder; not touching it." -ForegroundColor Red
                Pause-Any; return Show-Build $specs
            }
            $mb = [math]::Round((Get-ChildItem $ba2.Dir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum / 1MB, 0)
            Write-Host ("  " + $ba2.Dir + "  (" + $mb + " MB)") -ForegroundColor Yellow
            if (AskYes "delete it") {
                Remove-Item $ba2.Dir -Recurse -Force
                Write-Host "  removed; the next build starts clean." -ForegroundColor Green
            }
            Pause-Any
            return Show-Build $specs
        }
        "Escape" { return }
    }
    return Show-Build $specs
}

function Invoke-Build($b) {
    Clear-Host
    Write-Bar ("Building arch " + $b.Arch)
    $specs = Get-Specs
    $blockers = Get-BuildBlockers $specs
    if ($blockers.Count -gt 0) {
        foreach ($x in $blockers) { Write-Host ("  [FAIL] " + $x) -ForegroundColor Red }
        return
    }
    if ($env:CL) { Write-Host "  clearing a stray CL environment variable (it breaks nvcc)" -ForegroundColor DarkGray; Remove-Item Env:CL -ErrorAction SilentlyContinue }
    $ba = Get-BuildArgs $b
    Write-Host "  configure:" -ForegroundColor Gray
    & cmake @($ba.Configure)
    if ($LASTEXITCODE -ne 0) { Write-Host "  [FAIL] configure failed." -ForegroundColor Red; return }
    Write-Host ""
    Write-Host "  build (this is the long part):" -ForegroundColor Gray
    & cmake @($ba.Build)
    if ($LASTEXITCODE -ne 0) { Write-Host "  [FAIL] build failed." -ForegroundColor Red; return }
    $src = $null
    if (Test-Path $ba.Exe) { $src = $ba.Exe } elseif (Test-Path $ba.ExeAlt) { $src = $ba.ExeAlt }
    if (-not $src) { Write-Host "  [FAIL] no hyper.exe was produced." -ForegroundColor Red; return }
    New-Item -ItemType Directory -Path (Split-Path -Parent $EngineOut) -Force | Out-Null
    Copy-Item $src $EngineOut -Force
    $script:Engine = $EngineOut
    Write-Host ""
    Write-Host ("  engine: " + $EngineOut) -ForegroundColor Green
    if ($b.Vision -eq "1") {
        Write-Host "  building the picture encoder ..." -ForegroundColor Gray
        $vdir = Join-Path $Root "build-vision"
        $vargs = @("-S", (Join-Path $Root "tools\vision"), "-B", $vdir, "-G", "Visual Studio 17 2022", "-A", "x64",
                   "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_PORTABLE=OFF")
        $ldir = Join-Path $Root "third_party\llama.cpp"
        if (Test-Path $ldir) { $vargs += @("-DLLAMA_DIR=$ldir") }
        & cmake @vargs
        if ($LASTEXITCODE -eq 0) { & cmake --build $vdir --config Release --parallel $b.Jobs | Out-Null }
        foreach ($c in @((Join-Path $vdir "bin\Release\strata-vision.exe"), (Join-Path $vdir "bin\strata-vision.exe"))) {
            if (Test-Path $c) { Copy-Item $c $VisionExe -Force; break }
        }
        if (Test-Path $VisionExe) { Write-Host ("  picture encoder: " + $VisionExe) -ForegroundColor Green }
        else { Write-Host "  [WARN] the picture encoder did not build." -ForegroundColor Yellow }
    }
}

# ---------------------------------------------------------------------------
# Run config + start/stop
# ---------------------------------------------------------------------------
function New-RunConfig($m, $tokenizer, $profile, $out) {
    $dir = Split-Path -Parent $out
    if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $eargs = @("--model", $m.gguf, "--max-context", "$($m.ctx)", "--threads", "$($m.threads)",
               "--prompt-batch", "$($m.batch)", "--kv", $m.kv)
    if ($m.window)       { $eargs += @("--window", "$($m.window)") }
    if ($m.tail_skip)    { $eargs += @("--tail-skip", "$($m.tail_skip)") }
    if ($m.swaps)        { $eargs += @("--expert-swaps", "$($m.swaps)") }
    if ($m.vram_reserve) { $eargs += @("--vram-reserve-mib", "$($m.vram_reserve)") }
    if ($m.ram_experts)  { $eargs += @("--ram-experts-mib", "$($m.ram_experts)") }
    if ($profile)        { $eargs += @("--expert-profile", $profile) }
    if ($m.extra)        { $eargs += ($m.extra.Trim() -split '\s+') }
    $cfg = [ordered]@{
        exe          = $Engine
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
    if ($m.vision -and $m.mmproj -and (Test-Path $VisionExe)) {
        $cfg.vision = [ordered]@{
            exe     = $VisionExe
            mmproj  = $m.mmproj
            model   = $m.gguf
            gpu     = $false
            elastic = $false
        }
    }
    $cfg | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $out -Encoding UTF8
}

function Test-Model($m) {
    if ([string]::IsNullOrWhiteSpace($m.gguf)) { Write-Host "  set the GGUF path first (press P)" -ForegroundColor Red; return $false }
    if (-not (Test-Path $m.gguf)) { Write-Host ("  the model file does not exist: " + $m.gguf) -ForegroundColor Red; return $false }
    if ([int]$m.top_k -lt 1 -or [int]$m.top_k -gt 64) { Write-Host "  top_k must be 1..64" -ForegroundColor Red; return $false }
    if ([double]$m.top_p -le 0 -or [double]$m.top_p -gt 1) { Write-Host "  top_p must be above 0 and at most 1" -ForegroundColor Red; return $false }
    if ($m.family -eq "inkling2" -and $m.kv -ne "q4_0") { Write-Host "  Inkling 2 uses q4_0 KV only" -ForegroundColor Red; return $false }
    if ($m.vision) {
        if ([string]::IsNullOrWhiteSpace($m.mmproj)) { Write-Host "  vision is on, so the mmproj path is needed" -ForegroundColor Red; return $false }
        if (-not (Test-Path $m.mmproj)) { Write-Host ("  the mmproj file does not exist: " + $m.mmproj) -ForegroundColor Red; return $false }
        if (-not (Test-Path $VisionExe)) { Write-Host "  no picture encoder: build with vision on in the Build screen" -ForegroundColor Red; return $false }
    }
    return $true
}

function Start-Model($m) {
    $busy = Get-PortState $m.port
    if ($busy) {
        Write-Host ("  port " + $m.port + " is already in use (pid " + $busy + ").") -ForegroundColor Yellow
        if (AskYes "stop it and start this model") { [void](Stop-Server $m.port); Start-Sleep -Seconds 2 }
        else { return }
    }
    $pack = Join-Path $Packs $m.family
    if (-not (Test-Path $pack)) { New-Item -ItemType Directory -Path $pack -Force | Out-Null }
    $tok = Join-Path $pack "tokenizer"
    if (-not (Test-Path (Join-Path $tok "vocab.json"))) {
        Write-Host "  first run for this model: reading its vocabulary from the GGUF" -ForegroundColor Gray
        & python (Join-Path $Root "tools\strata_tokenizer.py") --gguf $m.gguf --out $pack
        if ($LASTEXITCODE -ne 0) { Write-Host "  [FAIL] the vocabulary could not be read" -ForegroundColor Red; return }
    }
    $profile = Join-Path $pack "expert-profile.txt"
    if (-not (Test-Path $profile)) { New-Item -ItemType File -Path $profile -Force | Out-Null }
    if (-not (Test-Path $Logs)) { New-Item -ItemType Directory -Path $Logs -Force | Out-Null }
    $cfgPath = Get-RunConfigPath $m
    New-RunConfig $m $tok $profile $cfgPath
    Write-Host ("  starting " + $m.title) -ForegroundColor Green
    $cmd = 'python -u serve\server.py --engine strata --config "' + $cfgPath + '" --port ' + $m.port + ' --open'
    Start-Process -FilePath "cmd.exe" -ArgumentList "/k", $cmd -WorkingDirectory $Root | Out-Null
    Write-Host "  waiting for the server ..." -ForegroundColor Gray
    $ok = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 1
        try {
            $h = Invoke-RestMethod -Uri ("http://127.0.0.1:" + $m.port + "/health") -TimeoutSec 1
            $ok = $true; break
        } catch { }
    }
    if ($ok) { Write-Host ("  server up: http://127.0.0.1:" + $m.port + "/v1") -ForegroundColor Green }
    else {
        Write-Host "  the server did not answer in 90 s; read its window or the Logs screen." -ForegroundColor Yellow
    }
}

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
function Show-Models($cat) {
    Clear-Host
    Write-Bar "Models"
    $i = 0
    foreach ($m in $cat.models) {
        $i++
        $ready = (-not [string]::IsNullOrWhiteSpace($m.gguf)) -and (Test-Path $m.gguf)
        if ($ready) { $state = "ready"; $color = "Green" } else { $state = "needs a GGUF"; $color = "DarkGray" }
        Write-Host ("  [" + $i + "] ") -ForegroundColor Yellow -NoNewline
        Write-Host ($m.title.PadRight(46)) -NoNewline
        Write-Host (" " + $state) -ForegroundColor $color
    }
    Write-Host ""
    Write-Host "  [number] open   [N] add a model   [Esc] back"
    $k = [Console]::ReadKey($true)
    if ($k.Key -eq "Escape") { return }
    if ($k.Key -eq "N") {
        $nm = [pscustomobject]@{
            id = "custom-" + (Get-Date -Format "HHmmss"); family = "qwen36"
            name = "custom"; title = "New model"; source = ""
            arch = "qwen35moe"; gguf = ""; mmproj = ""; vision = $false
            ctx = 131072; temp = 0.6; top_p = 0.95; top_k = 20; min_p = 0.0; presence = 0.0
            batch = 2048; window = 8; tail_skip = 6; swaps = 64; threads = 6
            kv = "q4_0"; extra = ""; ram_experts = ""; port = 8080; vram_reserve = 256
        }
        $cat.models += $nm
        Save-Catalog $cat
        Show-ModelForm $cat (@($cat.models).Count - 1)
        return
    }
    $n = 0
    if ([int]::TryParse([string]$k.KeyChar, [ref]$n) -and $n -ge 1 -and $n -le @($cat.models).Count) {
        Show-ModelForm $cat ($n - 1)
    }
}

function Show-ModelForm($cat, $index) {
    $m = $cat.models[$index]
    while ($true) {
        Clear-Host
        Write-Bar ($m.title)
        Write-Host ("  from: " + $m.source) -ForegroundColor DarkGray
        Write-Host ""
        $rows = @(
            @("1", "GGUF path (P = pick)", $m.gguf),
            @("2", "vision", $(if ($m.vision) { "on" } else { "off" })),
            @("3", "mmproj path", $m.mmproj),
            @("4", "context", $m.ctx),
            @("5", "threads", $m.threads),
            @("6", "prompt batch", $m.batch),
            @("7", "window", $m.window),
            @("8", "tail skip", $m.tail_skip),
            @("9", "expert swaps", $m.swaps),
            @("10", "KV cache", $m.kv),
            @("11", "temperature", $m.temp),
            @("12", "top_p", $m.top_p),
            @("13", "top_k", $m.top_k),
            @("14", "min_p", $m.min_p),
            @("15", "presence", $m.presence),
            @("16", "extra flags", $m.extra),
            @("17", "RAM experts (-1 = all)", $m.ram_experts),
            @("18", "VRAM reserve MiB", $m.vram_reserve),
            @("19", "port", $m.port)
        )
        foreach ($r in $rows) {
            if ($r[0] -eq "1") { Write-Host ""; Write-Host "  model" -ForegroundColor DarkCyan }
            if ($r[0] -eq "4") { Write-Host ""; Write-Host "  context and memory" -ForegroundColor DarkCyan }
            if ($r[0] -eq "11") { Write-Host ""; Write-Host "  sampling" -ForegroundColor DarkCyan }
            if ($r[0] -eq "16") { Write-Host ""; Write-Host "  advanced" -ForegroundColor DarkCyan }
            Write-Host ("  " + $r[0].PadLeft(2) + "  " + $r[1].PadRight(26) + " " + $r[2]) -ForegroundColor Gray
        }
        Write-Host ""
        Write-Host ("  family " + $m.family + ", arch " + $m.arch) -ForegroundColor DarkGray
        Write-Host "  [number] edit   [P] pick a GGUF   [R] run   [C] copy   [D] remove   [B] back" -ForegroundColor Yellow
        Write-Host ""
        $line = (Read-Host "  choice").Trim()
        if ($line -eq "") { continue }
        if ($line -eq "P") {
            $m.gguf = Show-PickGguf $m
            Save-Catalog $cat
            continue
        }
        $n = 0
        if ([int]::TryParse($line, [ref]$n)) {
            switch ($n) {
                1  { $m.gguf = Ask "GGUF path" $m.gguf }
                2  { $m.vision = -not $m.vision }
                3  { $m.mmproj = Ask "mmproj path" $m.mmproj }
                4  { $m.ctx = Ask "context tokens" $m.ctx }
                5  { $m.threads = Ask "threads" $m.threads }
                6  { $m.batch = Ask "prompt batch" $m.batch }
                7  { $m.window = Ask "window" $m.window }
                8  { $m.tail_skip = Ask "tail skip" $m.tail_skip }
                9  { $m.swaps = Ask "expert swaps" $m.swaps }
                10 {
                    if ($m.family -eq "inkling2") {
                        Write-Host "  Inkling 2's attention caches are q4_0 only." -ForegroundColor Yellow
                        $m.kv = "q4_0"
                    } else {
                        $m.kv = Ask "KV cache: q4_0, q8_0 or fp16" $m.kv
                        if ($m.kv -eq "f16") { $m.kv = "fp16" }
                        if (@("q4_0","q8_0","fp16") -notcontains $m.kv) {
                            Write-Host "  kept q4_0." -ForegroundColor Red; $m.kv = "q4_0"
                        }
                    }
                }
                11 { $m.temp = Ask "temperature" $m.temp }
                12 { $m.top_p = Ask "top_p" $m.top_p }
                13 { $m.top_k = Ask "top_k" $m.top_k }
                14 { $m.min_p = Ask "min_p" $m.min_p }
                15 { $m.presence = Ask "presence penalty" $m.presence }
                16 { $m.extra = Ask "extra engine flags" $m.extra }
                17 { $m.ram_experts = Ask "RAM experts (-1 = all)" $m.ram_experts }
                18 { $m.vram_reserve = Ask "VRAM reserve MiB" $m.vram_reserve }
                19 { $m.port = Ask "port" $m.port }
            }
            Save-Catalog $cat
            continue
        }
        switch ($line.ToUpper()) {
            "B" { return }
            "R" { if (Test-Model $m) { Save-Catalog $cat; Start-Model $m; Pause-Any } }
            "C" {
                $new = $m.PSObject.Copy()
                $new.id = $m.id + "-" + (Get-Date -Format "HHmmss")
                $new.name = Ask "new model name" ($m.name + "-copy")
                $new.title = Ask "new title" ($m.title + " copy")
                $cat.models += $new
                Save-Catalog $cat
                Write-Host "  variant made; it is in the list" -ForegroundColor Green
                Pause-Any
                return
            }
            "D" {
                if (AskYes ("remove " + $m.title)) {
                    $cat.models = @($cat.models | Where-Object { $_.id -ne $m.id })
                    Save-Catalog $cat
                    Write-Host "  removed from the list" -ForegroundColor Yellow
                    Pause-Any
                }
                return
            }
        }
    }
}

# ---------------------------------------------------------------------------
# Logs
# ---------------------------------------------------------------------------
function Show-Logs {
    Clear-Host
    Write-Bar "Logs"
    $files = @(Get-ChildItem $Logs -Filter *.log -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending)
    if ($files.Count -eq 0) { Write-Host "  no log yet." -ForegroundColor Yellow; Pause-Any; return }
    $i = 0
    foreach ($f in $files) {
        $i++
        Write-Host ("  [" + $i + "] " + $f.Name.PadRight(40) + " " + $f.LastWriteTime + "  " + [math]::Round($f.Length/1KB,0) + " KB")
    }
    Write-Host ""
    Write-Host "  [number] open   [Esc] back"
    $k = [Console]::ReadKey($true)
    if ($k.Key -eq "Escape") { return }
    $n = 0
    if (-not ([int]::TryParse([string]$k.KeyChar, [ref]$n)) -or $n -lt 1 -or $n -gt $files.Count) { return }
    $file = $files[$n - 1].FullName
    while ($true) {
        Clear-Host
        Write-Bar (Split-Path -Leaf $file)
        $tail = @(Get-Content $file -Tail 45 -ErrorAction SilentlyContinue)
        foreach ($t in $tail) { Write-Host ("  " + $t) }
        Write-Host ""
        Write-Host "  [R] refresh   [Esc] back" -ForegroundColor DarkGray
        $k2 = [Console]::ReadKey($true)
        if ($k2.Key -eq "Escape") { return }
    }
}

# ---------------------------------------------------------------------------
# Experts
# ---------------------------------------------------------------------------
function Get-Heat($file) {
    $counts = @{}
    $layers = 0
    $experts = 0
    $total = [long]0
    foreach ($line in Get-Content $file) {
        $p = $line -split '\s+'
        if ($p.Count -lt 3) { continue }
        $l = [int]$p[0]; $e = [int]$p[1]; $c = [long]$p[2]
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
    else { $q = ($p - 0.7) / 0.3; $r = [int](240 + 15 * $q); $g = [int](200 + 55 * $q); $b = [int](30 + 150 * $q) }
    return "$r;$g;$b"
}

function Get-LiveLine($port) {
    if (-not $port) {
        $procs = Get-ServerProcs
        if ($procs.Count -eq 0) { return "  no server" }
        $port = 8080
        $mm = [regex]::Match($procs[0].CommandLine, '--port\s+(\d+)')
        if ($mm.Success) { $port = [int]$mm.Groups[1].Value }
    }
    try {
        $mt = Invoke-RestMethod -Uri ("http://127.0.0.1:" + $port + "/metrics") -TimeoutSec 1
        $lv = $mt.live
        $tag = $null; $rate = $null
        if ($lv.state -eq "reading") { $tag = "read"; $rate = $lv.prefill_tok_s_mean }
        elseif ($lv.state -eq "generating") { $tag = "dec"; $rate = $lv.tok_s }
        if ($tag -and $rate -and ($null -ne $lv.elapsed_s)) {
            return ("  " + $tag + " " + [math]::Round([double]$rate) + "t/s " + [math]::Round([double]$lv.elapsed_s) + "s")
        }
        return ("  " + $lv.state)
    } catch { return "  no server on " + $port }
}

function Show-Experts {
    Clear-Host
    $cat = Get-Catalog
    $fams = @()
    foreach ($m in $cat.models) {
        $f = Join-Path $Packs ($m.family + "\expert-profile.txt")
        if ((Test-Path $f) -and ($fams -notcontains $m.family)) { $fams += $m.family }
    }
    if ($fams.Count -eq 0) {
        Write-Bar "Experts"
        Write-Host "  no expert profile yet." -ForegroundColor Yellow
        Write-Host ("  the engine writes it in " + (Join-Path $Packs "<family>\expert-profile.txt")) -ForegroundColor DarkGray
        Pause-Any; return
    }
    $fam = $fams[0]
    if ($fams.Count -gt 1) {
        Clear-Host; Write-Bar "Experts"
        $i = 0; foreach ($f in $fams) { $i++; Write-Host ("  [" + $i + "] " + $f) }
        $sel = Read-Host "  number"
        $n = 1; [void][int]::TryParse($sel, [ref]$n)
        if ($n -ge 1 -and $n -le $fams.Count) { $fam = $fams[$n - 1] } else { return }
    }
    $file = Join-Path $Packs ($fam + "\expert-profile.txt")
    $esc = [char]27
    $selL = 0; $selE = 0; $pan = 0
    while ($true) {
        $heat = Get-Heat $file
        $max = [long]1
        foreach ($l in $heat.Counts.Keys) { foreach ($e in $heat.Counts[$l].Keys) { if ($heat.Counts[$l][$e] -gt $max) { $max = $heat.Counts[$l][$e] } } }
        try { $cols = [Console]::WindowWidth - 7 } catch { $cols = 150 }
        $cols = [math]::Max(30, [math]::Min($heat.Experts, $cols))
        $panMax = [math]::Max(0, $heat.Experts - $cols)
        if ($selE -lt $pan) { $pan = $selE }
        if ($selE -ge $pan + $cols) { $pan = $selE - $cols + 1 }
        if ($pan -gt $panMax) { $pan = $panMax }
        Clear-Host
        Write-Bar ("Experts   " + $fam)
        Write-Host ("  " + $heat.Layers + " layers x " + $heat.Experts + " experts, " + $heat.Total + " uses.  cols " + ($pan + 1) + "-" + ($pan + $cols)) -ForegroundColor DarkGray
        Write-Host (Get-LiveLine) -ForegroundColor Cyan
        $l = 0
        while ($l -lt $heat.Layers) {
            $line = "  L" + $l.ToString("00") + " "
            $e = $pan
            while ($e -lt $pan + $cols) {
                $c = 0
                if ($heat.Counts.ContainsKey($l) -and $heat.Counts[$l].ContainsKey($e)) { $c = $heat.Counts[$l][$e] }
                $v = [double]$c / [double]$max
                $col = Get-HeatColor $v
                if ($l -eq $selL -and $e -eq $selE) {
                    $line += $esc + "[48;2;220;220;220m" + $esc + "[38;2;0;0;0m#"
                } elseif ($c -eq 0) {
                    $line += $esc + "[38;2;22;22;22m."
                } else {
                    $line += $esc + "[38;2;" + $col + "m#"
                }
                $e++
            }
            $line += $esc + "[0m"
            Write-Host $line
            $l++
        }
        $sc = 0
        if ($heat.Counts.ContainsKey($selL) -and $heat.Counts[$selL].ContainsKey($selE)) { $sc = $heat.Counts[$selL][$selE] }
        $pct = [math]::Round(100.0 * $sc / [math]::Max(1, $max), 1)
        Write-Host ""
        Write-Host ("  L" + $selL + " E" + $selE + "   " + $sc + " uses   " + $pct + "% of peak") -ForegroundColor Yellow
        Write-Host "  arrows move   [A]/[D] pan   [R] reload   [Esc] back" -ForegroundColor DarkGray
        $k = [Console]::ReadKey($true)
        switch ($k.Key) {
            "Escape" { return }
            "UpArrow" { if ($selL -gt 0) { $selL-- } }
            "DownArrow" { if ($selL -lt $heat.Layers - 1) { $selL++ } }
            "LeftArrow" { if ($selE -gt 0) { $selE-- } }
            "RightArrow" { if ($selE -lt $heat.Experts - 1) { $selE++ } }
            "A" { $pan = [math]::Max(0, $pan - $cols); $selE = [math]::Max(0, $selE - $cols) }
            "D" { $pan = [math]::Min($panMax, $pan + $cols); $selE = [math]::Min($heat.Experts - 1, $selE + $cols) }
        }
    }
}

# ---------------------------------------------------------------------------
# Update / rollback
# ---------------------------------------------------------------------------
function Show-Update {
    Clear-Host
    Write-Bar "Update the engine source"
    $cands = @(Get-ChildItem $Root -Directory | Where-Object { $_.Name -like "engine-*" -and (Test-Path (Join-Path $_.FullName "CMakeLists.txt")) })
    Write-Host "  Drop a new unpacked engine source beside this folder as engine-<name>, then come back." -ForegroundColor DarkGray
    Write-Host ""
    if ($cands.Count -eq 0) { Write-Host "  no engine-* folder found" -ForegroundColor Yellow }
    $i = 0
    foreach ($c in $cands) {
        $i++
        $mark = Join-Path $c.FullName "VERSION"
        $when = $c.LastWriteTime
        if (Test-Path $mark) { $when = (Get-Item $mark).LastWriteTime }
        Write-Host ("  [" + $i + "] " + $c.Name + "   " + $when)
    }
    Write-Host ""
    $backs = @(Get-ChildItem $BackupDir -Filter "hyper-*.exe" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending)
    if ($backs.Count -gt 0) {
        Write-Host "  backups:" -ForegroundColor Gray
        $j = 0
        foreach ($bk in $backs) { $j++; Write-Host ("  [b" + $j + "] " + $bk.Name + "   " + $bk.LastWriteTime) }
    }
    Write-Host ""
    Write-Host "  [number] rebuild from that source (old engine saved to backup\)   [bN] roll back   [Esc] back"
    $line = Read-Host "  choice"
    if ($line -match '^b(\d+)$') {
        $idx = [int]$Matches[1] - 1
        if ($idx -ge 0 -and $idx -lt $backs.Count) {
            New-Item -ItemType Directory -Path (Split-Path -Parent $EngineOut) -Force | Out-Null
            Copy-Item $backs[$idx].FullName $EngineOut -Force; $script:Engine = $EngineOut
            Write-Host ("  restored " + $backs[$idx].Name) -ForegroundColor Green
        }
        Pause-Any; return
    }
    $n = 0
    if ([int]::TryParse($line, [ref]$n) -and $n -ge 1 -and $n -le $cands.Count) {
        $src = $cands[$n - 1].FullName
        New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
        if (Test-Path $Engine) {
            $tag = Get-Date -Format "yyyyMMdd-HHmmss"
            Copy-Item $Engine (Join-Path $BackupDir ("hyper-" + $tag + ".exe")) -Force
            Write-Host "  old engine saved to backup\" -ForegroundColor DarkGray
        }
        $specs = Get-Specs
        $b = Get-BuildConfig $specs
        $ba = Get-BuildArgs $b
        $ba.Configure = @("-S", $src, "-B", $ba.Dir, "-G", "Visual Studio 17 2022", "-A", "x64",
                          "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON",
                          "-DGGML_NATIVE=ON", "-DSTRATA_PORTABLE=OFF",
                          "-DCMAKE_CUDA_ARCHITECTURES=$($b.Arch)")
        Write-Host ("  building " + (Split-Path $src -Leaf) + " ...") -ForegroundColor Gray
        & cmake @($ba.Configure)
        if ($LASTEXITCODE -eq 0) { & cmake @($ba.Build) }
        if ($LASTEXITCODE -ne 0) { Write-Host "  [FAIL] build failed; the old engine is untouched" -ForegroundColor Red; Pause-Any; return }
        $out = $null
        if (Test-Path $ba.Exe) { $out = $ba.Exe } elseif (Test-Path $ba.ExeAlt) { $out = $ba.ExeAlt }
        if ($out) { Copy-Item $out $EngineOut -Force; $script:Engine = $EngineOut; Write-Host ("  engine: " + $EngineOut) -ForegroundColor Green }
        Pause-Any
    }
}

# ---------------------------------------------------------------------------
# Non-interactive checks
# ---------------------------------------------------------------------------
function Show-SelfTest {
    $s = Get-Specs
    Write-Host "GPU:  $($s.GPU)  cc $($s.CC)  arch $($s.Arch)"
    Write-Host "CPU:  $($s.CPU)  $($s.Cores)c/$($s.Threads)t  recommended threads $($s.RecThreads)"
    Write-Host "RAM:  $($s.RAM) GB"
    $cat = Get-Catalog
    $set = @($cat.models | Where-Object { -not [string]::IsNullOrWhiteSpace($_.gguf) -and (Test-Path $_.gguf) }).Count
    Write-Host "models: $($set)/$(@($cat.models).Count) configured"
    foreach ($m in $cat.models) { Write-Host ("  " + $m.id.PadRight(14) + " " + $m.family.PadRight(9) + " " + $m.title) }
    Write-Host ("engine: " + (Test-Path $Engine))
}

if ($DiscoverTest) {
    $d = Get-Discovered
    Write-Host ("found: " + $d.Count)
    foreach ($x in $d) { Write-Host ("  " + $x.Family.PadRight(9) + " " + $x.GB.ToString().PadLeft(6) + " GB  " + $x.Path) }
    exit 0
}

if ($HeatTest) {
    $file = $env:LAB_PROFILE
    if (-not $file -or -not (Test-Path $file)) { Write-Host "set LAB_PROFILE to an expert-profile.txt"; exit 1 }
    $heat = Get-Heat $file
    $max = [long]1
    foreach ($l in $heat.Counts.Keys) { foreach ($e in $heat.Counts[$l].Keys) { if ($heat.Counts[$l][$e] -gt $max) { $max = $heat.Counts[$l][$e] } } }
    $esc = [char]27
    $cols = 64
    Write-Host ("$($heat.Layers) layers x $($heat.Experts) experts, $($heat.Total) uses, peak $max")
    $l = 0
    while ($l -lt [math]::Min($heat.Layers, 41)) {
        $line = "  L" + $l.ToString("00") + " "
        $e = 0
        while ($e -lt [math]::Min($heat.Experts, $cols)) {
            $c = 0
            if ($heat.Counts.ContainsKey($l) -and $heat.Counts[$l].ContainsKey($e)) { $c = $heat.Counts[$l][$e] }
            if ($c -eq 0) { $line += $esc + "[38;2;22;22;22m." }
            else { $line += $esc + "[38;2;" + (Get-HeatColor ([double]$c / [double]$max)) + "m#" }
            $e++
        }
        Write-Host ($line + $esc + "[0m")
        $l++
    }
    exit 0
}

if ($HomeTest) {
    $cat = Get-Catalog
    if ($env:LAB_MODEL) { $cat.models[0].gguf = $env:LAB_MODEL }
    Show-Home $cat
    exit 0
}

if ($ConfigTest) {
    $s = Get-Specs
    $b = Get-BuildConfig $s
    $ba = Get-BuildArgs $b
    Write-Host ("cmake " + ($ba.Configure -join " "))
    Write-Host ("cmake " + ($ba.Build -join " "))
    $path = $env:LAB_MODEL
    if ($path) {
        $cat = Get-Catalog
        $m = $cat.models[0]
        $m.gguf = $path
        $out = Join-Path $PSScriptRoot "run\_test.json"
        New-RunConfig $m (Join-Path $Packs ($m.family + "\tokenizer")) (Join-Path $Packs ($m.family + "\expert-profile.txt")) $out
        Get-Content $out -Raw
        Remove-Item $out -Force
    }
    exit 0
}

if ($SelfTest) { Show-SelfTest; exit 0 }

if (-not (Test-Path $Engine)) { Show-Build (Get-Specs) }

while ($true) {
    $cat = Get-Catalog
    Show-Home $cat
    $ready = Get-ReadyModels $cat
    $k = [Console]::ReadKey($true)
    if ($k.Key -eq "Escape") { continue }
    $n = 0
    if ([int]::TryParse([string]$k.KeyChar, [ref]$n)) {
        if ($n -ge 1 -and $n -le $ready.Count) {
            if (Test-Model $ready[$n - 1]) { Start-Model $ready[$n - 1]; Pause-Any }
        }
        continue
    }
    switch ($k.Key) {
        "B" { Show-Build (Get-Specs) }
        "M" { Show-Models $cat }
        "E" { Show-Experts }
        "L" { Show-Logs }
        "U" { Show-Update }
        "S" {
            $procs = Get-ServerProcs
            if ($procs.Count -eq 0) { Write-Host "  no server is running." -ForegroundColor Yellow }
            elseif (AskYes "stop the server and its engine") {
                $rport = 8080
                $mm = [regex]::Match($procs[0].CommandLine, '--port\s+(\d+)')
                if ($mm.Success) { $rport = [int]$mm.Groups[1].Value }
                $n2 = Stop-Server $rport
                Write-Host ("  stopped " + $n2 + " process tree(s).") -ForegroundColor Green
            }
            Pause-Any
        }
        "Q" { Clear-Host; exit 0 }
    }
}
