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

# ---------------------------------------------------------------------------
# Console: VT sequences for color, UTF-8 for the frame characters.
# Every glyph below is built from a code point so this file stays pure ASCII
# (Windows PowerShell 5.1 reads .ps1 files as ANSI without a BOM).
# ---------------------------------------------------------------------------
$script:E = [char]27
$script:Ansi = -not [Console]::IsOutputRedirected
try {
    Add-Type -Namespace Lab32 -Name Con -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern IntPtr GetStdHandle(int n);
[DllImport("kernel32.dll")] public static extern bool GetConsoleMode(IntPtr h, out uint m);
[DllImport("kernel32.dll")] public static extern bool SetConsoleMode(IntPtr h, uint m);
"@ -ErrorAction Stop
    $hnd = [Lab32.Con]::GetStdHandle(-11)
    $mode = [uint32]0
    if ([Lab32.Con]::GetConsoleMode($hnd, [ref]$mode)) { [void][Lab32.Con]::SetConsoleMode($hnd, $mode -bor 0x4) }
    if (-not [Console]::IsOutputRedirected) { $script:Ansi = $true }
} catch { }

$script:Unicode = $false
try {
    [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
    if ([Console]::OutputEncoding.CodePage -eq 65001) { $script:Unicode = $true }
} catch { }

if ($script:Unicode) {
    $script:B = @{
        TL = [char]0x256D; TR = [char]0x256E; BL = [char]0x2570; BR = [char]0x256F
        H  = [char]0x2500; V  = [char]0x2502
        ML = [char]0x251C; MR = [char]0x2524
        TOP = [char]0x252C; BOT = [char]0x2534
    }
} else {
    $script:B = @{ TL = "+"; TR = "+"; BL = "+"; BR = "+"; H = "-"; V = "|"; ML = "+"; MR = "+"; TOP = "+"; BOT = "+" }
}

try { $Host.UI.RawUI.WindowTitle = "HyperStrata Lab" } catch { }

function C([string]$rgb, [string]$text) {
    if (-not $script:Ansi) { return "$text" }
    return "$script:E[38;2;${rgb}m$text$script:E[0m"
}
function CB([string]$rgb, [string]$text) {
    if (-not $script:Ansi) { return "$text" }
    return "$script:E[1m$script:E[38;2;${rgb}m$text$script:E[0m"
}
function BG([string]$rgb, [string]$text, [string]$fg) {
    if (-not $script:Ansi) { return "$text" }
    return "$script:E[48;2;${rgb}m$script:E[38;2;${fg}m$text$script:E[0m"
}
function Vis([string]$s) { return [regex]::Replace($s, "$([char]27)\[[0-9;]*m", "") }

# Pad (or trim) to exactly $n visible characters, escape sequences preserved.
function Fit([string]$s, [int]$n) {
    if ($null -eq $s) { $s = "" }
    $vis = Vis $s
    if ($vis.Length -eq $n) { return $s }
    if ($vis.Length -lt $n) { return $s + (" " * ($n - $vis.Length)) }
    $sb = New-Object System.Text.StringBuilder
    $count = 0; $i = 0
    while ($i -lt $s.Length -and $count -lt $n) {
        if ($s[$i] -eq $script:E) {
            $j = $i
            while ($j -lt $s.Length -and $s[$j] -ne "m") { [void]$sb.Append($s[$j]); $j++ }
            if ($j -lt $s.Length) { [void]$sb.Append("m"); $j++ }
            $i = $j
        } else {
            [void]$sb.Append($s[$i]); $count++; $i++
        }
    }
    [void]$sb.Append("$script:E[0m")
    return $sb.ToString()
}

function Get-FrameWidth {
    $w = 100
    try { $w = [Console]::WindowWidth } catch { }
    if ($null -eq $w -or $w -le 0) { $w = 100 }
    if ($w -lt 60) { $w = 60 }
    if ($w -gt 118) { $w = 118 }
    return $w
}
function Get-FrameHeight {
    $h = 40
    try { $h = [Console]::WindowHeight } catch { }
    if ($null -eq $h -or $h -le 0) { $h = 40 }
    return $h
}

$script:Tabs = @("Dashboard", "Models", "Build", "Experts", "Logs", "Update")
$script:Tab = "Dashboard"
$script:Quit = $false
$script:DashSel = 0
$script:DashMsg = ""
$script:Task = @{ Title = ""; Lines = @() }

function Get-Tab-Bar([int]$inner) {
    $e = $script:E
    $parts = @()
    foreach ($t in $script:Tabs) {
        if ($t -eq $script:Tab) {
            if ($script:Ansi) { $parts += "$e[1m$e[48;2;56;189;248m$e[38;2;8;25;38m " + $t + " $e[0m" }
            else { $parts += "[" + $t + "]" }
        } else {
            $parts += (C "107;114;128" (" " + $t + " "))
        }
    }
    $line = ($parts -join "")
    return Fit $line $inner
}

function Get-Header-Right {
    $info = Get-ServerInfoCached
    if ($info.Running) {
        $m = "$($info.Model)"
        if ([string]::IsNullOrWhiteSpace($m)) { $m = "loading" }
        if ($m.Length -gt 28) { $m = $m.Substring(0, 27) + "~" }
        return (BG "20;83;45" " RUNNING " "74;222;128") + (C "107;114;128" (" " + $m + " :" + $info.Port))
    }
    return (BG "39;39;42" " STOPPED " "161;161;170")
}

function Write-Frame {
    param(
        [string]$Tab = "",
        [string]$Subtitle = "",
        [string[]]$Body = @(),
        [string]$Hint = "",
        [switch]$NoClear
    )
    if (-not $NoClear -and -not [Console]::IsOutputRedirected) { Clear-Host }
    $W = Get-FrameWidth
    $C = $W - 4
    $b = $script:B
    $v = [string]$b.V
    $h = [string]$b.H
    $top = [string]$b.TL + ($h * ($W - 2)) + [string]$b.TR
    $sep = [string]$b.ML + ($h * ($W - 2)) + [string]$b.MR
    $bot = [string]$b.BL + ($h * ($W - 2)) + [string]$b.BR

    $label = $Tab
    if (-not $label) { $label = $script:Tab }
    $left = (CB "229;231;235" " HyperStrata") + (C "75;85;99" "  /  ") + (C "56;189;248" $label)
    if ($Subtitle) { $left += (C "107;114;128" (" " + $Subtitle + " ")) }
    $right = Get-Header-Right
    $gap = $C - (Vis $left).Length - (Vis $right).Length
    if ($gap -lt 1) { $head = Fit $left $C }
    else { $head = $left + (" " * $gap) + $right }

    $maxBody = [Math]::Max(6, (Get-FrameHeight) - 8)
    if ($Body.Count -gt $maxBody) {
        $Body = @($Body[0..($maxBody - 2)]) + @((C "75;85;99" "  ..."))
    }

    if ($script:Ansi) { Write-Host (C "45;52;64" $top) } else { Write-Host $top }
    Write-Host ($v + " " + (Fit $head $C) + " " + $v)
    Write-Host ($v + " " + (Get-Tab-Bar $C) + " " + $v)
    if ($script:Ansi) { Write-Host (C "45;52;64" $sep) } else { Write-Host $sep }
    foreach ($line in $Body) { Write-Host ($v + " " + (Fit $line $C) + " " + $v) }
    if ($script:Ansi) { Write-Host (C "45;52;64" $sep) } else { Write-Host $sep }
    if (-not $Hint) { $Hint = (C "75;85;99" " tab switch   esc back   q quit ") }
    Write-Host ($v + " " + (Fit $Hint $C) + " " + $v)
    if ($script:Ansi) { Write-Host (C "45;52;64" $bot) } else { Write-Host $bot }
}

function KC([string]$key) { return (CB "234;179;8" $key) }
function Mute([string]$text) { return (C "107;114;128" $text) }
function Rule([int]$n) { $w = [Math]::Max(4, $n); return ([string]$script:B.H) * $w }

function Step-Tab([int]$d) {
    $i = [Array]::IndexOf($script:Tabs, $script:Tab)
    if ($i -lt 0) { $i = 0 }
    $i = ($i + $d + $script:Tabs.Count) % $script:Tabs.Count
    $script:Tab = $script:Tabs[$i]
}

function Nav-Key($k) {
    $shift = (($k.Modifiers -band [ConsoleModifiers]::Shift) -ne 0)
    if ($k.Key -eq [ConsoleKey]::Tab) {
        if ($shift) { Step-Tab -1 } else { Step-Tab 1 }
        return $true
    }
    if ($k.KeyChar -eq "[") { Step-Tab -1; return $true }
    if ($k.KeyChar -eq "]") { Step-Tab 1; return $true }
    $ks = $k.Key.ToString()
    if ($ks -match '^F([1-6])$') { $script:Tab = $script:Tabs[[int]$Matches[1] - 1]; return $true }
    if ($k.KeyChar -eq "Q") { $script:Quit = $true; return $true }
    return $false
}

# ---------------------------------------------------------------------------
# Tiny prompt helpers for value entry (they draw below the frame on purpose,
# the same place a terminal app puts its command line).
# ---------------------------------------------------------------------------
function Ask($prompt, $current) {
    if ($null -eq $current) { $current = "" }
    Write-Host ""
    Write-Host ("  " + (C "56;189;248" "> ") + (C "229;231;235" $prompt) + (C "75;85;99" (" [" + $current + "]"))) -NoNewline
    Write-Host " " -NoNewline
    $v = Read-Host
    if ([string]::IsNullOrWhiteSpace($v)) { return $current }
    return $v.Trim()
}
function AskYes($prompt) {
    Write-Host ""
    Write-Host ("  " + (C "234;179;8" "? ") + (C "229;231;235" $prompt) + (C "75;85;99" " [y/N] ")) -NoNewline
    $v = Read-Host
    return ($v -match '^(y|yes)$')
}
function Pause-Any {
    Write-Host ""
    Write-Host ("  " + (C "75;85;99" "press any key")) -NoNewline
    [void][Console]::ReadKey($true)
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

$script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
function Get-ServerInfoCached {
    $age = ((Get-Date) - $script:ServerCache.At).TotalSeconds
    if ($script:ServerCache.Info -and $age -lt 2) { return $script:ServerCache.Info }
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
        if ($procId) { & taskkill /PID $procId /T /F 2>$null | Out-Null; $killed++ }
    }
    $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
    return $killed
}

function Get-ReadyModels($cat) {
    return @($cat.models | Where-Object {
        (-not [string]::IsNullOrWhiteSpace($_.gguf)) -and (Test-Path $_.gguf)
    })
}

# ---------------------------------------------------------------------------
# Task screen (build progress, model start progress)
# ---------------------------------------------------------------------------
function Paint-Task {
    Write-Frame -Tab "Dashboard" -Subtitle $script:Task.Title -Body $script:Task.Lines -Hint (C "107;114;128" " working ... please wait")
}
function Task-Start([string]$title) {
    $script:Task = @{ Title = $title; Lines = @(); }
    Paint-Task
}
function Task-Line([string]$text) {
    $script:Task.Lines += $text
    if ($script:Task.Lines.Count -gt 14) {
        $script:Task.Lines = @($script:Task.Lines | Select-Object -Last 14)
    }
    Paint-Task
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
        Write-Host ""
        Write-Host ("  " + (C "234;179;8" "no .gguf found in the usual folders."))
        Write-Host ("  " + (C "107;114;128" "set HYPER_MODELS to your models folder, or type the path."))
        return (Ask "GGUF path" $m.gguf)
    }
    $sel = 0
    while ($true) {
        $W = Get-FrameWidth; $C = $W - 4
        $body = @("")
        $body += ("  " + (C "107;114;128" "Found " + $list.Count + " model files.  Enter picks one."))
        $body += ""
        $tw = [math]::Max(18, $C - 26)
        $head = "    " + ("FILE".PadRight($tw)) + "  " + ("SIZE".PadLeft(7)) + "  FAMILY"
        $body += ("  " + (C "75;85;99" $head))
        $i = 0
        foreach ($x in $list) {
            $name = $x.Name
            if ($name.Length -gt $tw) { $name = $name.Substring(0, $tw - 3) + "..." }
            $fam = $x.Family
            if (-not $fam) { $fam = "?" }
            if ($i -eq $sel) {
                $plain = "  > " + $name.PadRight($tw) + "  " + ("$($x.GB) GB").PadLeft(7) + "  " + $fam
                $body += (BG "30;58;95" (Fit $plain $C) "229;231;235")
            } else {
                $body += ("    " + (C "229;231;235" $name.PadRight($tw)) + "  " + (C "107;114;128" ("$($x.GB) GB").PadLeft(7)) + "  " + (C "167;139;250" $fam))
            }
            $i++
        }
        $body += ""
        $hint = (KC "up/down") + (Mute " select   ") + (KC "enter") + (Mute " use   ") + (KC "m") + (Mute " type a path   ") + (KC "esc") + (Mute " cancel")
        Write-Frame -Tab "Models" -Subtitle "Pick a GGUF" -Body $body -Hint $hint
        $k = [Console]::ReadKey($true)
        if (Nav-Key $k) { return $m.gguf }
        switch ($k.Key) {
            "Escape" { return $m.gguf }
            "UpArrow" { if ($sel -gt 0) { $sel-- } }
            "DownArrow" { if ($sel -lt $list.Count - 1) { $sel++ } }
            "Enter" {
                $pick = $list[$sel]
                if ($pick.Family) { $m.family = $pick.Family }
                if ($pick.Mmproj) { $m.mmproj = $pick.Mmproj }
                return $pick.Path
            }
        }
        if ($k.KeyChar -eq "M" -or $k.KeyChar -eq "m") { return (Ask "GGUF path" $m.gguf) }
    }
}

# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
function Get-ModelProblem($m) {
    if ([string]::IsNullOrWhiteSpace($m.gguf)) { return "set the GGUF path first (Models tab)" }
    if (-not (Test-Path $m.gguf)) { return ("the model file does not exist: " + $m.gguf) }
    if ([int]$m.top_k -lt 1 -or [int]$m.top_k -gt 64) { return "top_k must be 1..64" }
    if ([double]$m.top_p -le 0 -or [double]$m.top_p -gt 1) { return "top_p must be above 0 and at most 1" }
    if ($m.family -eq "inkling2" -and $m.kv -ne "q4_0") { return "Inkling 2 uses q4_0 KV only" }
    if ($m.vision) {
        if ([string]::IsNullOrWhiteSpace($m.mmproj)) { return "vision is on, so the mmproj path is needed" }
        if (-not (Test-Path $m.mmproj)) { return ("the mmproj file does not exist: " + $m.mmproj) }
        if (-not (Test-Path $VisionExe)) { return "no picture encoder: build with vision on in the Build tab" }
    }
    return ""
}

function Start-Model($m) {
    $busy = Get-PortState $m.port
    if ($busy) {
        if (-not (AskYes ("port " + $m.port + " is in use (pid " + $busy + "). stop it and start this model"))) { return $false }
        [void](Stop-Server $m.port)
        Start-Sleep -Seconds 2
    }
    Task-Start ("Starting " + $m.title)
    Task-Line (Mute ("  model   " + $m.gguf))
    Task-Line (Mute ("  context " + $m.ctx + "   kv " + $m.kv + "   threads " + $m.threads))
    $pack = Join-Path $Packs $m.family
    if (-not (Test-Path $pack)) { New-Item -ItemType Directory -Path $pack -Force | Out-Null }
    $tok = Join-Path $pack "tokenizer"
    if (-not (Test-Path (Join-Path $tok "vocab.json"))) {
        Task-Line (C "234;179;8" "  first run: reading the vocabulary from the GGUF ...")
        & python (Join-Path $Root "tools\strata_tokenizer.py") --gguf $m.gguf --out $pack
        if ($LASTEXITCODE -ne 0) {
            Task-Line (C "239;68;68" "  [FAIL] the vocabulary could not be read")
            Task-Line (Mute "  press any key to return")
            [void][Console]::ReadKey($true)
            return $false
        }
    }
    $profile = Join-Path $pack "expert-profile.txt"
    if (-not (Test-Path $profile)) { New-Item -ItemType File -Path $profile -Force | Out-Null }
    if (-not (Test-Path $Logs)) { New-Item -ItemType Directory -Path $Logs -Force | Out-Null }
    $cfgPath = Get-RunConfigPath $m
    New-RunConfig $m $tok $profile $cfgPath
    Task-Line (C "56;189;248" "  launching the server ...")
    $cmd = 'python -u serve\server.py --engine strata --config "' + $cfgPath + '" --port ' + $m.port + ' --open'
    Start-Process -FilePath "cmd.exe" -ArgumentList "/k", $cmd -WorkingDirectory $Root | Out-Null
    $ok = $false
    for ($i = 0; $i -lt 120; $i++) {
        Start-Sleep -Seconds 1
        if (($i % 5) -eq 0) { Task-Line (Mute ("  waiting for /health ... " + $i + " s")) }
        try {
            $h = Invoke-RestMethod -Uri ("http://127.0.0.1:" + $m.port + "/health") -TimeoutSec 1
            if ($h) { $ok = $true; break }
        } catch { }
    }
    if ($ok) {
        $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
        Task-Line (C "74;222;128" "  server is up")
        Task-Line (C "229;231;235" ("  http://127.0.0.1:" + $m.port + "/v1"))
        Task-Line ""
        Task-Line (Mute "  press any key to return to the dashboard")
    } else {
        Task-Line (C "234;179;8" "  the server did not answer in 120 s")
        Task-Line (Mute "  check the server window, or the Logs tab")
        Task-Line ""
        Task-Line (Mute "  press any key to return")
    }
    [void][Console]::ReadKey($true)
    return $ok
}

function Invoke-Launch($m) {
    if (-not (Test-Path $Engine)) { $script:DashMsg = C "239;68;68" "no engine yet: open the Build tab and press B"; return }
    $problem = Get-ModelProblem $m
    if ($problem) { $script:DashMsg = C "239;68;68" $problem; return }
    $ok = Start-Model $m
    if ($ok) { $script:DashMsg = C "74;222;128" ("running: " + $m.title) }
    else { $script:DashMsg = C "239;68;68" ("the server did not start; see the Logs tab (" + $m.title + ")") }
}

function Show-Dashboard {
    param([switch]$Once)
    while ($true) {
        $cat = Get-Catalog
        $all = @($cat.models)
        if ($all.Count -eq 0) { $script:DashSel = 0 }
        elseif ($script:DashSel -ge $all.Count) { $script:DashSel = $all.Count - 1 }
        elseif ($script:DashSel -lt 0) { $script:DashSel = 0 }
        $ready = Get-ReadyModels $cat
        # The header already caches this for two seconds; reuse it so holding an
        # arrow key does not run a CIM query on every repaint.
        $si = Get-ServerInfoCached
        $W = Get-FrameWidth; $C = $W - 4
        $body = @("")

        if (Test-Path $Engine) {
            $e = Get-Item $Engine
            $rel = $e.FullName
            if ($rel.StartsWith($Root)) { $rel = $rel.Substring($Root.Length).TrimStart('\') }
            $body += ("  " + (C "107;114;128" "ENGINE   ") + (C "74;222;128" $rel) + (Mute ("  " + [math]::Round($e.Length / 1MB, 1) + " MB   built " + $e.LastWriteTime.ToString("dd MMM HH:mm"))))
        } else {
            $body += ("  " + (C "107;114;128" "ENGINE   ") + (C "239;68;68" "not built") + (Mute "   open the Build tab and press B"))
        }
        $pic = if (Test-Path $VisionExe) { C "74;222;128" "ready" } else { C "107;114;128" "not built" }
        $body += ("  " + (C "107;114;128" "PICTURES ") + $pic + (Mute ("   data " + $LabHome)))
        if ($si.Running) {
            $body += ("  " + (C "107;114;128" "SERVER   ") + (C "74;222;128" "running") + (C "229;231;235" ("   " + $si.Model)) + (Mute ("   http://127.0.0.1:" + $si.Port + "/v1")))
        } else {
            $body += ("  " + (C "107;114;128" "SERVER   ") + (C "107;114;128" "stopped"))
        }
        $body += ""
        $body += ("  " + (CB "56;189;248" "MODELS") + (Mute ("   " + $ready.Count + " of " + $all.Count + " files ready")))
        $body += ""

        $tw = [math]::Max(18, $C - 44)
        $head = "    " + ("MODEL".PadRight($tw)) + "  " + ("CONTEXT".PadLeft(7)) + "  " + ("KV".PadRight(5)) + "  FILE"
        $body += ("  " + (C "75;85;99" $head))
        $i = 0
        foreach ($m in $all) {
            $ok = (-not [string]::IsNullOrWhiteSpace($m.gguf)) -and (Test-Path $m.gguf)
            $title = "$($m.title)"
            if ($title.Length -gt $tw) { $title = $title.Substring(0, $tw - 3) + "..." }
            $file = if ($ok) { "ready" } else { "no file" }
            $pics = if ($m.vision) { " + pics" } else { "" }
            if ($i -eq $script:DashSel) {
                $plain = "  > " + $title.PadRight($tw) + "  " + ("$($m.ctx)").PadLeft(7) + "  " + ("$($m.kv)").PadRight(5) + "  " + $file + $pics
                $body += (BG "30;58;95" (Fit $plain $C) "229;231;235")
            } else {
                $stateCol = if ($ok) { C "74;222;128" $file } else { C "234;179;8" $file }
                $body += ("    " + (C "229;231;235" $title.PadRight($tw)) + "  " + (C "107;114;128" ("$($m.ctx)").PadLeft(7)) + "  " + (C "167;139;250" ("$($m.kv)").PadRight(5)) + "  " + $stateCol + (Mute $pics))
            }
            $i++
        }
        $body += ""
        if ($script:DashMsg) { $body += ("  " + $script:DashMsg) }
        else { $body += ("  " + (Mute "Enter runs the selected model and opens the chat page in a browser.")) }

        $hint = (KC "up/down") + (Mute " select   ") + (KC "enter") + (Mute " run   ") + (KC "s") + (Mute " stop   ") + (KC "tab") + (Mute " switch tab   ") + (KC "q") + (Mute " quit")
        Write-Frame -Tab "Dashboard" -Body $body -Hint $hint
        if ($Once) { return }

        $k = [Console]::ReadKey($true)
        if (Nav-Key $k) { return }
        $script:DashMsg = ""
        $digit = 0
        if ([int]::TryParse([string]$k.KeyChar, [ref]$digit) -and $digit -ge 1 -and $digit -le $all.Count) {
            $script:DashSel = $digit - 1
            Invoke-Launch $all[$script:DashSel]
            continue
        }
        switch ($k.Key) {
            "UpArrow" { if ($script:DashSel -gt 0) { $script:DashSel-- } }
            "DownArrow" { if ($script:DashSel -lt $all.Count - 1) { $script:DashSel++ } }
            "Enter" {
                if ($all.Count -gt 0) {
                    $m = $all[$script:DashSel]
                    $ok = (-not [string]::IsNullOrWhiteSpace($m.gguf)) -and (Test-Path $m.gguf)
                    if ($ok) { Invoke-Launch $m } else { $script:Tab = "Models"; return }
                }
            }
            "S" {
                $info = Get-ServerInfo
                if (-not $info.Running) { $script:DashMsg = C "234;179;8" "nothing is running" }
                elseif (AskYes ("stop the server on port " + $info.Port + " and its engine")) {
                    $n = Stop-Server $info.Port
                    $script:DashMsg = C "74;222;128" ("stopped " + $n + " process tree(s)")
                }
            }
            "Q" { $script:Quit = $true; return }
            "R" { }
        }
    }
}

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
function Invoke-Build($b) {
    Clear-Host
    Write-Host ""
    Write-Host ("  " + (CB "56;189;248" ("Building the engine for arch " + $b.Arch))) 
    Write-Host ("  " + (Mute "cmake output follows; the TUI comes back when it ends."))
    Write-Host ""
    $specs = Get-Specs
    $blockers = Get-BuildBlockers $specs
    if ($blockers.Count -gt 0) {
        foreach ($x in $blockers) { Write-Host ("  " + (C "239;68;68" ("[FAIL] " + $x))) }
        return
    }
    if ($env:CL) { Write-Host "  clearing a stray CL environment variable (it breaks nvcc)" -ForegroundColor DarkGray; Remove-Item Env:CL -ErrorAction SilentlyContinue }
    $ba = Get-BuildArgs $b
    Write-Host ("  " + (C "107;114;128" "configure:"))
    & cmake @($ba.Configure)
    if ($LASTEXITCODE -ne 0) { Write-Host ("  " + (C "239;68;68" "[FAIL] configure failed.")); return }
    Write-Host ""
    Write-Host ("  " + (C "107;114;128" "build (this is the long part):"))
    & cmake @($ba.Build)
    if ($LASTEXITCODE -ne 0) { Write-Host ("  " + (C "239;68;68" "[FAIL] build failed.")); return }
    $src = $null
    if (Test-Path $ba.Exe) { $src = $ba.Exe } elseif (Test-Path $ba.ExeAlt) { $src = $ba.ExeAlt }
    if (-not $src) { Write-Host ("  " + (C "239;68;68" "[FAIL] no hyper.exe was produced.")); return }
    New-Item -ItemType Directory -Path (Split-Path -Parent $EngineOut) -Force | Out-Null
    Copy-Item $src $EngineOut -Force
    $script:Engine = $EngineOut
    Write-Host ""
    Write-Host ("  " + (C "74;222;128" ("engine: " + $EngineOut)))
    if ($b.Vision -eq "1") {
        Write-Host ("  " + (C "107;114;128" "building the picture encoder ..."))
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
        if (Test-Path $VisionExe) { Write-Host ("  " + (C "74;222;128" ("picture encoder: " + $VisionExe))) }
        else { Write-Host ("  " + (C "234;179;8" "[WARN] the picture encoder did not build.")) }
    }
}

function Show-Build {
    param([switch]$Once)
    while ($true) {
        $specs = Get-Specs
        $b = Get-BuildConfig $specs
        $blockers = Get-BuildBlockers $specs
        $W = Get-FrameWidth; $C = $W - 4
        $body = @("")
        $body += ("  " + (C "107;114;128" "GPU  ") + (C "229;231;235" $specs.GPU) + (Mute ("   compute " + $specs.CC)))
        $body += ("  " + (C "107;114;128" "CPU  ") + (C "229;231;235" $specs.CPU) + (Mute ("   " + $specs.Cores + " cores / " + $specs.Threads + " threads   " + $specs.RAM + " GB")))
        if ($blockers.Count -gt 0) {
            $body += ""
            foreach ($x in $blockers) { $body += ("  " + (C "239;68;68" ("[STOP] " + $x))) }
        } else {
            $body += ("  " + (C "74;222;128" "toolchain and NVIDIA card look ready"))
        }
        $body += ""
        $body += ("  " + (CB "56;189;248" "PRESETS"))
        $presets = @(
            @("1", "RTX 20 (Turing)", "arch 75"),
            @("2", "RTX 30 (Ampere)", "arch 86"),
            @("3", "RTX 40 (Ada)", "arch 89"),
            @("4", "RTX 50 (Blackwell)", "arch 120"),
            @("5", "several cards", "arch 75;86;89;120"),
            @("6", "this PC's card", ("arch " + $specs.Arch))
        )
        foreach ($p in $presets) {
            $mark = if ($b.Arch -eq ($p[2] -replace 'arch ', '')) { C "74;222;128" " *" } else { "  " }
            $body += ("   " + (KC $p[0]) + $mark + "  " + (C "229;231;235" $p[1].PadRight(20)) + (Mute $p[2]))
        }
        $body += ""
        $body += ("  " + (CB "56;189;248" "SETTINGS"))
        $body += ("     " + (C "229;231;235" "arch  ".PadRight(10)) + (C "234;179;8" $b.Arch.PadRight(18)) + (Mute "A change"))
        $body += ("     " + (C "229;231;235" "jobs  ".PadRight(10)) + (C "234;179;8" $b.Jobs.PadRight(18)) + (Mute "J change"))
        $body += ("     " + (C "229;231;235" "dir   ".PadRight(10)) + (C "234;179;8" $b.Dir.PadRight(18)) + (Mute "D change"))
        $vision = if ($b.Vision -eq "1") { "on" } else { "off" }
        $body += ("     " + (C "229;231;235" "pictures".PadRight(10)) + (C "234;179;8" $vision.PadRight(18)) + (Mute "V toggle"))
        $body += ""
        $ba = Get-BuildArgs $b
        $confText = ("cmake " + ($ba.Configure -join " ")).Replace($Root, ".")
        $buildText = ("cmake " + ($ba.Build -join " ")).Replace($Root, ".")
        $body += ("  " + (C "107;114;128" "configure  ") + (C "75;85;99" $confText))
        $body += ("  " + (C "107;114;128" "build      ") + (C "75;85;99" $buildText))
        $body += ""
        $body += ("  " + (Mute "Native build: GGML_NATIVE=ON, STRATA_PORTABLE=OFF."))
        $body += ""
        $hint = (KC "b") + (Mute " build   ") + (KC "x") + (Mute " clean folder   ") + (Mute "1-6 preset   ") + (KC "tab") + (Mute " switch tab")
        Write-Frame -Tab "Build" -Body $body -Hint $hint
        if ($Once) { return }

        $k = [Console]::ReadKey($true)
        if (Nav-Key $k) { return }
        $changed = $false
        switch ($k.Key) {
            "D1" { $b.Arch = "75"; $changed = $true }
            "D2" { $b.Arch = "86"; $changed = $true }
            "D3" { $b.Arch = "89"; $changed = $true }
            "D4" { $b.Arch = "120"; $changed = $true }
            "D5" { $b.Arch = "75;86;89;120"; $changed = $true }
            "D6" { $b.Arch = $specs.Arch; $changed = $true }
            "Escape" { $script:Tab = "Dashboard"; return }
            "B" { Invoke-Build $b; Pause-Any }
            "X" {
                $ba2 = Get-BuildArgs $b
                if (-not (Test-Path $ba2.Dir)) { $body = $body; Write-Host ("  " + (C "234;179;8" "nothing to clean: the folder does not exist.")); Pause-Any }
                elseif (-not (Test-Path (Join-Path $ba2.Dir "CMakeCache.txt"))) {
                    Write-Host ("  " + (C "239;68;68" "that folder is not a cmake build folder; not touching it.")); Pause-Any
                } else {
                    $mb = [math]::Round((Get-ChildItem $ba2.Dir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum / 1MB, 0)
                    if (AskYes ("delete " + $ba2.Dir + " (" + $mb + " MB)")) {
                        Remove-Item $ba2.Dir -Recurse -Force
                        Write-Host ("  " + (C "74;222;128" "removed; the next build starts clean."))
                        Pause-Any
                    }
                }
            }
        }
        if ($changed) { Save-BuildConfig $b }
        if ($k.KeyChar -eq "A") { $b.Arch = Ask "CUDA arch (e.g. 86 or 75;86;89;120)" $b.Arch; Save-BuildConfig $b }
        elseif ($k.KeyChar -eq "J") { $b.Jobs = Ask "parallel jobs" $b.Jobs; Save-BuildConfig $b }
        elseif ($k.KeyChar -eq "D") { $b.Dir = Ask "build folder" $b.Dir; Save-BuildConfig $b }
        elseif ($k.KeyChar -eq "V") {
            if ($b.Vision -eq "1") { $b.Vision = "0" } else { $b.Vision = "1" }
            Save-BuildConfig $b
        }
    }
}

# ---------------------------------------------------------------------------
# Run config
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

# ---------------------------------------------------------------------------
# Models tab + editor
# ---------------------------------------------------------------------------
function Show-Models {
    $cat = Get-Catalog
    $sel = [int]$script:ModelSel
    while ($true) {
        $cat = Get-Catalog
        $all = @($cat.models)
        if ($all.Count -eq 0) { $sel = 0 }
        elseif ($sel -ge $all.Count) { $sel = $all.Count - 1 }
        elseif ($sel -lt 0) { $sel = 0 }
        $W = Get-FrameWidth; $C = $W - 4
        $body = @("")
        $body += ("  " + (C "107;114;128" "Pick a model, then Enter to edit it.  N adds a new one."))
        $body += ""
        $tw = [math]::Max(18, $C - 34)
        $body += ("  " + (C "75;85;99" ("    " + "NAME".PadRight($tw) + "  " + "FAMILY".PadRight(9) + "  FILE")))
        $i = 0
        foreach ($m in $all) {
            $ok = (-not [string]::IsNullOrWhiteSpace($m.gguf)) -and (Test-Path $m.gguf)
            $title = "$($m.title)"
            if ($title.Length -gt $tw) { $title = $title.Substring(0, $tw - 3) + "..." }
            $file = if ($ok) { "ready" } else { "no file" }
            if ($i -eq $sel) {
                $plain = "  > " + $title.PadRight($tw) + "  " + ("$($m.family)").PadRight(9) + "  " + $file
                $body += (BG "30;58;95" (Fit $plain $C) "229;231;235")
            } else {
                $stateCol = if ($ok) { C "74;222;128" $file } else { C "234;179;8" $file }
                $body += ("    " + (C "229;231;235" $title.PadRight($tw)) + "  " + (C "167;139;250" ("$($m.family)").PadRight(9)) + "  " + $stateCol)
            }
            $i++
        }
        $body += ""
        $script:ModelSel = $sel
        $hint = (KC "up/down") + (Mute " select   ") + (KC "enter") + (Mute " edit   ") + (KC "n") + (Mute " new   ") + (KC "d") + (Mute " remove   ") + (KC "tab") + (Mute " switch tab")
        Write-Frame -Tab "Models" -Body $body -Hint $hint
        $k = [Console]::ReadKey($true)
        if (Nav-Key $k) { return }
        switch ($k.Key) {
            "Escape" { $script:Tab = "Dashboard"; return }
            "UpArrow" { if ($sel -gt 0) { $sel-- } }
            "DownArrow" { if ($sel -lt $all.Count - 1) { $sel++ } }
            "Enter" { if ($all.Count -gt 0) { Show-ModelForm $cat $sel } }
            "N" {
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
            }
        }
        if ($k.KeyChar -eq "D" -and $all.Count -gt 0) {
            $m = $all[$sel]
            if (AskYes ("remove " + $m.title)) {
                $cat.models = @($cat.models | Where-Object { $_.id -ne $m.id })
                Save-Catalog $cat
            }
        }
    }
}

function Show-ModelForm($cat, $index) {
    $m = $cat.models[$index]
    $sel = 0
    $fields = @(
        @{ k = "gguf";            g = "MODEL";    label = "GGUF file" },
        @{ k = "vision";          g = "";         label = "vision" },
        @{ k = "mmproj";          g = "";         label = "mmproj file" },
        @{ k = "ctx";             g = "CONTEXT";  label = "context" },
        @{ k = "threads";         g = "";         label = "threads" },
        @{ k = "batch";           g = "";         label = "prompt batch" },
        @{ k = "window";          g = "";         label = "window" },
        @{ k = "tail_skip";       g = "";         label = "tail skip" },
        @{ k = "swaps";           g = "";         label = "expert swaps" },
        @{ k = "kv";              g = "";         label = "KV cache" },
        @{ k = "temp";            g = "SAMPLING"; label = "temperature" },
        @{ k = "top_p";           g = "";         label = "top_p" },
        @{ k = "top_k";           g = "";         label = "top_k" },
        @{ k = "min_p";           g = "";         label = "min_p" },
        @{ k = "presence";        g = "";         label = "presence" },
        @{ k = "extra";           g = "ADVANCED"; label = "extra flags" },
        @{ k = "ram_experts";     g = "";         label = "RAM experts (-1 = all)" },
        @{ k = "vram_reserve";    g = "";         label = "VRAM reserve MiB" },
        @{ k = "port";            g = "";         label = "port" }
    )
    while ($true) {
        $W = Get-FrameWidth; $C = $W - 4
        $labelW = 24
        $body = @("")
        $body += ("  " + (C "229;231;235" $m.title) + (Mute ("   " + $m.family + " / " + $m.arch)))
        $body += ("  " + (Mute ("from " + $m.source)))
        $body += ""
        $i = 0
        foreach ($f in $fields) {
            if ($f.g) {
                if ($i -gt 0) { $body += "" }
                $body += ("  " + (CB "56;189;248" $f.g))
            }
            $val = "$($m.($f.k))"
            if ($f.k -eq "vision") { if ($m.vision) { $val = "on" } else { $val = "off" } }
            if ([string]::IsNullOrWhiteSpace($val)) { $val = "-" }
            if ($val.Length -gt ($C - $labelW - 8)) { $val = $val.Substring(0, $C - $labelW - 11) + "..." }
            if ($i -eq $sel) {
                $plain = "  > " + $f.label.PadRight($labelW) + "  " + $val
                $body += (BG "30;58;95" (Fit $plain $C) "229;231;235")
            } else {
                $body += ("    " + (C "107;114;128" $f.label.PadRight($labelW)) + "  " + (C "229;231;235" $val))
            }
            $i++
        }
        $body += ""
        $body += ("  " + (Mute ("Enter edits the selected row.  P picks a GGUF from disk.")))
        $hint = (KC "up/down") + (Mute " select   ") + (KC "enter") + (Mute " edit   ") + (KC "p") + (Mute " pick GGUF   ") + (KC "r") + (Mute " run   ") + (KC "esc") + (Mute " back")
        Write-Frame -Tab "Models" -Subtitle $m.title -Body $body -Hint $hint

        $k = [Console]::ReadKey($true)
        if (Nav-Key $k) { return }
        if ($k.Key -eq [ConsoleKey]::Escape) { return }
        if ($k.Key -eq [ConsoleKey]::UpArrow) { if ($sel -gt 0) { $sel-- }; continue }
        if ($k.Key -eq [ConsoleKey]::DownArrow) { if ($sel -lt $fields.Count - 1) { $sel++ }; continue }

        if ($k.KeyChar -eq "P") {
            $m.gguf = Show-PickGguf $m
            Save-Catalog $cat
            continue
        }
        $field = $fields[$sel]
        $edit = ($k.Key -eq [ConsoleKey]::Enter) -or ($k.Key -eq [ConsoleKey]::Spacebar)
        $runKey = ($k.KeyChar -eq "R")
        $copyKey = ($k.KeyChar -eq "C")
        $delKey = ($k.Key -eq [ConsoleKey]::Delete) -or ($k.KeyChar -eq "D")

        if ($copyKey) {
            $new = $m.PSObject.Copy()
            $new.id = $m.id + "-" + (Get-Date -Format "HHmmss")
            $new.name = Ask "new model name" ($m.name + "-copy")
            $new.title = Ask "new title" ($m.title + " copy")
            $cat.models += $new
            Save-Catalog $cat
            return
        }
        if ($delKey) {
            if (AskYes ("remove " + $m.title)) {
                $cat.models = @($cat.models | Where-Object { $_.id -ne $m.id })
                Save-Catalog $cat
            }
            return
        }
        if ($runKey) {
            $problem = Get-ModelProblem $m
            if ($problem) { Write-Host ("  " + (C "239;68;68" $problem)); Pause-Any }
            else { $null = Start-Model $m }
            continue
        }
        if (-not $edit) { continue }

        switch ($field.k) {
            "gguf"   { $m.gguf = Show-PickGguf $m }
            "vision" { $m.vision = -not $m.vision }
            "mmproj" { $m.mmproj = Ask "mmproj path" $m.mmproj }
            "ctx"    { $m.ctx = Ask "context tokens" $m.ctx }
            "threads"{ $m.threads = Ask "threads" $m.threads }
            "batch"  { $m.batch = Ask "prompt batch" $m.batch }
            "window" { $m.window = Ask "window" $m.window }
            "tail_skip" { $m.tail_skip = Ask "tail skip" $m.tail_skip }
            "swaps"  { $m.swaps = Ask "expert swaps" $m.swaps }
            "kv"     {
                if ($m.family -eq "inkling2") {
                    Write-Host ("  " + (C "234;179;8" "Inkling 2's attention caches are q4_0 only."))
                    Pause-Any
                    $m.kv = "q4_0"
                } else {
                    $v = Ask "KV cache: q4_0, q8_0 or fp16" $m.kv
                    if ($v -eq "f16") { $v = "fp16" }
                    if (@("q4_0", "q8_0", "fp16") -notcontains $v) {
                        Write-Host ("  " + (C "234;179;8" "kept q4_0."))
                        Pause-Any
                        $v = "q4_0"
                    }
                    $m.kv = $v
                }
            }
            "temp"   { $m.temp = Ask "temperature" $m.temp }
            "top_p"  { $m.top_p = Ask "top_p" $m.top_p }
            "top_k"  { $m.top_k = Ask "top_k" $m.top_k }
            "min_p"  { $m.min_p = Ask "min_p" $m.min_p }
            "presence" { $m.presence = Ask "presence penalty" $m.presence }
            "extra"  { $m.extra = Ask "extra engine flags" $m.extra }
            "ram_experts" { $m.ram_experts = Ask "RAM experts (-1 = all)" $m.ram_experts }
            "vram_reserve" { $m.vram_reserve = Ask "VRAM reserve MiB" $m.vram_reserve }
            "port"   { $m.port = Ask "port" $m.port }
        }
        Save-Catalog $cat
    }
}

# ---------------------------------------------------------------------------
# Logs
# ---------------------------------------------------------------------------
function Show-Logs {
    $sel = 0
    while ($true) {
        $files = @(Get-ChildItem $Logs -Filter *.log -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending)
        if ($files.Count -eq 0) {
            $body = @("", ("  " + (C "234;179;8" "No log yet.  Start a model from the Dashboard.")), "")
            Write-Frame -Tab "Logs" -Body $body -Hint ((KC "tab") + (Mute " switch tab"))
            $k0 = [Console]::ReadKey($true)
            if (Nav-Key $k0) { return }
            if ($k0.Key -eq [ConsoleKey]::Escape) { $script:Tab = "Dashboard"; return }
            continue
        }
        if ($sel -ge $files.Count) { $sel = $files.Count - 1 }
        $W = Get-FrameWidth; $C = $W - 4
        $body = @("")
        $body += ("  " + (C "107;114;128" "The engine and server write one log per model."))
        $body += ""
        $body += ("  " + (C "75;85;99" ("    " + "FILE".PadRight(40) + "  " + "SIZE".PadLeft(8) + "  MODIFIED")))
        $i = 0
        foreach ($f in $files) {
            $size = ([math]::Round($f.Length / 1KB, 0)).ToString() + " KB"
            if ($i -eq $sel) {
                $plain = "  > " + $f.Name.PadRight(40) + "  " + $size.PadLeft(8) + "  " + $f.LastWriteTime.ToString("dd MMM HH:mm:ss")
                $body += (BG "30;58;95" (Fit $plain $C) "229;231;235")
            } else {
                $body += ("    " + (C "229;231;235" $f.Name.PadRight(40)) + "  " + (C "107;114;128" $size.PadLeft(8)) + "  " + (Mute $f.LastWriteTime.ToString("dd MMM HH:mm:ss")))
            }
            $i++
        }
        $body += ""
        $hint = (KC "up/down") + (Mute " select   ") + (KC "enter") + (Mute " open   ") + (KC "tab") + (Mute " switch tab")
        Write-Frame -Tab "Logs" -Body $body -Hint $hint
        $k = [Console]::ReadKey($true)
        if (Nav-Key $k) { return }
        if ($k.Key -eq [ConsoleKey]::Escape) { $script:Tab = "Dashboard"; return }
        if ($k.Key -eq [ConsoleKey]::UpArrow) { if ($sel -gt 0) { $sel-- } }
        if ($k.Key -eq [ConsoleKey]::DownArrow) { if ($sel -lt $files.Count - 1) { $sel++ } }
        if ($k.Key -eq [ConsoleKey]::Enter) { Show-LogView $files[$sel].FullName }
    }
}

function Show-LogView($file) {
    $all = @(Get-Content $file -ErrorAction SilentlyContinue)
    $view = [Math]::Max(6, (Get-FrameHeight) - 12)
    $off = [Math]::Max(0, $all.Count - $view)
    while ($true) {
        $W = Get-FrameWidth; $C = $W - 4
        $body = @("")
        $end = [Math]::Min($all.Count, $off + $view)
        if ($all.Count -eq 0) { $body += ("  " + (Mute "the log is empty")) }
        for ($i = $off; $i -lt $end; $i++) {
            $t = "$($all[$i])"
            if ($t.Length -gt $C - 2) { $t = $t.Substring(0, $C - 5) + "..." }
            $body += ("  " + $t)
        }
        $pct = 100
        if ($all.Count -gt $view) { $pct = [math]::Round(100 * $end / $all.Count) }
        $hint = (KC "up/down") + (Mute " scroll   ") + (KC "pgup/pgdn") + (Mute " page   ") + (KC "r") + (Mute " reload   ") + (KC "esc") + (Mute " back")
        Write-Frame -Tab "Logs" -Subtitle ((Split-Path -Leaf $file) + "   " + $pct + "%") -Body $body -Hint $hint
        $k = [Console]::ReadKey($true)
        if (Nav-Key $k) { return }
        if ($k.Key -eq [ConsoleKey]::Escape) { return }
        if ($k.Key -eq [ConsoleKey]::UpArrow) { if ($off -gt 0) { $off-- } }
        elseif ($k.Key -eq [ConsoleKey]::DownArrow) { if ($off -lt $all.Count - $view) { $off++ } }
        elseif ($k.Key -eq [ConsoleKey]::PageUp) { $off = [Math]::Max(0, $off - $view) }
        elseif ($k.Key -eq [ConsoleKey]::PageDown) { $off = [Math]::Min([Math]::Max(0, $all.Count - $view), $off + $view) }
        elseif ($k.KeyChar -eq "R") {
            $all = @(Get-Content $file -ErrorAction SilentlyContinue)
            $off = [Math]::Max(0, $all.Count - $view)
        }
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
        if ($procs.Count -eq 0) { return (Mute "no server") }
        $port = 8080
        $mm = [regex]::Match($procs[0].CommandLine, '--port\s+(\d+)')
        if ($mm.Success) { $port = [int]$mm.Groups[1].Value }
    }
    try {
        $mt = Invoke-RestMethod -Uri ("http://127.0.0.1:" + $port + "/metrics") -TimeoutSec 1
        $lv = $mt.live
        $tag = $null; $rate = $null
        if ($lv.state -eq "reading") { $tag = "reading"; $rate = $lv.prefill_tok_s_mean }
        elseif ($lv.state -eq "generating") { $tag = "decoding"; $rate = $lv.tok_s }
        if ($tag -and $rate -and ($null -ne $lv.elapsed_s)) {
            return (C "56;189;248" ("live  " + $tag + "  " + [math]::Round([double]$rate) + " tok/s  " + [math]::Round([double]$lv.elapsed_s) + " s"))
        }
        return (Mute ("live  " + $lv.state))
    } catch { return (Mute ("no server on " + $port)) }
}

function Show-Experts {
    $cat = Get-Catalog
    $fams = @()
    foreach ($m in $cat.models) {
        $f = Join-Path $Packs ($m.family + "\expert-profile.txt")
        if ((Test-Path $f) -and ($fams -notcontains $m.family)) { $fams += $m.family }
    }
    if ($fams.Count -eq 0) {
        $body = @("", ("  " + (C "234;179;8" "No expert profile yet.")), ("  " + (Mute "The engine writes it under the lab data folder after a run.")), "")
        Write-Frame -Tab "Experts" -Body $body -Hint ((KC "tab") + (Mute " switch tab"))
        $k0 = [Console]::ReadKey($true)
        if ($k0.Key -eq [ConsoleKey]::Escape) { $script:Tab = "Dashboard" }
        return
    }
    $fam = $fams[0]
    if ($fams.Count -gt 1) {
        $selF = 0
        while ($true) {
            $body = @("", ("  " + (Mute "Several families have profiles.  Pick one:")), "")
            $i = 0
            foreach ($f in $fams) {
                if ($i -eq $selF) { $body += (BG "30;58;95" (Fit ("  > " + $f) ((Get-FrameWidth) - 4)) "229;231;235") }
                else { $body += ("    " + (C "229;231;235" $f)) }
                $i++
            }
            $body += ""
            Write-Frame -Tab "Experts" -Body $body -Hint ((KC "up/down") + (Mute " select   ") + (KC "enter") + (Mute " open   ") + (KC "esc") + (Mute " back"))
            $k = [Console]::ReadKey($true)
            if (Nav-Key $k) { return }
            if ($k.Key -eq [ConsoleKey]::Escape) { $script:Tab = "Dashboard"; return }
            if ($k.Key -eq [ConsoleKey]::UpArrow -and $selF -gt 0) { $selF-- }
            if ($k.Key -eq [ConsoleKey]::DownArrow -and $selF -lt $fams.Count - 1) { $selF++ }
            if ($k.Key -eq [ConsoleKey]::Enter) { $fam = $fams[$selF]; break }
        }
    }
    $file = Join-Path $Packs ($fam + "\expert-profile.txt")
    $selL = 0; $selE = 0; $panE = 0; $panL = 0
    while ($true) {
        $heat = Get-Heat $file
        $max = [long]1
        foreach ($l in $heat.Counts.Keys) { foreach ($e in $heat.Counts[$l].Keys) { if ($heat.Counts[$l][$e] -gt $max) { $max = $heat.Counts[$l][$e] } } }
        $W = Get-FrameWidth; $C = $W - 4
        $cols = [Math]::Max(16, $C - 8)
        $cols = [Math]::Min($cols, $heat.Experts)
        $panMax = [Math]::Max(0, $heat.Experts - $cols)
        if ($selE -lt $panE) { $panE = $selE }
        if ($selE -ge $panE + $cols) { $panE = $selE - $cols + 1 }
        if ($panE -gt $panMax) { $panE = $panMax }
        $rows = [Math]::Max(6, (Get-FrameHeight) - 13)
        $rows = [Math]::Min($rows, $heat.Layers)
        $panLMax = [Math]::Max(0, $heat.Layers - $rows)
        if ($selL -lt $panL) { $panL = $selL }
        if ($selL -ge $panL + $rows) { $panL = $selL - $rows + 1 }
        if ($panL -gt $panLMax) { $panL = $panLMax }

        $body = @("")
        $body += ("  " + (C "107;114;128" ($heat.Layers.ToString() + " layers x " + $heat.Experts + " experts   " + $heat.Total + " uses   cols " + ($panE + 1) + "-" + ($panE + $cols))) + "   " + (Get-LiveLine $null))
        $body += ""
        $l = $panL
        while ($l -lt $panL + $rows) {
            $line = "  L" + $l.ToString("00") + " "
            $e = $panE
            while ($e -lt $panE + $cols) {
                $c = 0
                if ($heat.Counts.ContainsKey($l) -and $heat.Counts[$l].ContainsKey($e)) { $c = $heat.Counts[$l][$e] }
                $v = [double]$c / [double]$max
                $col = Get-HeatColor $v
                if ($l -eq $selL -and $e -eq $selE) {
                    $line += "$script:E[48;2;229;231;235m$script:E[38;2;0;0;0m#"
                } elseif ($c -eq 0) {
                    $line += "$script:E[38;2;55;65;81m."
                } else {
                    $line += "$script:E[38;2;" + $col + "m#"
                }
                $e++
            }
            $line += "$script:E[0m"
            $body += $line
            $l++
        }
        $sc = 0
        if ($heat.Counts.ContainsKey($selL) -and $heat.Counts[$selL].ContainsKey($selE)) { $sc = $heat.Counts[$selL][$selE] }
        $pct = [math]::Round(100.0 * $sc / [math]::Max(1, $max), 1)
        $body += ""
        $body += ("  " + (C "234;179;8" ("L" + $selL + " E" + $selE)) + (Mute ("   " + $sc + " uses   " + $pct + "% of peak")))
        $hint = (KC "arrows") + (Mute " move   ") + (KC "a/d") + (Mute " pan   ") + (KC "r") + (Mute " reload   ") + (KC "esc") + (Mute " back")
        Write-Frame -Tab "Experts" -Subtitle ("family " + $fam) -Body $body -Hint $hint
        $k = [Console]::ReadKey($true)
        if (Nav-Key $k) { return }
        if ($k.Key -eq [ConsoleKey]::Escape) { $script:Tab = "Dashboard"; return }
        switch ($k.Key) {
            "UpArrow" { if ($selL -gt 0) { $selL-- } }
            "DownArrow" { if ($selL -lt $heat.Layers - 1) { $selL++ } }
            "LeftArrow" { if ($selE -gt 0) { $selE-- } }
            "RightArrow" { if ($selE -lt $heat.Experts - 1) { $selE++ } }
        }
        if ($k.KeyChar -eq "A") { $panE = [math]::Max(0, $panE - $cols); $selE = [math]::Max(0, $selE - $cols) }
        elseif ($k.KeyChar -eq "D") { $panE = [math]::Min($panMax, $panE + $cols); $selE = [math]::Min($heat.Experts - 1, $selE + $cols) }
        elseif ($k.KeyChar -eq "R") { }
    }
}

# ---------------------------------------------------------------------------
# Update / rollback
# ---------------------------------------------------------------------------
function Show-Update {
    $sel = 0
    while ($true) {
        $cands = @(Get-ChildItem $Root -Directory | Where-Object { $_.Name -like "engine-*" -and (Test-Path (Join-Path $_.FullName "CMakeLists.txt")) })
        $backs = @(Get-ChildItem $BackupDir -Filter "hyper-*.exe" -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending)
        $W = Get-FrameWidth; $C = $W - 4
        $body = @("")
        $body += ("  " + (Mute "Drop a new unpacked engine source beside this folder as engine-<name>, then pick it here."))
        $body += ""
        $body += ("  " + (CB "56;189;248" "NEW SOURCES"))
        if ($cands.Count -eq 0) { $body += ("    " + (Mute "no engine-* folder found")) }
        $i = 0
        foreach ($c in $cands) {
            if ($i -eq $sel) {
                $body += (BG "30;58;95" (Fit ("  > " + $c.Name.PadRight(38) + "  " + $c.LastWriteTime.ToString("dd MMM HH:mm")) $C) "229;231;235")
            } else {
                $body += ("    " + (C "229;231;235" $c.Name.PadRight(38)) + "  " + (Mute $c.LastWriteTime.ToString("dd MMM HH:mm")))
            }
            $i++
        }
        $body += ""
        $body += ("  " + (CB "56;189;248" "BACKUPS"))
        if ($backs.Count -eq 0) { $body += ("    " + (Mute "no backup yet")) }
        $j = 0
        foreach ($bk in $backs) {
            $body += ("    " + (KC ("b" + ($j + 1))) + "  " + (C "229;231;235" $bk.Name.PadRight(34)) + "  " + (Mute $bk.LastWriteTime.ToString("dd MMM HH:mm")))
            $j++
        }
        $body += ""
        $hint = (KC "up/down") + (Mute " select   ") + (KC "enter") + (Mute " build   ") + (KC "1..9") + (Mute " roll back   ") + (KC "esc") + (Mute " back")
        Write-Frame -Tab "Update" -Body $body -Hint $hint
        $k = [Console]::ReadKey($true)
        if (Nav-Key $k) { return }
        if ($k.Key -eq [ConsoleKey]::Escape) { $script:Tab = "Dashboard"; return }
        if ($k.Key -eq [ConsoleKey]::UpArrow) { if ($sel -gt 0) { $sel-- } }
        if ($k.Key -eq [ConsoleKey]::DownArrow) { if ($sel -lt $cands.Count - 1) { $sel++ } }
        if ($k.Key -match "^D([1-9])$") {
            $idx = [int]$k.Key.ToString().Substring(1) - 1
            if ($idx -lt $backs.Count) {
                New-Item -ItemType Directory -Path (Split-Path -Parent $EngineOut) -Force | Out-Null
                Copy-Item $backs[$idx].FullName $EngineOut -Force
                $script:Engine = $EngineOut
                Write-Host ("  " + (C "74;222;128" ("restored " + $backs[$idx].Name)))
                Pause-Any
            }
        } elseif ($k.Key -eq [ConsoleKey]::Enter -and $cands.Count -gt 0) {
            $src = $cands[$sel].FullName
            New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
            if (Test-Path $Engine) {
                $tag = Get-Date -Format "yyyyMMdd-HHmmss"
                Copy-Item $Engine (Join-Path $BackupDir ("hyper-" + $tag + ".exe")) -Force
            }
            $specs = Get-Specs
            $b = Get-BuildConfig $specs
            $ba = Get-BuildArgs $b
            $ba.Configure = @("-S", $src, "-B", $ba.Dir, "-G", "Visual Studio 17 2022", "-A", "x64",
                              "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON",
                              "-DGGML_NATIVE=ON", "-DSTRATA_PORTABLE=OFF",
                              "-DCMAKE_CUDA_ARCHITECTURES=$($b.Arch)")
            Clear-Host
            Write-Host ("  " + (CB "56;189;248" ("Building " + (Split-Path $src -Leaf) + " ...")))
            Write-Host ""
            & cmake @($ba.Configure)
            if ($LASTEXITCODE -eq 0) { & cmake @($ba.Build) }
            if ($LASTEXITCODE -ne 0) {
                Write-Host ("  " + (C "239;68;68" "[FAIL] build failed; the old engine is untouched"))
                Pause-Any
            } else {
                $out = $null
                if (Test-Path $ba.Exe) { $out = $ba.Exe } elseif (Test-Path $ba.ExeAlt) { $out = $ba.ExeAlt }
                if ($out) {
                    Copy-Item $out $EngineOut -Force
                    $script:Engine = $EngineOut
                    Write-Host ("  " + (C "74;222;128" ("engine: " + $EngineOut)))
                }
                Pause-Any
            }
        }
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
    Show-Dashboard -Once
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

# ---------------------------------------------------------------------------
# Main loop: one tab owns the screen until it hands over.
# ---------------------------------------------------------------------------
if (-not (Test-Path $Engine)) { $script:Tab = "Build" }

while (-not $script:Quit) {
    switch ($script:Tab) {
        "Dashboard" { Show-Dashboard }
        "Models"    { Show-Models }
        "Build"     { Show-Build }
        "Experts"   { Show-Experts }
        "Logs"      { Show-Logs }
        "Update"    { Show-Update }
        default     { $script:Tab = "Dashboard" }
    }
}
Clear-Host
