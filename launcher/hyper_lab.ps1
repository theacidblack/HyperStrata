param(
    [switch]$SelfTest,
    [switch]$ConfigTest,
    [switch]$HomeTest,
    [switch]$HeatTest,
    [switch]$DiscoverTest
)

$ErrorActionPreference = "Stop"
$Root            = Split-Path -Parent $PSScriptRoot
$CatalogDefaults = Join-Path $PSScriptRoot "models.json"
$PresetsDefaults = Join-Path $PSScriptRoot "presets.json"
$LabCode         = Join-Path $PSScriptRoot "lab"

# Run-time data lives outside the source tree:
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
$script:Engine = $Engine
$script:VisionExe = $VisionExe

# ---------------------------------------------------------------------------
# Console: VT sequences for color, UTF-8 for the frame characters.
# Every glyph is built from a code point so this file stays pure ASCII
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
    $script:Block = [string][char]0x2588
    $script:SparkChars = @([char]0x2581, [char]0x2582, [char]0x2583, [char]0x2584, [char]0x2585, [char]0x2586, [char]0x2587, [char]0x2588)
} else {
    $script:B = @{ TL = "+"; TR = "+"; BL = "+"; BR = "+"; H = "-"; V = "|"; ML = "+"; MR = "+"; TOP = "+"; BOT = "+" }
    $script:Block = "#"
    $script:SparkChars = @(".", ":", "-", "=", "+", "*", "#", "@")
}

try { $Host.UI.RawUI.WindowTitle = "HyperStrata Lab" } catch { }

# ---------------------------------------------------------------------------
# Load the lab. Each file owns one concern.
# ---------------------------------------------------------------------------
. (Join-Path $LabCode "theme.ps1")
. (Join-Path $LabCode "gguf.ps1")
. (Join-Path $LabCode "state.ps1")
. (Join-Path $LabCode "frame.ps1")
. (Join-Path $LabCode "data.ps1")
. (Join-Path $LabCode "live.ps1")
. (Join-Path $LabCode "tasks.ps1")
. (Join-Path $LabCode "migrate.ps1")
. (Join-Path $LabCode "boot.ps1")
. (Join-Path $LabCode "screens\dashboard.ps1")
. (Join-Path $LabCode "screens\models.ps1")
. (Join-Path $LabCode "screens\editor.ps1")
. (Join-Path $LabCode "screens\build.ps1")
. (Join-Path $LabCode "screens\experts.ps1")
. (Join-Path $LabCode "screens\logs.ps1")
. (Join-Path $LabCode "screens\server.ps1")
. (Join-Path $LabCode "screens\arch.ps1")
. (Join-Path $LabCode "screens\logview.ps1")
. (Join-Path $LabCode "screens\update.ps1")
. (Join-Path $LabCode "screens\picker.ps1")
. (Join-Path $LabCode "screens\task.ps1")
. (Join-Path $LabCode "screens\setup.ps1")
. (Join-Path $LabCode "input.ps1")
. (Join-Path $LabCode "main.ps1")

# ---------------------------------------------------------------------------
# Non-interactive checks
# ---------------------------------------------------------------------------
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

if ($HomeTest) {
    Load-All
    if ($env:LAB_MODEL) { $script:Cat.models[0].gguf = $env:LAB_MODEL }
    $L = Get-Layout
    Paint $L (Get-Screen $L)
    exit 0
}

# ---------------------------------------------------------------------------
# Interactive app
# ---------------------------------------------------------------------------
# The window is ours from the first millisecond: size it if it is cramped, take
# the alternate screen before loading a single module, and restore both on every
# exit path including an exception during load.
try {
    if ([Console]::WindowWidth -lt 100 -or [Console]::WindowHeight -lt 30) {
        $w = [Math]::Min(120, [Console]::LargestWindowWidth)
        $h = [Math]::Min(38, [Console]::LargestWindowHeight)
        if ($w -ge 100 -and $h -ge 30) {
            if ([Console]::BufferWidth -lt $w) { [Console]::SetBufferSize($w, [Math]::Max($h, [Console]::BufferHeight)) }
            if ([Console]::BufferHeight -lt $h) { [Console]::SetBufferSize([Math]::Max($w, [Console]::BufferWidth), $h) }
            [Console]::SetWindowSize($w, $h)
        }
    }
} catch { }

$script:AltOk = $false
if ($script:Ansi -and -not [Console]::IsInputRedirected) {
    try {
        [Console]::Out.Write("$script:E[?1049h$script:E[?25l")
        [Console]::Out.Flush()
        $script:AltOk = $true
    } catch { }
}

try {
    Load-All
    Show-App
} finally {
    if ($script:AltOk) {
        try {
            [Console]::Out.Write("$script:E[?25h$script:E[0m$script:E[?1049l")
            [Console]::Out.Flush()
        } catch { }
    }
}
