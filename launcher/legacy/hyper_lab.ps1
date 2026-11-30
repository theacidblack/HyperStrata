param(
    [switch]$SelfTest,
    [switch]$ConfigTest,
    [switch]$HomeTest,
    [switch]$HeatTest,
    [switch]$DiscoverTest,
    [switch]$FrameTest,
    [switch]$KeyTest,
    [switch]$LoopTest,
    [switch]$FuzzTest,
    [int]$Seeds = 1000,
    [int]$Steps = 12,
    [switch]$WindowTest,
    [switch]$PerfTest,
    [switch]$VisionTest,
    [switch]$DraftTest,
    [string]$View = "",
    [string]$Snapshot = "",
    [int]$Width = 0,
    [int]$Height = 0
)

$ErrorActionPreference = "Stop"
# This file lived in launcher/ and now lives in launcher/legacy/; keep the source root and the two data files
# correct wherever it sits, so an archive move cannot change a path.
$LauncherDir = $PSScriptRoot
$Root        = Split-Path -Parent $PSScriptRoot
if ((Split-Path -Leaf $PSScriptRoot) -eq "legacy") {
    $LauncherDir = Split-Path -Parent $PSScriptRoot
    $Root        = Split-Path -Parent $LauncherDir
}
$CatalogDefaults = Join-Path $LauncherDir "models.json"
$PresetsDefaults = Join-Path $LauncherDir "presets.json"
$LabCode         = Join-Path $PSScriptRoot "lab"
# The one file that knows the OS. Everything after this asks it.
. (Join-Path $LabCode "platform.ps1")

# Run-time data lives outside the source tree:
#   <parent of the source>\hyper-lab\{models,logs,run,packs,backup,build.json}
# Override with the LAB_HOME environment variable.
$LabHome = $env:LAB_HOME
if ([string]::IsNullOrWhiteSpace($LabHome)) { $LabHome = Join-Path (Split-Path -Parent $Root) "hyper-lab" }
if (-not (Test-Path $LabHome)) { New-Item -ItemType Directory -Path $LabHome -Force | Out-Null }
$UserCatalog = Join-Path $LabHome "models.json"
$BuildCfg    = Join-Path $LabHome "build.json"
$SettingsFile = Join-Path $LabHome "settings.json"
$Logs        = Join-Path $LabHome "logs"
$Packs       = Join-Path $LabHome "packs"
$BackupDir   = Join-Path $LabHome "backup"
$EngineOut   = Join-Path $Root $script:EngineRel
$Engine      = $EngineOut
$LegacyEngine = Join-Path $Root $script:LegacyEngineRel
if (-not (Test-Path $Engine) -and (Test-Path $LegacyEngine)) { $Engine = $LegacyEngine }
$VisionExe   = Join-Path $Root "build/hyper-vision.exe"
$VisionLegacy = Join-Path $Root "build/strata-vision.exe"
if (-not (Test-Path $VisionExe) -and (Test-Path $VisionLegacy)) { $VisionExe = $VisionLegacy }
$script:Engine = $Engine
$script:VisionExe = $VisionExe

# A failed event loop never shows a stack trace. The user gets one sentence;
# this file gets the full detail.
function Write-LabErrorLog($err) {
    $dir = Join-Path $LabHome "logs"
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $file = $script:LabErrorPath
    if (-not $file) { $file = Join-Path $dir "lab-error.log" }
    $rows = @()
    $rows += ("time: " + (Get-Date).ToString("yyyy-MM-dd HH:mm:ss"))
    try { $rows += ("message: " + $err.Exception.Message) } catch { }
    try { $rows += ("type: " + $err.Exception.GetType().FullName) } catch { }
    try { if ($err.InvocationInfo) { $rows += ("at: " + $err.InvocationInfo.PositionMessage) } } catch { }
    $rows += "script stack:"
    $rows += @($err.ScriptStackTrace)
    $rows += "detail:"
    $rows += @(($err | Out-String -Width 200) -split "`r?`n")
    $rows += ""
    Add-Content -LiteralPath $file -Value $rows -Encoding UTF8
    return $file
}

# A test must never read or write the owner's data folder. Each test that loads
# the lab runs in a temporary home with the owner's files copied in, so a test
# key press cannot leave a row behind. (It did: -KeyTest pressed N and saved a
# blank "New model" row into the real catalog.)
function New-TestHome {
    $realHome = $LabHome
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("hyper-lab-test-" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $tmp -Force | Out-Null
    foreach ($f in @("models.json", "build.json", "settings.json")) {
        $src = Join-Path $realHome $f
        if (Test-Path -LiteralPath $src) { Copy-Item -LiteralPath $src -Destination (Join-Path $tmp $f) -Force }
    }
    $realLogs = Join-Path $realHome "logs"
    if (Test-Path -LiteralPath $realLogs) { Copy-Item -LiteralPath $realLogs -Destination $tmp -Recurse -Force -ErrorAction SilentlyContinue }
    New-Item -ItemType Directory -Path (Join-Path $tmp "packs") -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $tmp "backup") -Force | Out-Null
    return @{
        Home = $tmp
        Catalog = (Join-Path $tmp "models.json")
        BuildCfg = (Join-Path $tmp "build.json")
        Settings = (Join-Path $tmp "settings.json")
        Logs = (Join-Path $tmp "logs")
        Packs = (Join-Path $tmp "packs")
        Backup = (Join-Path $tmp "backup")
    }
}

function Use-TestHome($h) {
    $env:LAB_HOME = $h.Home
    $script:LabHome = $h.Home
    $script:UserCatalog = $h.Catalog
    $script:BuildCfg = $h.BuildCfg
    $script:SettingsFile = $h.Settings
    $script:Logs = $h.Logs
    $script:Packs = $h.Packs
    $script:BackupDir = $h.Backup
    $script:Cat = $null
    $script:EngineProbeCache = $null
}

function Remove-TestHome($h) {
    try { Remove-Item -LiteralPath $h.Home -Recurse -Force -ErrorAction Stop } catch { }
}

# ---------------------------------------------------------------------------
# Console: VT sequences for color, UTF-8 for the frame characters.
# Every glyph is built from a code point so this file stays pure ASCII
# (Windows PowerShell 5.1 reads .ps1 files as ANSI without a BOM).
# ---------------------------------------------------------------------------
$script:E = [char]27
$script:Ansi = -not [Console]::IsOutputRedirected
$script:ConHandle = $null
$script:PrevConMode = $null
$script:ConModeRestoreCalls = 0
try {
    Add-Type -Namespace Lab32 -Name Con -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern IntPtr GetStdHandle(int n);
[DllImport("kernel32.dll")] public static extern bool GetConsoleMode(IntPtr h, out uint m);
[DllImport("kernel32.dll")] public static extern bool SetConsoleMode(IntPtr h, uint m);
"@ -ErrorAction Stop
    $hnd = [Lab32.Con]::GetStdHandle(-11)
    $mode = [uint32]0
    if ([Lab32.Con]::GetConsoleMode($hnd, [ref]$mode)) {
        $script:ConHandle = $hnd
        $script:PrevConMode = $mode
        [void][Lab32.Con]::SetConsoleMode($hnd, $mode -bor 0x4)
    }
    if (-not [Console]::IsOutputRedirected) { $script:Ansi = $true }
} catch { }

# Window placement. Full source because the P/Invoke set needs three structs.
# Every call is best effort: a host that refuses it changes nothing.
$script:WinOk = $false
try {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

namespace Lab32 {
    public static class Win {
        [StructLayout(LayoutKind.Sequential)]
        public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }

        [StructLayout(LayoutKind.Sequential)]
        public struct MONITORINFO { public int cbSize; public RECT rcMonitor; public RECT rcWork; public uint dwFlags; }

        [DllImport("kernel32.dll")] public static extern IntPtr GetConsoleWindow();
        [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT lpRect);
        [DllImport("user32.dll")] public static extern IntPtr MonitorFromWindow(IntPtr hwnd, uint dwFlags);
        [DllImport("user32.dll")] public static extern bool GetMonitorInfo(IntPtr hMonitor, ref MONITORINFO lpmi);
        [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr hWnd, IntPtr hWndInsertAfter, int X, int Y, int cx, int cy, uint uFlags);
        [DllImport("user32.dll")] public static extern int GetSystemMetrics(int nIndex);
    }
}
"@ -ErrorAction Stop
    $script:WinOk = Test-LabWindows
} catch { }

# Ctrl+C is a key, never an interrupt. TreatControlCAsInput is set before the
# first paint and put back on every exit path. CancelKeyPress is a backstop for
# a console host that resets the flag: its handler cancels the event and sets a
# static flag the loop reads.
$script:CtrlOk = $false
try {
    Add-Type -Namespace Lab32 -Name Ctrl -MemberDefinition @"
public static volatile bool Requested = false;
public static void OnCancel(object sender, System.ConsoleCancelEventArgs e) { e.Cancel = true; Requested = true; }
public static System.ConsoleCancelEventHandler MakeHandler() { return new System.ConsoleCancelEventHandler(OnCancel); }
"@ -ErrorAction Stop
    $script:CtrlOk = $true
} catch { }
$script:TreatCtrlCHistory = New-Object System.Collections.ArrayList
$script:TreatCtrlCValue = $null
$script:TreatCtrlCApplied = $false
$script:PrevTreatCtrlC = $null
$script:TreatCtrlCSaved = $false
$script:CancelHandler = $null

function Set-LabTreatCtrlC([bool]$v) {
    $script:TreatCtrlCValue = $v
    $script:TreatCtrlCApplied = $false
    try { [Console]::TreatControlCAsInput = $v; $script:TreatCtrlCApplied = $true } catch { }
    [void]$script:TreatCtrlCHistory.Add($v)
}
function Get-LabTreatCtrlC {
    try { return [Console]::TreatControlCAsInput } catch { return $null }
}
function Install-LabCancelHandler {
    if (-not $script:CtrlOk) { return $false }
    if ($script:CancelHandler) { return $true }
    try {
        $script:CancelHandler = [Lab32.Ctrl]::MakeHandler()
        [Console]::add_CancelKeyPress($script:CancelHandler)
        return $true
    } catch {
        $script:CancelHandler = $null
        return $false
    }
}
function Remove-LabCancelHandler {
    if ($script:CancelHandler) {
        try { [Console]::remove_CancelKeyPress($script:CancelHandler) } catch { }
        $script:CancelHandler = $null
    }
}
function Test-LabCancelRequested {
    if (-not $script:CtrlOk) { return $false }
    try { return [Lab32.Ctrl]::Requested } catch { return $false }
}
function Clear-LabCancelRequested {
    if (-not $script:CtrlOk) { return }
    try { [Lab32.Ctrl]::Requested = $false } catch { }
}

# One exit path for the console. It shows the cursor, leaves the alternate
# screen only if it was entered, restores the saved console mode and puts back
# the previous TreatControlCAsInput. Safe to call more than once.
function Restore-LabConsole {
    $script:ConsoleRestoreCount = 1 + [int]$script:ConsoleRestoreCount
    try {
        if (Get-Command Write-LabRaw -ErrorAction SilentlyContinue) {
            Write-LabRaw "$script:E[?25h$script:E[0m"
            if ($script:AltOk) {
                Write-LabRaw "$script:E[?1049l"
                $script:AltOk = $false
            }
        } else {
            [Console]::Out.Write("$script:E[?25h$script:E[0m")
            if ($script:AltOk) {
                [Console]::Out.Write("$script:E[?1049l")
                $script:AltOk = $false
            }
            [Console]::Out.Flush()
        }
    } catch { }
    if ($null -ne $script:PrevConMode) {
        $script:ConModeRestoreCalls = 1 + [int]$script:ConModeRestoreCalls
        try { [void][Lab32.Con]::SetConsoleMode([IntPtr]$script:ConHandle, [uint32]$script:PrevConMode); $script:ConModeRestored = $true } catch { }
    }
    if ($script:TreatCtrlCSaved) { Set-LabTreatCtrlC ([bool]$script:PrevTreatCtrlC) }
}

# --- Window grid and placement ---------------------------------------------
# Pure maths: centre a window in a work area, then clamp so no edge leaves it.
# A window larger than the work area starts at the work-area left/top.
function Get-LabCenterPos([int]$WinW, [int]$WinH, [int]$L, [int]$T, [int]$R, [int]$B) {
    $workW = $R - $L
    $workH = $B - $T
    if ($workW -lt 1) { $workW = 1 }
    if ($workH -lt 1) { $workH = 1 }
    $x = $L + [int][Math]::Floor(($workW - $WinW) / 2)
    $y = $T + [int][Math]::Floor(($workH - $WinH) / 2)
    if ($WinW -ge $workW) {
        $x = $L
    } else {
        if ($x -lt $L) { $x = $L }
        if (($x + $WinW) -gt $R) { $x = $R - $WinW }
        if ($x -lt $L) { $x = $L }
    }
    if ($WinH -ge $workH) {
        $y = $T
    } else {
        if ($y -lt $T) { $y = $T }
        if (($y + $WinH) -gt $B) { $y = $B - $WinH }
        if ($y -lt $T) { $y = $T }
    }
    return @{ X = $x; Y = $y }
}

function Get-LabWindowWorkArea($Handle) {
    if (-not $script:WinOk) { return $null }
    $mi = [Lab32.Win+MONITORINFO]::new()
    $mi.cbSize = [Runtime.InteropServices.Marshal]::SizeOf([type][Lab32.Win+MONITORINFO])
    $mon = [Lab32.Win]::MonitorFromWindow($Handle, 2)
    if ($mon -ne [IntPtr]::Zero) {
        $mi = [Lab32.Win+MONITORINFO]::new()
        $mi.cbSize = [Runtime.InteropServices.Marshal]::SizeOf([type][Lab32.Win+MONITORINFO])
        if ([Lab32.Win]::GetMonitorInfo($mon, [ref]$mi)) {
            return @{ Left = $mi.rcWork.Left; Top = $mi.rcWork.Top; Right = $mi.rcWork.Right; Bottom = $mi.rcWork.Bottom }
        }
    }
    # Fall back to the primary monitor.
    $mon = [Lab32.Win]::MonitorFromWindow([IntPtr]::Zero, 1)
    if ($mon -ne [IntPtr]::Zero) {
        $mi = [Lab32.Win+MONITORINFO]::new()
        $mi.cbSize = [Runtime.InteropServices.Marshal]::SizeOf([type][Lab32.Win+MONITORINFO])
        if ([Lab32.Win]::GetMonitorInfo($mon, [ref]$mi)) {
            return @{ Left = $mi.rcWork.Left; Top = $mi.rcWork.Top; Right = $mi.rcWork.Right; Bottom = $mi.rcWork.Bottom }
        }
    }
    # Last fallback: the screen bounds.
    $sw = [Lab32.Win]::GetSystemMetrics(0)
    $sh = [Lab32.Win]::GetSystemMetrics(1)
    if ($sw -lt 1 -or $sh -lt 1) { return $null }
    return @{ Left = 0; Top = 0; Right = $sw; Bottom = $sh }
}

# $null handle means the real console window. IntPtr.Zero is an explicit
# "there is no window" and returns at once.
function Center-LabWindow($Handle = $null, [switch]$Redirected) {
    try {
        if ($Redirected) { return }
        try { if ([Console]::IsOutputRedirected) { return } } catch { return }
        if (-not $script:WinOk) { return }
        $h = $Handle
        if ($null -eq $h) { $h = [Lab32.Win]::GetConsoleWindow() }
        if ($h -eq [IntPtr]::Zero -or $null -eq $h) { return }
        $r = [Lab32.Win+RECT]::new()
        if (-not [Lab32.Win]::GetWindowRect($h, [ref]$r)) { return }
        $ww = [int]($r.Right - $r.Left)
        $wh = [int]($r.Bottom - $r.Top)
        if ($ww -lt 1 -or $wh -lt 1) { return }
        $wa = Get-LabWindowWorkArea $h
        if ($null -eq $wa) { return }
        $p = Get-LabCenterPos $ww $wh $wa.Left $wa.Top $wa.Right $wa.Bottom
        [void][Lab32.Win]::SetWindowPos($h, [IntPtr]::Zero, [int]$p.X, [int]$p.Y, 0, 0, 0x15)
    } catch { }
}

# The four grid steps, in order, through callbacks so a test can prove the
# order without touching the console. Each production callback catches its own
# failure, so one refused step never stops the rest.
function Invoke-LabWindowGrid($State, $Grow, $SetWin, $Shrink, $Center) {
    $w = [int]$State.W
    $h = [int]$State.H
    $bw = [int]$State.BufferW
    $bh = [int]$State.BufferH
    if ($bw -lt $w -or $bh -lt $h) {
        & $Grow ([Math]::Max($w, $bw)) ([Math]::Max($h, $bh))
    }
    & $SetWin $w $h
    & $Shrink $w $h
    & $Center
}

# The start order, in one place so a test can prove it: size and centre, load,
# centre again after the host has had its first chance to place the window,
# then the first frame. Nothing after this moves the window.
function Invoke-LabStartup($Size, $Load, $Center, $Paint) {
    & $Size
    & $Load
    & $Center
    & $Paint
}

function Resize-LabConsoleWindow {
    $w = 0; $h = 0; $bw = 0; $bh = 0; $maxW = 0; $maxH = 0
    try {
        $w = [Console]::WindowWidth
        $h = [Console]::WindowHeight
        $bw = [Console]::BufferWidth
        $bh = [Console]::BufferHeight
        $m = Get-LabTermMax
        $maxW = [int]$m.W
        $maxH = [int]$m.H
    } catch { return }
    if ($w -lt 1 -or $h -lt 1) { return }
    # The size rule: a cramped window becomes at least 100x30, at most 120x38,
    # and never larger than this host allows. A window already larger is left
    # as the user set it; only its buffer is made to match.
    if ($w -lt 100 -or $h -lt 30) {
        $tw = 120
        $th = 38
        if ($maxW -gt 0) { $tw = [Math]::Min(120, $maxW) }
        if ($maxH -gt 0) { $th = [Math]::Min(38, $maxH) }
        if ($tw -ge 100 -and $th -ge 30) { $w = $tw; $h = $th }
    }
    $state = @{ W = $w; H = $h; BufferW = $bw; BufferH = $bh }
    $grow = { param($gw, $gh) try { [Console]::SetBufferSize([int]$gw, [int]$gh) } catch { } }
    $setWin = { param($sw, $sh) try { [Console]::SetWindowSize([int]$sw, [int]$sh) } catch { } }
    $shrink = { param($kw, $kh) try { [Console]::SetBufferSize([int]$kw, [int]$kh) } catch { } }
    $center = { try { Center-LabWindow } catch { } }
    Invoke-LabWindowGrid $state $grow $setWin $shrink $center
}

function Show-WindowTest {
    $script:WindowBad = 0
    $script:WindowChecks = 0
    function CheckW([string]$what, [bool]$ok) {
        $script:WindowChecks = 1 + [int]$script:WindowChecks
        if (-not $ok) {
            Write-Host ("FAIL " + $what)
            $script:WindowBad = 1 + [int]$script:WindowBad
        }
    }
    $p = Get-LabCenterPos 100 30 0 0 1920 1040
    CheckW "100x30 in a 1920x1040 work area lands at 910,505" (($p.X -eq 910) -and ($p.Y -eq 505))
    $p = Get-LabCenterPos 2000 30 0 0 1920 1040
    CheckW "a window wider than the work area clamps to the left edge" ($p.X -eq 0)
    $p = Get-LabCenterPos 100 2000 0 0 1920 1040
    CheckW "a window taller than the work area keeps the work-area top" ($p.Y -eq 0)

    $zeroOk = $true
    try { Center-LabWindow ([IntPtr]::Zero) } catch { $zeroOk = $false }
    CheckW "a zero handle is a quiet no-op" $zeroOk
    $redirOk = $true
    try { Center-LabWindow -Redirected } catch { $redirOk = $false }
    CheckW "redirected output is a quiet no-op" $redirOk

    $script:WindowTestCalls = New-Object System.Collections.ArrayList
    $state = @{ W = 120; H = 40; BufferW = 80; BufferH = 20 }
    $grow = { param($gw, $gh) [void]$script:WindowTestCalls.Add("grow") }
    $setWin = { param($sw, $sh) [void]$script:WindowTestCalls.Add("set") }
    $shrink = { param($kw, $kh) [void]$script:WindowTestCalls.Add("shrink") }
    $center = { [void]$script:WindowTestCalls.Add("center") }
    Invoke-LabWindowGrid $state $grow $setWin $shrink $center
    $seq = (@($script:WindowTestCalls) -join ",")
    CheckW "the grid grows, sets, shrinks, then centers" ($seq -eq "grow,set,shrink,center")

    # The start order: size+centre, load, centre again, first frame. The second
    # centre is the one that beats the host placing the window after its first
    # write, and it still runs before any frame.
    $script:WindowTestCalls = New-Object System.Collections.ArrayList
    $size = {
        [void]$script:WindowTestCalls.Add("size")
        [void]$script:WindowTestCalls.Add("center")
    }
    $load = { [void]$script:WindowTestCalls.Add("load") }
    $again = { [void]$script:WindowTestCalls.Add("center") }
    $paint = { [void]$script:WindowTestCalls.Add("paint") }
    Invoke-LabStartup $size $load $again $paint
    $seq = (@($script:WindowTestCalls) -join ",")
    CheckW "size, centre, load, centre, first frame" ($seq -eq "size,center,load,center,paint")
    $script:WindowTestCalls = $null

    $bad = [int]$script:WindowBad
    if ($bad -eq 0) { Write-Host ("window ok: " + $script:WindowChecks + " checks") }
    else { Write-Host ("window failed: " + $bad + " of " + $script:WindowChecks) }
    return ($bad -eq 0)
}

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
. (Join-Path $LabCode "flags.ps1")
. (Join-Path $LabCode "archs.ps1")
. (Join-Path $LabCode "python.ps1")
. (Join-Path $LabCode "gguf.ps1")
. (Join-Path $LabCode "state.ps1")
. (Join-Path $LabCode "keys.ps1")
. (Join-Path $LabCode "frame.ps1")
. (Join-Path $LabCode "data.ps1")
. (Join-Path $LabCode "live.ps1")
. (Join-Path $LabCode "tasks.ps1")
. (Join-Path $LabCode "migrate.ps1")
. (Join-Path $LabCode "boot.ps1")
. (Join-Path $LabCode "screens/dashboard.ps1")
. (Join-Path $LabCode "screens/models.ps1")
. (Join-Path $LabCode "screens/editor.ps1")
. (Join-Path $LabCode "screens/build.ps1")
. (Join-Path $LabCode "screens/experts.ps1")
. (Join-Path $LabCode "screens/logs.ps1")
. (Join-Path $LabCode "screens/server.ps1")
. (Join-Path $LabCode "screens/arch.ps1")
. (Join-Path $LabCode "screens/engine.ps1")
. (Join-Path $LabCode "screens/onboard.ps1")
. (Join-Path $LabCode "screens/context.ps1")
. (Join-Path $LabCode "screens/settings.ps1")
. (Join-Path $LabCode "screens/picker.ps1")
. (Join-Path $LabCode "screens/mmproj.ps1")
. (Join-Path $LabCode "screens/draft.ps1")
. (Join-Path $LabCode "screens/task.ps1")
. (Join-Path $LabCode "screens/setup.ps1")
. (Join-Path $LabCode "visionflow.ps1")
. (Join-Path $LabCode "draftflow.ps1")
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
    # The fit suite builds synthetic profiles in %TEMP%; no catalog is needed.
    $ok = Show-HeatFitTest
    # An optional real profile still renders the older raw dump, so a hand-made
    # file can be eyeballed without the interactive lab.
    $file = $env:LAB_PROFILE
    if ($file -and (Test-Path -LiteralPath $file)) {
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
    }
    exit $(if ($ok) { 0 } else { 1 })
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
        $out = Join-Path $PSScriptRoot "run/_test.json"
        $pack = Initialize-ModelPack $m
        $tok = ""
        if ($pack) { $tok = Join-Path $pack "tokenizer" }
        New-RunConfig $m $tok (Get-ExpertProfilePath $m) $out
        Get-Content $out -Raw
        Remove-Item $out -Force
    }
    exit 0
}

if ($SelfTest) {
    Show-SelfTest
    $regOk = Show-FlagRegistryCheck
    $keyOk = Show-KeyCheck
    $archOk = Show-ArchCheck
    $profOk = Show-ProfileCheck
    $scanOk = Show-ScanCheck
    exit $(if ($regOk -and $keyOk -and $archOk -and $profOk -and $scanOk) { 0 } else { 1 })
}

if ($VisionTest) {
    # 100 cases of the pictures flow: folder pairing, what a file can do, and
    # whether pictures may be turned on. No model load, no server, temp tree only.
    $th = New-TestHome
    Use-TestHome $th
    Load-All
    $ok = Show-VisionFlowCheck
    Remove-TestHome $th
    exit $(if ($ok) { 0 } else { 1 })
}

if ($DraftTest) {
    # The separate-draft flow: which file pairs with which model, which family
    # takes one at all, and what applying it changes. Temp tree only.
    $th = New-TestHome
    Use-TestHome $th
    Load-All
    $ok = Show-DraftFlowCheck
    Remove-TestHome $th
    exit $(if ($ok) { 0 } else { 1 })
}

if ($KeyTest) {
    $th = New-TestHome
    Use-TestHome $th
    Load-All
    $ok = Show-KeyMatrix
    $contract = Show-KeyContractTest
    Remove-TestHome $th
    exit $(if ($ok -and $contract) { 0 } else { 1 })
}

if ($LoopTest) {
    $th = New-TestHome
    Use-TestHome $th
    Load-All
    $ok = Show-LoopTest
    Remove-TestHome $th
    exit $(if ($ok) { 0 } else { 1 })
}

if ($FuzzTest) {
    # 1000 seeded interaction workflows, each frame checked for size, title,
    # hint and cursor range. The process-facing actions are stubbed inside the
    # suite: no server, no build, no dialog, no child process.
    $th = New-TestHome
    Use-TestHome $th
    Load-All
    $ok = Show-FuzzTest -Seeds $Seeds -Steps $Steps
    Remove-TestHome $th
    exit $(if ($ok) { 0 } else { 1 })
}

if ($WindowTest) {
    $ok = Show-WindowTest
    exit $(if ($ok) { 0 } else { 1 })
}

if ($FrameTest) {
    # Render every page at every supported size and check the exact grid.
    # Escapes stay on so the check measures what Paint will write.
    $th = New-TestHome
    Use-TestHome $th
    $script:Ansi = $true
    $wasW = $script:ForceW; $wasH = $script:ForceH
    $sizes = @(@(54, 14), @(80, 24), @(100, 30), @(118, 32), @(140, 45), @(200, 50), @(40, 10))
    $bad = 0
    $checked = 0
    $script:Confirm = $null
    Load-All
    foreach ($sz in $sizes) {
        $script:ForceW = $sz[0]
        $script:ForceH = $sz[1]
        $lay = Get-Layout
        $modes = New-Object System.Collections.ArrayList
        foreach ($t in @(Get-AllTabs)) { [void]$modes.Add(@{ M = "tab"; T = $t; N = $t }) }
        [void]$modes.Add(@{ M = "onboard"; T = "Launchers"; N = "onboard welcome"; O = "welcome" })
        [void]$modes.Add(@{ M = "onboard"; T = "Launchers"; N = "onboard engine"; O = "engine" })
        [void]$modes.Add(@{ M = "context"; T = "Launchers"; N = "context" })
        [void]$modes.Add(@{ M = "tab"; T = "Build"; N = "arch picker"; A = $true })
        [void]$modes.Add(@{ M = "tab"; T = "Build"; N = "cpu picker"; I = $true })
        foreach ($case in $modes) {
            $script:Mode = $case.M
            $script:Tab = $case.T
            $script:Onboard = $null
            $script:ArchPick = $false
            $script:IsaPick = $false
            if ($case.A) { $script:ArchPick = $true; $script:ArchSel = 0 }
            if ($case.I) { $script:IsaPick = $true; $script:IsaSel = 0 }
            if ($case.M -eq "onboard") { $script:Onboard = @{ Step = $case.O } }
            if ($case.M -eq "context") { $script:CtxIndex = 0; $script:CtxSel = 2 }
            $page = Get-Screen $lay
            $lines = @(Build-Lines $lay $page)
            $checked++
            if ($lay.TooSmall) { continue }
            if ($lines.Count -ne $lay.H) {
                Write-Host ("FAIL " + $case.N + " " + $lay.W + "x" + $lay.H + ": " + $lines.Count + " rows")
                $bad++
                continue
            }
            for ($i = 0; $i -lt $lines.Count; $i++) {
                $vis = Vis $lines[$i]
                if ($vis.Length -ne $lay.W) {
                    Write-Host ("FAIL " + $case.N + " " + $lay.W + "x" + $lay.H + " row " + $i + ": " + $vis.Length + " cells")
                    $bad++
                    break
                }
            }
        }
    }
    # The two longest questions a page can ask. Every word, and [y/N], must be
    # on the frame at all three sizes; a cut word fails the check.
    $script:Mode = "tab"
    $script:Tab = "Launchers"
    $script:HelpOpen = $false
    $script:Onboard = $null
    $asks = @(
        "delete build folder D:\Models\build-hyper (1234 MB)? it holds build files only; the engine and your settings stay",
        "delete build folder D:\Models\build-hyper first, then build again from the start? it holds build files only; the engine and your settings stay"
    )
    foreach ($sz in @(@(54, 14), @(80, 24), @(120, 40))) {
        $script:ForceW = $sz[0]
        $script:ForceH = $sz[1]
        $lay = Get-Layout
        foreach ($q in $asks) {
            $script:Confirm = @{ Text = $q }
            $checked++
            $page = Get-Screen $lay
            $lines = @(Build-Lines $lay $page)
            if ($lines.Count -ne $lay.H) {
                Write-Host ("FAIL confirm " + $lay.W + "x" + $lay.H + ": " + $lines.Count + " rows")
                $bad++
                continue
            }
            for ($i = 0; $i -lt $lines.Count; $i++) {
                $vis = Vis $lines[$i]
                if ($vis.Length -ne $lay.W) {
                    Write-Host ("FAIL confirm " + $lay.W + "x" + $lay.H + " row " + $i + ": " + $vis.Length + " cells")
                    $bad++
                    break
                }
            }
            $flat = (($lines | ForEach-Object { Vis $_ }) -join " ")
            $flat = [regex]::Replace($flat, "\s+", " ")
            if (-not $flat.Contains("[y/N]")) {
                Write-Host ("FAIL confirm " + $lay.W + "x" + $lay.H + ": no [y/N]")
                $bad++
            }
            foreach ($word in @($q -split "\s+")) {
                if (-not $flat.Contains($word)) {
                    Write-Host ("FAIL confirm " + $lay.W + "x" + $lay.H + ": lost " + $word)
                    $bad++
                }
            }
        }
    }
    # The boot show is a frame too. Every row must be exactly the window width,
    # or a wide row wraps and desyncs the screen.
    foreach ($bsz in @(@(54, 14), @(80, 24), @(100, 30), @(120, 40), @(200, 50))) {
        $script:ForceW = $bsz[0]
        $script:ForceH = $bsz[1]
        foreach ($el in @(0, 40, 120, 200, 330, 500, 700, 900, 1200, 1700, 2099)) {
            $checked++
            $rows = @(Get-BootLines $el $bsz[0] $bsz[1])
            if ($rows.Count -ne $bsz[1]) {
                Write-Host ("FAIL boot " + $bsz[0] + "x" + $bsz[1] + " at " + $el + " ms: " + $rows.Count + " rows")
                $bad++
                continue
            }
            $frameBad = $false
            for ($i = 0; $i -lt $rows.Count; $i++) {
                $cells = (Vis $rows[$i]).Length
                if ($cells -ne $bsz[0]) {
                    Write-Host ("FAIL boot " + $bsz[0] + "x" + $bsz[1] + " at " + $el + " ms row " + $i + ": " + $cells + " cells")
                    $frameBad = $true
                }
            }
            if ($frameBad) { $bad++ }
        }
    }
    $script:Confirm = $null
    $script:Mode = "tab"
    $script:Onboard = $null
    $script:ForceW = $wasW; $script:ForceH = $wasH
    if ($bad -eq 0) { Write-Host ("frame ok: " + $checked + " page and size combinations") }
    else { Write-Host ("frame failed: " + $bad + " of " + $checked) }
    Remove-TestHome $th
    exit $(if ($bad -eq 0) { 0 } else { 1 })
}

if ($PerfTest) {
    # Every page is timed at 120x40, the lab's own window. The run uses a
    # temporary home: the owner's files are copied in and read, never written.
    $realHome = $LabHome
    $tmpHome = Join-Path ([IO.Path]::GetTempPath()) ("hyper-lab-perftest-" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $tmpHome -Force | Out-Null
    foreach ($f in @("models.json", "build.json", "settings.json")) {
        $src = Join-Path $realHome $f
        if (Test-Path -LiteralPath $src) { Copy-Item -LiteralPath $src -Destination (Join-Path $tmpHome $f) -Force }
    }
    # The Logs page reads the log folder, so the copy carries it too. A missing
    # folder is a cheap page and would hide a slow one.
    $realLogs = Join-Path $realHome "logs"
    if (Test-Path -LiteralPath $realLogs) { Copy-Item -LiteralPath $realLogs -Destination $tmpHome -Recurse -Force -ErrorAction SilentlyContinue }
    $env:LAB_HOME = $tmpHome
    $LabHome = $tmpHome
    $UserCatalog = Join-Path $tmpHome "models.json"
    $BuildCfg = Join-Path $tmpHome "build.json"
    $SettingsFile = Join-Path $tmpHome "settings.json"
    $Logs = Join-Path $tmpHome "logs"
    $Packs = Join-Path $tmpHome "packs"
    $BackupDir = Join-Path $tmpHome "backup"
    $script:Specs = $null
    $script:Build = $null
    $script:Cat = $null
    $script:BuildPageState = $null
    $script:PresetProblemCache = $null
    $script:BuildHintKey = $null
    $script:BuildHint = $null
    Load-All
    $script:Ansi = $true
    $script:ForceW = 120
    $script:ForceH = 40
    $script:Confirm = $null
    $script:Edit = $null
    $script:HelpOpen = $false
    $script:Mode = "tab"
    $script:Onboard = $null
    $script:Prev = @()
    $lay = Get-Layout
    $script:Lay = $lay
    $bad = @()
    $rows = @()
    $worstTab = ""
    $worstMs = 0.0
    $n = 20
    foreach ($t in @(Get-AllTabs)) {
        $script:Tab = $t
        [void](Get-Screen $lay)
        $sw = [Diagnostics.Stopwatch]::StartNew()
        for ($i = 0; $i -lt $n; $i++) { [void](Get-Screen $lay) }
        $sw.Stop()
        $ms = $sw.Elapsed.TotalMilliseconds / $n
        $rows += [pscustomobject]@{ Tab = $t; Ms = $ms }
        if ($ms -gt $worstMs) { $worstMs = $ms; $worstTab = $t }
        if ($ms -ge 33) { $bad += ("page " + $t + " at " + [Math]::Round($ms, 1) + " ms, at or above 33 ms") }
    }
    # The editor and the preset picker are modal, so no tab reaches them. They
    # are where a user spends the most time, so they are timed the same way: a
    # laggy edit screen is a laggy lab even when every tab is fast.
    if ($env:LAB_PROFILE_EDITOR -eq "1" -and @($script:Cat.models).Count -gt 0) {
        $mm = @($script:Cat.models)[0]
        $probe = [ordered]@{
            "field rows" = { [void](Get-EditorFieldRows $mm) }
            "flag rows"  = { [void](Get-FlagRows $mm) }
            "display"    = { $fr = @(Get-EditorFieldRows $mm); [void](Get-EditorDisplayRows $fr) }
            "caps"       = { [void](Get-ModelCaps $mm) }
            "state"      = { [void](Get-ModelState $mm (Get-ReadyMap)) }
        }
        foreach ($k in $probe.Keys) {
            $sw2 = [Diagnostics.Stopwatch]::StartNew()
            for ($i = 0; $i -lt 10; $i++) { & $probe[$k] }
            $sw2.Stop()
            Write-Host ("  probe {0,-12} {1,7:N1} ms" -f $k, ($sw2.Elapsed.TotalMilliseconds / 10))
        }
        $rows2 = @(Get-FlagPickRows $mm)
        $sw2 = [Diagnostics.Stopwatch]::StartNew()
        for ($i = 0; $i -lt 10; $i++) { foreach ($r in $rows2) { [void](Get-FlagAvailability $mm $r) } }
        $sw2.Stop()
        Write-Host ("  probe avail     {0,7:N1} ms" -f ($sw2.Elapsed.TotalMilliseconds / 10))
        $sw2 = [Diagnostics.Stopwatch]::StartNew()
        for ($i = 0; $i -lt 10; $i++) { foreach ($r in $rows2) { [void](Get-FlagValue $mm $r) } }
        $sw2.Stop()
        Write-Host ("  probe value     {0,7:N1} ms" -f ($sw2.Elapsed.TotalMilliseconds / 10))
        $sw2 = [Diagnostics.Stopwatch]::StartNew()
        for ($i = 0; $i -lt 10; $i++) { foreach ($r in $rows2) { [void](Test-FlagArch $r $mm) } }
        $sw2.Stop()
        Write-Host ("  probe arch      {0,7:N1} ms" -f ($sw2.Elapsed.TotalMilliseconds / 10))
    }
    if (@($script:Cat.models).Count -gt 0) {
        $script:Mode = "editor"
        $script:EditIndex = 0
        $script:Field = 0
        $script:EdFocus = "fields"
        $script:FlagSel = 0
        [void](Get-Screen $lay)
        $sw = [Diagnostics.Stopwatch]::StartNew()
        for ($i = 0; $i -lt $n; $i++) { [void](Get-Screen $lay) }
        $sw.Stop()
        $ms = $sw.Elapsed.TotalMilliseconds / $n
        $rows += [pscustomobject]@{ Tab = "Editor"; Ms = $ms }
        if ($ms -gt $worstMs) { $worstMs = $ms; $worstTab = "Editor" }
        if ($ms -ge 33) { $bad += ("page Editor at " + [Math]::Round($ms, 1) + " ms, at or above 33 ms") }

        $script:Mode = "preset"
        $script:PresetSel = 0
        $script:PresetBack = "editor"
        [void](Get-Screen $lay)
        $sw = [Diagnostics.Stopwatch]::StartNew()
        for ($i = 0; $i -lt $n; $i++) { [void](Get-Screen $lay) }
        $sw.Stop()
        $ms = $sw.Elapsed.TotalMilliseconds / $n
        $rows += [pscustomobject]@{ Tab = "Presets"; Ms = $ms }
        if ($ms -gt $worstMs) { $worstMs = $ms; $worstTab = "Presets" }
        if ($ms -ge 33) { $bad += ("page Presets at " + [Math]::Round($ms, 1) + " ms, at or above 33 ms") }
    }
    $script:Mode = "tab"
    foreach ($r in $rows) { Write-Host ("{0,-14} {1,7:N1} ms/frame" -f $r.Tab, $r.Ms) }
    Write-Host ("worst page:    {0} {1:N1} ms" -f $worstTab, $worstMs)
    # One key dispatch: the cheapest thing a user presses must also be cheap.
    $script:Tab = "Build"
    $down = New-ContractKey "DOWN"
    [void](Handle-Key $down)
    $sw = [Diagnostics.Stopwatch]::StartNew()
    [void](Handle-Key $down)
    $sw.Stop()
    $keyMs = $sw.Elapsed.TotalMilliseconds
    Write-Host ("key dispatch:  {0:N1} ms" -f $keyMs)
    if ($keyMs -gt 50) { $bad += ("key dispatch at " + [Math]::Round($keyMs, 1) + " ms, above 50 ms") }
    # One full loop iteration in the shape that stalled: a 400-line run tail and
    # a 2,000-line task, both synthetic. It runs the same update, screen and
    # paint the event loop does on a busy tick, in the temporary home.
    $script:Mode = "task"
    $taskLines = New-Object System.Collections.ArrayList
    for ($i = 0; $i -lt 2000; $i++) {
        [void]$taskLines.Add("[build] compiling source file number " + $i + " of the engine")
    }
    $script:Task = @{
        Title = "loading a model"; Stages = @(@{ Kind = "proc"; Name = "load" }); Index = 0
        Lines = @($taskLines); Started = (Get-Date); Done = $false; Ok = $false
        LastRead = (Get-Date); OutPos = [long]0; ErrPos = [long]0
    }
    $tailLines = New-Object System.Collections.ArrayList
    for ($i = 0; $i -lt 400; $i++) {
        $s = "hyper: loaded in 4.5 s; expert cache " + ($i % 100) + "% hit"
        if ($i % 40 -eq 0) { $s = "reading the prompt: " + (1000 + $i) + " of 13900 tokens, " + (900 + $i) + " tok/s, " + ($i / 40) + " s so far" }
        if ($i % 80 -eq 0) { $s = "request prompt 13900 cached 0 output 512 prompt_read 1200.0 ms total 1600.0 ms prefill 1158.3 tok/s decode 74.2 tok/s" }
        [void]$tailLines.Add($s)
    }
    $script:RunTail = @{ File = ""; Len = [long]0; Rest = ""; Lines = @($tailLines) }
    $script:TestCapture = New-Object System.Text.StringBuilder
    $script:Prev = @()
    [void](Get-Screen $lay)
    Paint $lay (Get-Screen $lay)
    $sw = [Diagnostics.Stopwatch]::StartNew()
    for ($i = 0; $i -lt 5; $i++) {
        $script:Lay = $lay
        [void](Invoke-LabTimed "Update-Task" { Update-Task })
        $page = Get-Screen $lay
        Paint $lay $page
    }
    $sw.Stop()
    $loopMs = $sw.Elapsed.TotalMilliseconds / 5
    Write-Host ("loop iteration: {0:N1} ms, 400-line tail and 2,000-line task" -f $loopMs)
    if ($loopMs -gt 50) { $bad += ("loop iteration at " + [Math]::Round($loopMs, 1) + " ms, above 50 ms") }
    $script:TestCapture = $null
    $script:Task = $null
    $script:RunTail = @{ File = ""; Len = [long]0; Rest = ""; Lines = @() }
    $script:Mode = "tab"
    $script:Prev = @()
    # The paint cost of one finished Build page: rows and diff only, so the
    # number says what a repaint adds on top of the screen.
    $script:BuildOff = 0
$script:ArchPick = $false
$script:ArchSel = 0
    $page = Get-Screen $lay
    $script:TestCapture = New-Object System.Text.StringBuilder
    Paint $lay $page
    $sw = [Diagnostics.Stopwatch]::StartNew()
    for ($i = 0; $i -lt $n; $i++) { Paint $lay $page }
    $sw.Stop()
    $script:TestCapture = $null
    Write-Host ("paint:         {0:N1} ms, rows and diff only" -f ($sw.Elapsed.TotalMilliseconds / $n))
    $script:ForceW = 0
    $script:ForceH = 0
    try { Remove-Item -LiteralPath $tmpHome -Recurse -Force -ErrorAction Stop } catch { }
    if ($bad.Count -gt 0) {
        foreach ($x in $bad) { Write-Host ("perf failed: " + $x) }
        exit 1
    }
    Write-Host ("perf ok: " + $rows.Count + " pages, worst " + $worstTab + " " + [Math]::Round($worstMs, 1) + " ms")
    exit 0
}

# A documentation snapshot: render one screen with its colours into a text file
# that tools/make_lab_shots.ps1 turns into a PNG. It reads the lab exactly as the
# window does and writes nothing else.
if ($Snapshot) {
    Load-All
    if ($Width -gt 0 -and $Height -gt 0) { $script:ForceW = $Width; $script:ForceH = $Height }
    $script:Ansi = $true
    if ($View) {
        if ($View -like "onboard-*") {
            $script:Mode = "onboard"
            $script:Tab = "Build"
            $script:Onboard = @{ Step = $View.Substring(8) }
        } elseif ($View -eq "context") {
            $script:Mode = "context"
            $script:CtxIndex = 0
            $script:CtxSel = 2
        } elseif ($View -eq "cores") {
            $script:Mode = "tab"
            $script:Tab = "Settings"
            $script:CorePick = $true
        } elseif ($View -eq "editor") {
            # A documentation frame of the model editor, first model, first field.
            $script:Mode = "editor"
            $script:Tab = "Models"
            $script:EditIndex = 0
            $script:EdFocus = "fields"
            $script:Field = 0
        } elseif ($View -eq "mmproj") {
            # A documentation frame of the picture-projector picker.
            $script:Mode = "editor"
            $script:Tab = "Models"
            $script:EditIndex = 0
            $script:EdFocus = "fields"
            Open-MmprojList (@($script:Cat.models)[0])
        } elseif ($View -eq "load") {
            # A documentation frame of the load screen. No process runs: the
            # lines and the clock are a sample, the layout is the real one.
            $script:Mode = "task"
            $script:Tab = "Server"
            $script:Task = @{
                Title = "Starting Inkling 2"; Stages = @(@{ Kind = "server"; Name = "server" }); Index = 0
                Lines = @("hyper: load: 40% (weights)"); LoadLines = @()
                Started = (Get-Date).AddSeconds(-14); Done = $false; Ok = $false; Cancelled = $false
                Ended = $null; Note = ""; Marks = @(); KeepTail = $false
                Load = @{ Title = "Inkling-2-Mini-UD-Q4_K_M"; Id = "preview"; Arch = "inkling2"
                          Family = "Inkling 2"; First = $true; Context = 131072; Started = (Get-Date) }
            }
            $script:LoadTail = $null
        } else {
            $script:Mode = "tab"
            $script:Tab = $View
        }
    }
    $L = Get-Layout
    $lines = @(Build-Lines $L (Get-Screen $L))
    Set-Content -LiteralPath $Snapshot -Value $lines -Encoding UTF8
    exit 0
}

if ($HomeTest) {
    Load-All
    if ($env:LAB_MODEL) { $script:Cat.models[0].gguf = $env:LAB_MODEL }
    if ($Width -gt 0 -and $Height -gt 0) { $script:ForceW = $Width; $script:ForceH = $Height }
    if ($View) {
        if ($View -like "onboard-*") {
            $script:Mode = "onboard"
            $script:Onboard = @{ Step = $View.Substring(8) }
        } elseif ($View -eq "context") {
            $script:Mode = "context"
            $script:CtxIndex = 0
            $script:CtxSel = 2
        } elseif ($View -eq "editor") {
            $script:Mode = "editor"
            $script:Tab = "Models"
            $script:EditIndex = 0
            $script:EdFocus = "fields"
            $script:Field = 0
        } elseif ($View -eq "mmproj") {
            $script:Mode = "editor"
            $script:Tab = "Models"
            $script:EditIndex = 0
            $script:EdFocus = "fields"
            Open-MmprojList (@($script:Cat.models)[0])
        } else {
            $script:Tab = $View
        }
    }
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
# One grid, then two centres. The buffer is grown, the window is set, and the
# buffer is shrunk to the same size, so no scrollbar can offset the frame. The
# first centre moves the window before any output. The second, after the load
# and its first console write, beats a host that places the window late. After
# the first frame nothing moves it again.
# Ctrl+C is input for the whole interactive life of the lab, not just the loop,
# so a key pressed during module load is queued instead of killing the process.
$script:AltOk = $false
try { $script:PrevTreatCtrlC = [Console]::TreatControlCAsInput; $script:TreatCtrlCSaved = $true } catch { $script:TreatCtrlCSaved = $false }
if ($script:TreatCtrlCSaved) { Set-LabTreatCtrlC $true }

$fatal = $null
$sizeStep = { try { Resize-LabConsoleWindow } catch { } }
$loadStep = {
    Load-All
    if ($script:Ansi -and -not [Console]::IsInputRedirected) {
        try {
            # Repair the window before drawing on it. A previous lab that was
            # killed instead of quit leaves the console in the alternate screen
            # with a hidden cursor and no scroll region; these sequences are
            # harmless on a clean window and fix a damaged one.
            [Console]::Out.Write("$script:E[?1049l$script:E[?25h$script:E[0m$script:E[r")
            try { [Console]::ResetColor() } catch { }
            [Console]::Out.Flush()
            [Console]::Out.Write("$script:E[?1049h$script:E[?25l")
            [Console]::Out.Flush()
            $script:AltOk = $true
        } catch { }
    }
}
$centerStep = { try { Center-LabWindow } catch { } }
$paintStep = { Show-App }
try {
    Invoke-LabStartup $sizeStep $loadStep $centerStep $paintStep
} catch {
    $fatal = $_
}

# Leave the alternate screen FIRST. The sentence then lands on the normal
# screen, and the cursor, console mode and Ctrl+C mode are already restored.
Restore-LabConsole
if ($fatal) {
    $err = $fatal
    $log = ""
    try { $log = Write-LabErrorLog $err } catch { }
    $msg = ""
    try { $msg = One-Line "$($err.Exception.Message)" } catch { }
    if (-not $msg) { $msg = "unknown error" }
    $line = "The lab stopped with an error: " + $msg
    if ($log) { $line += " (full detail: " + $log + ")" }
    try { Write-Host $line } catch { }
    if (-not [Console]::IsInputRedirected) {
        try { [void][Console]::ReadKey($true) } catch { }
    }
}
