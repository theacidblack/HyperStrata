# HyperStrata lab - the one file that knows the operating system.
#
# Every other file asks these functions. A screen never tests the OS itself, so
# one edit here reaches both Windows and Linux. Windows PowerShell 5.1 has no
# $IsWindows, and its absence means Windows.

$script:LabOnWindows = $true
if (Test-Path variable:IsWindows) { $script:LabOnWindows = [bool]$IsWindows }

function Test-LabWindows { return [bool]$script:LabOnWindows }

# The engine's file name and the two places a build can leave it. Windows adds
# the .exe and the Visual Studio Release folder; Linux has neither.
if (Test-LabWindows) {
    $script:ExeName = "hyper.exe"
    $script:EngineRel = "build\hyper.exe"
    $script:LegacyEngineRel = "build-hyper\Release\hyper.exe"
} else {
    $script:ExeName = "hyper"
    $script:EngineRel = "build/hyper"
    $script:LegacyEngineRel = "build-hyper/hyper"
}

# Physical cores on Linux as bitmasks over logical processors, the shape the
# Windows call returns. sysfs names each core's siblings, as "0,4" or "0-1".
# A machine with more than 64 logical processors answers nothing, because the
# engine's pinning uses one 64-bit mask.
function Get-LabPosixCoreMasks {
    $masks = @()
    $dirs = @()
    try {
        $dirs = @(Get-ChildItem -Path "/sys/devices/system/cpu" -Directory -ErrorAction Stop |
                  Where-Object { $_.Name -match '^cpu[0-9]+$' })
    } catch { return @() }
    $seen = @{}
    foreach ($d in $dirs) {
        $f = Join-Path $d.FullName "topology/thread_siblings_list"
        if (-not (Test-Path -LiteralPath $f)) { continue }
        $line = ""
        try { $line = (Get-Content -LiteralPath $f -TotalCount 1 -ErrorAction Stop).Trim() } catch { continue }
        if (-not $line -or $seen.ContainsKey($line)) { continue }
        $seen[$line] = $true
        $mask = [long]0
        foreach ($part in $line.Split(",")) {
            $p = $part.Trim()
            if (-not $p) { continue }
            if ($p -match '^(\d+)-(\d+)$') {
                $a = [int]$Matches[1]; $b = [int]$Matches[2]
                for ($t = $a; $t -le $b; $t++) {
                    if ($t -ge 64) { return @() }
                    $mask = $mask -bor ([long]1 -shl $t)
                }
            } else {
                $t = [int]$p
                if ($t -ge 64) { return @() }
                $mask = $mask -bor ([long]1 -shl $t)
            }
        }
        if ($mask -ne 0) { $masks += $mask }
    }
    return @($masks)
}

# Kill a process and its children. Windows uses taskkill; POSIX signals the
# process group first, then the single process.
function Stop-LabProcessTree([int]$ProcessId) {
    if ($ProcessId -le 0) { return }
    if (Test-LabWindows) {
        try {
            $p = Start-Process -FilePath "taskkill.exe" -ArgumentList "/PID $ProcessId /T /F" -NoNewWindow -PassThru -ErrorAction Stop
            [void]$p.WaitForExit(3000)
        } catch { }
        return
    }
    try { & /bin/kill -TERM ("-" + $ProcessId) 2>$null } catch { }
    Start-Sleep -Milliseconds 300
    try { & /bin/kill -KILL ("-" + $ProcessId) 2>$null } catch { }
}

# The terminal's own limits. A Windows console reports a maximum; a Unix
# terminal has none, and 0 means "no limit" to the caller.
function Get-LabTermMax {
    if (-not (Test-LabWindows)) { return @{ W = 0; H = 0 } }
    try {
        return @{ W = [int][Console]::LargestWindowWidth; H = [int][Console]::LargestWindowHeight }
    } catch { return @{ W = 0; H = 0 } }
}

# A window title. Linux terminals take it through the same host property when
# the host supports it; when they do not, the call changes nothing.
function Set-LabTitle([string]$Text) {
    try { $Host.UI.RawUI.WindowTitle = $Text } catch { }
}

# The folder a model file is opened from, and the two pickers that cannot open
# on Linux. A screen calls this and gets "" when no native dialog exists; it
# then offers the built-in browser, which reads the path from the keyboard.
function Test-LabNativeDialog { return (Test-LabWindows) }
