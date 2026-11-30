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
    $script:ExeSuffix = ".exe"
    $script:EngineRel = "build\hyper.exe"
    $script:LegacyEngineRel = "build-hyper\Release\hyper.exe"
} else {
    $script:ExeName = "hyper"
    $script:ExeSuffix = ""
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

# The CPU's highest instruction set the engine has a build floor for. The
# default build is AVX2; a CPU without it needs the experimental lower floor or
# the binary stops on its first vector instruction (#394, #595, #623).
# Windows: the kernel answers for AVX (39) and AVX2 (40), Windows 8.1 and newer.
# Linux: /proc/cpuinfo flags. If the probe fails, the answer is "avx", not
# "avx2": an AVX2 binary on an AVX-only CPU stops with an illegal instruction,
# and the AVX floor runs on both.
$script:LabIsa = $null
function Get-LabCpuIsa {
    if ($null -ne $script:LabIsa) { return "$script:LabIsa" }
    $script:LabIsa = "avx"
    # The floor is an x86 setting. On ARM the lab asks for no floor at all, so
    # ggml keeps the native ARM build it was configured for.
    $x86 = $true
    if ("$env:PROCESSOR_ARCHITECTURE" -match 'ARM') { $x86 = $false }
    if (-not (Test-LabWindows)) {
        try { if ((& uname -m 2>$null) -notmatch 'x86_64|i[3-6]86') { $x86 = $false } } catch { }
    }
    if (-not $x86) { $script:LabIsa = "avx2"; return "$script:LabIsa" }
    if (Test-LabWindows) {
        try {
            if (-not ("LabFeature.F" -as [type])) {
                Add-Type -Namespace LabFeature -Name F -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint feature);
'@ -ErrorAction Stop
            }
            if ([LabFeature.F]::IsProcessorFeaturePresent(40)) { $script:LabIsa = "avx2" }
            elseif ([LabFeature.F]::IsProcessorFeaturePresent(39)) { $script:LabIsa = "avx" }
            else { $script:LabIsa = "none" }
        } catch { }
        return "$script:LabIsa"
    }
    try {
        foreach ($line in @(Get-Content -LiteralPath "/proc/cpuinfo" -ErrorAction Stop)) {
            if ($line -notmatch '^flags\s*:\s*(.+)$') { continue }
            $flags = " " + $Matches[1].Trim() + " "
            if ($flags -match ' avx2 ') { $script:LabIsa = "avx2" }
            elseif ($flags -match ' avx ') { $script:LabIsa = "avx" }
            else { $script:LabIsa = "none" }
            break
        }
    } catch { }
    return "$script:LabIsa"
}

# A copied engine must still run. Windows has no mode bit; on Linux a copy that
# lost its execute bit is started by the server and fails with a permission error.
function Set-LabExecutable([string]$Path) {
    if (Test-LabWindows) { return }
    if (-not $Path -or -not (Test-Path -LiteralPath $Path)) { return }
    try { & chmod +x $Path 2>$null } catch { }
}

# A folder for the lab's own small files. Windows sets TEMP; a Linux shell may
# set TMPDIR and nothing else, and .NET answers for both.
function Get-LabTemp {
    try { return ([IO.Path]::GetTempPath()).TrimEnd('/', '\') } catch { return "." }
}

# Files the lab writes must carry the user's real path characters.
#
# Windows PowerShell's `Set-Content -Encoding utf8` adds a byte order mark, and
# cmd.exe reads that mark as part of the first command. `-Encoding ASCII`
# replaces every non-ASCII character with '?', so a folder named with `ö` or a
# user name with `é` produced a launcher that pointed at nothing. Every file
# here is UTF-8 without a mark.
function Write-LabText([string]$Path, $Lines) {
    $text = if ($Lines -is [string]) { $Lines } else { (($Lines -join "`r`n") + "`r`n") }
    [IO.File]::WriteAllText($Path, $text, (New-Object Text.UTF8Encoding $false))
}

# A batch file needs one more line: cmd.exe decodes the file in the console code
# page. The switch is second, after `@echo off`, so every later line may carry a
# non-ASCII path.
function Write-LabBatch([string]$Path, $Lines) {
    $all = @($Lines)
    if ($all.Count -gt 0 -and $all[0] -match '^@echo off') {
        $all = @($all[0], "chcp 65001 >nul") + @($all | Select-Object -Skip 1)
    } else {
        $all = @("chcp 65001 >nul") + $all
    }
    [IO.File]::WriteAllText($Path, (($all -join "`r`n") + "`r`n"), (New-Object Text.UTF8Encoding $false))
}

# A number typed or read from a config. The machine's culture must not decide
# what `0.95` means: on de-DE the decimal point is a thousands separator, so the
# preset's top_p read as 95 and every start was refused.
function ConvertTo-LabDouble([string]$Text) {
    $v = 0.0
    $ok = [double]::TryParse(("$Text").Trim(), [Globalization.NumberStyles]::Float,
        [Globalization.CultureInfo]::InvariantCulture, [ref]$v)
    if (-not $ok) { return $null }
    return $v
}

# A number written where another program reads it: always with a dot.
function Format-LabDouble([double]$Value) {
    return $Value.ToString("0.################", [Globalization.CultureInfo]::InvariantCulture)
}

# Direct children of a process, the shape both OSes need. Windows asks WMI;
# Linux reads the parent field of /proc/<pid>/stat.
function Get-LabChildProcessIds([int]$ParentId) {
    $out = @()
    if ($ParentId -le 0) { return $out }
    if (Test-LabWindows) {
        try {
            $out = @(Get-CimInstance Win32_Process -Filter ("ParentProcessId=" + $ParentId) -ErrorAction SilentlyContinue |
                ForEach-Object { [int]$_.ProcessId })
        } catch { }
        return @($out)
    }
    foreach ($d in @(Get-ChildItem -LiteralPath "/proc" -Directory -ErrorAction SilentlyContinue)) {
        $id = 0
        if (-not [int]::TryParse($d.Name, [ref]$id)) { continue }
        try { $txt = [IO.File]::ReadAllText((Join-Path $d.FullName "stat")) } catch { continue }
        # The command name may hold spaces and parentheses: the fields after the
        # last ')' are "state ppid ..." in both cases.
        $i = $txt.LastIndexOf(")")
        if ($i -lt 0) { continue }
        $f = $txt.Substring($i + 1).Trim().Split(" ")
        if ($f.Count -lt 2) { continue }
        $pp = 0
        if ([int]::TryParse($f[1], [ref]$pp) -and $pp -eq $ParentId) { $out += $id }
    }
    return @($out)
}

# A process and every descendant, children first so a signal reaches the leaves
# before their parent. The stop paths use it on Linux, where there is no
# taskkill and a child may not share the lab's process group.
function Get-LabProcessTreeIds([int]$ProcessId) {
    $out = New-Object System.Collections.ArrayList
    if ($ProcessId -le 0) { return @() }
    $queue = New-Object System.Collections.Queue
    $queue.Enqueue($ProcessId)
    $seen = @{}; $seen[$ProcessId] = $true
    while ($queue.Count -gt 0) {
        $cur = [int]$queue.Dequeue()
        foreach ($k in @(Get-LabChildProcessIds $cur)) {
            if ($seen.ContainsKey($k)) { continue }
            $seen[$k] = $true
            [void]$out.Add($k)
            $queue.Enqueue($k)
        }
    }
    [void]$out.Add($ProcessId)
    return @($out)
}

# Kill a process and its children. Windows uses taskkill; POSIX walks the tree,
# sends TERM, then KILL to what is left.
function Stop-LabProcessTree([int]$ProcessId) {
    if ($ProcessId -le 0) { return }
    if (Test-LabWindows) {
        try {
            $p = Start-Process -FilePath "taskkill.exe" -ArgumentList "/PID $ProcessId /T /F" -NoNewWindow -PassThru -ErrorAction Stop
            [void]$p.WaitForExit(3000)
        } catch { }
        return
    }
    $ids = @(Get-LabProcessTreeIds $ProcessId)
    foreach ($i in $ids) { try { & /bin/kill -TERM $i 2>$null } catch { } }
    Start-Sleep -Milliseconds 500
    foreach ($i in $ids) { try { & /bin/kill -KILL $i 2>$null } catch { } }
}

# The terminal's own limits. A Windows console reports a maximum; a Unix
# terminal has none, and 0 means "no limit" to the caller.
function Get-LabTermMax {
    if (-not (Test-LabWindows)) { return @{ W = 0; H = 0 } }
    try {
        return @{ W = [int][Console]::LargestWindowWidth; H = [int][Console]::LargestWindowHeight }
    } catch { return @{ W = 0; H = 0 } }
}

# Shell quoting for a /bin/sh command line. A bare token needs nothing; anything
# else is single-quoted, and a quote inside becomes the four-character escape.
function Format-LabShellArg([string]$Value) {
    $v = "$Value"
    if ($v -eq "") { return "''" }
    if ($v -match '^[A-Za-z0-9_@%+=:,./-]+$') { return $v }
    return ("'" + ($v -replace "'", "'\''") + "'")
}

# Open a folder or a link in the desktop's own program. Windows uses the shell
# association; Linux asks xdg-open, which every desktop provides.
function Open-LabFolder([string]$Path) {
    if (-not $Path) { return }
    try {
        if (Test-LabWindows) { Start-Process explorer.exe -ArgumentList $Path | Out-Null }
        else { Start-Process xdg-open -ArgumentList $Path | Out-Null }
    } catch { }
}

function Open-LabUrl([string]$Url) {
    if (-not $Url) { return }
    try {
        if (Test-LabWindows) { Start-Process $Url | Out-Null }
        else { Start-Process xdg-open -ArgumentList $Url | Out-Null }
    } catch { }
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
