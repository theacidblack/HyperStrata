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

# The CPU's highest instruction set the engine has a build floor for, as one of
# "avx512", "avx2", "avx" or "none" (SSE4.2). The normal build is this host's
# own set; a named floor is for another PC or for a probe that reads wrong.
# Windows: the kernel answers for AVX (39), AVX2 (40) and AVX-512F (41), on
# Windows 10 2004 and newer. Linux: /proc/cpuinfo flags. If the probe fails, the
# answer is "avx", not "avx2": an AVX2 binary on an AVX-only CPU stops with an
# illegal instruction, and the AVX floor runs on both.
$script:LabIsa = $null
# The owner-facing name of a CPU build floor. "none" is the SSE4.2 baseline, and
# a bare "none" in a note reads as "nothing chosen", so it is always spelled out.
function Get-IsaFloorLabel([string]$f) {
    switch ("$f") {
        "avx512" { return "AVX-512" }
        "avx2" { return "AVX2" }
        "avx" { return "AVX" }
        "none" { return "SSE4.2" }
    }
    if (-not $f) { return "native" }
    return "$f"
}

# Whether the build host is x86-64. A CPU instruction floor is an x86 setting:
# on an ARM host there is no second CPU to target, and a floor would turn
# GGML_NATIVE off and drop the build to generic armv8-a.
function Test-LabX86Host {
    if ("$env:PROCESSOR_ARCHITECTURE" -match 'ARM') { return $false }
    if (-not (Test-LabWindows)) {
        try { if ((& uname -m 2>$null) -notmatch 'x86_64|i[3-6]86') { return $false } } catch { }
    }
    return $true
}

function Get-LabCpuIsa {
    if ($null -ne $script:LabIsa) { return "$script:LabIsa" }
    $script:LabIsa = "avx"
    # On ARM the answer is "native": no floor exists and none must be offered.
    if (-not (Test-LabX86Host)) { $script:LabIsa = "native"; return "$script:LabIsa" }
    if (Test-LabWindows) {
        try {
            if (-not ("LabFeature.F" -as [type])) {
                Add-Type -Namespace LabFeature -Name F -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint feature);
'@ -ErrorAction Stop
            }
            if ([LabFeature.F]::IsProcessorFeaturePresent(41)) { $script:LabIsa = "avx512" }
            elseif ([LabFeature.F]::IsProcessorFeaturePresent(40)) { $script:LabIsa = "avx2" }
            elseif ([LabFeature.F]::IsProcessorFeaturePresent(39)) { $script:LabIsa = "avx" }
            else { $script:LabIsa = "none" }
        } catch { }
        return "$script:LabIsa"
    }
    try {
        foreach ($line in @(Get-Content -LiteralPath "/proc/cpuinfo" -ErrorAction Stop)) {
            if ($line -notmatch '^flags\s*:\s*(.+)$') { continue }
            $flags = " " + $Matches[1].Trim() + " "
            if ($flags -match ' avx512f ' -and $flags -match ' avx512bw ' -and $flags -match ' avx512vl ' -and $flags -match ' avx512dq ') { $script:LabIsa = "avx512" }
            elseif ($flags -match ' avx2 ') { $script:LabIsa = "avx2" }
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

# The compute lanes the engine builds for, and the one fact a run needs from
# each.  The engine prints the same sentence at startup
# (include/strata/core/gpu_lane.hpp); this copy exists because the lab must warn
# BEFORE a start, not after one, and it must not guess from a card's name.
# Cuda is the last toolkit that compiles the lane; "current" means none has
# dropped it.  EngineCuda is the first toolkit the engine table allows, and it
# is set only where the lab's build rule (CUDA 13.0 and newer) is later than the
# engine's own window; the arch picker shows the drift and the build rule stays.
# The numbers behind each row are in RAW/audit/gpu-hw-2026-11-30/.
$script:GpuLaneTable = @(
    @{ Cc = "60"; Family = "Pascal (GP100)"; Cuda = "12.9"
       Note = "GP100 has no DP4A and no mma.sync: attention and the int8 cache run the portable fallback, and half arithmetic is the only fast unit here" }
    @{ Cc = "61"; Family = "Pascal (GP10x)"; Cuda = "12.9"
       Note = "this lane has no tensor cores and half arithmetic runs at 1/64, so q8_0 (DP4A) is expected to be the faster cache here, not q4_0 (not measured)" }
    @{ Cc = "70"; Family = "Volta"; Cuda = "12.9"
       Note = "Volta has no ldmatrix, no cp.async and no int8 tensor cores: attention runs the Pascal fallback" }
    @{ Cc = "75"; Family = "Turing"; Cuda = "current"
       Note = "Turing has no cp.async and no m16n8k16/k32 int8 mma; it has IMMA m8n8k16, which this engine does not use" }
    @{ Cc = "80"; Family = "Ampere (data centre)"; Cuda = "current"
       Note = "8.0 holds 2048 threads an SM and 163 KiB of shared memory, unlike 8.6" }
    @{ Cc = "86"; Family = "Ampere (consumer)"; Cuda = "current"
       Note = "" }
    @{ Cc = "89"; Family = "Ada Lovelace"; Cuda = "current"
       Note = "8.9 holds 1536 threads an SM; GeForce Ada runs FP32-accumulate tensor math at half rate" }
    @{ Cc = "90"; Family = "Hopper"; Cuda = "current"
       Note = "Hopper offers 227 KiB of shared memory, but the engine uses mma.sync rather than wgmma" }
    @{ Cc = "100"; Family = "Blackwell (data centre)"; Cuda = "current"; EngineCuda = "12.8"
       Note = "a plain sm_100 build has no tcgen05; mma.sync is native here. FP4 weights need the a/f target, which this build does not produce; MXFP4 files run the int8 tiles" }
    @{ Cc = "103"; Family = "Blackwell Ultra"; Cuda = "current"; EngineCuda = "12.9"
       Note = "10.3 runs the int8 tensor path at a fraction of 10.0's rate: correct, but not the fast arm" }
    @{ Cc = "120"; Family = "Blackwell (consumer)"; Cuda = "current"; EngineCuda = "12.8"
       Note = "12.0 holds 1536 threads an SM and 99 KiB of shared memory, not Hopper's 227 KiB" }
    @{ Cc = "121"; Family = "Grace-Blackwell (GB10)"; Cuda = "current"; EngineCuda = "12.9"
       Note = "GB10 shares one memory pool with the CPU: the free-VRAM figure under-reports, and an overcommit freezes the machine" }
)

# One lane row for a compute capability as the lab stores it ("86" or "86-real").
function Get-GpuLane([string]$cc) {
    $v = "$cc"
    if ($v -match '^(\d+)') { $v = $Matches[1] }
    if (-not $v) { return $null }
    foreach ($l in @($script:GpuLaneTable)) { if ($l.Cc -eq $v) { return $l } }
    return $null
}

# The sentence a start should show for this card, or "" when the lane has
# nothing to say.  $cc is a compute capability, not a card name.
function Get-GpuLaneNote([string]$cc) {
    $l = Get-GpuLane $cc
    if (-not $l) { return "" }
    return "$($l.Note)"
}

# The cache advice for a lane, for a chosen format at a chosen context.  The
# lab offers every format the engine takes; this text is what the run screen and
# the KV row add to it.  Nothing here refuses a start: the engine can run every
# format on every lane.
#
# Lane 61: the fast unit is the int8 dot, not half arithmetic.  The claim that
# q8_0 beats q4_0 has no measurement on this rig, so it says so.
# Lane 60: there is no DP4A, so q8_0 runs the portable int8 path; that works,
# it is just not fast.  fp16 at 131072 is about 3.6 times the q4_0 bytes and
# usually runs out of memory on these cards.  Both stay selectable.
function Get-GpuLaneKvNote([string]$cc, [string]$kv, [int]$ctx = 0) {
    $l = Get-GpuLane $cc
    if (-not $l) { return "" }
    $v = "$kv"
    if ($l.Cc -eq "61") {
        if ($v -eq "q4_0") {
            return ("this lane has DP4A and only 1/64-rate half arithmetic, so q8_0 is expected to beat q4_0 here (not measured)")
        }
        if ($v -eq "q8_0") {
            return ("q8_0 is the expected fast cache on this lane (not measured); q4_0 is the default")
        }
    }
    if ($l.Cc -eq "60") {
        if ($v -eq "q8_0") {
            return ("GP100 has no DP4A, so q8_0 runs the portable int8 path here: the engine can run it, but it is not the fast arm")
        }
        if ($v -eq "fp16" -and $ctx -ge 131072) {
            return ("fp16 KV takes about 3.6 times the q4_0 bytes, and at 131072 it usually runs out of memory on this lane; q4_0 is the safe choice")
        }
    }
    return ""
}

# Whether that advice is a warning for this run (lane 60 at 131072), so the run
# log can colour it as a warning.  Everything else is a note.
function Test-GpuLaneKvWarn([string]$cc, [string]$kv, [int]$ctx = 0) {
    $l = Get-GpuLane $cc
    if (-not $l -or $l.Cc -ne "60") { return $false }
    if ("$kv" -eq "q8_0") { return $true }
    if ("$kv" -eq "fp16" -and $ctx -ge 131072) { return $true }
    return $false
}

# One line for the editor: the card's lane, its own sentence, and the cache
# advice for the format and context this launcher now carries.  The editor and
# the preset editor both draw it, so the lane is never only a passing toast.
function Get-GpuLaneHint([string]$cc, [string]$kv, [int]$ctx = 0) {
    $l = Get-GpuLane $cc
    if (-not $l) { return "" }
    $t = "lane sm_" + $l.Cc + " " + $l.Family
    $note = "$($l.Note)"
    if ($note) { $t += ": " + $note }
    $kvNote = Get-GpuLaneKvNote $cc $kv $ctx
    if ($kvNote) { $t += "   KV " + "$kv" + ": " + $kvNote }
    return $t
}

# The last toolkit that compiles the lane, for the build page's advice.
function Get-GpuLaneCuda([string]$cc) {
    $l = Get-GpuLane $cc
    if (-not $l) { return "" }
    return "$($l.Cuda)"
}

# The first toolkit the engine's own lane table allows, when it is known.
function Get-GpuLaneEngineCuda([string]$cc) {
    $l = Get-GpuLane $cc
    if (-not $l) { return "" }
    return "$($l.EngineCuda)"
}

# Where the lab's build rule and the engine's table disagree about the first
# toolkit, one sentence for the lane detail.  The rule is not changed here; the
# drift is made visible so an owner can decide.
function Get-GpuLaneToolkitDrift([string]$cc) {
    $l = Get-GpuLane $cc
    if (-not $l -or -not "$($l.EngineCuda)") { return "" }
    return ("the engine table builds this lane from CUDA " + $l.EngineCuda + " to current; the lab's build page needs CUDA 13.0 or newer, and that rule is unchanged")
}
