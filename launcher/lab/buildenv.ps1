# HyperStrata lab - PC specs, CPU topology, lab settings and the build plan.


function Get-Specs {
    $gpu = $null; $cc = $null; $vendor = "none"; $noDriver = $false; $vram = 0
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $line = (& nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
        if ($line -and ($line -notmatch "not supported")) {
            $gpu = ($line -split ",")[0].Trim(); $cc = ($line -split ",")[1].Trim(); $vendor = "nvidia"
        }
        # Total VRAM in MiB. A separate query keeps the name parse above unchanged
        # on a driver that does not answer memory.total.
        try {
            $mem = (& nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
            if ("$mem" -match '^\s*(\d+)') { $vram = [int]$Matches[1] }
        } catch { }
        if (-not $gpu) {
            $gpu = (& nvidia-smi --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1)
            if ($gpu) { $gpu = $gpu.Trim(); $vendor = "nvidia" }
        }
    }
    if (-not $gpu -and (Test-LabWindows)) {
        # Windows only: WMI names the adapter even when the driver is missing.
        # Linux has no equivalent that is worth a dependency; nvidia-smi above
        # answers for every card this engine can use.
        $allVc = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue)
        $vc = $allVc | Where-Object { $_.Name -notmatch 'Basic|Remote|Microsoft' } | Select-Object -First 1
        if ($vc) {
            $gpu = $vc.Name
            if ($gpu -match 'AMD|Radeon') { $vendor = "amd" }
            elseif ($gpu -match 'Intel|Arc') { $vendor = "intel" }
            else { $vendor = "other" }
        } elseif (@($allVc | Where-Object { $_.Name -match 'Basic Display|Basic Render' }).Count -gt 0) {
            # Windows shows a basic adapter when a card has no driver. That is not
            # the same as no card, and the build page must say which one it is.
            $noDriver = $true
        }
    }
    if (-not $cc -and $gpu -and $vendor -eq "nvidia") {
        # The card name is the fallback only when the driver does not report a
        # compute capability. The long names come first where one contains
        # another: A100 before A10, L40 before L4, B200 before B20. A card
        # outside every pattern keeps an empty cc, and the lab asks for one.
        if ($gpu -match "GB10|DGX\s*Spark") { $cc = "12.1" }
        elseif ($gpu -match "RTX\s*PRO|RTX\s*50[0-9]{2}") { $cc = "12.0" }
        elseif ($gpu -match "GB300|B300") { $cc = "10.3" }
        elseif ($gpu -match "GB200|B200|B100") { $cc = "10.0" }
        elseif ($gpu -match "Jetson\s*(T[0-9]{4}|Thor)") { $cc = "11.0" }
        elseif ($gpu -match "Orin") { $cc = "8.7" }
        elseif ($gpu -match "Xavier") { $cc = "7.2" }
        elseif ($gpu -match "H100|H200|H800|H20") { $cc = "9.0" }
        elseif ($gpu -match "RTX\s*40|L40|L4") { $cc = "8.9" }
        elseif ($gpu -match "A100|A30") { $cc = "8.0" }
        elseif ($gpu -match "RTX\s*30|A4000|A5000|A6000|A40|A10|A16") { $cc = "8.6" }
        elseif ($gpu -match "GTX\s*16|RTX\s*20|T4") { $cc = "7.5" }
        elseif ($gpu -match "V100|Titan\s*V") { $cc = "7.0" }
        elseif ($gpu -match "P100") { $cc = "6.0" }
        elseif ($gpu -match "GTX\s*10[0-9]{2}|P40|Titan\s*X|Quadro\s*P") { $cc = "6.1" }
    }
    $arch = ""
    # Only the 12 offered lanes resolve to a build arch. Xavier (7.2), Orin (8.7)
    # and Thor (11.0) are not lanes here: they must not build a plan the engine
    # then refuses at start, so they stay empty and the missing-list speaks.
    switch ($cc) {
        "6.0" { $arch = "60" } "6.1" { $arch = "61" } "7.0" { $arch = "70" }
        "7.5" { $arch = "75" } "8.0" { $arch = "80" } "8.6" { $arch = "86" }
        "8.9" { $arch = "89" } "9.0" { $arch = "90" } "10.0" { $arch = "100" }
        "10.3" { $arch = "103" } "12.0" { $arch = "120" } "12.1" { $arch = "121" }
    }
    $cpuName = ""; $cores = 0; $threads = 0; $ram = 0
    if (Test-LabWindows) {
        $cpu = Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($cpu) {
            $cpuName = "$($cpu.Name)".Trim()
            $cores = [int]$cpu.NumberOfCores
            $threads = [int]$cpu.NumberOfLogicalProcessors
        }
        $cs = Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue
        if ($cs) { $ram = [math]::Round($cs.TotalPhysicalMemory / 1GB, 0) }
    } else {
        # Linux: the kernel's own files. A socket reports "cpu cores" once, so
        # sum those per physical id; without them fall back to the thread count.
        $byPkg = @{}; $pkg = $null
        try {
            foreach ($line in @(Get-Content -LiteralPath "/proc/cpuinfo" -ErrorAction Stop)) {
                if ($line -match '^processor\s*:') { $threads++ }
                elseif ($line -match '^model name\s*:\s*(.+)$') { if (-not $cpuName) { $cpuName = $Matches[1].Trim() } }
                elseif ($line -match '^physical id\s*:\s*(\d+)') { $pkg = $Matches[1] }
                elseif ($line -match '^cpu cores\s*:\s*(\d+)') { if ($null -ne $pkg) { $byPkg[$pkg] = [int]$Matches[1] } }
            }
        } catch { }
        foreach ($v in $byPkg.Values) { $cores += $v }
        if ($cores -le 0) { $cores = $threads }
        if ($threads -le 0) { $threads = $cores }
        try {
            foreach ($line in @(Get-Content -LiteralPath "/proc/meminfo" -ErrorAction Stop)) {
                if ($line -match '^MemTotal:\s*(\d+)\s*kB') { $ram = [math]::Round([double]$Matches[1] / 1048576, 0); break }
            }
        } catch { }
    }
    $recThreads = [math]::Max(1, [math]::Floor($cores * 0.75))
    $archReal = $arch
    if ($arch) { $archReal = "$arch-real" }
    return [ordered]@{
        GPU = $gpu; CC = $cc; Arch = $arch; ArchReal = $archReal; Vendor = $vendor
        CPU = $cpuName; Cores = $cores; Threads = $threads
        RAM = $ram; RecThreads = $recThreads; NoDriver = $noDriver; Vram = $vram
    }
}


function Get-SpecsCached {
    if (-not $script:Specs) { $script:Specs = Get-Specs }
    return $script:Specs
}


function Get-BuildConfig($specs) {
    # A file from the old lab holds arch, jobs, dir and vision only. A key this
    # file does not hold takes its default, so an old file builds as it did.
    if (Test-Path $BuildCfg) {
        try {
            $c = Get-Content $BuildCfg -Raw | ConvertFrom-Json
            $b = [ordered]@{
                Arch = "$($c.arch)"; Jobs = "$($c.jobs)"; Dir = "$($c.dir)"; Vision = "$($c.vision)"
                Cuda = "$($c.cuda)"; Generator = "$($c.generator)"; Sm60 = "$($c.sm60)"; Extra = "$($c.extra)"
                Isa = "$($c.isa)"
            }
            if (-not $b.Arch) { $b.Arch = "auto" }
            if (-not $b.Jobs) { $b.Jobs = "$([math]::Max(2, $specs.Cores - 1))" }
            if (-not $b.Dir) { $b.Dir = "build-hyper" }
            if (-not $b.Vision) { $b.Vision = "1" }
            if (-not $b.Cuda) { $b.Cuda = "auto" }
            if (-not $b.Generator) { $b.Generator = "auto" }
            if (-not $b.Sm60) { $b.Sm60 = "auto" }
            if (-not $b.Isa) { $b.Isa = "auto" }
            return $b
        } catch { }
    }
    $jobs = [math]::Max(2, $specs.Cores - 1)
    return [ordered]@{ Arch = "auto"; Jobs = "$jobs"; Dir = "build-hyper"; Vision = "1"
                       Cuda = "auto"; Generator = "auto"; Sm60 = "auto"; Extra = ""; Isa = "auto" }
}


function Get-TunedBuild($specs) {
    $arch = $specs.ArchReal
    if (-not $arch) { $arch = $specs.Arch }
    $jobs = [math]::Max(2, $specs.Cores - 1)
    # Toolkit, generator and the Pascal/Volta switch go back to auto: the plan
    # then picks what this card needs, so an old saved choice cannot break a
    # tuned build.
    return @{ Arch = "auto"; Jobs = "$jobs"; Cuda = "auto"; Generator = "auto"; Sm60 = "auto"; Isa = "auto" }
}


function Save-BuildConfig($b) {
    # A single "-" clears the free-text field; it is stored as empty.
    $extra = "$($b.Extra)"
    if ($extra.Trim() -eq "-") { $extra = "" }
    $json = @{ arch = $b.Arch; jobs = $b.Jobs; dir = $b.Dir; vision = $b.Vision
       cuda = $b.Cuda; generator = $b.Generator; sm60 = $b.Sm60; extra = $extra; isa = $b.Isa } | ConvertTo-Json
    Write-TextFileAtomic $BuildCfg $json
}


function Get-BuildCached {
    if (-not $script:Build) { $script:Build = Get-BuildConfig (Get-SpecsCached) }
    return $script:Build
}


# Real topology, never an assumed layout. GetLogicalProcessorInformation returns
# one entry per physical core and its ProcessorMask says which logical
# processors belong to it. On this 8c/16t box core 0 owns logical 0 and 1, core
# 1 owns 2 and 3, and core 2 owns 4 and 5: siblings are adjacent.
if (-not ("LabCpuTopo" -as [type])) {
    $labCpuSrc = @'
using System;
using System.Runtime.InteropServices;
public static class LabCpuTopo {
    [StructLayout(LayoutKind.Sequential)]
    struct SLPI {
        public UIntPtr ProcessorMask;
        public int Relationship;
        public ulong Reserved1;
        public ulong Reserved2;
    }
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool GetLogicalProcessorInformation(IntPtr Buffer, ref uint ReturnLength);
    [DllImport("kernel32.dll")]
    static extern ushort GetActiveProcessorGroupCount();
    [DllImport("kernel32.dll")]
    static extern uint GetActiveProcessorCount(ushort GroupNumber);
    public static int GroupCount() { return (int)GetActiveProcessorGroupCount(); }
    public static int TotalLogical() { return (int)GetActiveProcessorCount((ushort)0xFFFF); }
    public static long[] CoreMasks() {
        uint len = 0;
        GetLogicalProcessorInformation(IntPtr.Zero, ref len);
        if (len == 0) return null;
        IntPtr buf = Marshal.AllocHGlobal((int)len);
        try {
            if (!GetLogicalProcessorInformation(buf, ref len)) return null;
            int size = Marshal.SizeOf(typeof(SLPI));
            int n = (int)(len / (uint)size);
            long[] masks = new long[n];
            int k = 0;
            for (int i = 0; i < n; i++) {
                IntPtr p = new IntPtr(buf.ToInt64() + (long)i * size);
                SLPI e = (SLPI)Marshal.PtrToStructure(p, typeof(SLPI));
                if (e.Relationship == 0) masks[k++] = (long)e.ProcessorMask.ToUInt64();
            }
            Array.Resize(ref masks, k);
            return masks;
        } finally {
            Marshal.FreeHGlobal(buf);
        }
    }
}
'@
    try { Add-Type -TypeDefinition $labCpuSrc -Language CSharp -ErrorAction Stop } catch { }
}


# One entry per physical core: Index, Mask and the logical thread numbers.
# Cached once per session, like Get-SpecsCached. If the call fails the code
# falls back to an arithmetic layout and says so on the Settings page.
function Get-CpuTopology {
    if ($null -ne $script:CpuTopo) { return $script:CpuTopo }
    $script:CpuTopo = @()
    $script:PinningAvailable = $false
    $script:PinningReason = "topology unreadable"
    $masks = @()
    try {
        # One processor group is the limit of the classic API. A machine with
        # more than 64 logical processors spans groups and the masks would name
        # threads the engine cannot pin, so pinning is reported unavailable.
        if (Test-LabWindows) {
            if ([LabCpuTopo]::GroupCount() -gt 1 -or [LabCpuTopo]::TotalLogical() -gt 64) {
                $script:PinningReason = "more than 64 threads"
                return $script:CpuTopo
            }
            $masks = @([LabCpuTopo]::CoreMasks())
        } else {
            $masks = @(Get-LabPosixCoreMasks)
            if ($masks.Count -eq 0) { $script:PinningReason = "topology unreadable"; return $script:CpuTopo }
        }
    } catch {
        return $script:CpuTopo
    }
    $out = @()
    foreach ($m in $masks) {
        $mask = [long]$m
        if ($mask -eq 0) { continue }
        $bits = @()
        for ($b = 0; $b -lt 64; $b++) {
            if (($mask -band ([long]1 -shl $b)) -ne 0) { $bits += $b }
        }
        if ($bits.Count -eq 0) { continue }
        $out += @{ Mask = $mask; Low = [int]$bits[0]; Threads = @($bits) }
    }
    if ($out.Count -eq 0) { return $script:CpuTopo }
    $sorted = @($out | Sort-Object { $_.Low })
    $final = @()
    $i = 0
    foreach ($e in $sorted) {
        $final += @{ Index = $i; Mask = [long]$e.Mask; Threads = @($e.Threads) }
        $i++
    }
    $script:CpuTopo = @($final)
    $script:PinningAvailable = $true
    $script:PinningReason = ""
    return $script:CpuTopo
}


function Get-TopoThreadCount {
    $n = 0
    foreach ($c in @(Get-CpuTopology)) { $n += @($c.Threads).Count }
    return $n
}


function Get-CoreForThread([int]$t) {
    $i = 0
    foreach ($c in @(Get-CpuTopology)) {
        if (@($c.Threads) -contains $t) { return $i }
        $i++
    }
    return -1
}


function Get-PrimaryThread([int]$core) {
    $topo = @(Get-CpuTopology)
    if ($core -lt 0 -or $core -ge $topo.Count) { return -1 }
    return [int](@($topo[$core].Threads)[0])
}


# The engine may use at most 80% of the physical cores and must leave 2 cores
# (4 threads) to the system. On a machine with fewer than 4 cores the floor of
# 2 wins, because the owner rule also says the picker must always offer a run.
function Get-CoreCap($specs) {
    $cores = [int]$specs.Cores
    $byShare = [int][Math]::Floor($cores * 0.8)
    $byReserve = $cores - 2
    $cap = [Math]::Max(1, [Math]::Min($byShare, $byReserve))
    if ($cap -gt $cores) { $cap = $cores }
    if ($cap -lt 1) { $cap = 1 }
    return $cap
}


function Get-ThreadCap {
    # Hard rule in threads mode: leave at least 4 logical processors alone.
    # On a 4-thread machine that would be zero, so always allow one thread.
    $n = Get-TopoThreadCount
    $cap = $n - 4
    if ($cap -lt 1) { $cap = 1 }
    return $cap
}


# The default leaves the first 2 cores to the system and takes the LAST cores,
# at most 8, so a 12, 16 or 24-core PC does not pin most of the machine. On
# this 8-core box: cores 2..7, logical 4,6,8,10,12,14. A 2-core box has nothing
# left after the skip, so it takes the last core and the reserve cannot be met.
function Get-DefaultCores($specs) {
    $topo = @(Get-CpuTopology)
    $count = $topo.Count
    if ($count -lt 1) { return @() }
    $cap = Get-CoreCap $specs
    $want = [Math]::Min($cap, 8)
    $start = [Math]::Max(2, $count - $want)
    $out = @()
    for ($i = $start; $i -lt $count; $i++) {
        if ($out.Count -ge $want) { break }
        $out += $i
    }
    if ($out.Count -lt 1) { $out = @($count - 1) }
    return @($out)
}


function Get-DefaultThreads($specs) {
    $out = @()
    foreach ($c in @(Get-DefaultCores $specs)) { $out += (Get-PrimaryThread ([int]$c)) }
    return @($out | Where-Object { $_ -ge 0 })
}


# The live poll runs once per tick. The choices are a fixed list, and every
# read clamps to it, so a hand-edited file cannot set 0 or 99.
$script:TickChoices = @(1, 2, 3, 4, 5)


function Get-LabTickChoice($v) {
    $n = 0
    if (-not [int]::TryParse("$v", [ref]$n)) { return 1 }
    if ($n -lt 1) { return 1 }
    if ($n -gt 5) { return 5 }
    return $n
}


function Get-LabTick {
    # One field in settings.json, read fresh so a tick change applies on the
    # next poll. A missing file, a damaged file or a missing field is 1.
    $t = 1
    if (Test-Path -LiteralPath $SettingsFile) {
        try {
            $raw = Get-Content -LiteralPath $SettingsFile -Raw
            if (-not [string]::IsNullOrWhiteSpace($raw)) {
                $c = $raw | ConvertFrom-Json
                if ($c -and $null -ne $c.PSObject.Properties["tick"]) { $t = Get-LabTickChoice $c.tick }
            }
        } catch {
            $t = 1
        }
    }
    return [int]$t
}


function Set-LabTick([int]$n) {
    $t = Get-LabTickChoice $n
    Save-LabSettings "$script:CoreMode" @($script:CoreSel) @($script:ThreadSel) $t
    return $t
}


# Run logs are opt-in. A user who leaves this off gets a live log on the Server
# page while a model runs and nothing on disk after it stops; the Logs page is
# not shown at all. A developer turns it on to keep each run for later reading.
function Get-LabLogRuns {
    if (Test-Path -LiteralPath $SettingsFile) {
        try {
            $raw = Get-Content -LiteralPath $SettingsFile -Raw
            if (-not [string]::IsNullOrWhiteSpace($raw)) {
                $c = $raw | ConvertFrom-Json
                if ($c -and $null -ne $c.PSObject.Properties["run_logs"]) {
                    $v = "$($c.run_logs)"
                    return ($v -eq "True" -or $v -eq "true" -or $v -eq "1" -or $v -eq "on")
                }
            }
        } catch { }
    }
    return $false
}


function Test-RunLogsOn { return [bool](Get-LabLogRuns) }


function Set-LabLogRuns([bool]$on) {
    Save-LabSettings "$script:CoreMode" @($script:CoreSel) @($script:ThreadSel) $null $on
    return [bool]$on
}


function Get-LabSettings {
    # settings.json holds a mode and a selection. "cores" selects whole physical
    # cores and contributes only their primary thread; "threads" selects
    # individual logical processors, siblings included. An index this machine
    # does not have, or a list that breaks the cap, is stale: the default wins.
    $specs = Get-SpecsCached
    $topo = @(Get-CpuTopology)
    $cores = $topo.Count
    if (-not $script:PinningAvailable) {
        return @{ Mode = "cores"; Cores = @(); Threads = @(); Source = "unavailable"; Available = $false; Tick = (Get-LabTick) }
    }
    $capCores = Get-CoreCap $specs
    $defCores = @(Get-DefaultCores $specs)
    $defThreads = @(Get-DefaultThreads $specs)
    $def = @{ Mode = "cores"; Cores = $defCores; Threads = $defThreads; Source = "missing"; Available = $true; Tick = (Get-LabTick) }
    if (-not (Test-Path -LiteralPath $SettingsFile)) { return $def }
    try {
        $raw = Get-Content -LiteralPath $SettingsFile -Raw
        if ([string]::IsNullOrWhiteSpace($raw)) { $def.Source = "invalid"; return $def }
        $c = $raw | ConvertFrom-Json
        if ($null -eq $c) { $def.Source = "invalid"; return $def }
        $mode = "$($c.mode)"
        if ($mode -ne "threads") { $mode = "cores" }
        if ($mode -eq "cores") {
            $list = @()
            foreach ($x in @($c.cores)) {
                $v = 0
                if (-not [int]::TryParse("$x", [ref]$v)) { $def.Source = "invalid"; return $def }
                $list += $v
            }
            $list = @($list | Sort-Object -Unique)
            if ($list.Count -lt 1 -or $list.Count -gt $capCores) { $def.Source = "invalid"; return $def }
            foreach ($v in $list) {
                if ($v -lt 0 -or $v -ge $cores) { $def.Source = "invalid"; return $def }
            }
            $threads = @()
            foreach ($v in $list) { $threads += (Get-PrimaryThread ([int]$v)) }
            return @{ Mode = "cores"; Cores = $list; Threads = @($threads); Source = "saved"; Available = $true; Tick = (Get-LabTick) }
        }
        $all = @{}
        foreach ($tc in $topo) { foreach ($t in @($tc.Threads)) { $all[[int]$t] = $true } }
        $sel = @()
        foreach ($x in @($c.threads)) {
            $v = 0
            if (-not [int]::TryParse("$x", [ref]$v)) { $def.Source = "invalid"; return $def }
            if (-not $all.ContainsKey($v)) { $def.Source = "invalid"; return $def }
            $sel += $v
        }
        $sel = @($sel | Sort-Object -Unique)
        if ($sel.Count -lt 1 -or $sel.Count -gt (Get-ThreadCap)) { $def.Source = "invalid"; return $def }
        $distinct = @{}
        foreach ($t in $sel) {
            $ci = Get-CoreForThread ([int]$t)
            if ($ci -lt 0) { $def.Source = "invalid"; return $def }
            $distinct[$ci] = $true
        }
        if ($distinct.Count -gt $capCores) { $def.Source = "invalid"; return $def }
        $coreList = @($distinct.Keys | Sort-Object)
        # A saved threads list that is exactly one primary thread per saved core
        # is the same pin as cores mode, with no SMT sibling. Cores mode is the
        # clearer record and is the one the engine gets. The file is rewritten on
        # the next Settings save.
        $savedCores = @()
        try { foreach ($x in @($c.cores)) { $v = 0; if ([int]::TryParse("$x", [ref]$v)) { $savedCores += $v } } } catch { $savedCores = @() }
        $savedCores = @($savedCores | Sort-Object -Unique)
        if ($savedCores.Count -gt 0 -and (($savedCores -join ",") -eq ($coreList -join ","))) {
            $prim = @()
            foreach ($v in $savedCores) { $prim += (Get-PrimaryThread ([int]$v)) }
            if ((@($prim | Sort-Object -Unique) -join ",") -eq ($sel -join ",")) {
                return @{ Mode = "cores"; Cores = @($savedCores); Threads = @($prim); Source = "saved"; Available = $true; Tick = (Get-LabTick) }
            }
        }
        return @{ Mode = "threads"; Cores = @($coreList); Threads = $sel; Source = "saved"; Available = $true; Tick = (Get-LabTick) }
    } catch {
        $def.Source = "invalid"
        return $def
    }
}


function Save-LabSettings([string]$mode, $cores, $threads, $tick = $null, $logRuns = $null) {
    if ($mode -ne "threads") { $mode = "cores" }
    # The tick is a fourth field in the same file and the same writer. A caller
    # that does not name one keeps the tick already saved.
    $t = Get-LabTick
    if ($null -ne $tick) { $t = Get-LabTickChoice $tick }
    # Run logs are the fifth field, and stay off unless a caller turns them on.
    $l = Get-LabLogRuns
    if ($null -ne $logRuns) { $l = [bool]$logRuns }
    $json = [ordered]@{
        mode     = $mode
        cores    = @(@($cores) | ForEach-Object { [int]$_ } | Sort-Object -Unique)
        threads  = @(@($threads) | ForEach-Object { [int]$_ } | Sort-Object -Unique)
        tick     = $t
        run_logs = [bool]$l
    } | ConvertTo-Json
    Write-TextFileAtomic $SettingsFile $json
}


function Get-BuildBlockers($specs, $b) {
    # Every line names what to install or which key to press. The plan adds the
    # arch, toolkit and Ninja lines, so a task never starts on a plan that cannot
    # succeed.
    if (-not $b) { $b = Get-BuildCached }
    $missing = @()
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue) -and -not (Get-VenvTool "cmake")) {
        $missing += "CMake is not on PATH; install CMake 3.24+ with Add to PATH"
    }
    if ($specs.Vendor -ne "nvidia") {
        if ($specs.NoDriver) {
            $missing += "no NVIDIA driver: Windows sees only a basic display adapter; install the driver from nvidia.com, then open the lab again"
        } else {
            $missing += "no NVIDIA GPU; this engine is CUDA only, so install an NVIDIA card (found: " + $specs.GPU + ")"
        }
    }

    if (@(Get-CudaToolkits).Count -eq 0 -and -not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
        $missing += "no CUDA toolkit found; install CUDA 13.x (or CUDA 12.4 for a card below compute 7.5)"
    }
    if ((Test-LabWindows) -and (-not (Test-VsCppTools))) {
        $missing += "Visual Studio C++ tools are missing; install the Desktop development with C++ workload"
    }
    $ccn = ConvertTo-LabDouble "$($specs.CC)"
    if ($null -ne $ccn -and $ccn -lt 6.0) {
        $missing += ("compute capability " + $specs.CC + " is below 6.0; this engine needs a card at 6.0 or above")
    }
    # The two Jetson modules need a build on the device and have never been run.
    # The owner removed them from the offered list on 2026-11-30, so a card that
    # reports one of these arches gets a sentence, not a build. The typed arch is
    # resolved first: "auto" on a card reporting 7.2 must still hit this, not slip
    # through because the loop reads the word "auto".
    $archTry = "$($b.Arch)"
    if (-not $archTry -or $archTry -eq "auto") { $archTry = "$($specs.ArchReal)" }
    if (-not $archTry) { $archTry = "$($specs.Arch)" }
    foreach ($lane in @(Get-ArchBases $archTry)) {
        if ($lane -eq "72" -or $lane -eq "110") {
            $what = "Jetson Xavier"
            if ($lane -eq "110") { $what = "Jetson Thor" }
            $missing += ($what + " is not offered by this release; the build must run on the device and it has not been verified. Use a desktop or datacenter NVIDIA card")
        } elseif ($lane -and -not (Get-GpuLane $lane)) {
            $missing += ("compute capability " + $specs.CC + " is not one of the 12 lanes this engine builds; use a supported NVIDIA card")
        }
        # The host architecture must match the lane's device class. An x86 lab
        # cannot make a program for GB10, and an ARM lab cannot make one for an
        # x86-64 card; the wrong pair builds and then cannot start.
        if ($lane -eq "121" -and (Test-LabWindows)) {
            $missing += "GB10 (sm_121) runs DGX OS on aarch64, not Windows; build and run it on that machine."
        } elseif ($lane -eq "121" -and (Test-LabX86Host)) {
            $missing += "GB10 (sm_121) is an aarch64 device; build and run the lab on that machine, not on this x86 host."
        }
        if (-not (Test-LabX86Host) -and ($lane -in @("60", "61", "70", "75", "80", "86", "89", "120"))) {
            $missing += ("this ARM host cannot build sm_" + $lane + ": the host program would be ARM and that card takes x86-64. Use sm_90 (GH200) or sm_121 (GB10).")
        }
    }
    foreach ($x in @((Get-BuildPlan $specs $b).Blockers)) {
        if ($missing -notcontains $x) { $missing += $x }
    }
    return $missing
}


# Visual Studio 2022 Build Tools or the full IDE, with the C++ workload. vswhere
# ships with every VS 2017+ installer. A missing vswhere means no VS at all.
# The answer is cached: the build page asks on every repaint, and vswhere is a
# process start.
function Test-VsCppTools {
    if ($null -ne $script:VsCpp) { return [bool]$script:VsCpp }
    $script:VsCpp = $false
    if (-not (Test-LabWindows)) { return $false }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $req = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
        $path = & $vswhere -latest -products * -requires $req -property installationPath 2>$null
        if ($path) { $script:VsCpp = $true }
    }
    return [bool]$script:VsCpp
}


# ---------------------------------------------------------------------------
# The build plan. It resolves arch, toolkit, generator and the exact cmake
# arguments in one place, so the page, the preflight and the task never disagree.
# CUDA 13.x dropped sm_60, sm_61 and sm_70: a card below compute 7.5 needs a
# 12.x toolkit. The Visual Studio generator always uses the BuildCustomizations
# it finds on disk (13.3 here), so a 12.x build goes through Ninja with an
# explicit nvcc path instead.
# ---------------------------------------------------------------------------

# One folder per lane. A CMake folder keeps the generator it was configured
# with, so a Ninja build must never reuse the Visual Studio folder.
function Get-LaneDir([string]$gen, $tk) {
    if ($gen -eq "vs") { return "build-hyper" }
    $v = ""
    if ($tk) { $v = "$($tk.Version)" }
    if ($v) { return ("build-hyper-ninja-" + $v) }
    return "build-hyper-ninja"
}


# A folder name the lab itself suggests, so it may follow the lane. Any other
# name is the user's own and stays.
function Test-DefaultBuildDir([string]$dir) {
    if (-not $dir) { return $true }
    return ("$dir" -match '^build-hyper(-ninja(-\d+\.\d+)?)?$')
}


# Arch text is a list, "86-real" or "75;86;89;120". The number is what the
# toolkit and the CMake refusal check compare.
function Get-ArchBases([string]$arch) {
    $out = @()
    foreach ($a in @("$arch" -split ';')) {
        $t = "$a".Trim()
        if (-not $t) { continue }
        $n = 0
        if ([int]::TryParse(($t -replace '-.*$', ''), [ref]$n)) { $out += $n }
    }
    return @($out)
}


function Split-ArgText([string]$text) {
    # Free text, split like a command line: a double quoted piece stays one arg,
    # even inside a -D value such as -DFOO="a b".
    $out = @()
    if ([string]::IsNullOrWhiteSpace($text)) { return $out }
    $cur = ""
    $inQ = $false
    $has = $false
    foreach ($ch in $text.ToCharArray()) {
        if ($ch -eq '"') { $inQ = -not $inQ; $has = $true; continue }
        if (-not $inQ -and [char]::IsWhiteSpace($ch)) {
            if ($has) { $out += $cur; $cur = ""; $has = $false }
            continue
        }
        $cur += $ch
        $has = $true
    }
    if ($has) { $out += $cur }
    return $out
}


# Every toolkit under the NVIDIA install folder plus CUDA_PATH. The arch list is
# read from that toolkit's own nvcc: a version number is not a promise that an
# arch is still there. Newest first, cached once per session.
function Get-CudaToolkits {
    if ($null -ne $script:CudaToolkits) { return @($script:CudaToolkits) }
    $script:CudaToolkits = @()
    $roots = @()
    if (Test-LabWindows) {
        $base = Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit\CUDA"
        if (Test-Path $base) {
            foreach ($d in @(Get-ChildItem $base -Directory -ErrorAction SilentlyContinue)) { $roots += $d.FullName }
        }
    } else {
        # Linux keeps each toolkit in /usr/local/cuda-X.Y, with /usr/local/cuda as a link.
        foreach ($d in @(Get-ChildItem -Path "/usr/local" -Directory -ErrorAction SilentlyContinue |
                         Where-Object { $_.Name -like "cuda*" })) { $roots += $d.FullName }
    }
    if ($env:CUDA_PATH) { $roots += $env:CUDA_PATH }
    $seen = @{}
    $list = @()
    foreach ($r in $roots) {
        if (-not $r) { continue }
        $key = "$r".ToLowerInvariant()
        if ($seen.ContainsKey($key)) { continue }
        if (Test-LabWindows) { $nv = Join-Path (Join-Path $r "bin") "nvcc.exe" }
        else { $nv = Join-Path (Join-Path $r "bin") "nvcc" }
        if (-not (Test-Path -LiteralPath $nv)) { continue }
        $seen[$key] = $true
        $ver = (Split-Path -Leaf $r) -replace '^v', ''
        if ($ver -notmatch '^\d+\.\d+$') { $ver = "" }
        $archs = @()
        try {
            $txt = (& $nv --list-gpu-arch 2>$null | Out-String)
            foreach ($m in [regex]::Matches($txt, 'compute_(\d+)')) { $archs += [int]$m.Groups[1].Value }
        } catch { }
        $list += @{ Version = $ver; Path = $r; Nvcc = $nv; Arches = @($archs | Sort-Object -Unique) }
    }
    $script:CudaToolkits = @($list | Sort-Object { try { [version]$_.Version } catch { [version]"0.0" } } -Descending)
    return @($script:CudaToolkits)
}


function Test-CudaToolkit($tk, $archs) {
    if (-not $tk) { return @{ Ok = $false; Reason = "no toolkit" } }
    if (-not (Test-Path -LiteralPath $tk.Nvcc)) { return @{ Ok = $false; Reason = ("no nvcc in " + $tk.Path) } }
    if (@($tk.Arches).Count -eq 0) { return @{ Ok = $false; Reason = "nvcc --list-gpu-arch printed no arch" } }
    foreach ($a in @($archs)) {
        $b = "$a" -replace '-.*$', ''
        if (@($tk.Arches) -notcontains [int]$b) { return @{ Ok = $false; Reason = ("its nvcc has no sm_" + $b) } }
    }
    return @{ Ok = $true; Reason = "" }
}


# The support rule on top of nvcc's arch list. The lab docs and CMake say the
# Blackwell lanes need CUDA 13.0 or newer: 100/103 are only proven there, and
# 120/121 are refused by CMake below 13.0 because a 12.8 engine crashed on long
# prompts. Checking it here stops the configure before it can fail.
function Get-ArchToolkitRule([string]$version, $bases) {
    $v = $null
    try { if ($version) { $v = [version]$version } } catch { }
    if (-not $v) { return "the toolkit version is unknown" }
    foreach ($b in @($bases)) {
        if ($b -ge 100 -and $v -lt [version]"13.0") {
            return ("sm_" + $b + " needs CUDA 13.0 or newer; this toolkit is " + $version)
        }
    }
    return ""
}


# The CUDA BuildCustomizations the installed Visual Studio carries. The VS
# generator always uses these, so a toolkit whose version is not listed cannot
# be built with that generator, whatever CUDACXX says.
function Get-VsCudaTargets {
    if ($null -ne $script:VsCudaTargets) { return @($script:VsCudaTargets) }
    $script:VsCudaTargets = @()
    if (-not (Test-LabWindows)) { return @() }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { return @() }
    $req = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
    $seen = @{}
    foreach ($vs in @(& $vswhere -latest -products * -requires $req -property installationPath 2>$null)) {
        if (-not $vs) { continue }
        $vc = Join-Path $vs "MSBuild/Microsoft/VC"
        if (-not (Test-Path $vc)) { continue }
        foreach ($v in @(Get-ChildItem $vc -Directory -ErrorAction SilentlyContinue)) {
            foreach ($f in @(Get-ChildItem (Join-Path $v.FullName "BuildCustomizations") -Filter "CUDA *.targets" -File -ErrorAction SilentlyContinue)) {
                $ver = "$($f.BaseName)" -replace '^CUDA\s+', ''
                if ($ver -and -not $seen.ContainsKey($ver)) { $seen[$ver] = $true; $script:VsCudaTargets += $ver }
            }
        }
    }
    return @($script:VsCudaTargets)
}


# vcvars64.bat is found through vswhere, never through a fixed path: Ninja needs
# cl.exe and the Windows SDK in the same shell as cmake.
function Find-Vcvars64 {
    if ($null -ne $script:Vcvars64) { return "$($script:Vcvars64)" }
    $script:Vcvars64 = ""
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $req = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
        $vs = & $vswhere -latest -products * -requires $req -property installationPath 2>$null
        if ($vs) {
            $c = Join-Path $vs "VC/Auxiliary/Build/vcvars64.bat"
            if (Test-Path -LiteralPath $c) { $script:Vcvars64 = $c }
        }
    }
    return "$($script:Vcvars64)"
}


# Ninja ships with several installers. PATH first, then the Chocolatey default,
# which is not on PATH on this rig.
function Find-Ninja {
    if ($null -ne $script:NinjaExe) { return "$($script:NinjaExe)" }
    $script:NinjaExe = ""
    $c = Get-Command ninja -ErrorAction SilentlyContinue
    if ($c) { $script:NinjaExe = "$($c.Source)"; return "$($script:NinjaExe)" }
    # The private Python may carry ninja from requirements.txt. It is not on PATH
    # until the build puts it there, so it is named here.
    $vt = Get-VenvTool "ninja"
    if ($vt) { $script:NinjaExe = $vt; return "$($script:NinjaExe)" }
    $cands = @()
    if ($env:ChocolateyInstall) { $cands += (Join-Path $env:ChocolateyInstall "bin/ninja.exe") }
    $cands += "C:\ProgramData\chocolatey\bin\ninja.exe"
    foreach ($x in $cands) {
        if (Test-Path -LiteralPath $x) { $script:NinjaExe = $x; break }
    }
    return "$($script:NinjaExe)"
}


function Get-BuildPlan($specs, $b) {
    if (-not $b) { $b = Get-BuildCached }
    if (-not $specs) { $specs = Get-SpecsCached }
    $notes = @()
    $blockers = @()

    $archText = "$($b.Arch)"
    if (-not $archText -or $archText -eq "auto") { $archText = "$($specs.ArchReal)" }
    if (-not $archText) { $archText = "$($specs.Arch)" }
    $bases = @(Get-ArchBases $archText)
    if ($bases.Count -eq 0) {
        $blockers += "no CUDA arch is set; press C and type one such as 86-real"
    }
    # One build has one CUDA toolkit. sm_60/61/70 need CUDA 12.x; sm_100 and
    # newer need CUDA 13. The middle lanes build on either. A typed list that
    # crosses the two ends can never configure, so the plan stops before it.
    if (@($bases | Where-Object { $_ -ge 60 -and $_ -lt 75 }).Count -gt 0 -and
        @($bases | Where-Object { $_ -ge 100 }).Count -gt 0) {
        $blockers += "Pascal and Volta (sm_60, 61, 70) need CUDA 12.x and Blackwell/RTX 50 (sm_100+) need CUDA 13: one build has one toolkit, so build those cards separately"
    }
    if (($bases -contains 121) -and $bases.Count -gt 1) {
        $blockers += "GB10 (sm_121) is an aarch64 device: build it alone on that device, never with another card in one binary"
    }

    # Install decision. A build that runs here replaces build\hyper.exe. A build
    # for another card is saved beside it as build\hyper-sm<arch>.exe and never
    # touches the installed engine. A mixed list that includes this card runs
    # here and keeps the full list as its label.
    $archList = @($bases | ForEach-Object { "$_" })
    $runsHere = Test-ArchRunsHere $archList "$($specs.CC)"
    $installMode = "here"
    if ($runsHere -eq "no") { $installMode = "for-card" }
    if ($archList.Count -gt 0 -and -not (ConvertTo-ArchNumber "$($specs.CC)")) {
        $blockers += "this PC's CUDA capability is unknown, so the lab cannot tell whether a build runs here; read it with nvidia-smi and set the arch by hand"
    }
    $installPath = ""
    $sideFiles = @()
    $installNote = ""
    $archNames = @()
    foreach ($a in $archList) {
        $n = Get-CardArchName $a
        if ($n) { $archNames += ("arch " + $a + " (" + $n + ")") } else { $archNames += ("arch " + $a) }
    }
    if ($installMode -eq "for-card") {
        foreach ($a in $archList) {
            $sideFiles += @{ Arch = "$a"; Path = (Join-Path (Join-Path $Root "build") ("hyper-sm" + $a + $script:ExeSuffix)) }
        }
        if ($sideFiles.Count -gt 0) { $installPath = "$($sideFiles[0].Path)" }
        $names = ""
        if ($archNames.Count -eq 1) { $names = $archNames[0] }
        elseif ($archNames.Count -gt 1) { $names = (($archNames[0..($archNames.Count - 2)]) -join ", ") + " and " + $archNames[$archNames.Count - 1] }
        $installNote = "this build saves for " + $names + " and does not replace this PC's engine"
    } else {
        $installPath = Get-EngineOutPath
        if ($archList.Count -gt 1) {
            $names = (($archList[0..($archList.Count - 2)]) -join ", ") + " and " + $archList[$archList.Count - 1]
            $installNote = "this build installs for arch " + $names + " and replaces this PC's engine"
        } elseif ($archList.Count -eq 1) {
            $installNote = "this build installs to " + $script:EngineRel + " for arch " + $archList[0]
        }
    }
    $needsSm60 = $false
    foreach ($x in $bases) {
        if ($x -lt 75) { $needsSm60 = $true }
        if ($x -lt 60) { $blockers += ("arch " + $archText + " is below compute 6.0; this engine needs a card at 6.0 or above") }
    }
    # The experimental Pascal/Volta code is not a user setting: an arch below 7.5
    # needs it, so the plan adds it. A saved sm60 value from an older build file
    # is ignored.
    $sm60On = $needsSm60

    # Toolkit: auto takes the newest one that lists every arch in the list.
    $all = @(Get-CudaToolkits)
    $pick = $null
    $cudaWant = "$($b.Cuda)"
    if (-not $cudaWant) { $cudaWant = "auto" }
    if ($cudaWant -eq "auto") {
        $ruleReason = ""
        foreach ($tk in $all) {
            $fit = Test-CudaToolkit $tk $bases
            if (-not $fit.Ok) { continue }
            $rule = Get-ArchToolkitRule $tk.Version $bases
            if ($rule) { $ruleReason = $rule; continue }
            $pick = $tk; break
        }
        if (-not $pick) {
            if ($bases.Count -gt 0) {
                $high = @($bases | Where-Object { $_ -ge 100 }).Count -gt 0
                if ($ruleReason) {
                    $vers = @($all | ForEach-Object { $_.Version } | Where-Object { $_ })
                    $name = "none installed"
                    if ($vers.Count -gt 0) { $name = "CUDA " + ($vers -join ", CUDA ") }
                    $blockers += ("arch " + $archText + " needs CUDA 13.0 or newer (" + $ruleReason + "); found " + $name + ". Install CUDA 13.x, or tick a lane a 12.x toolkit can build.")
                } elseif ($needsSm60) {
                    $blockers += ("no installed CUDA toolkit can build arch " + $archText + "; install CUDA 12.9, the last 12.x that lists sm_60, sm_61 and sm_70")
                } else {
                    $min = ($bases | Measure-Object -Minimum).Minimum
                    $blockers += ("no installed CUDA toolkit can build arch " + $archText + "; install a CUDA toolkit that lists sm_" + $min)
                }
            }
        }
    } else {
        foreach ($tk in $all) {
            if ("$($tk.Path)".ToLowerInvariant() -eq $cudaWant.ToLowerInvariant()) { $pick = $tk; break }
            $tver = "$($tk.Version)"
            if ($tver -and ($cudaWant -eq $tver -or $cudaWant -eq ($tver -split '\.')[0])) { $pick = $tk; break }
        }
        if (-not $pick) {
            if ($cudaWant -match '[\\/]') {
                $blockers += ("the selected CUDA toolkit does not exist: " + $cudaWant + "; press K to pick an installed one")
            } else {
                $vers = @($all | ForEach-Object { $_.Version } | Where-Object { $_ })
                $name = "none installed"
                if ($vers.Count -gt 0) { $name = "CUDA " + ($vers -join ", CUDA ") }
                $blockers += ("CUDA " + $cudaWant + " is not installed (found: " + $name + "); press K to pick one")
            }
        } else {
            $t = Test-CudaToolkit $pick $bases
            if (-not $t.Ok) {
                $blockers += ("CUDA " + $pick.Version + " cannot build arch " + $archText + ": " + $t.Reason + "; press K for a toolkit that can")
            } else {
                $rule = Get-ArchToolkitRule $pick.Version $bases
                if ($rule) {
                    $blockers += ("CUDA " + $pick.Version + " cannot build arch " + $archText + ": " + $rule + "; press K for another toolkit")
                }
            }
        }
    }

    # Generator. VS only carries the BuildCustomizations already on disk; a
    # toolkit it does not carry goes through Ninja, and an explicit "vs" choice
    # stops here instead of falling back.
    $vsTargets = @(Get-VsCudaTargets)
    $genWant = "$($b.Generator)"
    if ($genWant -notin @("auto", "vs", "ninja")) { $genWant = "auto" }
    $gen = "vs"
    if ($genWant -eq "ninja") {
        $gen = "ninja"
    } elseif ($genWant -eq "auto") {
        if ($needsSm60) { $gen = "ninja" }
        elseif ($vsTargets.Count -eq 0) { $gen = "ninja" }
        elseif ($pick -and ($vsTargets -notcontains "$($pick.Version)")) { $gen = "ninja" }
    }
    if ($gen -eq "vs" -and $pick) {
        if ($vsTargets.Count -eq 0) {
            $blockers += "Visual Studio carries no CUDA build customisation; press G for ninja"
        } elseif ($vsTargets -notcontains "$($pick.Version)") {
            $blockers += ("Visual Studio carries CUDA " + ($vsTargets -join ", ") + " only, not " + $pick.Version + "; press G for ninja or K for a toolkit Visual Studio carries")
        }
    }

    $vcvars = ""
    $ninjaExe = ""
    if (-not (Test-LabWindows)) { $gen = "ninja" }
    if ($gen -eq "ninja") {
        $ninjaExe = Find-Ninja
        if (-not $ninjaExe) {
            $how = if (Test-LabWindows) { "choco install ninja" } else { "your package manager, for example sudo apt install ninja-build" }
            $blockers += ("Ninja is missing; install it (" + $how + ") or press G for the Visual Studio generator")
        }
        if (Test-LabWindows) {
            $vcvars = Find-Vcvars64
            if (-not $vcvars) {
                $blockers += "vcvars64.bat is missing; install Visual Studio 2022 Build Tools with the C++ workload"
            }
            $notes += "Ninja needs the Visual Studio environment, so the task calls vcvars64.bat first."
        }
    }

    # The folder follows the lane unless the user named one. A CMake folder keeps
    # its generator, so the Pascal lane must not reuse the Visual Studio folder.
    $laneDir = Get-LaneDir $gen $pick
    $dirName = "$($b.Dir)"
    $dirAuto = Test-DefaultBuildDir $dirName
    if ($dirAuto) { $dirName = $laneDir }
    $abs = Join-Path $Root $dirName

    # A folder already configured by the other generator cannot be reused: CMake
    # stops with "the generator ... does not match". Name it before the build.
    if (Test-Path (Join-Path $abs "CMakeCache.txt")) {
        $cached = ""
        foreach ($cl in @(Get-Content (Join-Path $abs "CMakeCache.txt") -ErrorAction SilentlyContinue)) {
            if ($cl -match '^CMAKE_GENERATOR:INTERNAL=(.+)$') { $cached = $Matches[1].Trim(); break }
        }
        $wasVs = ($cached -like "Visual Studio*")
        if ($gen -eq "vs" -and $cached -and -not $wasVs) {
            $blockers += ("folder " + $dirName + " was configured by " + $cached + ", not Visual Studio; press N to build a new folder or F to name another")
        } elseif ($gen -eq "ninja" -and $cached -and -not ($cached -like "Ninja*")) {
            $blockers += ("folder " + $dirName + " was configured by " + $cached + ", not Ninja; press N to build a new folder or F to name another")
        }
    }

    $conf = @("cmake", "-S", $Root, "-B", $abs)
    if ($gen -eq "vs") { $conf += @("-G", "Visual Studio 17 2022", "-A", "x64") }
    else { $conf += @("-G", "Ninja") }
    $conf += @("-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON")
    # The Pascal lane passes the bare number, the exact form the CUDA 12.4 build
    # was proven with. -real is a CMake suffix (SASS only, no PTX); the other
    # lanes keep it because their build is shipped and measured.
    $archOut = $archText
    if ($needsSm60) {
        $archOut = (@($archText -split ';' | ForEach-Object { "$_".Trim() -replace '-(real|virtual)$', '' } | Where-Object { $_ }) -join ';')
        if ($archOut -ne $archText) {
            $notes += ("the Pascal lane passes arch " + $archOut + ", not " + $archText + ": that is the exact form the CUDA 12.4 build was proven with.")
        }
    }
    if ($archOut) { $conf += "-DCMAKE_CUDA_ARCHITECTURES=$archOut" }
    if ($sm60On) { $conf += "-DSTRATA_EXPERIMENTAL_SM60=ON" }
    if ($gen -eq "ninja" -and $pick) {
        # The compiler is pinned by path, so the toolkit on PATH cannot win, and
        # the flag lets a toolkit older than the installed MSVC pass its test.
        $conf += ("-DCMAKE_CUDA_COMPILER=" + $pick.Nvcc)
        $conf += "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler"
    }
    # A source tree kept beside the lab means a clean build never downloads the
    # pinned llama.cpp again.
    $srcCache = Join-Path $LabHome "src/llama.cpp"
    if (Test-Path (Join-Path $srcCache "ggml/CMakeLists.txt")) {
        $conf += "-DFETCHCONTENT_SOURCE_DIR_STRATA_LLAMACPP=$srcCache"
    }
    # A single "-" clears the free-text field: the shared input handler refuses an
    # empty value, so the clear arrives as this token.
    $extraText = "$($b.Extra)"
    if ($extraText.Trim() -eq "-") { $extraText = "" }
    # The CPU instruction floor. auto follows this CPU: a host at AVX2 or newer
    # needs no flag (its build is native), an AVX-only or SSE4.2 host gets the
    # lower floor. A ticked list is a build for other PCs: the engine is built
    # for the oldest ticked floor, so one binary runs on all of them. An
    # explicit STRATA_ISA_FLOOR in Extra always wins.
    $isaWant = "$($b.Isa)"
    if (-not $isaWant) { $isaWant = "auto" }
    $rank = @{ none = 0; avx = 1; avx2 = 2; avx512 = 3 }
    $isaAuto = $false
    $isaPicked = @()
    foreach ($p in @($isaWant -split ';')) {
        $q = "$p".Trim().ToLowerInvariant()
        if (-not $q) { continue }
        if ($q -eq "auto") { $isaAuto = $true; continue }
        if ($q -eq "sse42") { $q = "none" }
        if ($rank.ContainsKey($q) -and ($isaPicked -notcontains $q)) { $isaPicked += $q }
    }
    if ($isaPicked.Count -eq 0) { $isaAuto = $true }
    if (-not (Test-LabX86Host)) {
        # An ARM host has one CPU to target: itself. A floor here is not just
        # useless, it turns GGML_NATIVE off and drops the build to armv8-a.
        $isaAuto = $true
        $isa = "native"
        $floor = ""
        if ($isaPicked.Count -gt 0) {
            $blockers += "a CPU instruction floor is an x86 setting; this is an ARM host, so the build is ARM-native. Clear the CPU picker."
        }
    } elseif ($isaAuto) {
        $isa = Get-LabCpuIsa
        $floor = ""
        if ($isa -notin @("avx2", "avx512")) { $floor = $isa }
    } else {
        $isa = @($isaPicked | Sort-Object { $rank[$_] })[0]
        $floor = $isa
        # A built binary runs on the PC that built it, so its floor can never be
        # above this host's own set: it would stop with an illegal instruction at
        # load (GGML_NATIVE is off, so nothing lowers it later).  Refuse the plan
        # with the reason instead of building a binary that cannot start here.
        $hostIsa = Get-LabCpuIsa
        if ($rank.ContainsKey("$hostIsa") -and $rank.ContainsKey("$floor") -and ($rank[$floor] -gt $rank[$hostIsa])) {
            $blockers += ("the CPU floor " + (Get-IsaFloorLabel $floor) + " is above this PC's own " + (Get-IsaFloorLabel $hostIsa) + ": a binary built that way stops with an illegal instruction on this PC. Pick " + (Get-IsaFloorLabel $hostIsa) + " or auto.")
        }
    }
    # ggml follows the same choice: with a floor CMake turns native off and
    # enables exactly that level, without one the build is native.  The printed
    # command says which, instead of always claiming -DGGML_NATIVE=ON.
    if ($extraText -notmatch 'STRATA_ISA_FLOOR') {
        if ($floor) { $conf += "-DGGML_NATIVE=OFF" } else { $conf += "-DGGML_NATIVE=ON" }
    }
    if ($floor -and $extraText -notmatch 'STRATA_ISA_FLOOR') {
        $conf += ("-DSTRATA_ISA_FLOOR=" + $floor)
        $fl = Get-IsaFloorLabel $floor
        if ($isaAuto) {
            $notes += ("this CPU has no AVX2, so the build targets " + $fl + " (STRATA_ISA_FLOOR=" + $floor + ").")
        } elseif ($isaPicked.Count -gt 1) {
            $names = @(@($isaPicked) | Sort-Object { $rank[$_] } | ForEach-Object { Get-IsaFloorLabel "$_" }) -join " and "
            $notes += ($names + " are ticked; the build targets the oldest, " + $fl + " (STRATA_ISA_FLOOR=" + $floor + "), so one engine runs on all of them.")
        } else {
            $notes += ("the build floor is " + $fl + " (STRATA_ISA_FLOOR=" + $floor + ").")
        }
    }
    foreach ($x in @(Split-ArgText $extraText)) { $conf += $x }
    if ($extraText -match 'STRATA_ISA_FLOOR') {
        $notes += "the Extra field sets STRATA_ISA_FLOOR, so the CPU picker does not describe this build."
    }
    if ($extraText -match 'STRATA_ALLOW_OLD_CUDA_RTX50') {
        $notes += "the Extra field overrides the RTX 50 CUDA guard, so the lane advice does not describe this build."
    }

    $build = @("cmake", "--build", $abs)
    if ($gen -eq "vs") { $build += @("--config", "Release") }
    $build += @("--target", "hyper", "--parallel", "$($b.Jobs)")

    $exe = Join-Path $abs $script:ExeName
    $alt = Join-Path (Join-Path $abs "Release") $script:ExeName
    if ($gen -eq "vs") { $exe = Join-Path (Join-Path $abs "Release") $script:ExeName; $alt = Join-Path $abs $script:ExeName }

    if ($pick -and $needsSm60) {
        $notes += ("sm_" + (($bases | Measure-Object -Minimum).Minimum) + " is below 7.5, so CUDA 13.x cannot compile it: this plan uses CUDA " + $pick.Version + ", the newest toolkit that lists the arch.")
    }
    if ($pick -and $gen -eq "ninja") {
        $notes += ("the CUDA compiler is " + $pick.Nvcc + ".")
    }

    return @{
        Arch = $archText; ArchList = @($archList); RunsHere = $runsHere
        InstallMode = $installMode; InstallPath = $installPath; SideFiles = @($sideFiles); InstallNote = $installNote
        Cc = "$($specs.CC)"; NeedsSm60 = $needsSm60; Sm60 = $(if ($sm60On) { "on" } else { "off" })
        Isa = $isa; IsaWant = $isaWant; IsaAuto = $isaAuto; IsaPicked = @($isaPicked); IsaFloor = $floor
        Toolkit = $pick; Generator = $gen; Configure = @($conf); Build = @($build)
        Exe = $exe; ExeAlt = $alt; Dir = $abs; DirName = $dirName; DirAuto = $dirAuto; LaneDir = $laneDir
        NeedsVcvars = ($gen -eq "ninja" -and (Test-LabWindows)); Vcvars = $vcvars; Ninja = $ninjaExe
        Notes = @($notes); Blockers = @($blockers)
    }
}


# cuBLAS is a DLL pair loaded at startup. The build copies the pair beside the
# built exe; the lab installs only hyper.exe, so the pair is copied beside the
# installed engine too. A machine with the driver but not the toolkit's bin on
# PATH then still starts the engine.
function Copy-EngineSideDlls([string]$fromDir, [string]$toDir) {
    if (-not $fromDir -or -not $toDir) { return }
    if (-not (Test-Path -LiteralPath $toDir)) { return }
    $patterns = @('cublas*64_*.dll')
    if (-not (Test-LabWindows)) { $patterns = @('libcublas.so*', 'libcublasLt.so*') }
    foreach ($pat in $patterns) {
        foreach ($d in @(Get-ChildItem -LiteralPath $fromDir -Filter $pat -File -ErrorAction SilentlyContinue)) {
            try { Copy-Item -LiteralPath $d.FullName -Destination $toDir -Force } catch { }
        }
    }
}


function Test-BuildConfigured($plan) {
    # True when the build folder was configured with exactly these settings, so a
    # build compiles only what changed. The marker is written by the build batch
    # after a configure succeeds; see Start-CmakeTask for why it exists.
    if (-not $plan -or -not $plan.Dir) { return $false }
    $marker = Join-Path $plan.Dir "strata-configure.txt"
    if (-not (Test-Path -LiteralPath $marker)) { return $false }
    if (-not (Test-Path -LiteralPath (Join-Path $plan.Dir "CMakeCache.txt"))) { return $false }
    try { return (((Get-Content -LiteralPath $marker -Raw) -as [string]).Trim() -eq ((Join-Args @($plan.Configure)).Trim())) } catch { return $false }
}


function Get-BuildArgs($b) {
    # The old shape: the caller prints "cmake" itself, so the executable is not
    # part of the list. The plan keeps the full command for the task writer.
    $plan = Get-BuildPlan (Get-SpecsCached) $b
    $conf = @($plan.Configure)
    $build = @($plan.Build)
    if ($conf.Count -gt 1) { $conf = @($conf[1..($conf.Count - 1)]) }
    if ($build.Count -gt 1) { $build = @($build[1..($build.Count - 1)]) }
    return @{
        Configure = @($conf); Build = @($build)
        Exe = $plan.Exe; ExeAlt = $plan.ExeAlt; Dir = $plan.Dir
    }
}
