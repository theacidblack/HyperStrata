# HyperStrata lab - server processes, ports, readiness and stop work.


function Get-RunningLauncher {
    $si = Get-ServerInfoCached
    if (-not $si -or -not $si.Running) { return $null }
    if ($si.Id) {
        foreach ($m in @($script:Cat.models)) { if ("$($m.id)" -eq "$($si.Id)") { return $m } }
    }
    foreach ($m in @($script:Cat.models)) {
        if ("$($m.title)" -eq "$($si.Model)") { return $m }
    }
    return $null
}


function Get-PortState($port) {
    if (-not $port) { return $null }
    # No listener, no owner: the native check answers in about 8 ms, before any Windows provider is loaded.
    if (-not (Test-PortListening $port)) { return $null }
    if (-not (Test-LabWindows)) {
        # Linux: ss names the listener and its pid. lsof answers when ss is absent.
        try {
            $txt = (& ss -ltnpH "sport = :$port" 2>$null | Out-String)
            $m = [regex]::Match($txt, 'pid=(\d+)')
            if ($m.Success) { return [int]$m.Groups[1].Value }
        } catch { }
        try {
            $txt = (& lsof -nP -iTCP:"$port" -sTCP:LISTEN -t 2>$null | Out-String).Trim()
            if ($txt) { return [int]($txt -split "`n")[0] }
        } catch { }
        return $null
    }
    # Who owns it.  netstat is a small native program and answers in tens of milliseconds.  Get-NetTCPConnection
    # loads the NetTCPIP provider and takes many seconds on its first call in a lab session, which is the moment a
    # launch asks.  That first-call stall is what made the first model of the day hang on the load screen.
    try {
        foreach ($line in @(& "$env:SystemRoot\System32\netstat.exe" -ano 2>$null)) {
            $t = "$line".Trim()
            if (-not $t.StartsWith("TCP")) { continue }
            $f = $t -split '\s+'
            if ($f.Count -lt 5) { continue }
            if ($f[3] -ne "LISTENING") { continue }
            $local = $f[1]
            $i = $local.LastIndexOf(':')
            if ($i -lt 1) { continue }
            $p = 0
            if (-not [int]::TryParse($local.Substring($i + 1), [ref]$p)) { continue }
            if ($p -ne [int]$port) { continue }
            $owner = 0
            if ([int]::TryParse($f[4], [ref]$owner) -and $owner -gt 0) { return $owner }
            return $null
        }
    } catch { }
    # netstat unavailable: the old query, slow on its first call but correct.
    try {
        $c = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($c) { return [int]$c.OwningProcess }
    } catch { }
    return $null
}


function Get-ServerProcs {
    # Only a python-family interpreter runs the server. py.exe is the Windows
    # launcher, and pythonw.exe runs without a console window. Filtering in WMI
    # beats scanning every process.
    if (-not (Test-LabWindows)) {
        # Linux has no WMI: the command line of a process is /proc/<pid>/cmdline.
        $out = @()
        foreach ($d in @(Get-ChildItem -Path "/proc" -Directory -ErrorAction SilentlyContinue)) {
            if ($d.Name -notmatch '^\d+$') { continue }
            $line = ""
            try {
                $line = ((Get-Content -LiteralPath (Join-Path $d.FullName "cmdline") -Raw -ErrorAction Stop) -replace "`0", " ").Trim()
            } catch { continue }
            if (-not $line) { continue }
            if ($line -match 'serve[\\/]server\.py') {
                $out += [pscustomobject]@{ ProcessId = [int]$d.Name; CommandLine = $line }
            }
        }
        return $out
    }
    $filter = "Name='python.exe' OR Name='pythonw.exe' OR Name='python3.exe' OR Name='py.exe'"
    return @(Get-CimInstance Win32_Process -Filter $filter -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -match 'serve[\\/]server\.py' })
}


function Test-ServerPort($p, $port) {
    # A run with no port recorded is stopped wherever it listens.
    if (-not $port) { return $true }
    return ("$($p.CommandLine)" -match ("--port\s+" + [regex]::Escape("$port") + "(\s|$)"))
}


function Get-RunningServerPids($port) {
    # A live server is a process on this port or a listener on it. One that the
    # process scan cannot name still keeps the card busy, so both are counted.
    $ids = @()
    foreach ($p in @(Get-ServerProcs)) {
        if (Test-ServerPort $p $port) { $ids += [int]$p.ProcessId }
    }
    if ($port) {
        $l = Get-PortState $port
        if ($l) { $ids += [int]$l }
    }
    return @($ids | Sort-Object -Unique)
}


function Get-ServersOnPort($port) {
    return @(Get-ServerProcs | Where-Object { Test-ServerPort $_ $port })
}


function Get-PortHolder($port) {
    # Who owns the port, and whether it is the lab's server. The lab may stop
    # only a process whose command line runs serve\server.py.
    $lpid = Get-PortState $port
    if (-not $lpid) { return $null }
    $name = ""
    $cmd = ""
    if (Test-LabWindows) {
        try {
            $p = Get-CimInstance Win32_Process -Filter ("ProcessId=" + [int]$lpid) -ErrorAction SilentlyContinue
            if ($p) { $name = "$($p.Name)"; $cmd = "$($p.CommandLine)" }
        } catch { }
    } else {
        try { $cmd = ((Get-Content -LiteralPath ("/proc/" + [int]$lpid + "/cmdline") -Raw -ErrorAction Stop) -replace "`0", " ").Trim() } catch { }
        try { $name = (Get-Content -LiteralPath ("/proc/" + [int]$lpid + "/comm") -ErrorAction Stop).Trim() } catch { }
    }
    if (-not $name) { $name = "another program" }
    return @{ Pid = [int]$lpid; Name = $name; CommandLine = $cmd; IsServer = ($cmd -match 'serve[\\/]server\.py') }
}


function Test-PortHeldByLiveProcess($port) {
    # A killed server can leave a LISTEN row for a while with a pid that is already
    # gone. That is not a busy port: nothing is there to answer, so the next start
    # must not wait for it.
    $p = Get-PortState $port
    if (-not $p) { return $false }
    return (Test-ServerPidAlive $p)
}


function Get-ForeignRefusal($port, $holder) {
    # One sentence: what holds the port, and that the lab leaves it alone.
    $name = "another program"
    $hp = 0
    if ($holder) {
        if ($holder.Name) { $name = "$($holder.Name)" }
        $hp = [int]$holder.Pid
    }
    return ("port " + $port + " is held by " + $name + " (pid " + $hp + "); the lab will not stop it")
}


function Test-ServerPidAlive($procId) {
    $p = $null
    try { $p = Get-Process -Id ([int]$procId) -ErrorAction SilentlyContinue } catch { }
    return [bool]($p -and -not $p.HasExited)
}


function Test-PortListening($port) {
    # A listener check without the CIM query: about 8 ms against about 50 ms
    # for Get-NetTCPConnection once its module is warm, and about 900 ms on the
    # first call in a process. The loop polls with this; the pid lookup stays
    # on the paths that need a name.
    if (-not $port) { return $false }
    try {
        foreach ($ep in [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()) {
            if ([int]$ep.Port -eq [int]$port) { return $true }
        }
    } catch { }
    return $false
}


# The stop work, run in a background runspace so the key handler returns at
# once. It is self-contained: a runspace has no lab functions. It checks the
# holder first and kills nothing when the port belongs to another program.
$script:StopWork = {
    param($Port, $TreeId)
    $out = @{ Ok = $false; Refused = $false; Message = ""; Killed = 0; Remaining = 1; Pids = @(); Port = $Port; Listener = $true }
    # This runspace has no lab functions, so the four facts it needs are read
    # here, for the OS it runs on. Windows uses WMI, netstat and taskkill;
    # Linux reads /proc and asks ss or lsof for the port.
    $win = ([System.Environment]::OSVersion.Platform -eq [System.PlatformID]::Win32NT)
    $procInfo = {
        param($procId)
        if ($win) {
            try {
                $p = Get-CimInstance Win32_Process -Filter ("ProcessId=" + [int]$procId) -ErrorAction SilentlyContinue
                if ($p) { return @{ Name = "$($p.Name)"; Cmd = "$($p.CommandLine)" } }
            } catch { }
            return @{ Name = ""; Cmd = "" }
        }
        $cmd = ""; $nm = ""
        try { $cmd = ((Get-Content -LiteralPath ("/proc/" + [int]$procId + "/cmdline") -Raw -ErrorAction Stop) -replace "`0", " ").Trim() } catch { }
        try { $nm = (Get-Content -LiteralPath ("/proc/" + [int]$procId + "/comm") -ErrorAction Stop).Trim() } catch { }
        return @{ Name = $nm; Cmd = $cmd }
    }
    $portPid = {
        param($p)
        if ($win) {
            try {
                foreach ($line in @(& "$env:SystemRoot\System32\netstat.exe" -ano 2>$null)) {
                    $t = "$line".Trim()
                    if (-not $t.StartsWith("TCP")) { continue }
                    $f = $t -split '\s+'
                    if ($f.Count -lt 5 -or $f[3] -ne "LISTENING") { continue }
                    $i = $f[1].LastIndexOf(':')
                    if ($i -lt 1) { continue }
                    $n = 0
                    if ([int]::TryParse($f[1].Substring($i + 1), [ref]$n) -and $n -eq [int]$p) {
                        $o = 0
                        if ([int]::TryParse($f[4], [ref]$o)) { return $o }
                    }
                }
            } catch { }
            try {
                $c = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($c) { return [int]$c.OwningProcess }
            } catch { }
            return 0
        }
        try {
            $txt = (& ss -ltnpH ("sport = :" + [int]$p) 2>$null | Out-String)
            $m = [regex]::Match($txt, 'pid=(\d+)')
            if ($m.Success) { return [int]$m.Groups[1].Value }
        } catch { }
        try {
            $txt = (& lsof -nP -iTCP:$p -sTCP:LISTEN -t 2>$null | Out-String).Trim()
            if ($txt) { return [int](($txt -split "`n")[0]) }
        } catch { }
        return 0
    }
    $treeIds = {
        param($root)
        if ($win) { return @([int]$root) }
        $parent = @{}
        foreach ($d in @(Get-ChildItem -LiteralPath "/proc" -Directory -ErrorAction SilentlyContinue)) {
            $id = 0
            if (-not [int]::TryParse($d.Name, [ref]$id)) { continue }
            try { $txt = [IO.File]::ReadAllText((Join-Path $d.FullName "stat")) } catch { continue }
            $i = $txt.LastIndexOf(")")
            if ($i -lt 0) { continue }
            $f = $txt.Substring($i + 1).Trim().Split(" ")
            if ($f.Count -lt 2) { continue }
            $pp = 0
            if ([int]::TryParse($f[1], [ref]$pp)) { $parent[$id] = $pp }
        }
        $list = @()
        $queue = New-Object System.Collections.Queue
        $queue.Enqueue([int]$root)
        $seen = @{}; $seen[[int]$root] = $true
        while ($queue.Count -gt 0) {
            $cur = [int]$queue.Dequeue()
            foreach ($k in @($parent.Keys)) {
                if ($parent[$k] -eq $cur -and -not $seen.ContainsKey($k)) { $seen[$k] = $true; $list += $k; $queue.Enqueue($k) }
            }
        }
        $list += [int]$root
        return @($list)
    }
    $killOne = {
        param($procId)
        if ($win) {
            try { & taskkill /PID $procId /T /F 2>$null | Out-Null } catch { }
            return ($LASTEXITCODE -eq 0)
        }
        foreach ($i in @(& $treeIds $procId)) { try { & /bin/kill -KILL $i 2>$null } catch { } }
        return $true
    }
    $holderPid = 0
    if ($Port) { $holderPid = [int](& $portPid $Port) }
    if ($holderPid -gt 0) {
        $info = & $procInfo $holderPid
        if ("$($info.Cmd)" -notmatch 'serve[\\/]server\.py') {
            $name = "$($info.Name)"; if (-not $name) { $name = "another program" }
            $out.Refused = $true
            $out.Message = "port " + $Port + " is held by " + $name + " (pid " + $holderPid + "); the lab will not stop it"
            return $out
        }
    }
    $killed = 0
    $used = @()
    $serverPids = @()
    if ($win) {
        try {
            $filter = "Name='python.exe' OR Name='pythonw.exe' OR Name='python3.exe' OR Name='py.exe'"
            $serverPids = @(Get-CimInstance Win32_Process -Filter $filter -ErrorAction SilentlyContinue |
                Where-Object { $_.CommandLine -and $_.CommandLine -match 'serve[\\/]server\.py' -and
                    (-not $Port -or ("$($_.CommandLine)" -match ("--port\s+" + [regex]::Escape("$Port") + "(\s|$)"))) } |
                ForEach-Object { [int]$_.ProcessId })
        } catch { }
    } else {
        foreach ($d in @(Get-ChildItem -LiteralPath "/proc" -Directory -ErrorAction SilentlyContinue)) {
            $id = 0
            if (-not [int]::TryParse($d.Name, [ref]$id)) { continue }
            $cmd = ""
            try { $cmd = ((Get-Content -LiteralPath ("/proc/" + $id + "/cmdline") -Raw -ErrorAction Stop) -replace "`0", " ").Trim() } catch { continue }
            if (-not $cmd -or $cmd -notmatch 'serve[\\/]server\.py') { continue }
            if ($Port -and $cmd -notmatch ("--port\s+" + [regex]::Escape("$Port") + "(\s|$)")) { continue }
            $serverPids += $id
        }
    }
    if ($Port -and $serverPids.Count -gt 0) {
        try {
            [void](Invoke-RestMethod -Uri ("http://127.0.0.1:" + $Port + "/unload?wait=1") -Method Post `
                -ContentType "application/json" -Body "{}" -TimeoutSec 5 -ErrorAction Stop)
        } catch { }
    }
    $own = $false
    if ($TreeId -gt 0) {
        $info = & $procInfo $TreeId
        if ("$($info.Cmd)" -match 'hyper-lab-[0-9]+-[0-9]+\.run\.(bat|sh)') { $own = $true }
    }
    if ($own) {
        $used += $TreeId
        if (& $killOne $TreeId) { $killed++ }
    }
    foreach ($procId in @($serverPids)) {
        if ($used -contains $procId) { continue }
        $used += $procId
        if (& $killOne $procId) { $killed++ }
    }
    $pending = @()
    $deadline = (Get-Date).AddSeconds(5)
    while ($true) {
        $left = @()
        if ($Port) {
            $lp = [int](& $portPid $Port)
            if ($lp -gt 0) { $left = @($lp) }
        }
        $aliveKilled = @($used | Where-Object {
            $q = Get-Process -Id $_ -ErrorAction SilentlyContinue
            [bool]($q -and -not $q.HasExited)
        })
        $pending = @(@($left) + @($aliveKilled) | Sort-Object -Unique)
        if ($pending.Count -eq 0) { break }
        if ((Get-Date) -ge $deadline) { break }
        Start-Sleep -Milliseconds 250
    }
    $listener = $false
    if ($Port) { $listener = ([int](& $portPid $Port) -gt 0) }
    $out.Ok = ($pending.Count -eq 0)
    $out.Killed = $killed
    $out.Remaining = $pending.Count
    $out.Pids = @($pending)
    $out.Listener = $listener
    return $out
}


function Start-StopWork($port, $treeId) {
    # A runspace is opened once at load (tasks.ps1) so this call is a queue and
    # a BeginInvoke, not a process start.
    $rs = $script:StopRunspace
    if (-not $rs) {
        try {
            $rs = [runspacefactory]::CreateRunspace()
            $rs.Open()
            $script:StopRunspace = $rs
        } catch { return $null }
    }
    try { if ($rs.RunspaceStateInfo.State -ne "Opened") { $rs.Open() } } catch { return $null }
    try {
        $ps = [powershell]::Create()
        $ps.Runspace = $rs
        [void]$ps.AddScript($script:StopWork.ToString()).AddArgument([int]$port).AddArgument([int]$treeId)
        $h = $ps.BeginInvoke()
        return @{ PS = $ps; Handle = $h; At = (Get-Date) }
    } catch {
        return $null
    }
}


function Stop-Server($port, [string]$reason = "user") {
    # The whole stop runs off the key path: the holder check, /unload, the tree
    # kill, the server kill and the bounded wait all live in Start-StopWork.
    # This function only queues it and answers in a few milliseconds.
    if ($script:StopPending) {
        return [pscustomobject]@{
            Ok = $false; Refused = $true; Pending = $true; Killed = 0; Remaining = 1
            Pids = @(); Port = $port; Listener = $true
            Message = "already stopping the server ..."
        }
    }
    $treeId = 0
    if ($script:RunProcId) { $treeId = [int]$script:RunProcId }
    $work = Start-StopWork $port $treeId
    if (-not $work) {
        return [pscustomobject]@{
            Ok = $false; Refused = $false; Pending = $false; Killed = 0; Remaining = 1
            Pids = @(); Port = $port; Listener = $true
            Message = "the stop could not start; press X to try again"
        }
    }
    $script:StopPending = @{ Work = $work; Port = $port; Reason = $reason; At = (Get-Date); Result = $null }
    return [pscustomobject]@{
        Ok = $false; Refused = $true; Pending = $true; Killed = 0; Remaining = 1
        Pids = @(); Port = $port; Listener = $true
        Message = "stopping the server and unloading the model ..."
    }
}


function Get-ServerInfo {
    $procs = @(Get-ServerProcs)
    if ($procs.Count -eq 0) { return @{ Running = $false; Port = $null; Model = $null; Id = ""; Start = ""; Loaded = $null } }
    $port = 8080
    $mm = [regex]::Match($procs[0].CommandLine, '--port\s+(\d+)')
    if ($mm.Success) { $port = [int]$mm.Groups[1].Value }
    # Which model is running comes from that server's own config, never from
    # the port: every launcher uses 8080 in turn, so matching on the port named
    # the first row in the list while another one was the one loaded.
    $id = ""
    $model = ""
    $cfgPath = ""
    $cm = [regex]::Match($procs[0].CommandLine, '--config\s+"([^"]+)"')
    if (-not $cm.Success) { $cm = [regex]::Match($procs[0].CommandLine, '--config\s+(\S+)') }
    if ($cm.Success) { $cfgPath = $cm.Groups[1].Value }
    if ($cfgPath -and (Test-Path -LiteralPath $cfgPath)) {
        try {
            $c = Get-Content -LiteralPath $cfgPath -Raw | ConvertFrom-Json
            $id = "$($c.launcher_id)"
            $model = "$($c.display_name)"
            if (-not $id -or -not $model) {
                $want = ""
                $list = @($c.args)
                for ($i = 0; $i -lt ($list.Count - 1); $i++) {
                    if ("$($list[$i])" -eq "--model") { $want = "$($list[$i + 1])"; break }
                }
                foreach ($m in @($script:Cat.models)) {
                    if ($want -and "$($m.gguf)".ToLowerInvariant() -eq $want.ToLowerInvariant()) {
                        $id = "$($m.id)"; $model = "$($m.title)"; break
                    }
                }
            }
        } catch { }
    }
    if (-not $model) { $model = "server" }
    # The run's own identity: a second run of the same launcher starts later, so
    # its process start time (and the ring key that includes it) is new. Without
    # this, old rates and old log lines survived into the next run.
    $start = ""
    try { if ($procs[0].CreationDate) { $start = ([datetime]$procs[0].CreationDate).ToUniversalTime().Ticks.ToString() } } catch { }
    # Loaded is what /health says, not what the process scan says: a live
    # server with a dead engine must not read as running. It starts unknown and
    # Update-Live fills it within a tick.
    return @{ Running = $true; Port = $port; Model = $model; Id = $id; Start = $start; Loaded = $null }
}


function Get-ServerInfoCached {
    # A process scan is a CIM query, so it is cached. Start and stop reset it.
    $age = ((Get-Date) - $script:ServerCache.At).TotalSeconds
    if ($script:ServerCache.Info -and $age -lt 15) { return $script:ServerCache.Info }
    $info = Get-ServerInfo
    $script:ServerCache = @{ At = (Get-Date); Info = $info }
    return $info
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


function Get-RunBlock([string]$path) {
    # Whether this engine build runs the file, asked of the file's own header and
    # the same table the engine dispatches on. A known arch is accepted here; the
    # load-time checks decide the rest.
    if (-not $path -or -not (Test-Path -LiteralPath $path)) { return "" }
    $key = ""
    try {
        $fi = Get-Item -LiteralPath $path
        $key = "$path|$($fi.Length)|$($fi.LastWriteTimeUtc.Ticks)"
    } catch { return "" }
    if ($script:RunBlockCache.ContainsKey($key)) { return $script:RunBlockCache[$key] }
    $why = ""
    $arch = ""
    try { $arch = "$((Read-GgufMeta $path).Arch)" } catch { }
    if ($arch -and -not (Test-KnownArch $arch)) {
        $why = "the engine does not run '" + $arch + "' files"
    }
    $script:RunBlockCache[$key] = $why
    return $why
}


function Get-ModelProblem($m) {
    if (-not $m) { return "no launcher is selected" }
    # The gate validates the args map the engine is sent, not the legacy fields.
    $arch = "$(Get-RowField $m "arch")"
    if (-not (Test-ScanArch $arch)) {
        if ($arch) { return ("the launcher's arch '" + $arch + "' is not one this engine runs; use " + (Get-ArchScanText)) }
        return ("the launcher has no arch; set it to " + (Get-ArchScanText))
    }
    $gguf = "$(Get-RowField $m "gguf")"
    if ([string]::IsNullOrWhiteSpace($gguf)) { return "set the GGUF path first (Models tab)" }
    if (-not (Test-Path -LiteralPath $gguf)) { return ("the model file does not exist: " + $gguf) }
    $h = ""
    try { $h = "$((Read-GgufMeta $gguf).Arch)" } catch { $h = "" }
    if (-not $h) { return ("the model file is not a readable GGUF: " + $gguf) }
    if (Test-ArchRefused $h) { return ("the model file's header says " + $h + " (" + (Get-ArchRefusedNote $h) + "), which this engine does not run") }
    if (-not (Test-ScanArch $h)) { return ("the engine does not run '" + $h + "' files") }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map -or $map.Count -eq 0) { return "the launcher has no engine args; open it in the editor and save once to build them" }
    $get = {
        param($name, $field)
        $v = ""
        if ($map.Contains($name)) { $v = "$($map[$name])" }
        if ($v -eq "" -and $field) { $v = "$(Get-RowField $m $field)" }
        return $v
    }
    # One of each conflicting pair only.
    $batch = & $get "--batch" "batch"
    $slots = & $get "--slots" ""
    if ($batch -ne "" -and $slots -ne "") { return "the launcher sets both --batch and --slots; keep one" }
    $tail = & $get "--tail-skip" "tail_skip"
    $skip = & $get "--skip-weight" ""
    if ($tail -ne "" -and $skip -ne "") { return "the launcher sets both --tail-skip and --skip-weight; keep one" }
    # Numeric ranges.
    $tk = & $get "--top-k" "top_k"
    if ($tk -ne "") {
        $n = 0
        if (-not [int]::TryParse($tk, [ref]$n)) { return ("--top-k must be a whole number") }
        if ($n -lt 1 -or $n -gt 64) { return ("--top-k must be 1..64") }
    }
    $tp = & $get "--top-p" "top_p"
    if ($tp -ne "") {
        $d = ConvertTo-LabDouble $tp
        if ($null -eq $d) { return ("--top-p must be a number") }
        if ($d -le 0 -or $d -gt 1) { return ("--top-p must be above 0 and at most 1") }
    }
    $mp = & $get "--min-p" "min_p"
    if ($mp -ne "") {
        $d = ConvertTo-LabDouble $mp
        if ($null -eq $d) { return ("--min-p must be a number") }
        if ($d -lt 0) { return ("--min-p must be 0 or more") }
    }
    $tmp = & $get "--temperature" "temp"
    if ($tmp -ne "") {
        $d = ConvertTo-LabDouble $tmp
        if ($null -eq $d) { return ("--temperature must be a number") }
        if ($d -lt 0) { return ("--temperature must be 0 or more") }
    }
    # A blank kv is the standard q4_0. Anything else must be on this model's list.
    $kvs = @(Get-KvFormats $m)
    $kv = & $get "--kv" "kv"
    if (-not $kv) { $kv = "q4_0" }
    if ($kv -notin $kvs) { return ("--kv must be one of: " + ($kvs -join ", ")) }
    $mtp = Test-MtpSetting $m
    if ($mtp) { return $mtp }
    if ($m.vision) {
        if ([string]::IsNullOrWhiteSpace("$($m.mmproj)")) { return "vision is on, so the mmproj path is needed (--mmproj)" }
        if (-not (Test-Path -LiteralPath $m.mmproj -PathType Leaf)) { return ("the mmproj file does not exist: " + $m.mmproj) }
    }
    # A row saved by an older lab can lack flags this build offers. Repair it
    # here, at the moment of a start, so the answer is about the row as it now
    # stands rather than the copy that was in memory when the lab opened.
    [void](Normalize-ModelArgs $m)
    $miss = @(Test-LauncherComplete $m)
    if ($miss.Count -gt 0) {
        $few = @($miss | Select-Object -First 5) -join ", "
        return ("launcher is incomplete: " + $few)
    }
    $bad = @(Get-UnknownEngineArgs @(Get-ModelEngineArgs $m))
    if ($bad.Count -gt 0) { return ("this engine does not take " + ($bad -join ", ")) }
    # The smallest supported file is 15.5 GB and the 35B/40B files are 21-23 GB.
    # A 4 GB card cannot hold the dense weights, the q4_0 KV cache at 131072 and
    # the scratch (about 3.7 GiB before an expert is placed), so it would load and
    # then fail or crawl. Refuse here with the number, not an engine error later.
    $vram = 0
    try { $vram = [int](Get-SpecsCached).Vram } catch { }
    if ($vram -gt 0 -and $vram -lt 5000) {
        return ("this card reports " + $vram + " MiB of VRAM; a supported file at 131072 needs about " +
                "3.7 GiB free before its weights, so it cannot run here. Use a card with 6 GiB or more")
    }
    return ""
}

# A card that can load the model but holds few experts. The start proceeds; the
# user is told what to expect, once, instead of reading a slow number later.
function Get-ModelMemoryNote($m) {
    $vram = 0
    try { $vram = [int](Get-SpecsCached).Vram } catch { }
    if ($vram -le 0 -or $vram -ge 8192) { return "" }
    if ($vram -lt 5000) { return "" }
    return ("this card has " + $vram + " MiB of VRAM; 8 GiB is the target, so only a small share of the experts stays on the card")
}
