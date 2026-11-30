# HyperStrata lab - long-running work with streamed output and Esc cancel.

# A running task must not outlive the lab: a build compile left behind keeps
# the disk and the CPU busy with no window to stop it. The tree root is
# remembered here, and one process-exit hook kills it. A finished task clears
# the id, so a live server (which is meant to survive the lab) is never killed.
$global:LabTaskTreePid = 0
# Closing the console window does not run PowerShell.Exiting: Windows tears the
# console down and the run would keep the card busy with no window to stop it.
# A console control handler does run on close, logoff and shutdown, and it kills
# the tree (the wrapper, the server, the engine) before the window goes away.
if (-not ("LabClose.Con" -as [type])) {
    Add-Type -Namespace LabClose -Name Con -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError=true)] public static extern bool SetConsoleCtrlHandler(Handler h, bool add);
public delegate bool Handler(uint type);
public static int TreePid = 0;
static Handler _h;
public static void Install() {
    // A Unix process has no console control handler; its signals end the lab.
    if (Environment.OSVersion.Platform == PlatformID.Unix) return;
    _h = new Handler(OnCtrl);
    SetConsoleCtrlHandler(_h, true);
}
public static void SetPid(int pid) { TreePid = pid; }
public static void KillTreeNow() {
    int pid = TreePid;
    if (pid <= 0) return;
    try {
        // Windows: the whole tree. POSIX: the process group first.
        var psi = Environment.OSVersion.Platform == PlatformID.Unix
            ? new System.Diagnostics.ProcessStartInfo("/bin/kill", "-TERM -" + pid)
            : new System.Diagnostics.ProcessStartInfo("taskkill.exe", "/PID " + pid + " /T /F");
        psi.UseShellExecute = false;
        psi.CreateNoWindow = true;
        var p = System.Diagnostics.Process.Start(psi);
        if (p != null) p.WaitForExit(3000);
    } catch { }
}
static bool OnCtrl(uint type) {
    KillTreeNow();
    // CTRL_CLOSE_EVENT (2) is handled here; the rest keep their default action.
    return type == 2;
}
'@
}
try { [LabClose.Con]::Install() } catch { }
# The stop runspace is opened once here, at load, so the first X press is a
# queue and a BeginInvoke instead of a runspace startup.
$script:StopRunspace = $null
try {
    $script:StopRunspace = [runspacefactory]::CreateRunspace()
    $script:StopRunspace.Open()
    # Pay the first BeginInvoke cost here, at load, where the boot show hides
    # it. Measured without this: the first X press spent 45 ms of the 50 ms
    # budget on the pipeline itself rather than on the stop.
    try {
        $warm = [powershell]::Create()
        $warm.Runspace = $script:StopRunspace
        [void]$warm.AddScript('$null')
        $wh = $warm.BeginInvoke()
        if ($wh.AsyncWaitHandle.WaitOne(2000)) { [void]$warm.EndInvoke($wh) }
        try { $warm.Dispose() } catch { }
    } catch { }
} catch { $script:StopRunspace = $null }
if (-not $global:LabExitHook) {
    $global:LabExitHook = $true
    try {
        Register-EngineEvent -SourceIdentifier PowerShell.Exiting -SupportEvent -Action {
            $pidToKill = 0
            try { $pidToKill = [int]$global:LabTaskTreePid } catch { }
            if ($pidToKill -gt 0) {
                $done = $false
                try { Stop-LabProcessTree $pidToKill; $done = $true } catch { }
                if (-not $done) {
                    try { & taskkill /PID $pidToKill /T /F 2>$null | Out-Null } catch { }
                }
            }
            # Scan and stop jobs are children too. The lab must not leave them
            # behind, and none of them owns a server.
            try {
                Get-Job -ErrorAction SilentlyContinue | Where-Object { "$($_.Name)" -like "lab-*" } |
                    Stop-Job -ErrorAction SilentlyContinue | Remove-Job -Force -ErrorAction SilentlyContinue
            } catch { }
        } | Out-Null
    } catch { }
}


function Join-Args($a) {
    # Quote a value with a space, and a -D value that starts with a dash: a bare
    # -DFLAG=-allow... is read as two tokens by some shells. The batch is the
    # only writer, so the lab shows exactly what runs.
    $parts = @()
    foreach ($x in $a) {
        $s = "$x"
        if ($s -match '[\s"]') { $s = '"' + ($s -replace '"', '\"') + '"' }
        elseif ($s -match '^-D[^=]+=-') { $s = '"' + $s + '"' }
        $parts += $s
    }
    return ($parts -join ' ')
}

function Clean-Line([string]$s) {
    if ($null -eq $s) { return "" }
    $x = [regex]::Replace($s, "$([char]27)\[[0-9;?]*[A-Za-z]", "")
    $x = $x.Replace("`t", "    ")
    return $x.TrimEnd()
}

function Read-TaskFile([string]$file, [string]$which) {
    $t = $script:Task
    if (-not $t -or -not $file -or -not (Test-Path $file)) { return @() }
    $pos = 0
    if ($which -eq "Out") { $pos = $t.OutPos } else { $pos = $t.ErrPos }
    try {
        $fs = [IO.File]::Open($file, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        if ($fs.Length -le $pos) { $fs.Close(); return @() }
        [void]$fs.Seek($pos, [IO.SeekOrigin]::Begin)
        $count = [int]($fs.Length - $pos)
        $buf = New-Object byte[] $count
        $n = $fs.Read($buf, 0, $count)
        $fs.Close()
    } catch { return @() }
    $txt = [Text.Encoding]::UTF8.GetString($buf, 0, $n)
    $last = $txt.LastIndexOf("`n")
    if ($last -lt 0) { return @() }
    $use = $txt.Substring(0, $last)
    $used = [Text.Encoding]::UTF8.GetByteCount($txt.Substring(0, $last + 1))
    if ($which -eq "Out") { $t.OutPos = $pos + $used } else { $t.ErrPos = $pos + $used }
    $lines = $use -split "`r?`n"
    return @($lines | ForEach-Object { Clean-Line $_ })
}

function Read-TapFile([string]$path, [ref]$pos, [ref]$rest) {
    if (-not $path -or -not (Test-Path -LiteralPath $path)) { return @() }
    $fs = $null
    try {
        $fs = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        $len = $fs.Length
        if ($len -lt $pos.Value) { $pos.Value = 0; $rest.Value = "" }
        if ($len -le $pos.Value) { return @() }
        [void]$fs.Seek($pos.Value, [IO.SeekOrigin]::Begin)
        $n = [int]($len - $pos.Value)
        $buf = New-Object byte[] $n
        $read = $fs.Read($buf, 0, $n)
        if ($read -le 0) { return @() }
        $txt = $rest.Value + [Text.Encoding]::UTF8.GetString($buf, 0, $read)
        $last = $txt.LastIndexOf("`n")
        # The offset is always the end of the file: held text is never re-read.
        $pos.Value = $len
        if ($last -lt 0) { $rest.Value = $txt; return @() }
        $use = $txt.Substring(0, $last)
        $rest.Value = $txt.Substring($last + 1)
        return @($use -split "`r?`n" | ForEach-Object { Clean-Line $_ } | Where-Object { $_.Trim().Length -gt 0 })
    } catch {
        return @()
    } finally {
        if ($fs) { $fs.Close() }
    }
}

# The run's log outlives the task screen. This tap reads the server's own output
# every tick and appends it to <id>.log, whether or not the task view is open.
function Read-RunTap {
    # At most twice a second: a 30 ms key loop must not open the log every tick.
    $now = Get-Date
    if (($now - $script:RunTapAt).TotalMilliseconds -lt 400) { return }
    $script:RunTapAt = $now
    $tp = $script:RunTap
    if (-not $tp -or -not $tp.Log) { return }
    # A [ref] to a hashtable member does not write back, so keep the offsets in
    # locals and store them after the read.
    $op = [long]$tp.OutPos; $ors = [string]$tp.OutRest
    $ep = [long]$tp.ErrPos; $ers = [string]$tp.ErrRest
    $a = @(Read-TapFile $tp.Out ([ref]$op) ([ref]$ors))
    $b = @(Read-TapFile $tp.Err ([ref]$ep) ([ref]$ers))
    $tp.OutPos = $op; $tp.OutRest = $ors
    $tp.ErrPos = $ep; $tp.ErrRest = $ers
    $new = @(@($a) + @($b))
    if ($new.Count -eq 0) { return }
    try { Add-Content -LiteralPath $tp.Log -Value $new -Encoding UTF8 } catch { }
}

function Read-TaskOut {
    $t = $script:Task
    if (-not $t) { return }
    $a = Read-TaskFile $t.OutFile "Out"
    $b = Read-TaskFile $t.ErrFile "Err"
    $new = @(@($a) + @($b))
    if ($new.Count -eq 0) { return }
    # One copy, not one per line: appending with += to a 2,000-line array copies
    # the whole array every time, which is what made the task view stall during
    # a build.
    $list = New-Object System.Collections.ArrayList
    foreach ($x in @($t.Lines)) { [void]$list.Add($x) }
    foreach ($x in $new) { [void]$list.Add($x) }
    while ($list.Count -gt 2000) { $list.RemoveAt(0) }
    $t.Lines = @($list.ToArray())
    # A stage mark is the only progress the batch reports, so its arrival time is
    # the stage time. The page then says configure 0 s, build 4.7 s, and so on,
    # instead of a single number for the whole task.
    foreach ($x in $new) {
        $s = "$x"
        if ($s -match '^\[stage\]\s+(\S.*)$') {
            $t.Marks = @($t.Marks) + @{ Name = $Matches[1].Trim(); At = (Get-Date) }
        }
    }
}

function Get-TaskExitCode($t) {
    if ($t.CodeFile -and (Test-Path -LiteralPath $t.CodeFile)) {
        for ($i = 0; $i -lt 10; $i++) {
            $raw = ""
            try { $raw = (Get-Content -LiteralPath $t.CodeFile -Raw -ErrorAction Stop).Trim() } catch { }
            $n = 0
            if ([int]::TryParse($raw, [ref]$n)) { return $n }
            Start-Sleep -Milliseconds 30
        }
    }
    try { if ($t.Proc) { return [int]$t.Proc.ExitCode } } catch { }
    return 1
}

function Start-Stage {
    $t = $script:Task
    if (-not $t) { return }
    if ($t.Index -ge $t.Stages.Count) { Finish-Task $true; return }
    $s = $t.Stages[$t.Index]
    $script:TaskSeq++
    $tag = "$PID-$($script:TaskSeq)"
    $tmp = Get-LabTemp
    $win = Test-LabWindows
    $t.OutFile = Join-Path $tmp ("hyper-lab-$tag.out")
    $t.ErrFile = Join-Path $tmp ("hyper-lab-$tag.err")
    if ($script:RunTap) {
        $script:RunTap.Out = $t.OutFile; $script:RunTap.OutPos = 0; $script:RunTap.OutRest = ""
        $script:RunTap.Err = $t.ErrFile; $script:RunTap.ErrPos = 0; $script:RunTap.ErrRest = ""
    }
    $t.CodeFile = Join-Path $tmp ("hyper-lab-$tag.code")
    $runFile = Join-Path $tmp ("hyper-lab-$tag.run" + $(if ($win) { ".bat" } else { ".sh" }))
    $t.OutPos = 0
    $t.ErrPos = 0
    Remove-Item $t.OutFile, $t.ErrFile, $t.CodeFile, $runFile -ErrorAction SilentlyContinue

    # Start-Process does not give a reliable exit code when output is redirected.
    # A small wrapper script runs the stage and writes the code to a file. On
    # Windows the wrapper is a batch, run by cmd.exe; on Linux it is /bin/sh,
    # written with Unix line endings.
    if ($win) {
        $exe = "$($s.File)"
        if ($exe -match '[\s"]') { $exe = '"' + $exe + '"' }
        $cmdLine = ($exe + " " + (Join-Args $s.Args)).TrimEnd()
        $lines = @(
            "@echo off",
            ("cd /d `"" + $s.Dir + "`"")
        )
        if ($s.Env) {
            foreach ($k in @($s.Env.Keys)) { $lines += ("set `"" + $k + "=" + $s.Env[$k] + "`"") }
        }
        $lines += @(
            $cmdLine,
            ("echo %errorlevel% > `"" + $t.CodeFile + "`"")
        )
        Write-LabBatch $runFile $lines
        $filePath = "cmd.exe"
        $argList = '/c "' + $runFile + '"'
    } else {
        $cmdLine = ((Format-LabShellArg "$($s.File)") + " " +
                    ((@($s.Args) | ForEach-Object { Format-LabShellArg "$_" }) -join " ")).TrimEnd()
        $lines = @("#!/bin/sh")
        if ("$($s.Dir)") { $lines += ("cd " + (Format-LabShellArg "$($s.Dir)") + " || exit 1") }
        if ($s.Env) {
            foreach ($k in @($s.Env.Keys)) { $lines += ("export " + $k + "=" + (Format-LabShellArg "$($s.Env[$k])")) }
        }
        $lines += @(
            $cmdLine,
            ("printf '%s' `$? > " + (Format-LabShellArg "$($t.CodeFile)"))
        )
        [IO.File]::WriteAllText($runFile, (($lines -join "`n") + "`n"), (New-Object Text.UTF8Encoding $false))
        $filePath = "/bin/sh"
        $argList = @($runFile)
    }
    $t.StageStart = Get-Date
    $t.Proc = $null
    $sp = @{
        FilePath = $filePath; ArgumentList = $argList; WorkingDirectory = $s.Dir
        RedirectStandardOutput = $t.OutFile; RedirectStandardError = $t.ErrFile; PassThru = $true
    }
    if ($win) { $sp.WindowStyle = "Hidden" }
    if ("$($s.Dir)") { $sp.WorkingDirectory = $s.Dir } else { $sp.Remove("WorkingDirectory") }
    try {
        $t.Proc = Start-Process @sp
        $global:LabTaskTreePid = [int]$t.Proc.Id
    try { [LabClose.Con]::SetPid($global:LabTaskTreePid) } catch { }
        if ("$($s.Kind)" -eq "server") {
            # The wrapper is the tree root: cmd.exe or /bin/sh, with python and
            # the engine under it. Stop-Server needs this id to free the card in
            # one kill.
            $script:RunProcId = [int]$t.Proc.Id
            $script:RunLauncherId = "$($s.Id)"
        }
    } catch {
        $t.Lines += ("cannot start " + $s.File + ": " + $_.Exception.Message)
        Finish-Task $false
    }
}

function Start-Blocked($m, [string]$why) {
    # A launch that cannot work says why on its own screen, in one sentence,
    # instead of starting a process that dies and prints a stack trace.
    $runDir = Get-RunLogDir
    if (-not (Test-Path -LiteralPath $runDir)) { New-Item -ItemType Directory -Path $runDir -Force | Out-Null }
    $log = Get-RunLogFile $m.id
    Set-Content -LiteralPath $log -Value @($why) -Encoding UTF8
    $script:Task = @{
        Title = "Starting " + $m.title; Stages = @(@{ Kind = "server"; Name = "server" }); Index = 0
        Lines = @($why); Started = (Get-Date); OutPos = 0; ErrPos = 0; OutFile = ""; ErrFile = ""
        Proc = $null; Done = $true; Ok = $false; Cancelled = $false; Post = $null; PostDone = $true
        KeepTail = $false; StageStart = (Get-Date); LastRead = [datetime]::MinValue
        LastHealth = [datetime]::MinValue; LogFile = $log
        Note = "This model cannot run with this engine build. Enter goes back."
    }
    $script:TaskOff = 0
    $script:TaskFollow = $true
    $script:Toast = $null
    # A refused launch is a state, not a task page: the Server page owns the
    # model's log and its reason.
    $script:Mode = "tab"
    $script:Tab = "Server"
    Toast "$why"
}

# --- Named writers for lab state --------------------------------------------
# A .GetNewClosure() block runs in a module of its own, so a $script: write
# inside it lands in that module and the event loop never sees it. Every
# closure below calls one of these functions instead.

function Reset-ServerCache {
    $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
}

function Start-PendingSwap($model) {
    $script:Pending = @{ Model = $model; At = (Get-Date); Stopped = $false; LastCheck = [datetime]::MinValue }
    Show-SwapScreen $model
}

# A swap takes several seconds: the old engine has to exit and the port has to
# clear before the new server can bind. Without this frame the lab stays on the
# Launchers page for that whole wait, which reads as a frozen program. The load
# screen appears at once and says what it is waiting for.
function Show-SwapScreen($model) {
    $now = Get-Date
    $script:Task = @{
        Title = ("Starting " + $model.title); Stages = @(@{ Kind = "swap"; Name = "stopping the previous model" })
        Index = 0; Lines = @(); LoadLines = @(); Started = $now
        OutPos = 0; ErrPos = 0; OutFile = ""; ErrFile = ""; CodeFile = ""; Proc = $null
        Done = $false; Ok = $false; Cancelled = $false; Post = $null; PostDone = $false; KeepTail = $false
        StageStart = $now; LastRead = $now; LastHealth = [datetime]::MinValue; Ended = $null; Marks = @()
        LogFile = ""; Swap = $true
    }
    $script:Task.Load = @{
        Title = "$($model.title)"; Id = "$($model.id)"; Arch = (Get-ArchDisplay "$($model.arch)")
        Family = (Get-ArchDisplay "$($model.family)"); First = $false
        Context = [int]$model.ctx; Started = $now; Swap = $true
    }
    $script:TaskOff = 0
    $script:TaskFollow = $true
    $script:LoadTail = $null
    $script:Mode = "tab"
    $script:Tab = "Server"
}

function Get-RunningModel {
    # The catalog row behind the running server. Its config names the row id, so
    # the match does not depend on a port or a display name.
    $info = Get-ServerInfoCached
    if (-not $info -or -not $info.Running) { return $null }
    $id = "$($info.Id)"
    if ($id) {
        foreach ($m in @($script:Cat.models)) {
            if ("$($m.id)" -eq $id) { return $m }
        }
    }
    return $null
}

function Restart-RunningModel {
    # One key after a build: stop the server and start the same model again, so
    # the engine that loads is the one just installed. The stop and the start run
    # in the event loop through the pending swap, never in this key handler.
    if ($script:Task -and -not $script:Task.Done) { Toast "a task is running; wait for it to finish"; return $false }
    $m = Get-RunningModel
    if (-not $m) {
        if ((Get-ServerInfoCached).Running) {
            Toast "the running server is not in the catalog; press X to stop it, then start it from Launchers"
        } else {
            Toast "no model is running; Enter on Launchers starts the selected one"
        }
        return $false
    }
    $script:Pending = $null
    Start-PendingSwap $m
    Toast ("restarting " + $m.title + " on the installed engine")
    return $true
}

function Set-EngineInstalled($path) {
    $script:Engine = $path
    $script:Toast = @{ Text = ("engine: " + $path); At = (Get-Date) }
    $script:EngineRefusal = $null
}

function Set-VisionInstalled($path) {
    $script:VisionExe = $path
}

function Get-ReadyModelCount {
    $ready = 0
    if ($script:Cat) {
        foreach ($m in @($script:Cat.models)) {
            if ($m.gguf -and (Test-Path -LiteralPath $m.gguf)) { $ready++ }
        }
    }
    return $ready
}

function Rotate-RunLog([string]$log) {
    # Keep the run before this one as <id>.previous.log instead of erasing it.
    # The Logs tab still shows the current file.
    if (-not $log) { return }
    if (Test-Path -LiteralPath $log) {
        $prev = [IO.Path]::ChangeExtension($log, ".previous.log")
        Move-Item -LiteralPath $log -Destination $prev -Force
    }
}

function Backup-InstalledEngine([string]$exe, [string]$logFile) {
    # Copy the engine a build is about to replace to hyper-<stamp>.exe beside
    # it. This is the only writer of dated backups. The keep count comes from
    # engines.json, and the same prune removes the row. A failure is a log line,
    # never a failed build.
    if (-not $exe -or -not (Test-Path -LiteralPath $exe)) { return "" }
    try {
        $dir = Split-Path -Parent $exe
        $stamp = (Get-Date).ToString("yyyy-MM-dd-HHmm")
        $bak = Join-Path $dir ("hyper-" + $stamp + $script:ExeSuffix)
        Copy-Item -LiteralPath $exe -Destination $bak -Force
        try { [void](Add-EngineRow $bak "rollback" @() "") } catch { }
        try { [void](Prune-EngineRows) } catch { }
        return $bak
    } catch {
        if ($logFile) {
            try { Add-Content -LiteralPath $logFile -Value ("[WARN] engine backup skipped: " + $_.Exception.Message) -Encoding UTF8 } catch { }
        }
        return ""
    }
}

function Start-Task([string]$title, [object[]]$stages, [scriptblock]$post, [string]$logFile = "") {
    # A new page owns the keys: no question, box or picker from the old page.
    Clear-Modal
    $script:Task = @{
        Title = $title; Stages = @($stages); Index = 0; Lines = @(); Started = (Get-Date)
        OutPos = 0; ErrPos = 0; OutFile = ""; ErrFile = ""; CodeFile = ""; Proc = $null
        Done = $false; Ok = $false; Cancelled = $false; Post = $post; PostDone = $false; KeepTail = $false
        StageStart = (Get-Date); LastRead = (Get-Date); LastHealth = [datetime]::MinValue; Ended = $null; Marks = @()
        LogFile = $logFile
    }
    $script:TaskOff = 0
    $script:TaskFollow = $true
    $script:Toast = $null
    $script:Mode = "task"
    $script:RunTail = @{ File = ""; Len = [long]0; Rest = ""; Lines = @() }
    $script:RunTailAt = [datetime]::MinValue
    $script:LoadTail = $null
    # A new run owns a new tree. No id from an earlier run survives into it.
    $script:RunProcId = $null
    $script:RunLauncherId = ""
    $script:RunTap = @{ Out = ""; OutPos = 0; OutRest = ""; Err = ""; ErrPos = 0; ErrRest = ""; Log = "$logFile" }
    Start-Stage
}

function Finish-Task([bool]$ok) {
    $t = $script:Task
    if (-not $t -or $t.Done) { return }
    Read-TaskOut
    $t.Done = $true
    $t.Ended = Get-Date
    $t.Ok = $ok
    if (-not $ok -and $t.Proc -and -not $t.Proc.HasExited) {
        Stop-LabProcessTree ([int]$t.Proc.Id)
    }
    if ($ok -and $t.Post -and -not $t.PostDone) {
        $t.PostDone = $true
        try { & $t.Post } catch { $t.Lines += ("post: " + $_.Exception.Message) }
    }
    if ($ok) {
        # The server stage keeps running after it is ready: tail it from now on.
        try { if ($t.Stages[$t.Index].Kind -eq "server") { $t.KeepTail = $true } } catch { }
        $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
        $script:ReadyAt = [datetime]::MinValue
    }
    $kind = ""
    try { $kind = "$($t.Stages[$t.Index].Kind)" } catch { }
    if ($ok -and $kind -eq "server") {
        # The model is still loaded and this lab started that tree, so the tree
        # id stays armed: quitting the lab or closing its window kills the tree
        # and frees the card. Stop-Server is the other path to the same end.
        try { [LabClose.Con]::SetPid([int]$global:LabTaskTreePid) } catch { }
    } else {
        # A finished task owns no process tree any more.
        $global:LabTaskTreePid = 0
        try { [LabClose.Con]::SetPid(0) } catch { }
    }
    # A build that ends while the user is on another page must not move the
    # page under them. The result is the status line's own sentence.
    if ($t.Build) {
        $word = "failed"
        if ($ok) { $word = "ok" }
        $line = "build finished: " + $word
        if ($ok -and (Get-ReadyModelCount) -eq 0) { $line += "   no model yet: Models tab, O adds a folder" }
        elseif ($ok) {
            try { if ((Get-ServerInfoCached).Running) { $line += "   R restarts the model on it" } } catch { }
        }
        Toast $line
    }
    # A run that ended owns no process tree. A server that passed its health
    # check is still live, so its wrapper stays recorded for Stop-Server.
    if (-not $ok -or $kind -ne "server") {
        $script:RunProcId = $null
        $script:RunLauncherId = ""
    }
}

function Stop-RunTreeNow {
    # The exit path kills the tree this lab started: the wrapper, the server and
    # the engine under it. A ready server is still that tree, so a quit or a
    # closed window unloads the model instead of leaving it holding the card.
    # It is a no-op when this lab started nothing.
    $id = 0
    try { $id = [int]$global:LabTaskTreePid } catch { }
    if ($id -gt 0) {
        Stop-LabProcessTree $id
    }
    $global:LabTaskTreePid = 0
    try { [LabClose.Con]::SetPid(0) } catch { }
    $script:RunProcId = $null
    $script:RunLauncherId = ""
}

function Kill-Task {
    $t = $script:Task
    if (-not $t -or $t.Done) { return }
    $script:LaunchPrep = $null
    if ($t.Swap) { $script:Pending = $null }   # the wait is the task: cancelling it cancels the launch
    if ($t.Proc -and -not $t.Proc.HasExited) {
        # A partly dead tree must not stop the rest of the stop.
        Stop-LabProcessTree ([int]$t.Proc.Id)
    }
    $global:LabTaskTreePid = 0
    try { [LabClose.Con]::SetPid(0) } catch { }
    $t.Cancelled = $true
    Finish-Task $false
}

function Update-Task {
    $t = $script:Task
    if (-not $t) { return }
    # The starting frame that goes up before the launch's own preparation runs.
    # It has no process and no stages yet.
    if ($t.Preparing -and -not $t.Done) { return }
    # A model that came up holds its ready frame for a beat, then the live page
    # takes over on its own. Nothing moves if the user already left this screen.
    if ($t.Done -and $t.Ok -and $t.Load -and $script:Mode -eq "task" -and $t.Ended) {
        if (((Get-Date) - $t.Ended).TotalSeconds -ge 1.2) {
            $script:Mode = "tab"
            $script:Tab = "Server"
            $script:TaskFollow = $true
            return
        }
    }
    if ($t.Done) {
        # A server keeps writing after it is ready. Keep feeding its log, or the
        # Server tab freezes at the moment the model became available.
        if ($t.KeepTail -and $t.Proc -and -not $t.Proc.HasExited) {
            $now = Get-Date
            if (($now - $t.LastRead).TotalMilliseconds -gt 500) {
                $t.LastRead = $now
                Read-RunTap
            }
        }
        return
    }
    $now = Get-Date
    if ($t.Proc) {
        if ($t.Proc.HasExited) {
            Read-TaskOut
            $code = Get-TaskExitCode $t
            $kind = "proc"
            try { $kind = $t.Stages[$t.Index].Kind } catch { }
            if ($kind -eq "server") {
                Finish-Task $false
            } elseif ($code -eq 0) {
                $t.Index++
                if ($t.Index -ge $t.Stages.Count) { Finish-Task $true } else { Start-Stage }
            } else {
                Finish-Task $false
            }
            return
        }
    }
    if (($now - $t.LastRead).TotalMilliseconds -gt 200) {
        $t.LastRead = $now
        Read-TaskOut
    }
    $stage = $null
    try { $stage = $t.Stages[$t.Index] } catch { }
    if ($stage -and $stage.Kind -eq "server" -and ($now - $t.LastHealth).TotalSeconds -ge 1) {
        $t.LastHealth = $now
        try {
            $h = Invoke-RestMethod -Uri ("http://127.0.0.1:" + $stage.Port + "/health") -TimeoutSec 1
            if ($h) { Finish-Task $true }
        } catch { }
    }
}

function Test-TokenizerPack([string]$dir) {
    if (-not $dir -or -not (Test-Path -LiteralPath $dir)) { return $false }
    foreach ($f in @("vocab.json", "token_type.json", "tokenizer.json")) {
        if (-not (Test-Path -LiteralPath (Join-Path $dir $f))) { return $false }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $dir "merges.txt")) -and
        -not (Test-Path -LiteralPath (Join-Path $dir "merges.json"))) { return $false }
    return $true
}

# The pack is rebuilt when its vocab.json is missing or older than the GGUF it
# was built from. A replaced model file must never keep the old vocabulary, or
# a second distill of the same family silently reads another model's tokens.
function Test-TokenizerStale([string]$tokDir, [string]$gguf) {
    if (-not $tokDir) { return $false }
    $vocab = Join-Path $tokDir "vocab.json"
    if (-not (Test-Path -LiteralPath $vocab)) { return $true }
    if (-not $gguf -or -not (Test-Path -LiteralPath $gguf)) { return $false }
    try {
        $pack = (Get-Item -LiteralPath $vocab -ErrorAction Stop).LastWriteTimeUtc
        $model = (Get-Item -LiteralPath $gguf -ErrorAction Stop).LastWriteTimeUtc
        return ($pack -lt $model)
    } catch { return $false }
}

# A launch trace: one line a step, with the time since Enter.  Written to
# logs\lab-launch-trace.log and cleared at every launch, so a start that spends
# seconds before its load screen says exactly where they went.
$script:TraceT0 = [datetime]::Now
function Get-LaunchTraceFile {
    # Fixed from this file's own path: dev\launcher\lab\tasks.ps1 -> dev\hyper-lab\logs.  Not $Logs, which is not in
    # scope here and made the first version of this trace write nothing at all.
    $dir = Join-Path (Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'hyper-lab') 'logs'
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    return (Join-Path $dir 'lab-launch-trace.log')
}
function Reset-LaunchTrace {
    $script:TraceT0 = [datetime]::Now
    $script:TraceLast = 0
    try { Set-Content -LiteralPath (Get-LaunchTraceFile) -Value @() -Encoding UTF8 } catch { }
}
function Trace-Launch([string]$step) {
    try {
        $ms = ([datetime]::Now - $script:TraceT0).TotalMilliseconds
        Add-Content -LiteralPath (Get-LaunchTraceFile) -Value ('+{0,8:0.0} ms  {1}' -f $ms, $step) -Encoding UTF8
        # A launch step that took 1.5 s or more names itself in lab-slow.log too, so a slow first start is one line
        # with the step that spent the time, not a guess.
        if ($script:TraceLast -gt 0 -and ($ms - $script:TraceLast) -ge 1500) {
            Add-LabSlowLog ("launch step: " + $step) ([long]($ms - $script:TraceLast))
        }
        $script:TraceLast = $ms
    } catch { }
}

# The first model of a Windows session pays for the CUDA driver and cuBLAS loading cold, and for the dGPU waking from
# its power state.  Nothing about the model explains it and every later load finds it warm, so it is paid here, behind
# the launcher list, instead of on the first Enter.  One --warm run brings the driver, the card's primary context and
# cuBLAS up, then exits.
function Start-EngineWarm {
    if ($script:EngineWarm) { return }
    $script:EngineWarm = $true
    try {
        if (-not $script:Engine -or -not (Test-Path -LiteralPath $script:Engine)) { return }
        if (-not (Test-Path -LiteralPath $script:Logs)) { New-Item -ItemType Directory -Path $script:Logs -Force | Out-Null }
        $out = Join-Path $script:Logs 'engine-warm.log'
        $script:EngineWarmAt = Get-Date
        $sp = @{ FilePath = $script:Engine; ArgumentList = '--warm'; PassThru = $true
                 RedirectStandardOutput = $out; RedirectStandardError = ($out + '.err') }
        if (Test-LabWindows) { $sp.NoNewWindow = $true }
        $script:EngineWarmProc = Start-Process @sp
    } catch { }
}

# Whether the boot's warm run is finished.  Tested, never waited on: a blocking wait here stops the load frame from
# moving.  The launch holds instead (Update-LaunchPrep) and checks again next turn, so the card is woken once and the
# page keeps animating.  The run's own time lands in lab-slow.log when it matters.
function Test-EngineWarmDone {
    $p = $script:EngineWarmProc
    if (-not $p) { return $true }
    try { if (-not $p.HasExited) { return $false } } catch { }
    $script:EngineWarmProc = $null
    if ($script:EngineWarmAt) {
        $ms = ([datetime]::Now - $script:EngineWarmAt).TotalMilliseconds
        if ($ms -ge 1500) { Add-LabSlowLog "engine warm" ([long]$ms) }
        $script:EngineWarmAt = $null
    }
    return $true
}

function Launch-Task($m) {
    Trace-Launch "Launch-Task start: $($m.id)"
    # The load screen comes up before the checks, not after them.  A start that spends seconds on the port, the
    # engine, the model file or the tokenizer must show the model's name and a moving wave, not a frozen page.
    # Start-Task replaces this stub with the real task; every early return below puts the tab back.
    $script:Task = @{
        Title = ("Starting " + $m.title); Stages = @(); Index = 0; Lines = @(); Started = (Get-Date)
        OutPos = 0; ErrPos = 0; OutFile = ""; ErrFile = ""; CodeFile = ""; Proc = $null
        Done = $false; Ok = $false; Cancelled = $false; Post = $null; PostDone = $false; KeepTail = $false
        StageStart = (Get-Date); LastRead = (Get-Date); LastHealth = [datetime]::MinValue; Ended = $null; Marks = @()
        LogFile = ""
    }
    $script:Task.Load = @{ Title = "$($m.title)"; Id = "$($m.id)"; Arch = (Get-ArchDisplay "$($m.arch)")
                           Family = (Get-ArchDisplay "$($m.family)"); First = $false; Context = [int]$m.ctx
                           Started = (Get-Date) }
    $script:Mode = "task"
    try { Save-Model $m } catch { }
    Trace-Launch "Save-Model done"
    if (-not (Test-Path $script:Engine)) { Toast "no engine yet: build it first"; $script:Tab = "Build"; $script:Mode = "tab"; return }
    # An engine whose own metadata says it was built for another card is not
    # started here. Unknown arch proceeds: the engine itself refuses a wrong
    # kernel, and a test build without --version must still run.
    $activeRow = $null
    foreach ($r in @(Get-EngineRows -NoProbe)) { if ($r.active) { $activeRow = $r; break } }
    if ($activeRow -and (Test-EngineRunsHere $activeRow) -eq "no") {
        $arch = (@(Get-RowField $activeRow "arch") -join ", ")
        $an = Get-CardArchName $arch
        $specs = Get-SpecsCached
        $card = "$($specs.Arch)"
        if (-not $card) { $card = "$($specs.CC)" }
        $cn = Get-CardArchName $card
        $text = "this engine is built for arch " + $arch
        if ($an) { $text += " (" + $an + ")" }
        $text += "; this card is arch " + $card
        if ($cn) { $text += " (" + $cn + ")" }
        $text += "; activate another engine, or build for this card"
        # The reason stays until the next build or activation, not for one
        # 8 s toast: a launch that cannot work is not a passing message.
        $script:EngineRefusal = @{ Text = $text; Engine = "$($script:Engine)" }
        Toast $text
        $script:Tab = "Build"
        $script:Mode = "tab"
        return
    }
    Trace-Launch "engine/row checks done"
    $problem = Get-ModelProblem $m
    Trace-Launch "Get-ModelProblem done"
    if ($problem) { $script:Mode = "tab"; Start-Blocked $m $problem; return }
    $memNote = Get-ModelMemoryNote $m
    if ($memNote) { Toast $memNote }
    # The card's own lane says what a run will do.  The model row's "arch" is the
    # GGUF arch (qwen35moe), never a compute capability, so this reads the specs.
    # The sentence goes into this run's log (and so the Server page) once, below,
    # instead of a toast the next message covered.
    $laneCc = ""
    try { $laneCc = "$((Get-SpecsCached).Arch)" } catch { }
    $laneNote = Get-GpuLaneNote $laneCc
    $kvNow = ""
    if (Test-ModelArg $m "--kv") { $kvNow = Get-ModelArgValue $m "--kv" }
    if (-not $kvNow) { $kvNow = "$($m.kv)" }
    if (-not $kvNow) { $kvNow = "q4_0" }
    $laneKv = Get-GpuLaneKvNote $laneCc $kvNow ([int]$m.ctx)
    $laneKvWarn = Test-GpuLaneKvWarn $laneCc $kvNow ([int]$m.ctx)
    if ($m.vision -and -not (Test-Path $script:VisionExe)) { Toast "pictures are off: the encoder did not build. running text only" }
    # Packs are per model, not per family: two distills with different
    # vocabularies or chat templates never share a folder, and a pack is built
    # from this model's own GGUF. The tokenizer stage below does that on the
    # first start; copying another file's pack could tokenize with its pieces.
    # A missing pack folder or a missing profile file is normal, never a launch
    # error. The folder is made best effort; the engine creates the profile on
    # its first save. A read-only tree still starts, with no profile.
    $pack = Initialize-ModelPack $m
    $tok = ""
    if ($pack) { $tok = Join-Path $pack "tokenizer" }
    $profile = Get-ExpertProfilePath $m
    $cfgPath = Get-RunConfigPath $m
    # A failed write must not close the lab: say what went wrong and start
    # nothing. The model's in-memory fields are unchanged by the config builder.
    try { New-RunConfig $m $tok $profile $cfgPath }
    catch {
        Toast ("the change was not saved: " + $_.Exception.Message)
        $script:Tab = "Launchers"
        return
    }
    # A launch that would die on an unknown flag is stopped here, with the flag
    # named, instead of leaving a wall of engine usage text in the log.
    try {
        $cfg = Get-Content -LiteralPath $cfgPath -Raw | ConvertFrom-Json
        $bad = @(Get-UnknownEngineArgs @($cfg.args))
        if ($bad.Count -gt 0) {
            Toast ("this engine does not take " + ($bad -join ', ') + ": not started")
            $script:Tab = "Launchers"
            $script:Mode = "tab"
            return
        }
    } catch { }
    Trace-Launch "unknown-flag check done"
    $stages = @()
    $firstStart = $false
    if ($pack -and ((-not (Test-TokenizerPack $tok)) -or (Test-TokenizerStale $tok "$($m.gguf)"))) {
        $firstStart = $true
        $stages += @{ Kind = "proc"; Name = "tokenizer"; File = (Get-LabPython); Dir = $Root
                      Args = @("-u", (Join-Path $Root "tools/strata_tokenizer.py"), "--gguf", $m.gguf, "--out", $pack) }
    }
    $stages += @{ Kind = "server"; Name = "server"; File = (Get-LabPython); Dir = $Root
                  Args = @("-u", (Join-Path $Root "serve/server.py"), "--engine", "strata",
                           "--config", $cfgPath, "--port", "$($m.port)")
                  Port = [int]$m.port; Id = "$($m.id)" }
    $title = "Starting " + $m.title
    $mm = $m
    $post = {
        Reset-ServerCache
        # The run bar already names the model and says ready. A toast that
        # repeats it is noise; a real failure still has its own sentence.
    }.GetNewClosure()
    # The run's own log lives at <id>.log. With run logs on it is cleared at
    # launch and the run before it becomes <id>.previous.log, so the Server tab
    # and the log view read this run while the last one is still on disk. With
    # run logs off it lives in the temp run folder and is removed when the run
    # stops; the Server tab still reads it live.
    $runDir = Get-RunLogDir
    if (-not (Test-Path -LiteralPath $runDir)) { New-Item -ItemType Directory -Path $runDir -Force | Out-Null }
    $runLog = Get-RunLogFile $m.id
    try {
        if (Test-RunLogsOn) { Rotate-RunLog $runLog }
        elseif (Test-Path -LiteralPath $runLog) { Remove-Item -LiteralPath $runLog -Force }
        Set-Content -LiteralPath $runLog -Value @() -Encoding UTF8
    } catch {
        Toast ("the change was not saved: " + $_.Exception.Message)
        $script:Tab = "Launchers"
        return
    }
    Trace-Launch "tokenizer check done; Start-Task now"
    # The lane sentence, once, with the run: the Server page shows this file, so
    # the warning stays in front of the user instead of passing as a toast.
    $laneLines = @()
    if ($laneNote) { $laneLines += ("  note  sm_" + $laneCc + " " + $laneNote) }
    if ($laneKv) {
        $tag = "  note  "
        if ($laneKvWarn) { $tag = "  warn  " }
        $laneLines += ($tag + $laneKv)
    }
    if ($laneLines.Count -gt 0) {
        try { Add-Content -LiteralPath $runLog -Value $laneLines -Encoding UTF8 } catch { }
    }
    Start-Task $title $stages $post $runLog
    Trace-Launch "Start-Task returned"
    # The Server page is the load view: one plain log, from the first line the
    # engine writes to the last. There is no separate load panel to wait on.
    $script:Task.Load = @{
        Title = "$($m.title)"; Id = "$($m.id)"; Arch = (Get-ArchDisplay "$($m.arch)")
        Family = (Get-ArchDisplay "$($m.family)"); First = $firstStart
        Context = [int]$m.ctx; Started = (Get-Date)
    }
    Trace-Launch "load screen set"
    $script:LastRunId = "$($m.id)"
    $script:HeatFamInit = $false
    # The scan that answered "nothing is running" a moment ago is stale now.
    # Without this reset the Server page stays blank until the 15 s cache ages
    # out, which reads as a launch that did nothing.
    Reset-ServerCache
    $script:ReadyAt = [datetime]::MinValue
    # A launch opens the Server page at once, in its own log. The task lines
    # stand in until the server writes its first line, so the page is never
    # blank and there is no load panel to close.
    $script:Mode = "tab"
    $script:Tab = "Server"
    $script:TaskFollow = $true
    $script:TaskOff = 0
    $script:SrvOff = 0
}

# The launcher's preparation (the port check, the model header, the tokenizer
# check and the run config) can wait on the model file or on Windows itself.
# The starting frame goes up first; the preparation runs on the next turn of the
# event loop, so a slow disk never leaves the launchers page looking frozen with
# nothing on screen.
function Show-LaunchFrame($m) {
    Clear-Modal
    $now = Get-Date
    $script:Task = @{
        Title = ("Starting " + $m.title); Stages = @(@{ Kind = "prep"; Name = "checking the model" })
        Index = 0; Lines = @(); LoadLines = @(); Started = $now
        OutPos = 0; ErrPos = 0; OutFile = ""; ErrFile = ""; CodeFile = ""; Proc = $null
        Done = $false; Ok = $false; Cancelled = $false; Post = $null; PostDone = $false; KeepTail = $false
        StageStart = $now; LastRead = $now; LastHealth = [datetime]::MinValue; Ended = $null; Marks = @()
        LogFile = ""; Preparing = $true
    }
    $script:Task.Load = @{ Title = "$($m.title)"; Id = "$($m.id)"; Arch = (Get-ArchDisplay "$($m.arch)")
                           Family = (Get-ArchDisplay "$($m.family)"); First = $false; Context = [int]$m.ctx
                           Started = $now }
    $script:TaskOff = 0
    $script:TaskFollow = $true
    $script:LoadTail = $null
    # A launch is a log, not a panel: the Server page shows it from the first
    # line, the same as a run that is already up.
    $script:Mode = "tab"
    $script:Tab = "Server"
}

function Request-Launch($m) {
    if (-not $m) { return }
    if ($script:LaunchPrep) { Toast "a model is already starting"; return }
    if ($script:Task -and -not $script:Task.Done -and -not $script:Task.Preparing) { Toast "a task is running; wait for it"; return }
    Reset-LaunchTrace
    Trace-Launch "Request-Launch: $($m.id)"
    Show-LaunchFrame $m
    $script:LaunchPrep = @{ Model = $m; At = (Get-Date) }
}

# Called from the event loop, after the starting frame is on screen. The short
# age guard keeps the preparation out of the same frame as the key press, so the
# frame is painted first.
function Update-LaunchPrep {
    $lp = $script:LaunchPrep
    if (-not $lp) { return }
    if (((Get-Date) - $lp.At).TotalMilliseconds -lt 100) { return }
    # The boot's warm run takes the card first.  Hold the launch until it exits instead of waking the driver twice;
    # the load wave is already on screen and keeps moving, because this returns and the loop repaints.  A run that
    # never exits must not hold the model forever, so the hold is bounded.
    if (-not (Test-EngineWarmDone)) {
        if (((Get-Date) - $lp.At).TotalSeconds -lt 45) { return }
    }
    $script:LaunchPrep = $null
    # The page may be the Server log, a tab or the task view; what matters is
    # that this launch owns a live task.
    if (-not $script:Task -or $script:Task.Done) { return }
    Trace-Launch "launch prep start"
    try { Request-LaunchNow $lp.Model }
    catch {
        $script:Mode = "tab"
        $script:Task = $null
        Toast ("the launch could not start: " + (One-Line "$($_.Exception.Message)"))
    }
}

function Request-LaunchNow($m) {
    # A free port starts at once. A port held by the lab's own server is a swap:
    # the old model goes down, then the new one goes up, as one action with its
    # own screen. Only a program the lab did not start is refused.
    Trace-Launch "port check start"
    $busy = Test-PortHeldByLiveProcess $m.port
    Trace-Launch "port $($m.port) checked: busy=$busy"
    if ($busy) {
        $holder = Get-PortHolder $m.port
        if ($holder -and -not $holder.IsServer) {
            # Never offer to stop a program the lab did not start.
            Toast (Get-ForeignRefusal $m.port $holder)
            return
        }
        # A swap waits for the old engine to exit before it spawns the new one, and that wait used to show nothing at
        # all for up to a dozen seconds.  The load screen goes up first, with the swap's own words.
        $script:Task = @{
            Title = ("Starting " + $m.title); Stages = @(); Index = 0; Lines = @(); Started = (Get-Date)
            OutPos = 0; ErrPos = 0; OutFile = ""; ErrFile = ""; CodeFile = ""; Proc = $null
            Done = $false; Ok = $false; Cancelled = $false; Post = $null; PostDone = $false; KeepTail = $false
            StageStart = (Get-Date); LastRead = (Get-Date); LastHealth = [datetime]::MinValue; Ended = $null; Marks = @()
            LogFile = ""; Swap = $true
        }
        $script:Task.Load = @{ Title = "$($m.title)"; Id = "$($m.id)"; Arch = (Get-ArchDisplay "$($m.arch)")
                               Family = (Get-ArchDisplay "$($m.family)"); First = $false; Context = [int]$m.ctx
                               Started = (Get-Date) }
        $script:Mode = "task"
        Start-PendingSwap $m
        return    }
    Launch-Task $m
}

# One launch waiting for a port to clear. Called from the event loop at most
# twice a second, so the lab never blocks on a socket query in a key handler.
# The same update path finishes a background scan and a background stop.
# The server leaves a note when the engine refused a flag and it removed the
# flag. Apply the note to the launcher, so the same start is clean next time.
function Update-GateResults {
    $now = Get-Date
    if ($script:GateCheckedAt -and ($now - $script:GateCheckedAt).TotalSeconds -lt 2) { return }
    $script:GateCheckedAt = $now
    try {
        if ((Apply-GateResults) -gt 0) { Reload-Catalog }
    } catch { }
}

function Update-Pending {
    Update-LaunchPrep
    Update-SetupScan
    Update-StopPending
    Update-EngineRefusal
    Update-GateResults
    $p = $script:Pending
    if (-not $p) { return }
    $now = Get-Date
    if (($now - $p.LastCheck).TotalMilliseconds -lt 500) { return }
    $p.LastCheck = $now
    $model = $p.Model
    if (-not $p.Stopped) {
        $p.Stopped = $true
        if (Test-PortHeldByLiveProcess $model.port) {
            $r = Stop-Server $model.port "swap"
            if ($r -and $r.Refused -and -not $r.Pending) {
                $script:Pending = $null
                $script:Mode = "tab"
                $script:Tab = "Launchers"
                Toast $r.Message
                return
            }
        }
        Toast ("stopping the old server, then starting " + $model.title)
        return
    }
    if ($now - $p.At -gt [TimeSpan]::FromSeconds(12)) {
        $script:Pending = $null
        $script:Mode = "tab"
        $script:Tab = "Launchers"
        $h = Get-PortHolder $model.port
        $what = "the port"
        if ($h -and $h.Name) { $what = "$($h.Name) (pid $($h.Pid))" }
        Toast ("port " + $model.port + " is still held by " + $what + "; nothing was started")
        return
    }
    # The old process is gone as soon as its pid dies. A LISTEN row it left behind
    # is not a reason to wait, so the new load starts on the next check.
    if (-not (Test-PortHeldByLiveProcess $model.port)) {
        $script:Pending = $null
        Launch-Task $model
    }
}

# The wrong-card refusal from a launch is a lasting sentence, not an 8 s
# toast. It goes away when the engine it named is replaced (an activation) or a
# build starts (which clears it directly).
function Update-EngineRefusal {
    $r = $script:EngineRefusal
    if (-not $r) { return }
    if ("$($r.Engine)" -ne "$($script:Engine)") { $script:EngineRefusal = $null; return }
    if (-not $script:Toast -or "$($script:Toast.Text)" -ne "$($r.Text)") {
        Toast "$($r.Text)"
    } elseif (-not (Toast-Fresh)) {
        # Keep the one sentence on the status line without a new toast flash.
        $script:Toast = @{ Text = "$($r.Text)"; At = (Get-Date) }
    }
}

# The stop started in Stop-Server finishes here. The job reports Ok, the
# number still running and whether the port is still held; the sentence is the
# one the inline path used, with a retry when it did not finish.
function Update-StopPending {
    $sp = $script:StopPending
    if (-not $sp) { return }
    if ($sp.Work) {
        if (-not $sp.Work.Handle.IsCompleted) { return }
        $res = $null
        try {
            $arr = @($sp.Work.PS.EndInvoke($sp.Work.Handle))
            if ($arr.Count -gt 0) { $res = $arr[$arr.Count - 1] }
        } catch { }
        try { $sp.Work.PS.Dispose() } catch { }
        $sp.Work = $null
        if ($res) { $sp.Result = $res }
        else { $sp.Result = @{ Ok = $false; Refused = $false; Killed = 0; Remaining = 1; Pids = @(); Port = $sp.Port; Listener = $true; Message = "" } }
    }
    if (-not $sp.Result) { return }
    $script:StopPending = $null
    $r = $sp.Result
    $swap = ("$($sp.Reason)" -eq "swap")
    # Another program holds the port: nothing was killed, and the sentence is
    # the refusal the inline path gave at once.
    if ($r.Refused) {
        if ($swap -and $script:Pending) { $script:Pending = $null }
        if ($script:Mode -eq "unloading") { $script:Mode = "tab"; $script:Unloading = $null }
        Toast "$($r.Message)"
        return
    }
    $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
    $script:ReadyAt = [datetime]::MinValue
    if ($r.Ok) {
        if ($script:Mode -eq "unloading") { $script:Mode = "tab"; $script:Tab = "Server"; $script:Unloading = $null }
        if (Get-Command Clear-RunState -ErrorAction SilentlyContinue) { try { Clear-RunState } catch { } }
        # The server task's only job was this run. Another task (a build) is
        # left alone.
        if ($script:Task) {
            $kind = ""
            try { $kind = "$($script:Task.Stages[$script:Task.Index].Kind)" } catch { }
            if ($kind -eq "server") {
                try { $script:Task.Done = $true; $script:Task.Ok = $false; $script:Task.Cancelled = $true } catch { }
                $script:Task = $null
            }
        }
        if (-not $swap) { Toast "stopped; the model is unloaded and the card is free" }
        return
    }
    if ($swap) {
        # The swap path polls the port itself and has its own timeout sentence.
        return
    }
    if ($script:Mode -eq "unloading") { $script:Mode = "tab"; $script:Unloading = $null }
    $left = 0
    if ($r) { $left = [int]$r.Remaining }
    if ($left -gt 0) {
        Toast ("stopped some processes; " + $left + " still running; press X to try again")
    } elseif ($r -and $r.Listener) {
        Toast ("the server is gone but port " + $sp.Port + " is still held; press X to try again")
    } else {
        Toast "the stop did not finish; press X to try again"
    }
}

function Get-CmakeGenerator([string]$dir) {
    $gen = "Visual Studio 17 2022"
    $plat = "x64"
    $cache = Join-Path $dir "CMakeCache.txt"
    if (Test-Path $cache) {
        foreach ($line in Get-Content $cache) {
            if ($line -match '^CMAKE_GENERATOR:INTERNAL=(.+)$') { $gen = $Matches[1].Trim() }
            elseif ($line -match '^CMAKE_GENERATOR_PLATFORM:INTERNAL=(.*)$') { $plat = $Matches[1].Trim() }
        }
    }
    if ([string]::IsNullOrWhiteSpace($plat)) { $plat = "x64" }
    return @{ Generator = $gen; Platform = $plat }
}

function Get-VisionSource {
    foreach ($c in @((Join-Path $LabHome "src/llama.cpp"), (Join-Path $Root "third_party/llama.cpp"), (Join-Path $Root "build-hyper/_deps/strata_llamacpp-src"), (Join-Path $Root "build/_deps/strata_llamacpp-src"))) {
        if (Test-Path (Join-Path $c "tools/mtmd")) { return $c }
    }
    return ""
}

function Start-CmakeTask([string]$source, [string]$title) {
    if ($script:Task -and -not $script:Task.Done) { Toast "a task is already running"; return }
    # A build answers any wrong-card refusal on the screen.
    $script:EngineRefusal = $null
    $specs = Get-SpecsCached
    $b = Get-BuildCached
    # The plan is the only builder. A plan with a blocker writes no file and
    # starts no process.
    $plan = Get-BuildPlan $specs $b
    if ($plan.Blockers.Count -gt 0) { Toast $plan.Blockers[0]; return }
    $abs = $plan.Dir
    $win = Test-LabWindows
    # One builder, two shells. The lines below are written in the shell of the
    # OS this lab runs on; the commands inside them are the same.
    $cmdText = {
        param($arr)
        if ($win) { return (Join-Args $arr) }
        return ((@($arr) | ForEach-Object { Format-LabShellArg "$_" }) -join " ")
    }
    $lines = @()
    if ($win) { $lines += @("@echo off", "cd /d `"$Root`"", "set `"CL=`"") }
    else { $lines += @("#!/bin/sh", ("cd " + (Format-LabShellArg $Root) + " || exit 1"), "unset CL") }
    # A private Python may carry cmake and ninja from requirements.txt. Its folder
    # goes at the end of PATH, so a tool the user installed still wins.
    $venvScripts = Get-VenvScripts
    if ($venvScripts -and (Test-Path -LiteralPath $venvScripts)) {
        if ($win) { $lines += ('set "PATH=%PATH%;' + $venvScripts + '"') }
        else { $lines += ('export PATH="$PATH:' + $venvScripts + '"') }
    }
    if ($plan.NeedsVcvars) {
        # Ninja needs cl.exe and the Windows SDK in this shell. vcvars64 comes
        # from vswhere, never from a fixed path. The errorlevel is checked before
        # configure, so a missing environment stops with one readable line.
        $vcvars = Find-Vcvars64
        $lines += "echo [stage] C++ environment"
        $lines += ('call "' + $vcvars + '" >nul')
        $lines += "if %ERRORLEVEL% NEQ 0 ("
        $lines += "echo [ERROR] vcvars64.bat failed. Install the Visual Studio 2022 C++ tools, then build again."
        $lines += "exit /b 1"
        $lines += ")"
        # Ninja may sit outside PATH (the Chocolatey folder is not on PATH here),
        # so its own folder goes in front before the check.
        if ($plan.Ninja) { $lines += ('set "PATH=' + (Split-Path -Parent $plan.Ninja) + ';%PATH%"') }
        $lines += "where ninja >nul 2>&1"
        $lines += "if %ERRORLEVEL% NEQ 0 ("
        $lines += "echo [ERROR] ninja.exe was not found. Install Ninja (choco install ninja), then build again."
        $lines += "exit /b 1"
        $lines += ")"
    }
    $dep = Join-Path $abs "_deps/strata_llamacpp-src"
    $depDone = Join-Path $dep "CMakeLists.txt"
    if ($win) {
        $lines += ('if exist "' + $dep + '" if not exist "' + $depDone + '" (')
        $lines += ('attrib -r -s -h /s /d "' + $dep + '" >nul 2>&1')
        $lines += ('rd /s /q "' + $dep + '" >nul 2>&1')
        $lines += ')'
    } else {
        $lines += ('if [ -d ' + (Format-LabShellArg $dep) + ' ] && [ ! -f ' + (Format-LabShellArg $depDone) +
                   ' ]; then rm -rf ' + (Format-LabShellArg $dep) + '; fi')
    }
    # The plan holds the source root; a task started from another source tree
    # (Settings S) swaps only that argument.
    $conf = @($plan.Configure)
    if ($source -ne $Root -and $conf.Count -gt 2 -and $conf[1] -eq "-S") { $conf[2] = $source }
    # Every configure rewrites ggml\src\ggml-version.h: its content is fixed but
    # the stamp is new, and every CUDA unit includes it. So a configure turns a
    # build with no change into a 29-unit CUDA rebuild, minutes on this PC. The
    # configure therefore runs only when its command line differs from the last
    # one that succeeded; cmake --build still regenerates by itself when a
    # CMakeLists changes. The marker is written by the batch, after a success.
    $confLine = (& $cmdText $conf)
    $marker = Join-Path $abs "strata-configure.txt"
    $sameConf = $false
    if ((Test-Path -LiteralPath (Join-Path $abs "CMakeCache.txt")) -and (Test-Path -LiteralPath $marker)) {
        try { $sameConf = (((Get-Content -LiteralPath $marker -Raw) -as [string]).Trim() -eq $confLine.Trim()) } catch { $sameConf = $false }
    }
    if ($sameConf) {
        $lines += "echo [stage] configure engine"
        $lines += "echo   settings unchanged since the last configure, skipped"
    } else {
        $confTmp = Join-Path (Get-LabTemp) ("hyper-lab-conf-" + $PID + ".txt")
        Write-LabText $confTmp "$confLine"
        $lines += "echo [stage] configure engine"
        $lines += $confLine
        if ($win) {
            $lines += "if errorlevel 1 exit /b 1"
            $lines += ('copy /Y "' + $confTmp + '" "' + $marker + '" >nul')
        } else {
            $lines += "if [ `$? -ne 0 ]; then exit 1; fi"
            $lines += ("cp -f " + (Format-LabShellArg $confTmp) + " " + (Format-LabShellArg $marker))
        }
    }
    $lines += "echo [stage] build engine"
    $lines += (& $cmdText $plan.Build)
    if ($win) { $lines += "if errorlevel 1 exit /b 1" }
    else { $lines += "if [ `$? -ne 0 ]; then exit 1; fi" }
    if ($b.Vision -eq "1" -and $win) {
        $vdir = Join-Path $Root "build-vision"
        $vg = Get-CmakeGenerator $vdir
        $vconf = @("cmake", "-S", (Join-Path $Root "tools/vision"), "-B", $vdir, "-G", $vg.Generator)
        if ($vg.Generator -like "Visual Studio*") { $vconf += @("-A", $vg.Platform) }
        $vconf += @("-DCMAKE_BUILD_TYPE=Release")
        $ldir = Get-VisionSource
        if ($ldir) { $vconf += "-DLLAMA_DIR=$ldir" }
        # The pinned llama.cpp has no "inkling2v" projector. Put it in before the
        # configure; a checkout that already carries it is left alone. A refusal
        # (a different llama.cpp version) is a warning, not a failed build.
        if ($ldir) {
            $applier = Join-Path $Root "tools/vision/Add-Inkling2v.ps1"
            if (Test-Path $applier) {
                $lines += "echo [stage] add the Inkling 2 projector"
                $lines += ('powershell -NoProfile -ExecutionPolicy Bypass -File "' + $applier + '" -LlamaDir "' + $ldir +
                           '" || echo [WARN] the Inkling 2 projector was not added; pictures on Inkling will fail')
            }
        }
        $lines += "echo [stage] configure pictures"
        $lines += (Join-Args $vconf)
        $lines += "if errorlevel 1 goto novision"
        $lines += "echo [stage] build pictures"
        $lines += (Join-Args @("cmake", "--build", $vdir, "--config", "Release", "--parallel", $b.Jobs))
        $lines += "if errorlevel 1 goto novision"
        $lines += "goto endbuild"
        $lines += ":novision"
        $lines += "echo [WARN] the picture encoder did not build. The engine is still installed."
        $lines += ":endbuild"
    }
    $lines += "echo [stage] install engine"
    $depSrc = Join-Path $abs "_deps/strata_llamacpp-src"
    $srcCache = Join-Path $LabHome "src/llama.cpp"
    if ($srcCache -and $depSrc) {
        if ($win) {
            $lines += ('if not exist "' + $srcCache + '\ggml\CMakeLists.txt" if exist "' + $depSrc + '\ggml\CMakeLists.txt" xcopy /E /I /Q /Y "' + $depSrc + '" "' + $srcCache + '" >nul')
        } else {
            $ggmlSrc = Join-Path $srcCache "ggml/CMakeLists.txt"
            $ggmlDep = Join-Path $depSrc "ggml/CMakeLists.txt"
            $lines += ('if [ ! -f ' + (Format-LabShellArg $ggmlSrc) + ' ] && [ -f ' + (Format-LabShellArg $ggmlDep) +
                       ' ]; then mkdir -p ' + (Format-LabShellArg $srcCache) + ' && cp -R ' +
                       (Format-LabShellArg $depSrc) + '/. ' + (Format-LabShellArg $srcCache) + '/; fi')
        }
    }
    if ($win) { $lines += "exit /b 0" } else { $lines += "exit 0" }
    $bat = Join-Path (Get-LabTemp) ("hyper-lab-build-" + $PID + $(if ($win) { ".bat" } else { ".sh" }))
    if ($win) { Write-LabBatch $bat $lines }
    else { [IO.File]::WriteAllText($bat, (($lines -join "`n") + "`n"), (New-Object Text.UTF8Encoding $false)) }

    if (-not (Test-Path $Logs)) { New-Item -ItemType Directory -Path $Logs -Force | Out-Null }
    $buildLog = Join-Path $Logs ("build-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".log")
    $installWhere = "$($plan.InstallPath)"
    if (@($plan.SideFiles).Count -gt 0) { $installWhere = (@($plan.SideFiles | ForEach-Object { "$($_.Path)" }) -join "; ") }
    $head = @(
        ("HyperStrata build " + (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")),
        ("source " + $source),
        ("folder " + $abs),
        ("arch " + $plan.Arch + "  generator " + $plan.Generator + "  SM60 " + $plan.Sm60),
        ("toolkit " + $(if ($plan.Toolkit) { "CUDA " + $plan.Toolkit.Version + " at " + $plan.Toolkit.Path } else { "none resolved" })),
        ("install " + $plan.InstallMode + " " + $installWhere),
        ""
    )
    Set-Content -LiteralPath $buildLog -Value $head -Encoding UTF8

    $started = Get-Date
    $post = {
        $src = $null
        if (Test-Path $plan.Exe) { $src = $plan.Exe } elseif (Test-Path $plan.ExeAlt) { $src = $plan.ExeAlt }
        if ($src) {
            if ("$($plan.InstallMode)" -eq "for-card") {
                # A build for another card never replaces this PC's engine.
                $made = @()
                $names = @()
                foreach ($entry in @($plan.SideFiles)) {
                    $dest = "$($entry.Path)"
                    $dd = Split-Path -Parent $dest
                    if ($dd) { New-Item -ItemType Directory -Path $dd -Force | Out-Null }
                    Copy-Item $src $dest -Force
                    Set-LabExecutable $dest
                    Copy-EngineSideDlls (Split-Path -Parent $src) $dd
                    try { [void](Add-EngineRow $dest "chosen-cards" @("$($entry.Arch)") "") } catch { }
                    $made += $dest
                    $an = Get-CardArchName "$($entry.Arch)"
                    if ($an) { $names += ("arch " + $entry.Arch + " (" + $an + ")") }
                    else { $names += ("arch " + $entry.Arch) }
                }
                if ($made.Count -eq 1) {
                    $rel = $made[0]
                    if ($rel.StartsWith($Root)) { $rel = $rel.Substring($Root.Length).TrimStart([char]'\') }
                    Toast ("engine saved for " + $names[0] + " at " + $rel + "; this PC's engine is unchanged")
                } elseif ($made.Count -gt 1) {
                    $plain = @($plan.SideFiles | ForEach-Object { "$($_.Arch)" })
                    Toast ("engines saved for arch " + ($plain -join ", ") + " at build\; this PC's engine is unchanged")
                }
            } else {
                New-Item -ItemType Directory -Path (Split-Path -Parent $EngineOut) -Force | Out-Null
                # Keep the engine this build replaces, Get-EngineKeep at most.
                # A backup that cannot be made is a line in the build log, not a
                # failed build.
                [void](Backup-InstalledEngine $EngineOut $buildLog)
                Copy-Item $src $EngineOut -Force
                Set-LabExecutable $EngineOut
                Copy-EngineSideDlls (Split-Path -Parent $src) (Split-Path -Parent $EngineOut)
                Set-EngineInstalled $EngineOut
                try { [void](Add-EngineRow $EngineOut "this-pc" @($plan.ArchList) "") } catch { }
            }
            try { [void](Prune-EngineRows) } catch { }
        }
        if ($b.Vision -eq "1" -and (Test-LabWindows)) {
            foreach ($c in @((Join-Path $Root "build-vision/bin/Release/strata-vision.exe"), (Join-Path $Root "build-vision/bin/strata-vision.exe"))) {
                if (Test-Path $c) {
                    $fresh = ((Get-Item $c).LastWriteTime -ge $started)
                    if ($fresh -or -not (Test-Path $VisionExe)) {
                        Copy-Item $c $VisionExe -Force
                        Set-VisionInstalled $VisionExe
                    }
                    break
                }
            }
        }
    }.GetNewClosure()
    $installed = $post
    $post = {
        & $installed
    }.GetNewClosure()
    Start-Task $title @(@{ Kind = "proc"; Name = "cmake"; File = $(if ($win) { "cmd.exe" } else { "/bin/sh" });
        Args = $(if ($win) { @("/c", $bat) } else { @($bat) }); Dir = $Root }) $post $buildLog
    # A finished build reports in the status line and leaves the user on the
    # page they are on. It never moves the page to Setup.
    if ($script:Task) { $script:Task.Build = $true }
}
