# HyperStrata lab - long-running work with streamed output and Esc cancel.

function Join-Args($a) {
    $parts = @()
    foreach ($x in $a) {
        $s = "$x"
        if ($s -match '[\s"]') { $s = '"' + ($s -replace '"', '\"') + '"' }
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
    foreach ($line in $new) { $t.Lines += $line }
    if ($t.Lines.Count -gt 2000) { $t.Lines = @($t.Lines | Select-Object -Last 2000) }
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
    $t.OutFile = Join-Path $env:TEMP ("hyper-lab-$tag.out")
    $t.ErrFile = Join-Path $env:TEMP ("hyper-lab-$tag.err")
    if ($script:RunTap) {
        $script:RunTap.Out = $t.OutFile; $script:RunTap.OutPos = 0; $script:RunTap.OutRest = ""
        $script:RunTap.Err = $t.ErrFile; $script:RunTap.ErrPos = 0; $script:RunTap.ErrRest = ""
    }
    $t.CodeFile = Join-Path $env:TEMP ("hyper-lab-$tag.code")
    $runBat = Join-Path $env:TEMP ("hyper-lab-$tag.run.bat")
    $t.OutPos = 0
    $t.ErrPos = 0
    Remove-Item $t.OutFile, $t.ErrFile, $t.CodeFile, $runBat -ErrorAction SilentlyContinue

    # Start-Process does not give a reliable exit code when output is redirected.
    # A small batch wrapper runs the stage and writes the code to a file.
    $exe = "$($s.File)"
    if ($exe -match '[\s"]') { $exe = '"' + $exe + '"' }
    $cmdLine = ($exe + " " + (Join-Args $s.Args)).TrimEnd()
    $batLines = @(
        "@echo off",
        ("cd /d `"" + $s.Dir + "`"")
    )
    if ($s.Env) {
        foreach ($k in @($s.Env.Keys)) { $batLines += ("set `"" + $k + "=" + $s.Env[$k] + "`"") }
    }
    $batLines += @(
        $cmdLine,
        ("echo %errorlevel% > `"" + $t.CodeFile + "`"")
    )
    Set-Content -Path $runBat -Value $batLines -Encoding ASCII
    $argLine = '/c "' + $runBat + '"'
    $t.StageStart = Get-Date
    $t.Proc = $null
    try {
        $t.Proc = Start-Process -FilePath "cmd.exe" -ArgumentList $argLine -WorkingDirectory $s.Dir `
            -RedirectStandardOutput $t.OutFile -RedirectStandardError $t.ErrFile `
            -WindowStyle Hidden -PassThru
    } catch {
        $t.Lines += ("cannot start " + $s.File + ": " + $_.Exception.Message)
        Finish-Task $false
    }
}

function Start-Task([string]$title, [object[]]$stages, [scriptblock]$post, [string]$logFile = "") {
    $script:Task = @{
        Title = $title; Stages = @($stages); Index = 0; Lines = @(); Started = (Get-Date)
        OutPos = 0; ErrPos = 0; OutFile = ""; ErrFile = ""; CodeFile = ""; Proc = $null
        Done = $false; Ok = $false; Cancelled = $false; Post = $post; PostDone = $false; KeepTail = $false
        StageStart = (Get-Date); LastRead = (Get-Date); LastHealth = [datetime]::MinValue
        LogFile = $logFile
    }
    $script:TaskOff = 0
    $script:TaskFollow = $true
    $script:Toast = $null
    $script:Mode = "task"
    $script:RunTail = @{ File = ""; Len = [long]0; Rest = ""; Lines = @() }
    $script:RunTailAt = [datetime]::MinValue
    $script:RunTap = @{ Out = ""; OutPos = 0; OutRest = ""; Err = ""; ErrPos = 0; ErrRest = ""; Log = "$logFile" }
    Start-Stage
}

function Finish-Task([bool]$ok) {
    $t = $script:Task
    if (-not $t -or $t.Done) { return }
    Read-TaskOut
    $t.Done = $true
    $t.Ok = $ok
    if (-not $ok -and $t.Proc -and -not $t.Proc.HasExited) {
        try { & taskkill /PID $t.Proc.Id /T /F 2>$null | Out-Null } catch { }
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
}

function Kill-Task {
    $t = $script:Task
    if (-not $t -or $t.Done) { return }
    if ($t.Proc -and -not $t.Proc.HasExited) {
        & taskkill /PID $t.Proc.Id /T /F 2>$null | Out-Null
    }
    $t.Cancelled = $true
    Finish-Task $false
}

function Update-Task {
    $t = $script:Task
    if (-not $t) { return }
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

function Launch-Task($m) {
    if (-not (Test-Path $script:Engine)) { Toast "no engine yet: build it first"; $script:Tab = "Build"; return }
    $problem = Get-ModelProblem $m
    if ($problem) { Toast $problem; return }
    if ($m.vision -and -not (Test-Path $script:VisionExe)) { Toast "pictures are off: the encoder did not build. running text only" }
    $pack = Join-Path $Packs $m.family
    if (-not (Test-Path $pack)) { New-Item -ItemType Directory -Path $pack -Force | Out-Null }
    $tok = Join-Path $pack "tokenizer"
    $profile = Join-Path $pack "expert-profile.txt"
    $cfgPath = Get-RunConfigPath $m
    New-RunConfig $m $tok $profile $cfgPath
    # A launch that would die on an unknown flag is stopped here, with the flag
    # named, instead of leaving a wall of engine usage text in the log.
    try {
        $cfg = Get-Content -LiteralPath $cfgPath -Raw | ConvertFrom-Json
        $bad = @(Get-UnknownEngineArgs @($cfg.args))
        if ($bad.Count -gt 0) {
            Toast ("this engine does not take " + ($bad -join ', ') + ": not started")
            $script:Tab = "Launchers"
            return
        }
    } catch { }
    $stages = @()
    if (-not (Test-TokenizerPack $tok)) {
        $stages += @{ Kind = "proc"; Name = "tokenizer"; File = "python"; Dir = $Root
                      Args = @("-u", (Join-Path $Root "tools\strata_tokenizer.py"), "--gguf", $m.gguf, "--out", $pack) }
    }
    $stages += @{ Kind = "server"; Name = "server"; File = "python"; Dir = $Root
                  Args = @("-u", (Join-Path $Root "serve\server.py"), "--engine", "strata",
                           "--config", $cfgPath, "--port", "$($m.port)", "--open")
                  Env = @{ STRATA_REQUEST_LINES = "1" }
                  Port = [int]$m.port }
    $title = "Starting " + $m.title
    $mm = $m
    $post = {
        $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
        Toast ("running: " + $mm.title)
    }.GetNewClosure()
    # The run's own log lives at <id>.log, cleared at launch, so the Server tab
    # and the log view read this run and nothing older.
    if (-not (Test-Path -LiteralPath $Logs)) { New-Item -ItemType Directory -Path $Logs -Force | Out-Null }
    $runLog = Join-Path $Logs ($m.id + ".log")
    Set-Content -LiteralPath $runLog -Value @() -Encoding UTF8
    Start-Task $title $stages $post $runLog
}

function Request-Launch($m) {
    $busy = Get-PortState $m.port
    if ($busy) {
        $mm = $m
        $act = {
            [void](Stop-Server $mm.port)
            Start-Sleep -Seconds 2
            Launch-Task $mm
        }.GetNewClosure()
        $script:Confirm = @{ Text = ("port " + $m.port + " is in use. stop it and start " + $m.title + "?"); Yes = $act }
        return
    }
    Launch-Task $m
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
    foreach ($c in @((Join-Path $LabHome "src\llama.cpp"), (Join-Path $Root "third_party\llama.cpp"), (Join-Path $Root "build-hyper\_deps\strata_llamacpp-src"), (Join-Path $Root "build\_deps\strata_llamacpp-src"))) {
        if (Test-Path (Join-Path $c "tools\mtmd")) { return $c }
    }
    return ""
}

function Start-CmakeTask([string]$source, [string]$title) {
    if ($script:Task -and -not $script:Task.Done) { Toast "a task is already running"; return }
    $specs = Get-SpecsCached
    $b = Get-BuildCached
    $blockers = @(Get-BuildBlockers $specs)
    if ($blockers.Count -gt 0) { Toast $blockers[0]; return }
    $ba = Get-BuildArgs $b
    $eg = Get-CmakeGenerator $ba.Dir
    $lines = @("@echo off", "cd /d `"$Root`"", "set `"CL=`"")
    $dep = Join-Path $ba.Dir "_deps\strata_llamacpp-src"
    $depDone = Join-Path $dep "CMakeLists.txt"
    $lines += ('if exist "' + $dep + '" if not exist "' + $depDone + '" (')
    $lines += ('attrib -r -s -h /s /d "' + $dep + '" >nul 2>&1')
    $lines += ('rd /s /q "' + $dep + '" >nul 2>&1')
    $lines += ')'
    $conf = @("cmake", "-S", $source, "-B", $ba.Dir, "-G", $eg.Generator)
    if ($eg.Generator -like "Visual Studio*") { $conf += @("-A", $eg.Platform) }
    $conf += @("-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON",
               "-DGGML_NATIVE=ON", "-DSTRATA_PORTABLE=OFF",
               "-DCMAKE_CUDA_ARCHITECTURES=$($b.Arch)")
    # A source tree kept beside the lab means a clean build never downloads the
    # pinned llama.cpp again.
    $srcCache = Join-Path $LabHome "src\llama.cpp"
    if (Test-Path (Join-Path $srcCache "ggml\CMakeLists.txt")) {
        $conf += "-DFETCHCONTENT_SOURCE_DIR_STRATA_LLAMACPP=$srcCache"
    }
    $lines += "echo [stage] configure engine"
    $lines += (Join-Args $conf)
    $lines += "if errorlevel 1 exit /b 1"
    $lines += "echo [stage] build engine"
    $lines += (Join-Args @("cmake", "--build", $ba.Dir, "--config", "Release", "--target", "hyper", "--parallel", $b.Jobs))
    $lines += "if errorlevel 1 exit /b 1"
    if ($b.Vision -eq "1") {
        $vdir = Join-Path $Root "build-vision"
        $vg = Get-CmakeGenerator $vdir
        $vconf = @("cmake", "-S", (Join-Path $Root "tools\vision"), "-B", $vdir, "-G", $vg.Generator)
        if ($vg.Generator -like "Visual Studio*") { $vconf += @("-A", $vg.Platform) }
        $vconf += @("-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_PORTABLE=OFF")
        $ldir = Get-VisionSource
        if ($ldir) { $vconf += "-DLLAMA_DIR=$ldir" }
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
    $depSrc = Join-Path $ba.Dir "_deps\strata_llamacpp-src"
    if ($srcCache -and $depSrc) {
        $lines += ('if not exist "' + $srcCache + '\ggml\CMakeLists.txt" if exist "' + $depSrc + '\ggml\CMakeLists.txt" xcopy /E /I /Q /Y "' + $depSrc + '" "' + $srcCache + '" >nul')
    }
    $lines += "exit /b 0"
    $bat = Join-Path $env:TEMP ("hyper-lab-build-" + $PID + ".bat")
    Set-Content -Path $bat -Value $lines -Encoding ASCII

    if (-not (Test-Path $Logs)) { New-Item -ItemType Directory -Path $Logs -Force | Out-Null }
    $buildLog = Join-Path $Logs ("build-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".log")
    $head = @(
        ("HyperStrata build " + (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")),
        ("source " + $source),
        ("folder " + $ba.Dir),
        ("generator " + $eg.Generator + " " + $eg.Platform),
        ""
    )
    Set-Content -LiteralPath $buildLog -Value $head -Encoding UTF8

    $started = Get-Date
    $post = {
        $src = $null
        if (Test-Path $ba.Exe) { $src = $ba.Exe } elseif (Test-Path $ba.ExeAlt) { $src = $ba.ExeAlt }
        if ($src) {
            New-Item -ItemType Directory -Path (Split-Path -Parent $EngineOut) -Force | Out-Null
            Copy-Item $src $EngineOut -Force
            $script:Engine = $EngineOut
            $script:Toast = @{ Text = ("engine: " + $EngineOut); At = (Get-Date) }
        }
        if ($b.Vision -eq "1") {
            foreach ($c in @((Join-Path $Root "build-vision\bin\Release\strata-vision.exe"), (Join-Path $Root "build-vision\bin\strata-vision.exe"))) {
                if (Test-Path $c) {
                    $fresh = ((Get-Item $c).LastWriteTime -ge $started)
                    if ($fresh -or -not (Test-Path $VisionExe)) {
                        Copy-Item $c $VisionExe -Force
                        $script:VisionExe = $VisionExe
                    }
                    break
                }
            }
        }
    }.GetNewClosure()
    $installed = $post
    $post = {
        & $installed
        $ready = 0
        foreach ($m in @($script:Cat.models)) { if ($m.gguf -and (Test-Path -LiteralPath $m.gguf)) { $ready++ } }
        if ($ready -eq 0) { Start-Setup }
    }.GetNewClosure()
    Start-Task $title @(@{ Kind = "proc"; Name = "cmake"; File = "cmd.exe"; Args = @("/c", $bat); Dir = $Root }) $post $buildLog
}
