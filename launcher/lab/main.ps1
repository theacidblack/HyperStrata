# HyperStrata lab - startup state, event loop and tests.

function Load-All {
    $script:Cat = Get-Catalog
    $script:ReadyAt = [datetime]::MinValue
    $script:LogsAt = [datetime]::MinValue
    $script:UpdAt = [datetime]::MinValue
    $script:CatalogForBoot = $script:Cat
    $script:Lay = Get-Layout
    $set = Get-LabSettings
    $script:CoreMode = "$($set.Mode)"
    $script:CoreSel = @($set.Cores)
    $script:ThreadSel = @($set.Threads)
    $script:CoreSource = "$($set.Source)"
}

# --- Stall evidence ---------------------------------------------------------
# A timed step costs one Stopwatch. When it takes 1500 ms or more it writes one
# line to logs\lab-slow.log. The file keeps 200 lines. It never blocks, never
# repaints and is not a screen or a flag.
#
# The status row shows the words in this table, not the internal name. A name
# the table does not hold is shown as it is.
$script:WorkWords = @{
    "Update-Pending" = "checking the lab"
    "Update-Live"    = "reading the server"
    "Update-Task"    = "reading the task"
    "Read-RunTap"    = "reading the run"
    "Update-RunTail" = "reading the log"
    "Get-Screen"     = "drawing the page"
    "Paint"          = "drawing the page"
}
function Add-LabSlowLog([string]$what, [long]$ms) {
    try {
        $file = $script:LabSlowPath
        if (-not $file) { $file = Join-Path (Join-Path $LabHome "logs") "lab-slow.log" }
        $dir = Split-Path -Parent $file
        if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
        $line = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss") + " " + $what + " " + $ms
        Add-Content -LiteralPath $file -Value $line -Encoding UTF8
        $rows = @(Get-Content -LiteralPath $file -ErrorAction Stop)
        if ($rows.Count -gt 200) { Set-Content -LiteralPath $file -Value @($rows | Select-Object -Last 200) -Encoding UTF8 }
    } catch { }
}

function Invoke-LabTimed([string]$what, [scriptblock]$block) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $armed = $false
    if ($script:StatusTimer -and -not (Toast-Fresh)) {
        # The timer is armed for every timed step; it draws nothing until the
        # step passes one second. A fresh toast owns the row, so it is skipped.
        try {
            $w = 100; $h = 44
            if ($script:Lay) { $w = [int]$script:Lay.W; $h = [int]$script:Lay.H }
            $script:WorkStatus = @{ Name = $what; At = (Get-Date) }
            # Words on the row, never a function name: the log keeps the real
            # name, the user reads what the lab is doing. "working: Update-Pending"
            # read as an update check and meant nothing.
            $word = "$($script:WorkWords[$what])"
            if (-not $word) { $word = $what }
            [Lab32.StatusTimer]::Begin($word, [Diagnostics.Stopwatch]::GetTimestamp(), $w, $h)
            $armed = $true
        } catch { $script:WorkStatus = $null }
    }
    try { return (& $block) }
    finally {
        $sw.Stop()
        if ($armed) {
            try { [Lab32.StatusTimer]::End() } catch { }
            $script:WorkStatus = $null
        }
        if ($sw.ElapsedMilliseconds -ge 1500) { Add-LabSlowLog $what $sw.ElapsedMilliseconds }
    }
}

function Show-App {
    $redirected = [Console]::IsInputRedirected
    if ($redirected -or -not $script:Ansi) {
        $lay = Get-Layout
        Paint $lay (Get-Screen $lay)
        return
    }
    $needSetup = $false
    $ready = 0
    foreach ($m in @($script:Cat.models)) { if ($m.gguf -and (Test-Path -LiteralPath $m.gguf)) { $ready++ } }
    if ($ready -eq 0) { $needSetup = $true }
    # Warm the CUDA driver and cuBLAS before the boot animation, so the wake runs under it and is done by the time
    # the launcher list is up.  The first model of a Windows session otherwise pays for it on the first Enter, which
    # no per-model work explains.
    if (-not [Console]::IsInputRedirected) { Start-EngineWarm }
    # The boot show is the first thing on the window: it paints before the slow
    # reads, so a boot never looks like an empty console. The reads then land
    # behind it, and the first page and the first launch do not stall on a CIM
    # query or an engine header read.
    if (-not $script:FirstRun) { Start-Boot }
    try { [void](Get-SpecsCached) } catch { }
    try { [void](Get-ServerInfoCached) } catch { }
    try { [void](Get-ReadyMap) } catch { }
    try { [void](Get-EngineFlags) } catch { }
    # The private Python is needed by the server on every page, so it is asked
    # for once, before anything runs, even in a lab that is already set up.
    $needVenv = Test-NeedsVenvStep
    # The engine is the prerequisite; launchers are the destination. Setup is a
    # step inside that, never the place an installed lab opens on.
    if (-not (Test-Path $script:Engine)) {
        $script:Tab = "Build"
        Start-Onboard
        if ($needVenv) { $script:Onboard.Step = "python" }
    } elseif ($needVenv) {
        Start-Onboard
        $script:Onboard.Only = $true
        $script:Onboard.Step = "python"
    } elseif ($script:FirstRun -and $needSetup) {
        Start-Onboard
    } elseif ($needSetup) {
        # Engine built, nothing runnable yet: the Models tab is where a folder
        # becomes launchers.
        $script:Tab = "Models"
    } else {
        $script:Tab = "Launchers"
    }
    Invoke-EventLoop
}

# The event loop is separate from Show-App so a test can drive it with a fake
# key list and a captured console. TestKeys = $null means the real console.
function Invoke-EventLoop {
    param(
        [object[]]$TestKeys = $null,
        [int]$MaxLoops = 0,
        [int]$BudgetMs = 0
    )
    $test = ($null -ne $TestKeys)
    $keys = @()
    if ($test) { $keys = @($TestKeys) }
    $keyIndex = 0
    $budget = [Diagnostics.Stopwatch]::StartNew()
    $ctrlPrev = Get-LabTreatCtrlC
    $ctrlSaved = $true
    if ($null -eq $ctrlPrev) { $ctrlSaved = $false }
    Set-LabTreatCtrlC $true
    $lastPaint = [DateTime]::MinValue
    $lastLive = [DateTime]::MinValue
    $lastW = 0
    $lastH = 0
    $script:LoopIterations = 0
    if (-not $test) {
        [void](Install-LabCancelHandler)
        Start-LabStatusTimer
        try { Write-LabRaw "$script:E[?25l" } catch { }
    }
    try {
        while (-not $script:Quit) {
            if ($BudgetMs -gt 0 -and $budget.ElapsedMilliseconds -ge $BudgetMs) { break }
            if ($MaxLoops -gt 0 -and $script:LoopIterations -ge $MaxLoops) { break }
            $script:LoopIterations = 1 + [int]$script:LoopIterations
            $keyed = $false
            $k = $null

            # Backstop: the console host reset TreatControlCAsInput and raised
            # CancelKeyPress. The handler cancelled it; raise the same question.
            if (Test-LabCancelRequested) {
                Clear-LabCancelRequested
                Request-CtrlC
                $keyed = $true
            }

            # A task in the background still owns the log and the phase, so it
            # keeps the fast tick even when its page is not the one on screen.
            $busy = ($script:Mode -eq "task") -or ($script:Mode -eq "unloading") -or ($null -ne $script:Task -and -not $script:Task.Done)
            if (-not $test -and -not $busy) {
                try { $busy = [bool](Get-ServerInfoCached).Running } catch { $busy = $false }
            }

            if ($test) {
                if ($keyIndex -ge $keys.Count) { break }
                $k = $keys[$keyIndex]
                $keyIndex++
            } else {
                $deadline = (Get-Date).AddMilliseconds(20)
                while ((Get-Date) -lt $deadline) {
                    if ([Console]::KeyAvailable) {
                        $k = [Console]::ReadKey($true)
                        break
                    }
                    Start-Sleep -Milliseconds 3
                }
            }

            if ($null -ne $k) {
                $ctrlC = (($k.Key -eq [ConsoleKey]::C) -and (($k.Modifiers -band [ConsoleModifiers]::Control) -ne 0))
                if ($ctrlC) {
                    Request-CtrlC
                } else {
                    # A failing key handler is one line in the error log and a
                    # toast. The loop stays alive with its input state restored.
                    $beforeEdit = $script:Edit
                    $beforeConfirm = $script:Confirm
                    try {
                        Handle-Key $k
                    } catch {
                        $log = ""
                        try { $log = Write-LabErrorLog $_ } catch { }
                        $script:Edit = $beforeEdit
                        $script:Confirm = $beforeConfirm
                        try {
                            $text = "key action failed: " + (One-Line "$($_.Exception.Message)")
                            if ($log) { $text += " (detail: " + $log + ")" }
                            Toast $text
                        } catch { }
                    }
                }
                $keyed = $true
            }

            $now = Get-Date
            # A resize is detected at once, not at the next idle tick. A failed
            # read means the size is changing; force a full paint.
            $t = $null
            try { $t = Get-Term } catch { $script:TermError = $true }
            if ($null -eq $t) {
                if ($script:Lay) { $t = @{ W = $script:Lay.W; H = $script:Lay.H } }
                else { $t = @{ W = 100; H = 44 } }
            }
            $resized = ($t.W -ne $lastW -or $t.H -ne $lastH)
            if ($script:TermError) { $script:TermError = $false; $resized = $true }
            if ($resized) { $lastW = $t.W; $lastH = $t.H; $script:Prev = @(); $script:PrevW = 0; $script:PrevH = 0 }
            $tick = 250
            if (-not $busy) { $tick = 1000 }
            # A live task runs its spinner and its elapsed clock at 6 frames a
            # second. That is smooth and costs one screen build per frame.
            if ($script:Task -and -not $script:Task.Done) { $tick = 160 }
            $need = $keyed -or $resized -or (($now - $lastPaint).TotalMilliseconds -ge $tick)

            if ($need) {
                $stepErr = $null
                try {
                    [void](Invoke-LabTimed "Update-Pending" { Update-Pending })
                    if (-not $test) {
                        if ($busy -or $keyed) {
                            [void](Invoke-LabTimed "Update-Live" { Update-Live })
                            [void](Invoke-LabTimed "Update-Task" { Update-Task })
                            [void](Invoke-LabTimed "Read-RunTap" { Read-RunTap })
                            [void](Invoke-LabTimed "Update-RunTail" { Update-RunTail })
                        } elseif (($now - $lastLive).TotalMilliseconds -ge 1000) {
                            [void](Invoke-LabTimed "Update-Live" { Update-Live })
                            [void](Invoke-LabTimed "Update-Task" { Update-Task })
                            [void](Invoke-LabTimed "Read-RunTap" { Read-RunTap })
                            [void](Invoke-LabTimed "Update-RunTail" { Update-RunTail })
                        }
                    }
                    $lastLive = Get-Date
                    $lay = Get-Layout
                    $script:Lay = $lay
                    $view = Invoke-LabTimed "Get-Screen" { Get-Screen $lay }
                    [void](Invoke-LabTimed "Paint" { Paint $lay $view })
                    $lastPaint = Get-Date
                } catch {
                    $stepErr = $_
                }
                if ($stepErr) {
                    $log = ""
                    try { $log = Write-LabErrorLog $stepErr } catch { }
                    try {
                        $text = "screen error: " + (One-Line "$($stepErr.Exception.Message)")
                        if ($log) { $text += " (detail: " + $log + ")" }
                        Toast $text
                    } catch { }
                    $script:Prev = @()
                    $script:PrevW = 0
                    $script:PrevH = 0
                    try {
                        $lay2 = Get-Layout
                        Paint-ErrorFrame $lay2 $stepErr
                    } catch { }
                    $lastPaint = Get-Date
                }
            }
        }
    } finally {
        if (-not $test) { try { Write-LabRaw "$script:E[?25h$script:E[0m" } catch { } }
        Remove-LabCancelHandler
        if ($ctrlSaved) { Set-LabTreatCtrlC ([bool]$ctrlPrev) } else { Set-LabTreatCtrlC $false }
    }
}

# ---------------------------------------------------------------------------
# Interaction fuzz. -FuzzTest runs this. It drives the real key handlers and
# the real screens through 1000 seeded workflows and checks every frame. The
# process-side actions are stubbed: no server, no build, no dialog, no process.
# Every state the Server page can show is exercised, so the one state model is
# tested in all of them.
# ---------------------------------------------------------------------------
function Show-FuzzTest([int]$Seeds = 1000, [int]$Steps = 12) {
    $script:Ansi = $true
    $wasW = $script:ForceW; $wasH = $script:ForceH

    # --- stubs: nothing here may start a process, open a dialog or touch the
    # owner's folder. Every stub is a script-scope function, so a screen that
    # calls it by name gets the stub.
    $script:FuzzServer = @{ Running = $false; Loaded = $null; Model = ""; Port = $null; Id = ""; Start = "" }
    Set-Item function:script:Get-ServerInfoCached -Value {
        return $script:FuzzServer
    }
    Set-Item function:script:Get-ReadyMap -Value {
        $m = @{}
        foreach ($x in @($script:Cat.models)) { if ($x.gguf) { $m["$($x.id)"] = $true } }
        return $m
    }
    Set-Item function:script:Get-PortState -Value { param($p) return $false }
    Set-Item function:script:Get-PortHolder -Value { param($p) return $null }
    Set-Item function:script:Stop-Server -Value { param($p) return @{ Ok = $true; Refused = $false; Killed = 1; Remaining = 0 } }
    Set-Item function:script:Start-Stage -Value { }
    Set-Item function:script:Request-Build -Value { }
    Set-Item function:script:Request-CleanBuild -Value { }
    Set-Item function:script:Update-EnginePath -Value { param($p) return $false }
    Set-Item function:script:Request-EngineBuild -Value { param($p) return $false }
    Set-Item function:script:Request-Migrate -Value { param($p) return $false }
    Set-Item function:script:Select-FileDialog -Value { param($s, $f, $t) return "" }
    Set-Item function:script:Select-FolderDialog -Value { param($s) return @{ Ok = $false; Path = "" } }
    Set-Item function:script:Select-UpdatePath -Value { return "" }
    Set-Item function:script:Start-Process -Value { param([Parameter(ValueFromRemainingArguments = $true)]$a) return $null }

    $sizes = @(@(54, 14), @(60, 18), @(80, 24), @(96, 30), @(120, 40), @(160, 50))
    $keys = @(
        "TAB", "SHIFT+TAB", "W", "S", "A", "D", "UP", "DOWN", "LEFT", "RIGHT",
        "PGUP", "PGDN", "HOME", "END", "ENTER", "ESC", "BACK", "DEL", "?", "Y", "N",
        "Q", "X", "B", "C", "E", "F", "G", "H", "L", "M", "O", "P", "R", "T", "V",
        "1", "2", "3", "4", "5"
    )
    # Six server states, one per seed, so every state is hit many times. The
    # model and arch labels come from the first arch row.
    $fz = @(Get-ArchTable)[0]
    $fzArch = "$(@($fz.Archs)[0])"
    $fzModel = "$($fz.Name)" + "-35B-A3B"
    $states = @(
        @{ Running = $false; Loaded = $null; Model = ""; Port = $null; Id = ""; Start = ""; Live = $null; Phase = "" },
        @{ Running = $true; Loaded = $null; Model = $fzModel; Port = 8080; Id = $fzArch; Start = "1"; Live = @{ live = @{ state = "unloaded" } }; Phase = "loading" },
        @{ Running = $true; Loaded = $true; Model = $fzModel; Port = 8080; Id = $fzArch; Start = "2"; Live = @{ live = @{ state = "idle" } }; Phase = "ready" },
        @{ Running = $true; Loaded = $true; Model = $fzModel; Port = 8080; Id = $fzArch; Start = "3"; Live = @{ live = @{ state = "reading"; phase = $null } }; Phase = "prefill" },
        @{ Running = $true; Loaded = $true; Model = $fzModel; Port = 8080; Id = $fzArch; Start = "4"; Live = @{ live = @{ state = "generating"; phase = "answering" } }; Phase = "answering" },
        @{ Running = $true; Loaded = $false; Model = $fzModel; Port = 8080; Id = $fzArch; Start = "5"; Live = $null; Phase = "error" }
    )
    $feed = @(
        "  read     24,742 /  25,577     1.0 s      - tok/s",
        "  read     25,394 /  25,577     2.0 s  608.0 tok/s",
        "  think        43 /  12,288     3.0 s   60.1 tok/s   max 16,384",
        "  answer      196 /  16,384     5.0 s   70.9 tok/s",
        "  done        452               9.0 s   70.2 tok/s   cache 61.9%",
        "  req      25,577    24,091  2,437 ms  609.7 tok/s   70.2 tok/s"
    )
    $script:FuzzLog = Join-Path $script:Logs "fuzz.log"
    try { New-Item -ItemType Directory -Path $script:Logs -Force | Out-Null; Set-Content -LiteralPath $script:FuzzLog -Value $feed -Encoding UTF8 } catch { }
    Set-Item function:script:Get-RunLogPath -Value { param($info) return $script:FuzzLog }

    $rng = New-Object System.Random 8675309
    $bad = New-Object System.Collections.ArrayList
    $seen = @{}
    $frames = 0
    $actions = 0
    $stuck = 0

    for ($seed = 1; $seed -le $Seeds; $seed++) {
        # Reset everything a user can leave behind.
        $script:Mode = "tab"; $script:Tab = "Launchers"; $script:Confirm = $null; $script:Edit = $null
        $script:HelpOpen = $false; $script:Task = $null; $script:Picker = $null; $script:EnginePick = $false
        $script:CorePick = $false; $script:Onboard = $null; $script:Setup = $null; $script:Quit = $false
        $script:Toast = $null; $script:DashSel = 0; $script:ModelSel = 0; $script:SettingsSel = 0
        $script:LogSel = 0; $script:EditIndex = -1; $script:Field = 0; $script:ExpL = 0; $script:ExpE = 0
        $script:StopPending = $null; $script:RunError = ""; $script:RunTail = @{ File = ""; Len = [long]0; Rest = ""; Lines = @() }
        $script:LaunchPrep = $null

        $st = $states[$seed % $states.Count]
        $script:FuzzServer = @{ Running = [bool]$st.Running; Loaded = $st.Loaded; Model = "$($st.Model)"; Port = $st.Port; Id = "$($st.Id)"; Start = "$($st.Start)" }
        $script:Live = $st.Live
        if ("$($st.Phase)" -eq "error") { $script:RunError = "the engine reported an error"; }
        if ($script:FuzzServer.Running) { $script:RunTail = @{ File = $script:FuzzLog; Len = [long]0; Rest = ""; Lines = @($feed) } }

        $sz = $sizes[$rng.Next(0, $sizes.Count)]
        $script:ForceW = $sz[0]; $script:ForceH = $sz[1]
        $history = New-Object System.Collections.ArrayList
        for ($step = 1; $step -le $Steps; $step++) {
            $name = $keys[$rng.Next(0, $keys.Count)]
            [void]$history.Add($name)
            $err = $null
            try { Handle-Key (New-ContractKey $name) } catch { $err = $_ }
            $actions++
            # A resize in the middle of a workflow is a resize while an overlay
            # is open: the hardest frame to get right.
            if ($rng.Next(0, 6) -eq 0) {
                $sz = $sizes[$rng.Next(0, $sizes.Count)]
                $script:ForceW = $sz[0]; $script:ForceH = $sz[1]
            }
            $lay = $null; $view = $null; $lines = @()
            try {
                $lay = Get-Layout
                $view = Get-Screen $lay
                $lines = @(Build-Lines $lay $view)
                $frames++
            } catch { if (-not $err) { $err = $_ } }

            if ($err) {
                $msg = "throw: " + (One-Line "$($err.Exception.Message)")
                if (-not $seen.ContainsKey($msg)) {
                    $seen[$msg] = $true
                    [void]$bad.Add("seed $seed [$($history -join ' ')] $msg at $($sz[0])x$($sz[1])")
                }
                continue
            }
            if ($lay.TooSmall) { continue }
            if ($lines.Count -ne $lay.H) {
                $msg = "row count " + $lines.Count + " not " + $lay.H
                if (-not $seen.ContainsKey($msg)) { $seen[$msg] = $true; [void]$bad.Add("seed $seed [$($history -join ' ')] $msg at $($sz[0])x$($sz[1])") }
                continue
            }
            $widthBad = ""
            for ($i = 0; $i -lt $lines.Count; $i++) {
                if ((Vis $lines[$i]).Length -ne $lay.W) { $widthBad = "row $i has " + (Vis $lines[$i]).Length + " cells"; break }
            }
            if ($widthBad) {
                if (-not $seen.ContainsKey($widthBad)) { $seen[$widthBad] = $true; [void]$bad.Add("seed $seed [$($history -join ' ')] $widthBad at $($sz[0])x$($sz[1])") }
                continue
            }
            if (-not "$($view.Title)") {
                $msg = "empty title"
                if (-not $seen.ContainsKey($msg)) { $seen[$msg] = $true; [void]$bad.Add("seed $seed [$($history -join ' ')] $msg at $($sz[0])x$($sz[1])") }
            }
            if (-not "$($view.Hint)" -and -not $script:HelpOpen -and -not $script:Confirm -and -not $script:Edit) {
                $msg = "empty hint on " + $script:Tab + " mode=" + $script:Mode
                if (-not $seen.ContainsKey($msg)) { $seen[$msg] = $true; [void]$bad.Add("seed $seed [$($history -join ' ')] $msg at $($sz[0])x$($sz[1])") }
            }
            $n = @($script:Cat.models).Count
            if ($script:DashSel -lt 0 -or ($n -gt 0 -and $script:DashSel -ge $n)) {
                $msg = "DashSel " + $script:DashSel + " outside 0.." + ($n - 1)
                if (-not $seen.ContainsKey($msg)) { $seen[$msg] = $true; [void]$bad.Add("seed $seed [$($history -join ' ')] $msg") }
            }
            if ($script:ModelSel -lt 0 -or ($n -gt 0 -and $script:ModelSel -ge $n)) {
                $msg = "ModelSel " + $script:ModelSel + " outside 0.." + ($n - 1)
                if (-not $seen.ContainsKey($msg)) { $seen[$msg] = $true; [void]$bad.Add("seed $seed [$($history -join ' ')] $msg") }
            }
            if ($script:ExpL -lt 0 -or $script:ExpE -lt 0) {
                $msg = "heat cursor below zero"
                if (-not $seen.ContainsKey($msg)) { $seen[$msg] = $true; [void]$bad.Add("seed $seed [$($history -join ' ')] $msg") }
            }
            if ($script:Quit) { $script:Quit = $false }
        }
    }

    $script:ForceW = $wasW; $script:ForceH = $wasH
    if ($bad.Count -eq 0) {
        Write-Host ("fuzz ok: " + $Seeds + " workflows, " + $actions + " keys, " + $frames + " frames")
    } else {
        Write-Host ("fuzz failed: " + $bad.Count + " distinct defects in " + $Seeds + " workflows, " + $actions + " keys, " + $frames + " frames")
        foreach ($b in @($bad | Select-Object -First 20)) { Write-Host ("  " + $b) }
    }
    return ($bad.Count -eq 0)
}


function Show-SelfTest {
    $s = Get-Specs
    Write-Host "GPU:  $($s.GPU)  cc $($s.CC)  arch $($s.Arch)"
    Write-Host "CPU:  $($s.CPU)  $($s.Cores)c/$($s.Threads)t  recommended threads $($s.RecThreads)"
    Write-Host "RAM:  $($s.RAM) GB"
    $cat = Get-Catalog
    $set = @($cat.models | Where-Object { -not [string]::IsNullOrWhiteSpace($_.gguf) -and (Test-Path $_.gguf) }).Count
    Write-Host "models: $($set)/$(@($cat.models).Count) configured"
    foreach ($m in $cat.models) { Write-Host ("  " + $m.id.PadRight(14) + " " + $m.family.PadRight(9) + " " + $m.title) }
    Write-Host ("engine: " + (Test-Path $script:Engine))
}

function Screen-TooSmall($lay) {
    return @{ Body = @("Window too small: need 54 x 14, now " + $lay.W + " x " + $lay.H); Hint = ""; Title = "Lab" }
}

function Get-HelpRows($lay) {
    # One label column for the key rows and the page rows. The longest key
    # label is 19 cells, so 20 keeps a space before every value. A value is cut
    # to the space left on the row, so a key row is never wider than the layout.
    $rows = New-Object System.Collections.ArrayList
    $screen = Get-ActiveKeyScreen
    $avail = [Math]::Max(8, [int]$lay.Inner - 20)
    [void]$rows.Add((Section "KEYS"))
    foreach ($r in @(Get-HelpLines $screen)) {
        $parts = @($r)
        if ($parts.Count -eq 1) {
            if ("$($parts[0])" -eq "") { [void]$rows.Add("") }
            else { [void]$rows.Add((Section "$($parts[0])")) }
            continue
        }
        $value = One-Readable "$($parts[1])" $avail
        if ($value.Length -gt $avail) { $value = Trunc-End $value $avail }
        [void]$rows.Add((Pad ((KC "$($parts[0])".PadRight(20)) + (C $script:Text $value))))
    }
    [void]$rows.Add("")
    [void]$rows.Add((Section "PAGES"))
    $pages = @(
        @("Launchers", "the model list, the run in progress and the system panel"),
        @("Models", "the catalog; pick a file, tune it, remove it"),
        @("Server", "what the model is doing now, and its rates"),
        @("Heat Map", "which experts the model used; cursor and detail"),
        @("Build", "the engine build for this PC"),
        @("Architecture", "the shape of the selected model file"),
        @("Logs", "every run and build log, in one viewer"),
        @("Settings", "the engine, the model folders and the lab data")
    )
    foreach ($r in $pages) {
        $value = One-Readable "$($r[1])" $avail
        if ($value.Length -gt $avail) { $value = Trunc-End $value $avail }
        [void]$rows.Add((Pad ((C $script:Text $r[0].PadRight(20)) + (Mute $value))))
    }
    return @($rows)
}

function Screen-Help($lay) {
    # The list scrolls by whole rows. The offset is kept in state so a key
    # moves it before the next paint, and it is clamped to the last page.
    $all = @(Get-HelpRows $lay)
    $room = [Math]::Max(1, [int]$lay.Body)
    $total = $all.Count
    $off = [int]$script:HelpOff
    if ($off -lt 0) { $off = 0 }
    $maxOff = [Math]::Max(0, $total - $room)
    if ($off -gt $maxOff) { $off = $maxOff }
    $script:HelpOff = $off
    $script:HelpTotal = $total
    $script:HelpRoom = $room
    $body = New-Object System.Collections.ArrayList
    $end = [Math]::Min($total, $off + $room)
    for ($i = $off; $i -lt $end; $i++) { [void]$body.Add($all[$i]) }
    while ($body.Count -lt $room) { [void]$body.Add("") }
    # The hint bar stays put while the list scrolls, so the close key and the
    # position label are always on screen. The leading comma keeps one pair.
    $hint = Hints @(, @("esc", "close")) $lay.Inner
    if ($total -gt $room) {
        $hint += (Mute ("   " + ($off + 1) + "-" + $end + " of " + $total))
    }
    return @{ Body = @($body); Hint = $hint; Title = "Help" }
}

function Get-Screen($lay) {
    if ($script:HelpOpen) { return (Screen-Help $lay) }
    if ($lay.TooSmall) { return (Screen-TooSmall $lay) }
    # The projector picker is a modal: it wins over the editor or the page behind it.
    if ($script:MmprojPick) { return (Screen-MmprojList $lay) }
    if ($script:DraftPick) { return (Screen-DraftList $lay) }
    $view = $null
    switch ($script:Mode) {
        "task"    { $view = Screen-Task $lay }
        "unloading" { $view = Screen-Unloading $lay }
        "editor"  { $view = Screen-Editor $lay }
        "preset"  { $view = Screen-Preset $lay }
        "presetedit" { $view = Screen-PresetEdit $lay }
        "picker"  { $view = Screen-Picker $lay }
        "setup"   { $view = Screen-Setup $lay }
        "onboard" { $view = Screen-Onboard $lay }
        "context" { $view = Screen-Context $lay }
        default {
            if ($script:ArchPick) { $view = Screen-ArchList $lay }
            elseif ($script:IsaPick) { $view = Screen-IsaList $lay }
            elseif ($script:EnginePick) { $view = Screen-EngineList $lay }
            else { switch ($script:Tab) {
                "Models"       { $view = Screen-Models $lay }
                "Build"        { $view = Screen-Build $lay }
                "Server"       { $view = Screen-Server $lay }
                "Architecture" { $view = Screen-Arch $lay }
                "Heat Map"     { $view = Screen-Experts $lay }
                "Logs"         { $view = Screen-Logs $lay }
                "Settings"     { $view = Screen-Settings $lay }
                default        { $view = Screen-Dashboard $lay }
            } }
        }
    }
    # A screen may hand back a cached view. Copy it before this frame changes
    # anything: a cached hint that took a confirm's key bar once would keep it.
    $copy = @{}
    foreach ($vk in $view.Keys) { $copy[$vk] = $view[$vk] }
    $view = $copy
    if (-not $view.Hint) { $view.Hint = "" }
    # A page's hint names that page's keys. X (stop the model) is the one key
    # that belongs on every page while a model is live; it is added by
    # Get-ScreenHints so the width fitting still applies.
    if ($script:Confirm) {
        # A destructive question gets its own wrapped rows above the hint. The
        # lead stays on the first row, every word is kept, and the body shrinks
        # to make room (see Build-Lines).
        $ask = One-Line "$($script:Confirm.Text)"
        $lead = "  " + (C $script:Warn "[y/N]") + " "
        $pad = " " * (Vis $lead).Length
        $w = [Math]::Max(8, $lay.Inner - (Vis $lead).Length)
        $parts = @(Wrap-Words $ask $w)
        $conf = New-Object System.Collections.ArrayList
        for ($i = 0; $i -lt $parts.Count; $i++) {
            if ($i -eq 0) { [void]$conf.Add($lead + (C $script:Text $parts[$i])) }
            else { [void]$conf.Add($pad + (C $script:Text $parts[$i])) }
        }
        $view.Confirm = @($conf)
        # A question owns its rows, not the key bar. The bar answers the
        # question, so it never goes blank and the keys are never a guess.
        $view.Hint = (Hints @(@("y", "yes"), @("n", "no"), @("esc", "cancel")) $lay.Inner)
    } elseif ($script:Edit) {
        $view.Hint = "  " + (C $script:Accent ">") + " " + (C $script:Muted $script:Edit.Prompt) + (C $script:Text (": " + $script:Edit.Value)) + (C $script:Accent "_") + " "
    }
    return $view
}

# ---------------------------------------------------------------------------
# Key contract harness. -KeyTest runs this. It drives the real handlers, so a
# pass means the screen obeys the law, not that the table says it does.
# ---------------------------------------------------------------------------
function New-ContractKey([string]$name) {
    $special = @{
        "UP" = [ConsoleKey]::UpArrow; "DOWN" = [ConsoleKey]::DownArrow
        "LEFT" = [ConsoleKey]::LeftArrow; "RIGHT" = [ConsoleKey]::RightArrow
        "PGUP" = [ConsoleKey]::PageUp; "PGDN" = [ConsoleKey]::PageDown
        "HOME" = [ConsoleKey]::Home; "END" = [ConsoleKey]::End
        "TAB" = [ConsoleKey]::Tab; "ENTER" = [ConsoleKey]::Enter
        "ESC" = [ConsoleKey]::Escape; "BACK" = [ConsoleKey]::Backspace
        "DEL" = [ConsoleKey]::Delete; "SPACE" = [ConsoleKey]::Spacebar
    }
    $shift = $false
    $code = $name
    if ($name -eq "SHIFT+TAB") { $shift = $true; $code = "TAB" }
    $ck = [ConsoleKey]::NoName
    if ($special.ContainsKey($code)) { $ck = $special[$code] }
    elseif ($name.Length -eq 1) {
        $n = [int][char]$name
        if (($n -ge 65 -and $n -le 90) -or ($n -ge 48 -and $n -le 57)) { $ck = [ConsoleKey]$n }
    }
    $ch = [char]0
    if ($name.Length -eq 1) { $ch = [char]$name }
    return (New-Object System.ConsoleKeyInfo($ch, $ck, $shift, $false, $false))
}

function Show-KeyContractTest {
    $bad = 0
    $checked = 0
    $script:Ansi = $false
    $wasW = $script:ForceW; $wasH = $script:ForceH
    Load-All
    $script:ForceW = 120; $script:ForceH = 40
    $script:Lay = Get-Layout
    $script:Confirm = $null; $script:Edit = $null; $script:HelpOpen = $false; $script:CorePick = $false
    $script:Mode = "tab"; $script:Tab = "Launchers"

    $dummy = @()
    $fd = @(Get-ArchTable)[0]
    for ($i = 0; $i -lt 20; $i++) {
        $dummy += [pscustomobject]@{
            id = "m$i"; title = "Model $i"; name = "m$i"; family = "$($fd.Family)"; arch = "$(@($fd.Archs)[0])"
            gguf = ""; mmproj = ""; vision = $false; ctx = 131072; kv = "q4_0"; threads = 6
            preset = ""; variant = "text"; port = 8080
        }
    }
    $script:Cat = @{ models = @($dummy) }

    function Check([string]$what, [bool]$ok) {
        if ($ok) { Write-Host ("PASS " + $what) }
        else { Write-Host ("FAIL " + $what); $script:ContractBad++ }
    }
    $script:ContractBad = 0

    # 1. Tab, Shift+Tab and A/D move the tab bar, circular. A/D never move a
    # page cursor; a page with a sideways axis uses h/l.
    $script:Tab = "Settings"; Handle-Key (New-ContractKey "TAB"); $checked++
    Check "tab from Settings wraps to Build" ($script:Tab -eq "Build")
    Handle-Key (New-ContractKey "SHIFT+TAB"); $checked++
    Check "shift+tab from Build wraps to Settings" ($script:Tab -eq "Settings")

    $script:Mode = "tab"; $script:Tab = "Models"; $script:ModelSel = 3
    Handle-Key (New-ContractKey "D"); $checked++
    Check "D on Models moves to the next tab" ($script:Tab -eq "Launchers")
    Check "D leaves the page cursor alone" ($script:ModelSel -eq 3)
    Handle-Key (New-ContractKey "A"); $checked++
    Check "A on Launchers moves to the previous tab" ($script:Tab -eq "Models")
    $script:Tab = "Settings"
    Handle-Key (New-ContractKey "D"); $checked++
    Check "D on Settings wraps to Build" ($script:Tab -eq "Build")
    # A text box owns its letters: a/d type, they do not move the tab.
    $script:Tab = "Models"; $script:Edit = @{ Kind = "build"; Key = "jobs"; Value = "1"; Fresh = $false }
    Handle-Key (New-ContractKey "D"); $checked++
    Check "D in a text box types, not tabs" ($script:Tab -eq "Models")
    $script:Edit = $null

    # 2. W/S, arrows, page and ends on the list screens.
    $script:Mode = "tab"
    foreach ($case in @(
        @{ N = "Launchers"; V = "DashSel" },
        @{ N = "Models"; V = "ModelSel" }
    )) {
        $script:Tab = $case.N
        Set-Variable -Name $case.V -Value 5 -Scope Script
        Handle-Key (New-ContractKey "DOWN")
        $v = Get-Variable -Name $case.V -Scope Script -ValueOnly
        Check ($case.N + " S/down moves down") ($v -eq 6)
        Handle-Key (New-ContractKey "UP")
        $v = Get-Variable -Name $case.V -Scope Script -ValueOnly
        Check ($case.N + " W/up moves up") ($v -eq 5)
        Handle-Key (New-ContractKey "END")
        $v = Get-Variable -Name $case.V -Scope Script -ValueOnly
        Check ($case.N + " End goes last") ($v -eq 19)
        Handle-Key (New-ContractKey "HOME")
        $v = Get-Variable -Name $case.V -Scope Script -ValueOnly
        Check ($case.N + " Home goes first") ($v -eq 0)
        Handle-Key (New-ContractKey "PGDN")
        $v = Get-Variable -Name $case.V -Scope Script -ValueOnly
        Check ($case.N + " PgDn moves a page") ($v -gt 1)
        $checked += 6
    }

    # Architecture scrolls its body with the standard keys; h/l keeps the one
    # model per page reachable now that w/s belongs to the view.
    $script:Mode = "tab"; $script:Tab = "Architecture"; $script:ArchOff = 5
    Handle-Key (New-ContractKey "DOWN")
    Check "Architecture S/down scrolls down" ($script:ArchOff -eq 6)
    Handle-Key (New-ContractKey "UP")
    Check "Architecture W/up scrolls up" ($script:ArchOff -eq 5)
    Handle-Key (New-ContractKey "END")
    Check "Architecture End goes to the bottom" ($script:ArchOff -gt 5)
    Handle-Key (New-ContractKey "HOME")
    Check "Architecture Home goes to the top" ($script:ArchOff -eq 0)
    Handle-Key (New-ContractKey "PGDN")
    Check "Architecture PgDn moves a page" ($script:ArchOff -gt 1)
    $checked += 6

    # Scroll screens keep their own direction.
    $script:Tab = "Build"; $script:BuildOff = 10
    Handle-Key (New-ContractKey "UP"); $checked++
    Check "Build W/up scrolls up" ($script:BuildOff -eq 9)
    Handle-Key (New-ContractKey "DOWN"); $checked++
    Check "Build S/down scrolls down" ($script:BuildOff -eq 10)
    # One log view. The viewer is the scroll surface; the list is what Enter opens.
    $script:Tab = "Logs"; $script:LogOpen = $true; $script:LogRowsOff = 5; $script:LogRowsShown = 10
    Handle-Key (New-ContractKey "DOWN"); $checked++
    Check "Logs S/down scrolls toward the end" ($script:LogRowsOff -eq 4)
    Handle-Key (New-ContractKey "UP"); $checked++
    Check "Logs W/up scrolls back" ($script:LogRowsOff -eq 5)
    Handle-Key (New-ContractKey "END"); $checked++
    Check "Logs End follows the end" ($script:LogRowsOff -eq 0)
    Handle-Key (New-ContractKey "ESC"); $checked++
    Check "Logs Esc returns to the list" ($script:LogOpen -eq $false)
    $script:Tab = "Server"
    $wasLogs = [bool](Get-LabLogRuns)
    [void](Set-LabLogRuns $true)
    Handle-Key (New-ContractKey "ENTER"); $checked++
    Check "Server Enter opens the one log view" ($script:Tab -eq "Logs" -and $script:LogOpen)
    [void](Set-LabLogRuns $wasLogs)
    $script:LogOpen = $false

    # 3. Editor: A/D move pane focus exactly as Left/Right do.
    $script:Mode = "editor"; $script:Tab = "Models"; $script:EditIndex = 0; $script:EdFocus = "fields"
    $script:Field = 0; $script:FlagSel = 0; $script:FlagEdit = $null
    Handle-Key (New-ContractKey "D"); $checked++
    Check "editor D moves to the reference pane" ($script:EdFocus -eq "ref")
    Handle-Key (New-ContractKey "A"); $checked++
    Check "editor A returns to the field pane" ($script:EdFocus -eq "fields")
    $script:Mode = "tab"

    # 4. Confirm answers: Y yes, N no, Enter neither, Esc no.
    $script:Confirm = @{ Text = "test?"; Kind = "test" }
    Handle-Key (New-ContractKey "ENTER"); $checked++
    Check "Enter does not answer a confirm" ($null -ne $script:Confirm)
    Handle-Key (New-ContractKey "N"); $checked++
    Check "N cancels the confirm" ($null -eq $script:Confirm)
    $script:Confirm = @{ Text = "test?"; Kind = "test" }
    Handle-Key (New-ContractKey "Y"); $checked++
    Check "Y answers the confirm" ($null -eq $script:Confirm)
    $script:Confirm = @{ Text = "test?"; Kind = "test" }
    Handle-Key (New-ContractKey "ESC"); $checked++
    Check "Esc cancels the confirm" ($null -eq $script:Confirm)

    # 5. Typing still edits; W is a letter in a text box.
    $script:Edit = @{ Prompt = "p"; Value = ""; Kind = ""; Key = ""; Model = $null; Fresh = $false }
    Handle-Key (New-ContractKey "W"); $checked++
    Check "typing keeps the letter W" ("$($script:Edit.Value)" -eq "W")
    $script:Edit = $null

    # 6. Remapped actions: new key acts, old key does not.
    $script:Mode = "tab"; $script:Tab = "Models"; $script:ModelSel = 0
    $rNew = Handle-ModelsKey (New-ContractKey "L")
    $rOld = Handle-ModelsKey (New-ContractKey "A")
    $checked += 2
    Check "Models L runs the auto launcher action" ($rNew -eq $true)
    Check "Models A no longer runs an action" ($rOld -eq $false)
    $script:Confirm = $null

    $script:Setup = @{ Stage = "browse"; BrowsePath = ""; BrowseSel = 1; BrowseItems = @(@{ Name = "C:"; Path = "C:\" }, @{ Name = "D:"; Path = "D:\" }); FolderSel = 0; Folders = @("C:\a", "C:\b"); Files = @(); Sel = 0; Scanned = ""; Matched = 0; Skipped = 0 }
    $script:Mode = "setup"
    Handle-SetupKey (New-ContractKey "D"); $checked++
    Check "setup browse D no longer lists drives" ($script:Setup.BrowseSel -eq 1)
    Handle-SetupKey (New-ContractKey "V"); $checked++
    Check "setup browse V lists drives" ($script:Setup.BrowseSel -eq 0)

    $sfd = ${function:Select-FolderDialog}
    $Request = $null
    function Select-FolderDialog([string]$start) { $script:TestSfd++; return @{ Ok = $true; Path = "" } }
    $script:TestSfd = 0
    $script:Setup = @{ Stage = "folder"; BrowsePath = ""; BrowseSel = 0; BrowseItems = @(); FolderSel = 0; Folders = @("C:\a", "C:\b"); Files = @(); Sel = 0; Scanned = ""; Matched = 0; Skipped = 0 }
    Handle-SetupKey (New-ContractKey "I"); $checked++
    Check "setup folder I opens the folder picker" ($script:TestSfd -eq 1)
    Handle-SetupKey (New-ContractKey "A"); $checked++
    Check "setup folder A no longer adds" ($script:TestSfd -eq 1)
    $script:Confirm = $null
    Handle-SetupKey (New-ContractKey "X"); $checked++
    Check "setup folder X asks to remove" ($null -ne $script:Confirm)
    $script:Confirm = $null
    Handle-SetupKey (New-ContractKey "D"); $checked++
    Check "setup folder D no longer removes" ($null -eq $script:Confirm)
    Handle-SetupKey (New-ContractKey "DEL"); $checked++
    Check "setup folder Del asks to remove" ($null -ne $script:Confirm)
    if ($sfd) { Set-Item function:Select-FolderDialog $sfd }

    $usm = ${function:Update-SetupMatch}
    $script:TestMatch = 0
    function Update-SetupMatch { $script:TestMatch++; return 0 }
    $script:Confirm = $null
    $script:Setup = @{ Stage = "match"; BrowsePath = ""; BrowseSel = 0; BrowseItems = @(); FolderSel = 0; Folders = @(); Files = @(); Sel = 0; Scanned = "C:\a"; Matched = 0; Skipped = 0 }
    Handle-SetupKey (New-ContractKey "T"); $checked++
    Check "setup match T tries a match" ($script:TestMatch -eq 1)
    Handle-SetupKey (New-ContractKey "A"); $checked++
    Check "setup match A no longer matches" ($script:TestMatch -eq 1)
    if ($usm) { Set-Item function:Update-SetupMatch $usm }

    # Settings F builds from a source folder; S does not.
    $reb = ${function:Request-EngineBuild}
    $rbuild = ${function:Select-FolderDialog}
    $script:TestBuild = 0
    function Select-FolderDialog([string]$start) { return @{ Ok = $true; Path = "C:\src" } }
    function Request-EngineBuild([string]$src) { $script:TestBuild++; return $null }
    $script:Mode = "tab"; $script:Tab = "Settings"; $script:CorePick = $false
    Handle-SettingsKey (New-ContractKey "F"); $checked++
    Check "Settings F builds from a source folder" ($script:TestBuild -eq 1)
    $script:TestBuild = 0
    Handle-SettingsKey (New-ContractKey "S"); $checked++
    Check "Settings S no longer builds from source" ($script:TestBuild -eq 0)
    if ($reb) { Set-Item function:Request-EngineBuild $reb }
    if ($rbuild) { Set-Item function:Select-FolderDialog $rbuild }

    # Build U opens the engine update; F still edits the build folder.
    $sup = ${function:Select-UpdatePath}
    $uep = ${function:Update-EnginePath}
    $script:TestUpd = 0
    function Select-UpdatePath { return "C:\engine.exe" }
    function Update-EnginePath([string]$path) { $script:TestUpd++; return $null }
    $script:Tab = "Build"; $script:Edit = $null
    Handle-BuildKey (New-ContractKey "U"); $checked++
    Check "Build U opens the engine update" ($script:TestUpd -eq 1)
    Handle-BuildKey (New-ContractKey "F"); $checked++
    Check "Build F edits the build folder" ("$($script:Edit.Key)" -eq "Dir")
    $script:Edit = $null
    if ($sup) { Set-Item function:Select-UpdatePath $sup }
    if ($uep) { Set-Item function:Update-EnginePath $uep }

    # 6b. A standard preset leaves the reserve and the phase swap to the engine.
    # Applying it must take a fixed value an older launcher carried out of the
    # args, and it must not write one back. This is how a 1536 reserve survived
    # an "auto" preset before the blank fields were made authoritative.
    $pm = $script:Cat.models[0]
    $pm | Add-Member -NotePropertyName vram_reserve -NotePropertyValue "1536" -Force
    $pm | Add-Member -NotePropertyName phase_prefill -NotePropertyValue "1536" -Force
    $pm | Add-Member -NotePropertyName phase_decode -NotePropertyValue "128" -Force
    $std = @(Get-PresetList "$($pm.family)")
    if ($std.Count -gt 0) {
        Apply-Preset $pm $std[0]
        $flat = (@(Get-ModelEngineArgs $pm) -join " ")
        $checked++
        Check "a standard preset drops the fixed reserve" (-not $flat.Contains("--vram-reserve-mib"))
        $checked++
        Check "a standard preset drops the fixed phase swap" (-not $flat.Contains("--phase-swap"))
        $checked++
        Check "the shipped preset writes no fixed reserve" ("$($std[0].fields.vram_reserve)" -eq "")
    }

    # 6c. Y copies the selected launcher under a new name, from the list itself.
    $script:Mode = "tab"; $script:Tab = "Launchers"; $script:DashSel = 0
    $before = @($script:Cat.models).Count
    Handle-Key (New-ContractKey "Y"); $checked++
    Check "Y on Launchers asks for a copy name" ($null -ne $script:Edit -and "$($script:Edit.Kind)" -eq "copy")
    if ($script:Edit) { Handle-InputKey (New-ContractKey "ENTER") }
    $checked++
    Check "the copy box adds the launcher" (@($script:Cat.models).Count -eq $before + 1)
    $script:Edit = $null

    # 7. Every registry hint fits 120 and 80 columns and names the axes.
    foreach ($w in @(118, 78)) {
        foreach ($name in @($script:ScreenKeyMap.Keys)) {
            $sec = $script:ScreenKeyMap[$name]
            $h = Get-ScreenHints $name $w
            $v = Vis $h
            $checked++
            $ok = ($v.Length -le $w)
            if ($sec.List) { $ok = $ok -and $v.Contains("w/s") }
            if ($sec.Horizontal) { $ok = $ok -and $v.Contains("a/d") }
            $ok = $ok -and (-not $v.Contains("up/down")) -and (-not $v.Contains("left/right"))
            Check ("hint " + $name + " fits " + ($w + 2)) $ok
        }
    }

    # 8. Render every tab at 120x40 and 80x24; the hint is the registry's and
    # it fits inside the frame.
    foreach ($sz in @(@(120, 40), @(80, 24))) {
        $script:ForceW = $sz[0]; $script:ForceH = $sz[1]
        $script:Lay = Get-Layout
        $script:Mode = "tab"
        foreach ($t in @(Get-AllTabs)) {
            $script:Tab = $t
            $p = Get-Screen $script:Lay
            $hv = Vis "$($p.Hint)"
            $sec = Get-ScreenSection $t
            $ok = ($hv.Length -le $script:Lay.Inner)
            if ($sec -and $sec.List) { $ok = $ok -and $hv.Contains("w/s") }
            if ($sec -and $sec.Horizontal) { $ok = $ok -and $hv.Contains("a/d") }
            $checked++
            Check ("render " + $t + " " + $sz[0] + "x" + $sz[1]) $ok
        }
    }

    $script:ForceW = $wasW; $script:ForceH = $wasH
    $bad = $script:ContractBad
    if ($bad -eq 0) { Write-Host ("key contract ok: " + $checked + " checks") }
    else { Write-Host ("key contract failed: " + $bad + " of " + $checked) }
    return ($bad -eq 0)
}

# ---------------------------------------------------------------------------
# Loop harness. -LoopTest runs this. It drives the real event loop with a fake
# key list and a captured console. No window, server or child process is used.
# ---------------------------------------------------------------------------
function Show-LoopTest {
    $script:LoopBad = 0
    $script:LoopChecks = 0
    function CheckL([string]$what, [bool]$ok) {
        $script:LoopChecks = 1 + [int]$script:LoopChecks
        if ($ok) { Write-Host ("PASS " + $what) }
        else { Write-Host ("FAIL " + $what); $script:LoopBad = 1 + [int]$script:LoopBad }
    }

    $wasW = $script:ForceW; $wasH = $script:ForceH
    $wasAnsi = $script:Ansi
    $wasCap = $script:TestCapture
    $wasErrPath = $script:LabErrorPath
    $wasSlowPath = $script:LabSlowPath
    $wasQuit = $script:Quit
    $wasAlt = $script:AltOk
    $wasMode = $script:Mode
    $wasTab = $script:Tab
    $origInfo = ${function:Get-ServerInfoCached}
    $origHandle = ${function:Handle-Key}
    $tmpErr = Join-Path (Get-LabTemp) ("hyper-lab-error-" + $PID + ".log")
    $tmpSlow = Join-Path (Get-LabTemp) ("hyper-lab-slow-" + $PID + ".log")

    try {
        Load-All
        # No CIM query and no server in a harness.
        function Get-ServerInfoCached { return @{ Running = $false; Port = $null; Model = ""; Id = "" } }
        $script:Ansi = $true
        $script:TestCapture = New-Object System.Text.StringBuilder
        $script:ForceW = 120; $script:ForceH = 40
        $script:Lay = Get-Layout
        $script:LabErrorPath = $tmpErr
        $script:LabSlowPath = $tmpSlow
        Remove-Item -LiteralPath $tmpErr, $tmpSlow -Force -ErrorAction SilentlyContinue

        # 1. A throwing key handler is logged once, toasts, and the loop lives.
        $script:Quit = $false
        $script:Mode = "tab"; $script:Tab = "Launchers"
        $script:Confirm = $null; $script:Edit = $null; $script:HelpOpen = $false
        $script:Toast = $null
        $marker = "injected key failure " + [Guid]::NewGuid().ToString("N")
        $script:ThrowOnce = $true
        function Handle-Key($k) {
            if ($script:ThrowOnce) { $script:ThrowOnce = $false; throw $marker }
        }
        $survKeys = @()
        for ($i = 0; $i -lt 5; $i++) { $survKeys += (New-ContractKey "Z") }
        Invoke-EventLoop -TestKeys $survKeys -MaxLoops 5
        Set-Item function:Handle-Key $origHandle
        $logText = ""
        if (Test-Path -LiteralPath $tmpErr) { $logText = Get-Content -LiteralPath $tmpErr -Raw -ErrorAction SilentlyContinue }
        $hits = 0
        if ($logText) { $hits = ([regex]::Matches($logText, [regex]::Escape($marker))).Count }
        $records = 0
        if ($logText) { $records = ([regex]::Matches($logText, "(?m)^time: ")).Count }
        CheckL "loop survives a throwing key handler" (($script:Quit -eq $false) -and ([int]$script:LoopIterations -ge 5))
        CheckL "the throwing key was logged once" ($hits -ge 1 -and $records -eq 1)
        CheckL "the throwing key set a toast" ($null -ne $script:Toast -and "$($script:Toast.Text)".Contains("key action failed"))

        # 2. Ctrl+C is a key: it opens the quit confirm, n closes it, the loop
        # paints again, and the console state is exactly what it was.
        $script:Quit = $false; $script:Confirm = $null; $script:Edit = $null
        $script:TreatCtrlCHistory.Clear()
        $actualBefore = Get-LabTreatCtrlC
        $altBefore = $script:AltOk
        $conCallsBefore = [int]$script:ConModeRestoreCalls
        $script:PaintCount = 0
        $ctrlKey = New-Object System.ConsoleKeyInfo([char]3, [ConsoleKey]::C, $false, $false, $true)
        $script:TestCapture.Clear() | Out-Null
        Invoke-EventLoop -TestKeys @($ctrlKey) -MaxLoops 1
        CheckL "TreatControlCAsInput is set on entry" ($script:TreatCtrlCHistory -contains $true)
        CheckL "Ctrl+C opens the quit confirm" (($null -ne $script:Confirm) -and ("$($script:Confirm.Text)" -eq "stop the lab?"))
        CheckL "Ctrl+C does not quit the lab" ($script:Quit -eq $false)
        $paintBefore = [int]$script:PaintCount
        Invoke-EventLoop -TestKeys @((New-ContractKey "N")) -MaxLoops 1
        CheckL "n closes the Ctrl+C confirm" ($null -eq $script:Confirm)
        CheckL "the loop paints again after n" ([int]$script:PaintCount -gt $paintBefore)
        $actualAfter = Get-LabTreatCtrlC
        $restored = $false
        if ($null -eq $actualBefore) { $restored = (-not $actualAfter) }
        else { $restored = ($actualAfter -eq $actualBefore) }
        CheckL "Ctrl+C restores TreatControlCAsInput" $restored
        CheckL "Ctrl+C leaves the alternate screen alone" ($script:AltOk -eq $altBefore)
        CheckL "Ctrl+C changes no console mode" ([int]$script:ConModeRestoreCalls -eq $conCallsBefore)

        # Esc answers the same confirm.
        $script:Confirm = @{ Text = "stop the lab?"; Kind = "quit" }
        Handle-Key (New-ContractKey "ESC")
        CheckL "Esc closes the Ctrl+C confirm" ($null -eq $script:Confirm -and $script:Quit -eq $false)

        # CancelKeyPress is the backstop when the host reset the Ctrl+C mode.
        $installed = Install-LabCancelHandler
        CheckL "CancelKeyPress backstop installs" ($script:CtrlOk -and $installed -and ($null -ne $script:CancelHandler))
        Remove-LabCancelHandler
        CheckL "CancelKeyPress backstop removes" ($null -eq $script:CancelHandler)
        Clear-LabCancelRequested
        $script:Confirm = $null; $script:Quit = $false
        $script:TestCapture = New-Object System.Text.StringBuilder
        if ($script:CtrlOk) { [Lab32.Ctrl]::Requested = $true }
        Invoke-EventLoop -TestKeys @() -MaxLoops 1
        CheckL "CancelKeyPress raises the same confirm" (($null -ne $script:Confirm) -and ("$($script:Confirm.Text)" -eq "stop the lab?"))
        $script:Confirm = $null
        Invoke-EventLoop -TestKeys @((New-ContractKey "N")) -MaxLoops 1
        CheckL "n closes the CancelKeyPress confirm" ($null -eq $script:Confirm -and $script:Quit -eq $false)

        # 3. Every exit path uses the one restore. Each must show the cursor,
        # leave the alternate screen, restore the console mode and Ctrl+C mode.
        $script:TreatCtrlCHistory.Clear()
        $conCallsBefore = [int]$script:ConModeRestoreCalls
        foreach ($path in @("normal quit", "fatal exception", "Ctrl+C confirm")) {
            $script:AltOk = $true
            $script:TestCapture = New-Object System.Text.StringBuilder
            Restore-LabConsole
            $cap = $script:TestCapture.ToString()
            CheckL ("restore " + $path + " shows the cursor") ($cap.Contains("$script:E[?25h"))
            CheckL ("restore " + $path + " leaves the alternate screen") ($cap.Contains("$script:E[?1049l"))
            CheckL ("restore " + $path + " clears the alt flag") (-not $script:AltOk)
        }
        CheckL "restore puts the console mode back" (($null -eq $script:PrevConMode) -or ([int]$script:ConModeRestoreCalls -ge ($conCallsBefore + 3)))
        CheckL "restore puts TreatControlCAsInput back" ([bool]$script:TreatCtrlCHistory[$script:TreatCtrlCHistory.Count - 1] -eq [bool]$script:PrevTreatCtrlC)
        $script:AltOk = $true
        $script:TestCapture = New-Object System.Text.StringBuilder
        Restore-LabConsole
        $once = ([regex]::Matches($script:TestCapture.ToString(), [regex]::Escape("$script:E[?1049l"))).Count
        Restore-LabConsole
        CheckL "a second restore is safe" ($once -eq 1 -and (-not $script:AltOk))

        # 4. Paint: 200 random frames, every row exactly the layout width, and a
        # height change forces a full repaint.
        $script:ForceW = 120; $script:ForceH = 40
        $script:Prev = @(); $script:PrevW = 0; $script:PrevH = 0
        $script:TestCapture = New-Object System.Text.StringBuilder
        $rand = New-Object System.Random(4242)
        $sizes = @(@(120, 40), @(80, 24), @(54, 14))
        $badFrames = 0
        $forceMissing = 0
        $wideChecked = 0
        for ($n = 0; $n -lt 200; $n++) {
            $sz = $sizes[$n % 3]
            $w = [int]$sz[0]; $h = [int]$sz[1]
            if ($n -gt 0 -and ($n % 19 -eq 0)) { $h = [Math]::Max(9, $h - 1) }
            $script:ForceW = $w; $script:ForceH = $h
            $lay = Get-Layout
            $body = @()
            for ($r = 0; $r -lt [Math]::Max(1, $lay.Body); $r++) { $body += ("row " + $r + " " + [char](65 + $rand.Next(26))) }
            if ($n % 13 -eq 0) { $body[0] = ("X" * ($lay.W + 1)); $wideChecked++ }
            $prevH = [int]$script:PrevH
            $prevCount = @($script:Prev).Count
            $script:TestCapture.Clear() | Out-Null
            Paint $lay @{ Title = "T"; Body = $body; Hint = "" }
            $cap = $script:TestCapture.ToString()
            $heightChanged = ($prevH -ne 0 -and ($prevH -ne $lay.H -or $prevCount -ne $lay.H))
            if ($heightChanged -and -not $cap.Contains("$script:E[2J")) { $forceMissing++ }
            if (@($script:Prev).Count -ne $lay.H) { $badFrames++; continue }
            foreach ($ln in @($script:Prev)) {
                if ((Vis $ln).Length -ne $lay.W) { $badFrames++; break }
            }
        }
        CheckL "200 frames keep exact rows and width" ($badFrames -eq 0)
        CheckL "an over-wide line is clamped to the layout" ($wideChecked -gt 0 -and $badFrames -eq 0)
        CheckL "a height change forces a full repaint" ($forceMissing -eq 0)

        # 5. The stall log: one line at 1500 ms or more, none for a fast call,
        # and the file never grows past 200 lines.
        Remove-Item -LiteralPath $tmpSlow -Force -ErrorAction SilentlyContinue
        [void](Invoke-LabTimed "stub-slow" { Start-Sleep -Milliseconds 2000 })
        $lines = @(Get-Content -LiteralPath $tmpSlow -ErrorAction SilentlyContinue)
        CheckL "a 2 s call writes one slow line" ($lines.Count -eq 1 -and "$($lines[0])" -match "stub-slow 2[0-9][0-9][0-9]")
        [void](Invoke-LabTimed "stub-fast" { Start-Sleep -Milliseconds 20 })
        $lines = @(Get-Content -LiteralPath $tmpSlow -ErrorAction SilentlyContinue)
        CheckL "a fast call writes no slow line" ($lines.Count -eq 1)
        for ($i = 0; $i -lt 205; $i++) { Add-LabSlowLog "fill" 1600 }
        $lines = @(Get-Content -LiteralPath $tmpSlow -ErrorAction SilentlyContinue)
        CheckL "the slow log keeps 200 lines" ($lines.Count -eq 200)

        # 6. Every overlay in this loop closes on Esc.
        $script:Mode = "tab"; $script:Tab = "Launchers"; $script:HelpOpen = $false
        $script:Edit = @{ Prompt = "p"; Value = "abc"; Kind = ""; Key = ""; Model = $null; Fresh = $false }
        Handle-Key (New-ContractKey "ESC")
        CheckL "Esc closes the text input overlay" ($null -eq $script:Edit)
        $script:Confirm = @{ Text = "x"; Kind = "test" }
        Handle-Key (New-ContractKey "ESC")
        CheckL "Esc closes the confirm overlay" ($null -eq $script:Confirm)
        # Help owns every key: a letter and Tab are consumed, the navigation
        # keys scroll by a row, a page and an end, and only Esc/Backspace/? close.
        $script:HelpOpen = $true; $script:HelpOff = 0; $script:HelpTotal = 40; $script:HelpRoom = 10
        $script:Tab = "Launchers"
        Handle-Key (New-ContractKey "Z")
        CheckL "help consumes a letter" ($script:HelpOpen -and $script:HelpOff -eq 0)
        Handle-Key (New-ContractKey "TAB")
        CheckL "help consumes Tab and keeps the tab" ($script:HelpOpen -and $script:Tab -eq "Launchers")
        Handle-Key (New-ContractKey "DOWN")
        CheckL "help S/down scrolls one row" ($script:HelpOpen -and $script:HelpOff -eq 1)
        Handle-Key (New-ContractKey "PGDN")
        CheckL "help PageDown moves one page" ($script:HelpOff -eq 11)
        Handle-Key (New-ContractKey "END")
        CheckL "help End goes to the last page" ($script:HelpOff -eq 30)
        Handle-Key (New-ContractKey "HOME")
        CheckL "help Home goes to the first page" ($script:HelpOff -eq 0)
        Handle-Key (New-ContractKey "ESC")
        CheckL "Esc closes the help overlay" (-not $script:HelpOpen)

        # 6b. P0: a task started while the engine list is open draws the task
        # screen, so the task screen owns the next key. Esc leaves the task; it
        # must not be eaten by the invisible list.
        $script:Mode = "task"; $script:Tab = "Build"; $script:EnginePick = $true
        $script:Task = @{ Title = "task over a list"; Stages = @(@{ Kind = "proc"; Name = "cmake" }); Index = 0
                          Lines = @(); Started = (Get-Date); Done = $false; Ok = $false }
        Handle-Key (New-ContractKey "ESC")
        CheckL "a task over an engine list gets Esc" ((-not $script:EnginePick) -and ($script:Mode -eq "tab"))
        $script:Task = $null; $script:EnginePick = $false; $script:Mode = "tab"

        # 7. A headless run: 200 scripted keys, a 30 s budget, a clean quit and
        # no child process.
        $script:Quit = $false; $script:Confirm = $null; $script:Edit = $null; $script:HelpOpen = $false
        $script:Mode = "tab"; $script:Tab = "Launchers"
        $keys = @()
        $helpKey = New-Object System.ConsoleKeyInfo([char]'?', [ConsoleKey]::NoName, $false, $false, $false)
        # Help consumes every key except Esc, Backspace and ?. 196 keys are 98
        # open/close pairs and end with help closed; two page keys are no-ops.
        for ($i = 0; $i -lt 196; $i++) {
            if (($i % 2) -eq 0) { $keys += $helpKey } else { $keys += (New-ContractKey "Z") }
        }
        $keys += (New-ContractKey "Z")
        $keys += (New-ContractKey "Z")
        $keys += (New-ContractKey "Q")
        $keys += (New-ContractKey "Y")
        $procBefore = @(Get-LabChildProcessIds $PID)
        $script:TestCapture = New-Object System.Text.StringBuilder
        $sw = [Diagnostics.Stopwatch]::StartNew()
        Invoke-EventLoop -TestKeys $keys -MaxLoops 400 -BudgetMs 30000
        $sw.Stop()
        $procAfter = @(Get-LabChildProcessIds $PID)
        $newProc = @($procAfter | Where-Object { $procBefore -notcontains $_ })
        CheckL "headless 200-key loop exits on the quit key" ($script:Quit -eq $true)
        CheckL "headless loop finishes inside 30 s" ($sw.ElapsedMilliseconds -lt 30000)
        CheckL "headless loop leaves no child process" ($newProc.Count -eq 0)
    } finally {
        Set-Item function:Get-ServerInfoCached $origInfo
        Set-Item function:Handle-Key $origHandle
        $script:ForceW = $wasW; $script:ForceH = $wasH
        $script:Ansi = $wasAnsi
        $script:TestCapture = $wasCap
        $script:LabErrorPath = $wasErrPath
        $script:LabSlowPath = $wasSlowPath
        $script:Quit = $wasQuit
        $script:AltOk = $wasAlt
        $script:Mode = $wasMode
        $script:Tab = $wasTab
        Remove-Item -LiteralPath $tmpErr, $tmpSlow -Force -ErrorAction SilentlyContinue
    }

    $bad = [int]$script:LoopBad
    if ($bad -eq 0) { Write-Host ("loop ok: " + $script:LoopChecks + " checks") }
    else { Write-Host ("loop failed: " + $bad + " of " + $script:LoopChecks) }
    return ($bad -eq 0)
}
