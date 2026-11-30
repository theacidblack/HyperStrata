# HyperStrata lab - Settings tab: engine, model folders and the CPU cores the
# engine may use. The selection is a real limiter, so it is stored as physical
# core indices (cores mode) or logical processor numbers (threads mode) and the
# engine receives exactly that list.

$script:SettingsOff = 0


# The optional `hyperlab` command. The shim lives in the user's own
# %LOCALAPPDATA%\HyperStrata\bin, never in a system folder. Installing adds one
# PATH entry; removing deletes the shim, the entry and the empty folder, so the
# PC is left as it was.
function Get-HyperlabBinDir { return (Join-Path $env:LOCALAPPDATA "HyperStrata\bin") }
function Get-HyperlabShim { return (Join-Path (Get-HyperlabBinDir) "hyperlab.cmd") }

function Test-HyperlabOnPath {
    $bin = Get-HyperlabBinDir
    $p = "$([Environment]::GetEnvironmentVariable('PATH', 'User'))"
    foreach ($x in @($p.Split(';'))) {
        if ($x -and ($x.TrimEnd('\') -eq $bin.TrimEnd('\'))) { return $true }
    }
    return $false
}

function Test-HyperlabInstalled {
    return ((Test-Path -LiteralPath (Get-HyperlabShim)) -and (Test-HyperlabOnPath))
}

function Install-HyperlabCommand {
    $bat = Join-Path $script:Root 'hyper_lab.bat'
    if (-not (Test-Path -LiteralPath $bat)) { return "hyper_lab.bat is not in this folder" }
    $bin = Get-HyperlabBinDir
    New-Item -ItemType Directory -Path $bin -Force | Out-Null
    $lines = @(
        "@echo off",
        "rem HyperStrata lab, started from any folder by the hyperlab command.",
        ("call `"$bat`" %*")
    )
    Set-Content -LiteralPath (Get-HyperlabShim) -Value $lines -Encoding ASCII
    if (-not (Test-HyperlabOnPath)) {
        $p = "$([Environment]::GetEnvironmentVariable('PATH', 'User'))"
        $parts = @($p.Split(';') | Where-Object { $_ })
        [Environment]::SetEnvironmentVariable('PATH', ((@($parts) + @($bin)) -join ';'), 'User')
    }
    return ""
}

function Remove-HyperlabCommand {
    $shim = Get-HyperlabShim
    if (Test-Path -LiteralPath $shim) { Remove-Item -LiteralPath $shim -Force }
    $bin = Get-HyperlabBinDir
    $p = "$([Environment]::GetEnvironmentVariable('PATH', 'User'))"
    $parts = @($p.Split(';') | Where-Object { $_ -and ($_.TrimEnd('\') -ne $bin.TrimEnd('\')) })
    [Environment]::SetEnvironmentVariable('PATH', ($parts -join ';'), 'User')
    # The folder was ours and is empty now; remove it and its parent when empty.
    try {
        if ((Test-Path -LiteralPath $bin) -and @(Get-ChildItem -LiteralPath $bin -Force).Count -eq 0) {
            Remove-Item -LiteralPath $bin -Force
            $up = Split-Path -Parent $bin
            if ((Test-Path -LiteralPath $up) -and @(Get-ChildItem -LiteralPath $up -Force).Count -eq 0) {
                Remove-Item -LiteralPath $up -Force
            }
        }
    } catch { }
    return ""
}

function Get-CoreThreadListText([int]$core) {
    $topo = @(Get-CpuTopology)
    if ($core -lt 0 -or $core -ge $topo.Count) { return "" }
    return (@($topo[$core].Threads) -join ",")
}

function Get-CoreLogicalText($list) {
    $parts = @()
    foreach ($i in @($list)) {
        $t = Get-PrimaryThread ([int]$i)
        if ($t -ge 0) { $parts += $t }
    }
    return ($parts -join ",")
}

function Get-CoreSourceText {
    $base = "default"
    switch ("$($script:CoreSource)") {
        "saved"       { $base = "saved choice" }
        "missing"     { $base = "default, no settings file" }
        "changed"     { $base = "default, machine changed" }
        "invalid"     { $base = "default, saved list was not usable" }
        "unavailable" { $base = "topology unavailable" }
    }
    return $base
}

function Get-ThreadOrder {
    $all = @()
    foreach ($c in @(Get-CpuTopology)) { foreach ($t in @($c.Threads)) { $all += [int]$t } }
    return @($all | Sort-Object -Unique)
}

function Screen-CorePick($lay) {
    $specs = Get-SpecsCached
    $topo = @(Get-CpuTopology)
    $coreCount = $topo.Count
    $threadCount = Get-TopoThreadCount
    $capCores = Get-CoreCap $specs
    $mode = "$($script:CoreMode)"
    $rows = $coreCount
    if ($mode -eq "threads") { $rows = $threadCount }
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add((Section "PERFORMANCE"))
    [void]$body.Add((Pad (C $script:Text (Trunc-End "$($specs.CPU)" ($lay.Inner - $script:Gutter)))))
    $capWord = "cores"
    if ($capCores -eq 1) { $capWord = "core" }
    [void]$body.Add((Pad (Mute ("$coreCount cores / $threadCount threads   max $capCores $capWord for the model"))))
    if ($mode -eq "threads") {
        [void]$body.Add((Pad ((C $script:Accent "MODE threads") + (Mute ("   leave at least 4 logical processors to the system")))))
    } else {
        [void]$body.Add((Pad ((C $script:Accent "MODE cores") + (Mute ("   one primary thread per core; 4-6-8 cores, the last ones, is the target")))))
    }
    if (($coreCount - $capCores) -lt 2) {
        [void]$body.Add((Pad (C $script:Warn "The system reserve cannot be met on this CPU.")))
    }
    [void]$body.Add("")
    if ($mode -eq "threads") {
        [void]$body.Add(("    " + (Mute ("THREAD".PadRight(11) + "CORE".PadRight(11) + "USE"))))
    } else {
        [void]$body.Add(("    " + (Mute ("CORE".PadRight(9) + "THREADS".PadRight(14) + "USE"))))
    }
    $room = $lay.Body - $body.Count
    if ($room -lt 1) { $room = 1 }
    if ($rows -lt 1) { $rows = 1 }
    if ($script:CoreCursor -ge $rows) { $script:CoreCursor = $rows - 1 }
    if ($script:CoreCursor -lt 0) { $script:CoreCursor = 0 }
    $first = Win-Start $script:CoreCursor $room $rows
    $last = [Math]::Min($rows, $first + $room)
    if ($mode -eq "threads") {
        $order = @(Get-ThreadOrder)
        for ($r = $first; $r -lt $last; $r++) {
            $t = [int]$order[$r]
            $ci = Get-CoreForThread $t
            $on = (@($script:ThreadSel) -contains $t)
            $mark = "[ ]"
            if ($on) { $mark = "[x]" }
            $threadCol = ("Thread $t").PadRight(11)
            $coreCol = ("core $ci").PadRight(11)
            if ($r -eq $script:CoreCursor) {
                [void]$body.Add((Row-Sel ("  > " + $threadCol + $coreCol + $mark) $lay.Inner))
            } else {
                $col = $script:Muted
                if ($on) { $col = $script:Text }
                [void]$body.Add("    " + (C $col $threadCol) + (Mute $coreCol) + (C $col $mark))
            }
        }
    } else {
        for ($i = $first; $i -lt $last; $i++) {
            $on = (@($script:CoreSel) -contains $i)
            $mark = "[ ]"
            if ($on) { $mark = "[x]" }
            $th = Get-CoreThreadListText $i
            $coreCol = ("Core $i").PadRight(9)
            $thCol = ("threads " + $th).PadRight(14)
            $suffix = ""
            if ($on) { $suffix = " t" + (Get-PrimaryThread $i) }
            if ($i -eq $script:CoreCursor) {
                [void]$body.Add((Row-Sel ("  > " + $coreCol + $thCol + $mark + $suffix) $lay.Inner))
            } else {
                $col = $script:Muted
                if ($on) { $col = $script:Text }
                [void]$body.Add("    " + (C $col $coreCol) + (Mute $thCol) + (C $col $mark) + (C $script:Accent2 $suffix))
            }
        }
    }
    if ($rows -gt $room) {
        [void]$body.Add((Pad (Mute (Win-Label $first $room $rows))))
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    $hint = (Get-ScreenHints "CorePick" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "CPU cores" }
}

function Screen-Settings($lay) {
    if ($script:CorePick -and $script:PinningAvailable) { return (Screen-CorePick $lay) }
    if ($script:CorePick) { $script:CorePick = $false }
    $specs = Get-SpecsCached
    $topo = @(Get-CpuTopology)
    $coreCount = $topo.Count
    $threadCount = Get-TopoThreadCount
    $cap = Get-CoreCap $specs
    $capWord = "cores"
    if ($cap -eq 1) { $capWord = "core" }
    $tick = Get-LabTick
    $body = New-Object System.Collections.ArrayList

    [void]$body.Add((Section "ENGINE"))
    if (Test-Path -LiteralPath $script:Engine) {
        $e = Get-Item -LiteralPath $script:Engine
        $size = ([math]::Round($e.Length / 1MB, 1)).ToString() + " MB"
        [void]$body.Add((Field "path" (C $script:Text (Trunc-Path $script:Engine (Field-Room $lay.Inner)))))
        [void]$body.Add((Field "built" (Mute ($e.LastWriteTime.ToString("dd MMM yyyy HH:mm")))))
        [void]$body.Add((Field "size" (Mute $size)))
    } else {
        [void]$body.Add((Field "path" (C $script:Bad "not installed")))
    }
    [void]$body.Add((Pad ((KC "U") + (C $script:Text " install an engine file you built or trust") + (Mute "   Build is the normal path"))))
    [void]$body.Add((Pad ((KC "F") + (C $script:Text " build from a source folder") + (Mute "   the current engine is saved first"))))
    $backs = @(Get-EngineBackups)
    if ($backs.Count -gt 0) {
        $shown = [Math]::Min(5, $backs.Count)
        [void]$body.Add((Field "saved" ((C $script:Text "$($backs.Count)") + (Mute ("   keys 1-" + $shown + " restore the newest")))))
    }
    $keepN = Get-EngineKeepValue
    [void]$body.Add((Field "kept" ((C $script:Text "$keepN") + (Mute "   ") + (KC "V") + (Mute " versions"))))

    [void]$body.Add("")
    [void]$body.Add((Section "LAB"))
    # One lab setting on its own row, in the same label column as the rest.
    [void]$body.Add((Field "refresh" ((C $script:Text "$tick s") + (Mute "   ") + (KC "T") + (Mute " changes"))))
    if (Test-LabWindows) {
        $cmdState = "off"
        $cmdTail = "   " + (KC "P") + (Mute " installs")
        if (Test-HyperlabInstalled) {
            $cmdState = "installed"
            $cmdTail = "   " + (KC "P") + (Mute " removes")
        }
        [void]$body.Add((Field "command" ((C $script:Text $cmdState) + $cmdTail)))
    }
    $logState = "off"
    if (Test-RunLogsOn) { $logState = "on" }
    [void]$body.Add((Field "run logs" ((C $script:Text $logState) + (Mute "   ") + (KC "L") + (Mute " toggles; off keeps no file after a run"))))

    [void]$body.Add("")
    [void]$body.Add((Section "MODELS"))
    $folders = @(Get-ModelFolders).Count
    $total = 0
    $ready = 0
    if ($script:Cat) {
        $total = @($script:Cat.models).Count
        $map = Get-ReadyMap
        foreach ($m in @($script:Cat.models)) { if ($map["$($m.id)"]) { $ready++ } }
    }
    [void]$body.Add((Field "folders" ((C $script:Text "$folders") + (Mute " model folder(s)"))))
    [void]$body.Add((Field "ready" ((C $script:Text "$ready") + (Mute (" of " + $total + " models")))))
    [void]$body.Add("")
    [void]$body.Add((Section "PERFORMANCE"))
    if (-not $script:PinningAvailable) {
        $reason = "$($script:PinningReason)"
        if (-not $reason) { $reason = "topology unreadable" }
        [void]$body.Add((Field "CPU cores" (C $script:Warn ("pinning unavailable on this CPU (" + $reason + ")"))))
        $specs = Get-SpecsCached
        $cores = [int]$specs.Cores
        $auto = [Math]::Max(1, [Math]::Min([int][Math]::Floor($cores * 0.8), $cores - 2))
        [void]$body.Add((Field "threads" ((C $script:Text "$auto") + (Mute "   plain --threads, no core pinning"))))
        [void]$body.Add((Field "source" (Mute (Get-CoreSourceText))))
        [void]$body.Add((Pad (Mute "The run still starts; this CPU's layout cannot be pinned safely.")))
    } else {
        $mode = "$($script:CoreMode)"
        $label = "CPU cores"
        $countText = "$(@($script:CoreSel).Count) of $coreCount"
        $logical = Get-CoreLogicalText @($script:CoreSel)
        if ($mode -eq "threads") {
            $label = "Threads"
            $countText = "$(@($script:ThreadSel).Count) of $threadCount"
            $logical = (@($script:ThreadSel) -join ",")
        }
        $tail = "   " + (KC "[enter]") + (Mute " change")
        $budget = (Field-Room $lay.Inner) - $countText.Length - 11 - 17
        if ($budget -lt 12) {
            $tail = ""
            $budget = (Field-Room $lay.Inner) - $countText.Length - 11
        }
        if ($budget -lt 4) { $budget = 4 }
        $logical = Trunc-End $logical $budget
        $row = (" " * $script:Gutter) + (Mute (PadT $label ($script:LabelW + 2))) +
               (C $script:Accent $countText) + (Mute ("   logical " + $logical)) + $tail
        [void]$body.Add($row)
        [void]$body.Add((Field "mode" ((C $script:Warn $mode) + (Mute "   M switches mode in the picker"))))
        [void]$body.Add((Field "limit" ((C $script:Warn "$cap $capWord max") + (Mute "   80% of cores, 2 cores left for the system"))))
        [void]$body.Add((Field "source" (Mute (Get-CoreSourceText))))
        if (($coreCount - $cap) -lt 2) {
            [void]$body.Add((Pad (C $script:Warn "The system reserve cannot be met on this CPU.")))
        }
        if ($mode -eq "threads") {
            [void]$body.Add((Pad (Mute "Logical processors are pinned as chosen; SMT siblings are allowed in this mode.")))
        } else {
            [void]$body.Add((Pad (Mute "One thread per chosen physical core; SMT siblings are never used.")))
        }
    }

    $body = Get-ScrolledBody @($body) $lay.Body ([ref]$script:SettingsOff)
    $hint = (Get-ScreenHints "Settings" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "Settings" }
}

function Open-CorePick {
    if (-not $script:PinningAvailable) {
        $reason = "$($script:PinningReason)"
        if (-not $reason) { $reason = "topology unreadable" }
        Toast ("CPU pinning is unavailable on this CPU (" + $reason + ")")
        return
    }
    $script:CoreBackup = @{ Mode = "$($script:CoreMode)"; Cores = @($script:CoreSel); Threads = @($script:ThreadSel) }
    $script:CoreCursor = 0
    $script:CorePick = $true
}

function Set-CoreMode([string]$mode) {
    if ($mode -eq "threads") {
        $prim = @()
        foreach ($c in @($script:CoreSel)) { $prim += (Get-PrimaryThread ([int]$c)) }
        $script:ThreadSel = @($prim | Where-Object { $_ -ge 0 } | Sort-Object -Unique)
        $script:CoreMode = "threads"
    } else {
        $cores = @()
        foreach ($t in @($script:ThreadSel)) {
            $ci = Get-CoreForThread ([int]$t)
            if ($ci -ge 0) { $cores += $ci }
        }
        if ($cores.Count -eq 0) {
            foreach ($c in @($script:CoreSel)) { $cores += [int]$c }
        }
        $script:CoreSel = @($cores | Sort-Object -Unique)
        $script:CoreMode = "cores"
    }
}

function Close-CorePick([bool]$apply) {
    if (-not $apply) {
        if ($script:CoreBackup) {
            $script:CoreMode = "$($script:CoreBackup.Mode)"
            $script:CoreSel = @($script:CoreBackup.Cores)
            $script:ThreadSel = @($script:CoreBackup.Threads)
        }
        $script:CoreBackup = @()
        $script:CorePick = $false
        return
    }
    $specs = Get-SpecsCached
    $capCores = Get-CoreCap $specs
    $threadCount = Get-TopoThreadCount
    $topoCount = @(Get-CpuTopology).Count
    if ($script:CoreMode -eq "threads") {
        $sel = @($script:ThreadSel | Sort-Object -Unique)
        if ($sel.Count -lt 1) { Toast "pick at least one logical processor"; return }
        if ($sel.Count -gt (Get-ThreadCap)) {
            Toast ("at most " + (Get-ThreadCap) + " threads; leave 4 logical processors to the system")
            return
        }
        $cores = @()
        foreach ($t in $sel) {
            $ci = Get-CoreForThread ([int]$t)
            if ($ci -lt 0) { Toast "that logical processor is not on this CPU"; return }
            $cores += $ci
        }
        $cores = @($cores | Sort-Object -Unique)
        if ($cores.Count -gt $capCores) {
            Toast ("at most $capCores cores; 2 cores stay with the system")
            return
        }
        Save-LabSettings "threads" $cores $sel
        $script:CoreMode = "threads"
        $script:CoreSel = @($cores)
        $script:ThreadSel = @($sel)
    } else {
        $sel = @($script:CoreSel | Sort-Object -Unique)
        if ($sel.Count -lt 1) { Toast "pick at least one core"; return }
        if ($sel.Count -gt $capCores) { Toast ("at most $capCores cores; 2 cores stay with the system"); return }
        foreach ($v in $sel) {
            if ($v -lt 0 -or $v -ge $topoCount) { Toast "that core is not on this CPU"; return }
        }
        $prim = @()
        foreach ($v in $sel) { $prim += (Get-PrimaryThread ([int]$v)) }
        Save-LabSettings "cores" $sel $prim
        $script:CoreMode = "cores"
        $script:CoreSel = @($sel)
        $script:ThreadSel = @($prim)
    }
    $script:CoreSource = "saved"
    $script:CorePick = $false
    $script:CoreBackup = @()
    $what = (@($script:CoreSel) -join ",")
    if ($script:CoreMode -eq "threads") { $what = (@($script:ThreadSel) -join ",") }
    Toast ("CPU cores saved: " + $what)
}

function Handle-CorePickKey($k) {
    if (-not $script:PinningAvailable) { Close-CorePick $false; return }
    $specs = Get-SpecsCached
    $topo = @(Get-CpuTopology)
    $coreCount = $topo.Count
    $threadCount = Get-TopoThreadCount
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $rows = $coreCount
    if ($script:CoreMode -eq "threads") { $rows = $threadCount }
    if ($kn -eq "Escape" -or $kn -eq "Backspace") { Close-CorePick $false; return }
    if ($kn -eq "Enter") { Close-CorePick $true; return }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return }
    if ($kn -eq "UpArrow" -or $kc -eq "W") {
        if ($script:CoreCursor -gt 0) { $script:CoreCursor-- }
        return
    }
    if ($kn -eq "DownArrow" -or $kc -eq "S") {
        if ($script:CoreCursor -lt ($rows - 1)) { $script:CoreCursor++ }
        return
    }
    $page = [Math]::Max(1, $script:Lay.Body - 8)
    if ($kn -eq "PageUp") { $script:CoreCursor = [Math]::Max(0, $script:CoreCursor - $page); return }
    if ($kn -eq "PageDown") { $script:CoreCursor = [Math]::Min([Math]::Max(0, $rows - 1), $script:CoreCursor + $page); return }
    if ($kn -eq "Home") { $script:CoreCursor = 0; return }
    if ($kn -eq "End") { $script:CoreCursor = [Math]::Max(0, $rows - 1); return }
    if ($kc -eq "M") {
        if ($script:CoreMode -eq "threads") { Set-CoreMode "cores" } else { Set-CoreMode "threads" }
        $script:CoreCursor = 0
        return
    }
    if ($kc -eq "R") {
        $script:CoreSel = @(Get-DefaultCores $specs)
        $script:ThreadSel = @(Get-DefaultThreads $specs)
        $script:CoreCursor = 0
        Toast "reset to the default cores"
        return
    }
    if ($kc -eq " " -or $kn -eq "Spacebar") {
        if ($script:CoreMode -eq "threads") {
            $sel = @($script:ThreadSel)
            $order = @(Get-ThreadOrder)
            if ($script:CoreCursor -lt 0 -or $script:CoreCursor -ge $order.Count) { return }
            $t = [int]$order[$script:CoreCursor]
            if ($sel -contains $t) {
                $script:ThreadSel = @($sel | Where-Object { $_ -ne $t })
                return
            }
            if (($sel.Count + 1) -gt (Get-ThreadCap)) {
                Toast "leave at least 4 logical processors to the system"
                return
            }
            $cores = @{}
            foreach ($x in $sel) {
                $ci = Get-CoreForThread ([int]$x)
                if ($ci -ge 0) { $cores[$ci] = $true }
            }
            $ci = Get-CoreForThread $t
            if ($ci -ge 0) { $cores[$ci] = $true }
            if ($cores.Count -gt (Get-CoreCap $specs)) {
                Toast ("at most " + (Get-CoreCap $specs) + " cores; 2 cores stay with the system")
                return
            }
            $script:ThreadSel = @(@($sel + $t) | Sort-Object -Unique)
        } else {
            $sel = @($script:CoreSel)
            if ($sel -contains $script:CoreCursor) {
                $script:CoreSel = @($sel | Where-Object { $_ -ne $script:CoreCursor })
            } else {
                if (($sel.Count + 1) -gt (Get-CoreCap $specs)) {
                    Toast ("at most " + (Get-CoreCap $specs) + " cores; 2 cores stay with the system")
                    return
                }
                $script:CoreSel = @(@($sel + $script:CoreCursor) | Sort-Object -Unique)
            }
        }
        return
    }
}

function Get-LabRunConfigFiles {
    $dir = Join-Path $LabHome "run"
    return @(Get-ChildItem -LiteralPath $dir -Filter *.json -File -ErrorAction SilentlyContinue)
}

# Reset removes the lab's own data only: the model list, the settings, the
# build choice and the run configs. Model files, tokenizer packs, expert
# profiles and logs stay. A dated copy goes to the lab's backup folder first.
function Request-ResetLab {
    $act = {
        $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
        $name = "lab-reset-" + $stamp
        $dest = Join-Path $BackupDir $name
        try {
            if (-not (Test-Path -LiteralPath $dest)) { New-Item -ItemType Directory -Path $dest -Force | Out-Null }
            foreach ($f in @($UserCatalog, $SettingsFile, $BuildCfg)) {
                if (Test-Path -LiteralPath $f) { Copy-Item -LiteralPath $f -Destination $dest -Force }
            }
            $runCopy = Join-Path $dest "run"
            foreach ($f in @(Get-LabRunConfigFiles)) {
                if (-not (Test-Path -LiteralPath $runCopy)) { New-Item -ItemType Directory -Path $runCopy -Force | Out-Null }
                Copy-Item -LiteralPath $f.FullName -Destination $runCopy -Force
            }
            foreach ($f in @($UserCatalog, $SettingsFile, $BuildCfg)) {
                if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force }
            }
            foreach ($f in @(Get-LabRunConfigFiles)) { Remove-Item -LiteralPath $f.FullName -Force }
        } catch {
            Toast ("reset stopped: " + (One-Line $_.Exception.Message))
            return
        }
        $script:Build = $null
        $script:Cat = $null
        $script:CorePick = $false
        Load-All
        Toast ("lab data reset; the copy is in backup\" + $name)
    }.GetNewClosure()
    $script:Confirm = @{ Text = "reset the lab? it removes the model list, the settings, the build choice and the run configs. the model files stay; the lab saves a copy first."; Yes = $act }
}

function Cycle-LabTick {
    # 1 -> 2 -> 3 -> 4 -> 5 -> 1. The write goes through the one atomic writer,
    # so the cores selection in the same file is kept as it stands.
    $cur = Get-LabTick
    $next = 1
    if ($cur -lt 5) { $next = $cur + 1 }
    [void](Set-LabTick $next)
    Toast ("refresh every " + $next + " s")
}

function Request-HyperlabCommand {
    if (-not (Test-LabWindows)) { return }
    if (Test-HyperlabInstalled) {
        $act = {
            $e = Remove-HyperlabCommand
            if ($e) { Toast $e } else { Toast "hyperlab removed; its PATH entry is gone too" }
        }.GetNewClosure()
        $script:Confirm = @{ Text = "remove the hyperlab command? it deletes the shim and the PATH entry it added. hyper_lab.bat stays."; Yes = $act }
        return
    }
    $e = Install-HyperlabCommand
    if ($e) { Toast $e; return }
    Toast "hyperlab installed; open a new terminal to use it"
}

function Cycle-RunLogs {
    # Off by default: a user gets the live log on the Server page and no file on
    # disk. On keeps each run under the lab's logs folder so it can be read later.
    $next = -not (Test-RunLogsOn)
    [void](Set-LabLogRuns $next)
    if ($next) { Toast "run logs on: each run is kept under the lab's logs folder" }
    else { Toast "run logs off: no file is kept after a run" }
}

function Handle-SettingsKey($k) {
    if ($script:CorePick) { Handle-CorePickKey $k; return $true }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $page = [Math]::Max(1, $script:Lay.Body - 2)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { $script:SettingsOff = [Math]::Max(0, [int]$script:SettingsOff - 1); return $true }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { $script:SettingsOff = [int]$script:SettingsOff + 1; return $true }
    if ($kn -eq "PageUp") { $script:SettingsOff = [Math]::Max(0, [int]$script:SettingsOff - $page); return $true }
    if ($kn -eq "PageDown") { $script:SettingsOff = [int]$script:SettingsOff + $page; return $true }
    if ($kn -eq "Home") { $script:SettingsOff = 0; return $true }
    if ($kn -eq "End") { $script:SettingsOff = 9999; return $true }
    if (Use-EngineActions $kc) { return $true }
    if ($kc -eq "V") { Open-EngineList; return $true }
    if ($kc -eq "T") { Cycle-LabTick; return $true }
    if ($kc -eq "P" -and (Test-LabWindows)) { Request-HyperlabCommand; return $true }
    if ($kc -eq "L") { Cycle-RunLogs; return $true }
    if ($kn -eq "Enter" -or $kc -eq "C") { Open-CorePick; return $true }
    if ($kc -eq "R") { Request-ResetLab; return $true }
    return $false
}
