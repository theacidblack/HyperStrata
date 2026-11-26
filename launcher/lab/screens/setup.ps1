# HyperStrata lab - first start: choose a model folder and fill the covered models.

function Get-ModelBlurb($m) {
    $q = Get-QuantTag ("$($m.title) $($m.name)")
    if (-not $q) { $q = "$($m.title)" }
    if ($m.family -eq "flint") { return ($q + ": Flint 40B A2.5B, dense, no draft model, temp 1.0") }
    if ($m.family -eq "inkling2") { return ($q + ": Inkling 2 Mini, loop layout, KV q4_0 only: the engine refuses q8_0 and fp16 for this family") }
    if ($m.family -eq "tiel36") { return ($q + ": Cyber-Tiel coder distill of Qwen 3.6, native MTP draft") }
    return ($q + ": Qwen 3.6 35B A3B, native MTP draft, vision when an mmproj is paired")
}

function Get-QuantTag([string]$s) {
    if (-not $s) { return "" }
    if ($s -match '(?i)(Q[0-9]+_K_[A-Z0-9_]+|Q[0-9]+_[0-9]+|Q[0-9]+_K)') { return $Matches[1].ToUpperInvariant() }
    return ""
}

function Get-MatchScore($m, $file) {
    $mt = Get-QuantTag ("$($m.title) $($m.name)")
    $ft = Get-QuantTag "$($file.Name)"
    if (-not $mt -or -not $ft -or $mt -ne $ft) { return -1 }
    if ($file.Arch -and -not (Test-ArchFamily $file.Arch $m.family)) { return -1 }
    $score = 0
    if ((Get-FamilyGuess "$($file.Name)") -eq $m.family) { $score += 10 }
    $hay = ("$($m.title) $($m.name)").ToLowerInvariant()
    $name = "$($file.Name)".ToLowerInvariant()
    foreach ($w in @("qwen", "tiel", "flint", "inkling", "kat")) {
        if ($hay.Contains($w) -and $name.Contains($w)) { $score += 4 }
    }
    if ($name -match '(?i)mtp' -and $hay -match 'mtp') { $score += 2 }
    return $score
}

function Update-SetupMatch {
    $s = $script:Setup
    if (-not $s) { return 0 }
    $used = @{}
    $matched = 0
    foreach ($m in @($script:Cat.models)) {
        if ($m.gguf -and (Test-Path -LiteralPath $m.gguf)) {
            $used[$m.gguf] = $true
            $matched++
        }
    }
    foreach ($m in @($script:Cat.models)) {
        if ($m.gguf -and (Test-Path -LiteralPath $m.gguf)) { continue }
        $best = $null
        $bestScore = -1
        foreach ($f in @($s.Files)) {
            if ($used.ContainsKey($f.Path)) { continue }
            $sc = Get-MatchScore $m $f
            if ($sc -gt $bestScore) { $bestScore = $sc; $best = $f }
        }
        if ($best -and $bestScore -ge 10) {
            $m.gguf = $best.Path
            if ($best.Family) { $m.family = $best.Family }
            if ($best.Mmproj) { $m.mmproj = $best.Mmproj; $m.vision = $true }
            else { $m.mmproj = ""; $m.vision = $false }
            $used[$best.Path] = $true
            $matched++
        }
    }
    $s.Matched = $matched
    return $matched
}

# The folder scan runs in its own process. It used to run inside the key
# handler, so the window painted one frame and stopped answering until
# Get-Discovered returned. Now the key starts a job, the screen says
# "scanning <folder> ... <n> files" and the count grows, Esc cancels, and the
# event loop keeps painting and reading keys.
function Stop-SetupScanJob {
    $sn = $script:SetupScan
    if (-not $sn) { return }
    if ($sn.Job) {
        try { Stop-Job -Job $sn.Job -ErrorAction SilentlyContinue } catch { }
        try { Remove-Job -Job $sn.Job -Force -ErrorAction SilentlyContinue } catch { }
    }
    foreach ($f in @($sn.Progress, $sn.Result)) {
        if ($f) { try { Remove-Item -LiteralPath $f -Force -ErrorAction SilentlyContinue } catch { } }
    }
    $script:SetupScan = $null
}

function Start-SetupScan([string]$dir) {
    $s = $script:Setup
    if (-not $s) { return }
    Stop-SetupScanJob
    $tag = "$PID-" + [Guid]::NewGuid().ToString("N").Substring(0, 8)
    $progress = Join-Path $env:TEMP ("hyper-lab-scan-" + $tag + ".count")
    $result = Join-Path $env:TEMP ("hyper-lab-scan-" + $tag + ".json")
    $job = $null
    $sb = {
        param($Dir, $LabCode, $ProgressFile, $ResultFile)
        $ErrorActionPreference = "Stop"
        # The job is a fresh PowerShell: the two readers come from the lab's
        # own files, so the scan uses the same header reader as the lab.
        . (Join-Path $LabCode "gguf.ps1")
        . (Join-Path $LabCode "data.ps1")
        $found = @()
        try {
            # -Depth 3 bounds a loop in a folder junction: the walk returns.
            foreach ($f in @(Get-ChildItem -LiteralPath $Dir -Recurse -Filter *.gguf -File -ErrorAction SilentlyContinue -Depth 3)) {
                if ($f.Name -match '(?i)dspark|^mmproj|mmproj-') { continue }
                if ($f.Name -match '(?i)-0000[0-9]-of-|\.part$') { continue }
                if ($f.Length -lt 200MB) { continue }
                $found += $f
            }
        } catch { }
        $total = @($found).Count
        Set-Content -LiteralPath $ProgressFile -Value ("0/" + $total) -Encoding ASCII
        $out = @()
        $n = 0
        foreach ($f in $found) {
            # A file another process holds open, a short or damaged header, and
            # a file that is not a GGUF at all each end as a stated result, not
            # an exception. They are unreadable, never "wrong architecture".
            $problem = ""
            $arch = ""
            $magic = ""
            try {
                $fs = [IO.File]::Open($f.FullName, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
                try {
                    $buf = New-Object byte[] 4
                    $got = $fs.Read($buf, 0, 4)
                    if ($got -eq 4) { $magic = [Text.Encoding]::ASCII.GetString($buf) }
                } finally { $fs.Dispose() }
            } catch {
                $problem = "the file is locked or unreadable"
            }
            if (-not $problem) {
                if ($magic -ne "GGUF") { $problem = "the file is not a GGUF" }
                else {
                    try { $arch = "$(Read-GgufArch $f.FullName)" } catch { $arch = "" }
                    if (-not $arch) { $problem = "the header is truncated or has no architecture" }
                }
            }
            $mm = ""
            if ($arch) { try { $mm = "$(Find-Mmproj $f.FullName)" } catch { $mm = "" } }
            $out += [pscustomobject]@{
                Path = $f.FullName; Name = $f.Name; Family = (Get-FamilyGuess $f.Name)
                GB = [math]::Round($f.Length / 1GB, 2); Arch = $arch; Mmproj = $mm; Problem = $problem
            }
            $n++
            Set-Content -LiteralPath $ProgressFile -Value ($n.ToString() + "/" + $total) -Encoding ASCII
        }
        $json = ConvertTo-Json -InputObject @($out) -Depth 4
        Set-Content -LiteralPath $ResultFile -Value $json -Encoding UTF8
    }
    try { $job = Start-Job -Name ("lab-scan-" + $PID) -ScriptBlock $sb -ArgumentList $dir, $LabCode, $progress, $result } catch { $job = $null }
    $s.Stage = "scanning"
    $s.Scanned = $dir
    $s.Files = @()
    $s.Sel = 0
    $s.Matched = 0
    $s.Skipped = 0
    $s.Unreadable = 0
    $s.ScanCount = 0
    $s.ScanTotal = 0
    $s.ScanNote = ""
    if (-not $job) {
        $s.Stage = "match"
        $s.ScanNote = "the scan could not start; press R to try again"
        Toast "the scan could not start; press R to try again"
        return
    }
    $script:SetupScan = @{ Job = $job; Dir = $dir; Progress = $progress; Result = $result; Started = (Get-Date); Count = 0; Total = 0 }
}

# The old entry point, kept by name: every caller starts the background scan.
function Scan-SetupFolder([string]$dir) {
    Start-SetupScan $dir
}

function Cancel-SetupScan {
    $sn = $script:SetupScan
    $n = 0
    if ($sn) { $n = [int]$sn.Count }
    Stop-SetupScanJob
    $s = $script:Setup
    if ($s) {
        $s.Stage = "match"
        $s.Files = @()
        $s.Sel = 0
        $s.Matched = 0
        $s.Skipped = 0
        $s.Unreadable = 0
        $s.ScanNote = "scan cancelled at " + $n + " files; press R to scan again"
    }
    Toast ("scan cancelled at " + $n + " files")
}

# The part that must run in the lab's own process: the catalog, the launchers
# and the match. It is the same work the inline scan did after Get-Discovered,
# so the match list, the counts and the next action are unchanged.
function Complete-SetupScan($files) {
    $s = $script:Setup
    if (-not $s) { return }
    $s.Files = @($files | Sort-Object Family, Name)
    $s.Stage = "match"
    $s.Sel = 0
    $s.ScanNote = ""
    $runnable = @($s.Files | Where-Object { "$($_.Arch)" -in @("qwen35moe", "clover_moe", "flint", "inkling2") })
    $unreadable = @($s.Files | Where-Object { "$($_.Problem)" })
    $s.Unreadable = @($unreadable).Count
    $s.Skipped = @($s.Files).Count - @($runnable).Count - @($unreadable).Count
    if ($s.Skipped -lt 0) { $s.Skipped = 0 }
    $script:Cat.models = @(Sync-CatalogFromFiles $runnable)
    # A file with a paired mmproj becomes two launchers: text and pictures.
    # New-AutoLaunchers replaces by id, so a rescan never doubles a row. A
    # pictures row is skipped: the text row makes it.
    if (Get-Command New-AutoLaunchers -ErrorAction SilentlyContinue) {
        foreach ($m in @($script:Cat.models)) {
            if (Test-ModelIsPictures $m) { continue }
            [void](New-AutoLaunchers $m)
        }
        Save-Catalog $script:Cat
    }
    [void](Update-SetupMatch)
    $s.Matched = @($script:Cat.models | Where-Object { $_.gguf -and (Test-Path -LiteralPath $_.gguf) }).Count
}

# Called from Update-Pending every loop tick. It reads the count file while the
# job runs and finishes the scan once, in the lab's process.
function Update-SetupScan {
    $sn = $script:SetupScan
    if (-not $sn) { return }
    $s = $script:Setup
    if (-not $s) { Stop-SetupScanJob; return }
    if (Test-Path -LiteralPath $sn.Progress) {
        try {
            $t = "$(Get-Content -LiteralPath $sn.Progress -Raw -ErrorAction Stop)".Trim()
            if ($t -match '^(\d+)/(\d+)$') {
                $sn.Count = [int]$Matches[1]
                $sn.Total = [int]$Matches[2]
                $s.ScanCount = $sn.Count
                $s.ScanTotal = $sn.Total
            }
        } catch { }
    }
    $job = $sn.Job
    if ($job -and ("$($job.State)" -eq "Running" -or "$($job.State)" -eq "NotStarted")) {
        if (((Get-Date) - $sn.Started).TotalMinutes -gt 15) {
            Cancel-SetupScan
            if ($script:Setup) { $script:Setup.ScanNote = "the scan took too long and was stopped at " + $sn.Count + " files" }
        }
        return
    }
    $err = ""
    if ($job) {
        try {
            foreach ($e in @($job.ChildJobs[0].Error)) { if ("$e") { $err = "$e" } }
        } catch { }
        try { Remove-Job -Job $job -Force -ErrorAction SilentlyContinue } catch { }
    }
    $files = @()
    $readErr = ""
    if (Test-Path -LiteralPath $sn.Result) {
        try {
            $raw = "$(Get-Content -LiteralPath $sn.Result -Raw -ErrorAction Stop)"
            if ($raw.Trim()) {
                # Windows PowerShell 5.1 hands a JSON array back as one object,
                # so @() must wrap the parsed value, not the pipeline.
                $parsed = $raw | ConvertFrom-Json
                if ($null -ne $parsed) { $files = @($parsed) }
            }
        } catch { $readErr = $_.Exception.Message }
    }
    $script:SetupScan = $null
    foreach ($f in @($sn.Progress, $sn.Result)) {
        try { Remove-Item -LiteralPath $f -Force -ErrorAction SilentlyContinue } catch { }
    }
    $why = $readErr
    if (-not $why -and $job -and "$($job.State)" -eq "Failed") { $why = $err }
    if (-not $why -and $job -and "$($job.State)" -ne "Completed") { $why = "the scan did not finish" }
    if ($why) {
        $s.Stage = "match"
        $s.Files = @()
        $s.ScanNote = "the scan stopped: " + $why
        Toast ("scan stopped: " + $why)
        return
    }
    Complete-SetupScan $files
}

function Get-ForegroundWindow {
    try {
        if (-not ("Lab32.Win" -as [type])) {
            Add-Type -Namespace Lab32 -Name Win -MemberDefinition @"
[DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
"@ -ErrorAction Stop
        }
        return [Lab32.Win]::GetForegroundWindow()
    } catch { return [IntPtr]::Zero }
}

# The real Windows folder chooser, owned by the lab's window so it comes to the
# front. Ok=false means the dialog could not open at all (no shell, no COM),
# which is the only case where the built-in browser is offered.
function Select-FolderDialog([string]$start) {
    Show-StatusNow "opening the folder dialog ..."
    try {
        $shell = New-Object -ComObject Shell.Application -ErrorAction Stop
        $hwnd = Get-ForegroundWindow
        $root = 17
        $flags = 0x0001 -bor 0x0040
        $f = $shell.BrowseForFolder([int64]$hwnd, "Choose the folder that holds your model files", $flags, $root)
        if ($f) { return @{ Ok = $true; Path = [string]$f.Self.Path } }
        return @{ Ok = $true; Path = "" }
    } catch { } finally {
        Reset-LabPaint
    }
    return @{ Ok = $false; Path = "" }
}

function Select-GgufFile([string]$start) {
    return (Select-FileDialog $start "GGUF model (*.gguf)|*.gguf|All files (*.*)|*.*" "Choose the model file")
}

function Get-BrowseItems([string]$path) {
    $out = New-Object System.Collections.ArrayList
    if (-not $path) {
        foreach ($d in @([IO.DriveInfo]::GetDrives())) {
            if (-not $d.IsReady) { continue }
            [void]$out.Add(@{ Name = $d.Name; Path = $d.Name })
        }
        return @($out)
    }
    $up = ""
    try {
        $p = (Get-Item -LiteralPath $path -Force -ErrorAction Stop).Parent
        if ($p) { $up = $p.FullName }
    } catch { }
    [void]$out.Add(@{ Name = ".."; Path = $up })
    try {
        foreach ($d in @(Get-ChildItem -LiteralPath $path -Directory -Force -ErrorAction Stop | Sort-Object Name)) {
            if ($d.Name -eq "System Volume Information" -or $d.Name -eq '$RECYCLE.BIN') { continue }
            [void]$out.Add(@{ Name = $d.Name; Path = $d.FullName })
        }
    } catch { }
    return @($out)
}

function Start-Browse([string]$path) {
    $s = $script:Setup
    if (-not $s) { return }
    if ($path -and -not (Test-Path -LiteralPath $path -PathType Container)) { $path = "" }
    $s.Stage = "browse"
    $s.BrowsePath = "$path"
    $s.BrowseSel = 0
    $s.BrowseItems = @(Get-BrowseItems "$path")
}

# Remove one folder from the list, always behind the same confirm. The folder
# and its files stay on disk.
function Request-RemoveSetupFolder([string]$gone) {
    if (-not $gone) { Toast "this screen has nothing to remove"; return }
    $act = {
        [void](Remove-ModelFolder $gone)
        $ss = $script:Setup
        if ($ss) {
            $ss.Folders = @(Get-ModelFolders)
            if ($ss.FolderSel -ge @($ss.Folders).Count) { $ss.FolderSel = [Math]::Max(0, @($ss.Folders).Count - 1) }
        }
        Toast ("removed from the list: " + $gone)
    }.GetNewClosure()
    $script:Confirm = @{ Text = ("remove " + $gone + " from the model folder list? the folder and its files stay on disk."); Yes = $act }
}

function Start-Setup {
    # Setup can open from a build post while another page's modal is still up.
    Clear-Modal
    Stop-SetupScanJob
    $folders = @(Get-ModelFolders) + @(Get-SearchRoots)
    $folders = @($folders | Select-Object -Unique)
    $script:Setup = @{ Stage = "folder"; FolderSel = 0; Folders = @($folders); Files = @(); Sel = 0; Scanned = ""; Matched = 0; Skipped = 0; Unreadable = 0; ScanCount = 0; ScanTotal = 0; ScanNote = ""; BrowsePath = ""; BrowseSel = 0; BrowseItems = @() }
    $script:Mode = "setup"
    $script:Focus = "body"
}

function Finish-Setup([bool]$save) {
    $s = $script:Setup
    $firstReady = $null
    if ($save) {
        foreach ($m in @($script:Cat.models)) {
            # A pictures launcher keeps its mmproj: a missing file is reported by
            # Get-ModelProblem, and clearing it would make a duplicate text row.
            if (Test-ModelIsPictures $m) { continue }
            # Only clean up a vision row whose own model file is here. A model
            # on an offline drive keeps its mmproj and comes back when it mounts.
            if (-not $m.gguf -or -not (Test-Path -LiteralPath $m.gguf)) { continue }
            if ($m.vision -and (-not $m.mmproj -or -not (Test-Path -LiteralPath $m.mmproj))) {
                $m.vision = $false
                $m.mmproj = ""
            }
        }
        # Keep every row for an arch the engine runs, whether its file is on
        # this PC right now or not. The Models page shows a missing file as
        # "no file"; dropping the row would silently lose the launcher.
        $script:Cat.models = @($script:Cat.models | Where-Object { "$($_.arch)" -in @("qwen35moe","clover_moe","flint","inkling2") })
        Save-Catalog $script:Cat
        Reload-Catalog
        $total = @($script:Cat.models).Count
        $ready = 0
        $missing = 0
        foreach ($m in @($script:Cat.models)) {
            if ($m.gguf -and (Test-Path -LiteralPath $m.gguf)) {
                $ready++
                if (-not $firstReady) { $firstReady = $m }
            } else {
                $missing++
            }
        }
        # One toast, so the count is not overwritten by the start hint.
        $msg = "models ready: " + $ready + " of " + $total
        if ($missing -gt 0) { $msg += " (" + $missing + " with no file right now)" }
        if ($firstReady) { $msg += ". Press Enter to start " + $firstReady.title }
        Toast $msg
    } else {
        Toast "pick model files later: Models tab, O for a folder"
    }
    Stop-SetupScanJob
    $script:Setup = $null
    $script:Onboard = $null
    $script:Mode = "tab"
    if ($save -and $firstReady) {
        $script:Tab = "Launchers"
    } else {
        $script:Tab = "Models"
    }
    $script:Focus = "body"
    if (-not (Test-Path $script:Engine)) { Request-TunedBuild }
}

# The room a list has, counted the same way the screen draws it, so a page key
# and the visible rows always agree. The header row and the lines under the
# list are part of the count.
function Get-SetupFolderRoom($lay) {
    $s = $script:Setup
    if (-not $s -or -not $lay) { return 1 }
    $n = 9
    if (@($s.Folders).Count -eq 0) { $n += 2 }
    return [Math]::Max(1, $lay.Body - $n)
}

function Get-SetupMatchRoom($lay) {
    $s = $script:Setup
    if (-not $s -or -not $lay) { return 1 }
    $n = 2
    if ("$($s.ScanNote)") {
        $n++
    } else {
        $n++
        if ([int]$s.Skipped -gt 0) { $n++ }
        if ([int]$s.Unreadable -gt 0) { $n++ }
        if (@($s.Files).Count -eq 0) { $n += 3 }
    }
    $n += 4
    if (@(Get-ModelListOrdered).Count -gt 0) { $n++ }
    return [Math]::Max(1, $lay.Body - $n)
}

function Screen-Setup($lay) {
    $s = $script:Setup
    $body = New-Object System.Collections.ArrayList
    if ($s.Stage -eq "browse") {
        [void]$body.Add((Section "STEP 2  FIND YOUR MODELS"))
        [void]$body.Add((Pad (C $script:Text "Choose the folder that holds your model files.")))
        $p = "$($s.BrowsePath)"
        if (-not $p) { $p = "this PC" }
        if ($p.Length -gt ($lay.Inner - 4)) { $p = "..." + $p.Substring($p.Length - ($lay.Inner - 7)) }
        [void]$body.Add("  " + (C $script:Text $p))
        [void]$body.Add("")
        $items = @($s.BrowseItems)
        $room = [Math]::Max(1, $lay.Body - 7)
        $first = Win-Start $s.BrowseSel $room $items.Count
        $win = Win-Label $first $room $items.Count
        if ($win) { $body[0] = (Section "STEP 2  FIND YOUR MODELS" $win) }
        $i = $first
        while ($i -lt $items.Count -and ($i - $first) -lt $room) {
            if ($i -eq $s.BrowseSel) { [void]$body.Add((Row-Sel ("  > " + [string]$items[$i].Name) $lay.Inner)) }
            else { [void]$body.Add("    " + (C $script:Text ([string]$items[$i].Name))) }
            $i++
        }
        if ($items.Count -eq 0) { [void]$body.Add("  " + (Mute "No folders here.")) }
        [void]$body.Add("")
        [void]$body.Add("  " + (Mute "C uses the folder shown above. Enter opens a folder. V lists drives."))
        if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        $hint = (Get-ScreenHints "SetupBrowse" $lay.Inner)
        return @{ Body = @($body); Hint = $hint; Title = "Model folder" }
    }
    if ($s.Stage -eq "scanning") {
        [void]$body.Add((Section "STEP 2  FIND YOUR MODELS"))
        $dir = "$($s.Scanned)"
        $tail = " ...  " + [int]$s.ScanCount + " files"
        $room = [Math]::Max(8, $lay.Inner - 14)
        if ($dir.Length -gt $room) { $dir = "..." + $dir.Substring($dir.Length - $room) }
        [void]$body.Add((Pad ((C $script:Accent "scanning ") + (C $script:Text $dir) + (Mute $tail))))
        if ([int]$s.ScanTotal -gt 0) {
            [void]$body.Add((Pad (Mute ("of " + [int]$s.ScanTotal + " model files found; the list follows when the scan ends"))))
        }
        [void]$body.Add("")
        [void]$body.Add((Pad (Mute "The lab keeps answering. Esc stops the scan at once; Ctrl+C still quits the lab.")))
        if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        $hint = (Hints @(@("esc", "cancel the scan"), @("?", "keys")) $lay.Inner)
        return @{ Body = @($body); Hint = $hint; Title = "Model folder" }
    }
    if ($s.Stage -eq "folder") {
        $folders = @($s.Folders)
        $room = Get-SetupFolderRoom $lay
        $first = Win-Start $s.FolderSel $room $folders.Count
        $win = Win-Label $first $room $folders.Count
        [void]$body.Add((Section "STEP 2  FIND YOUR MODELS" $win))
        [void]$body.Add((Pad (C $script:Text "Where are your model files?")))
        [void]$body.Add("  " + (Mute "Add the folders that hold your model files. A model file ends in .gguf and is bigger than 200 MB."))
        [void]$body.Add("  " + (Mute "The lab links each picture file (mmproj) to its model and fills the models it can run."))
        [void]$body.Add("  " + (Mute "You need at least one model file. If you have none, stop and download one first."))
        [void]$body.Add("")
        # One gutter: the header and the rows both start at column 4.
        [void]$body.Add("  " + (Mute "  FOLDER"))
        if ($folders.Count -eq 0) {
            [void]$body.Add("  " + (Mute "no folders yet: A adds the folder that holds your models."))
            [void]$body.Add("")
        }
        $i = $first
        while ($i -lt $folders.Count -and ($i - $first) -lt $room) {
            $f = "$($folders[$i])"
            if ($f.Length -gt ($lay.Inner - 8)) { $f = $f.Substring(0, [Math]::Max(1, $lay.Inner - 11)) + "..." }
            if ($i -eq $s.FolderSel) {
                [void]$body.Add((Row-Sel ("  > " + $f) $lay.Inner))
            } else {
                [void]$body.Add("    " + (C $script:Text $f))
            }
            $i++
        }
        # The scan state belongs to the folder list: a user who scans, comes
        # back and scans again needs the counts, not a blank window.
        if (($lay.Body - $body.Count) -ge 7) {
            [void]$body.Add("")
            $scanAt = "$($s.Scanned)"
            if (-not $scanAt) { $scanAt = "no scan yet" }
            else { $scanAt = Trunc-Path $scanAt ([Math]::Max(10, $lay.Inner - 24)) }
            [void]$body.Add((Section "SCAN STATE" $scanAt))
            $found = @($s.Files).Count
            $labelW = 14
            [void]$body.Add((Pad ((Mute (PadT "model files" $labelW)) + (C $script:Text "$found"))))
            [void]$body.Add((Pad ((Mute (PadT "skipped" $labelW)) + (C $script:Warn "$([int]$s.Skipped)"))))
            [void]$body.Add((Pad ((Mute (PadT "unreadable" $labelW)) + (C $script:Bad "$([int]$s.Unreadable)"))))
        }
        [void]$body.Add("")
        [void]$body.Add("  " + (Mute "I adds a folder, X removes one from the list.  Enter scans the selected folder."))
        if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        $hint = (Get-ScreenHints "SetupFolder" $lay.Inner)
        return @{ Body = @($body); Hint = $hint; Title = "Model folder" }
    }
    $ordered = @(Get-ModelListOrdered)
    $room = Get-SetupMatchRoom $lay
    $first = Win-Start $s.Sel $room $ordered.Count
    $win = Win-Label $first $room $ordered.Count
    [void]$body.Add((Section "STEP 2  FIND YOUR MODELS" $win))
    [void]$body.Add((Pad ((Mute "scanned  ") + (C $script:Text $s.Scanned))))
    if ("$($s.ScanNote)") {
        [void]$body.Add("  " + (C $script:Warn "$($s.ScanNote)"))
    } else {
        [void]$body.Add("  " + (Mute ("Found " + @($s.Files).Count + " model files. " + @($script:Cat.models).Count + " launchers can run on this engine.")))
        if ([int]$s.Skipped -gt 0) {
            [void]$body.Add("  " + (C $script:Warn ($s.Skipped.ToString() + " skipped: this engine does not run their architecture.")))
        }
        if ([int]$s.Unreadable -gt 0) {
            [void]$body.Add("  " + (C $script:Warn ($s.Unreadable.ToString() + " unreadable: locked, truncated, or not a GGUF file.")))
        }
        if (@($s.Files).Count -eq 0) {
            [void]$body.Add("  " + (C $script:Warn "No usable model files here. The lab needs one .gguf bigger than 200 MB."))
            $where = "$($s.Scanned)"
            if ($where.Length -gt ($lay.Inner - 30)) { $where = "..." + $where.Substring($where.Length - ($lay.Inner - 33)) }
            [void]$body.Add("  " + (Mute ("Put one in " + $where + ", then press R.")))
            [void]$body.Add("  " + (Mute "C creates the lab's own models folder. F picks another folder."))
        }
    }
    [void]$body.Add("")
    $nw = [Math]::Max(10, $lay.Inner - 34)
    [void]$body.Add("    " + (Mute ("LAUNCHER".PadRight($nw) + "  " + "FILE")))
    $i = $first
    while ($i -lt $ordered.Count -and ($i - $first) -lt $room) {
        $m = $ordered[$i]
        $title = "$($m.title)"
        if ($title.Length -gt $nw) { $title = $title.Substring(0, [Math]::Max(1, $nw - 3)) + "..." }
        $file = "not set"
        if ($m.gguf) { $file = Split-Path -Leaf $m.gguf }
        if (Test-ModelIsPictures $m) { $file = "pictures: " + $file }
        elseif ($m.gguf -and $m.vision) { $file = "+pics " + $file }
        if ($file.Length -gt 30) { $file = $file.Substring(0, 27) + "..." }
        if ($i -eq $s.Sel) {
            [void]$body.Add((Row-Sel ("  > " + $title.PadRight($nw) + "  " + $file) $lay.Inner))
        } else {
            $col = $script:Warn
            if ($m.gguf -and (Test-Path -LiteralPath $m.gguf)) { $col = $script:Ok }
            [void]$body.Add("    " + (C $script:Text $title.PadRight($nw)) + "  " + (C $col $file))
        }
        $i++
    }
    [void]$body.Add("")
    $selModel = $null
    if ($s.Sel -ge 0 -and $s.Sel -lt $ordered.Count) { $selModel = $ordered[$s.Sel] }
    if ($selModel) {
        $blurb = Get-ModelBlurb $selModel
        if (("  " + $blurb).Length -gt $lay.Inner) { $blurb = $blurb.Substring(0, [Math]::Max(1, $lay.Inner - 6)) + "..." }
        [void]$body.Add("  " + (C $script:Accent2 "this: ") + (Mute $blurb))
    }
    [void]$body.Add("  " + (Mute "Enter saves the launchers.  E edits the selected one."))
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Get-ScreenHints "SetupMatch" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "Model folder" }
}

function Handle-SetupKey($k) {
    $s = $script:Setup
    if (-not $s) { $script:Mode = "tab"; return }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()

    # A scan in flight owns one key: Esc stops it at once and keeps the lab.
    # Everything else is ignored until the scan ends, so a key can never act on
    # a half-read folder.
    if ($s.Stage -eq "scanning") {
        if ($kn -eq "Escape" -or $kn -eq "Backspace") { Cancel-SetupScan; return }
        return
    }

    if ($s.Stage -eq "browse") {
        $items = @($s.BrowseItems)
        if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($s.BrowseSel -gt 0) { $s.BrowseSel-- }; return }
        if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($s.BrowseSel -lt $items.Count - 1) { $s.BrowseSel++ }; return }
        $page = [Math]::Max(1, $script:Lay.Body - 7)
        if ($kn -eq "PageUp") { $s.BrowseSel = [Math]::Max(0, $s.BrowseSel - $page); return }
        if ($kn -eq "PageDown") { $s.BrowseSel = [Math]::Min([Math]::Max(0, $items.Count - 1), $s.BrowseSel + $page); return }
        if ($kn -eq "Home") { $s.BrowseSel = 0; return }
        if ($kn -eq "End") { $s.BrowseSel = [Math]::Max(0, $items.Count - 1); return }
        if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return }
        if ($kc -eq "V") { Start-Browse ""; return }
        if ($kc -eq "C" -and $s.BrowsePath) { Scan-SetupFolder $s.BrowsePath; return }
        if ($kn -eq "Enter" -and $items.Count -gt 0) { Start-Browse ([string]$items[$s.BrowseSel].Path); return }
        if ($kn -eq "Escape" -or $kn -eq "Backspace") {
            if (-not $s.BrowsePath) { $s.Stage = "folder"; return }
            $up = ""
            try {
                $p = (Get-Item -LiteralPath $s.BrowsePath -Force -ErrorAction Stop).Parent
                if ($p) { $up = $p.FullName }
            } catch { }
            Start-Browse $up
            return
        }
        return
    }

    if ($kn -eq "Escape" -or $kn -eq "Backspace") {
        if ($s.Stage -eq "match") { $s.Stage = "folder"; return }
        Finish-Setup $false
        return
    }

    if ($s.Stage -eq "folder") {
        $folders = @($s.Folders)
        if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($s.FolderSel -gt 0) { $s.FolderSel-- }; return }
        if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($s.FolderSel -lt $folders.Count - 1) { $s.FolderSel++ }; return }
        $page = Get-SetupFolderRoom $script:Lay
        if ($kn -eq "PageUp") { $s.FolderSel = [Math]::Max(0, $s.FolderSel - $page); return }
        if ($kn -eq "PageDown") { $s.FolderSel = [Math]::Min([Math]::Max(0, $folders.Count - 1), $s.FolderSel + $page); return }
        if ($kn -eq "Home") { $s.FolderSel = 0; return }
        if ($kn -eq "End") { $s.FolderSel = [Math]::Max(0, $folders.Count - 1); return }
        if ($kc -eq "M") {
            $script:Edit = @{ Prompt = "model folder"; Value = ""; Kind = "setup-folder"; Key = ""; Model = $null }
            return
        }
        if ($kc -eq "I") {
            $pick = Select-FolderDialog ""
            if ($pick.Ok) {
                if ($pick.Path) {
                    [void](Add-ModelFolder $pick.Path)
                    $s.Folders = @(Get-ModelFolders)
                    $s.FolderSel = [Math]::Max(0, @($s.Folders).Count - 1)
                    Scan-SetupFolder $pick.Path
                }
                return
            }
            $here = "$($s.Scanned)"
            if (-not $here -and $folders.Count -gt 0 -and $s.FolderSel -lt $folders.Count) { $here = "$($folders[$s.FolderSel])" }
            Start-Browse $here
            return
        }
        if ($kc -eq "X" -or $kn -eq "Delete") {
            if ($folders.Count -gt 0) { Request-RemoveSetupFolder "$($folders[$s.FolderSel])" }
            else { Toast "this screen has nothing to remove" }
            return
        }
        if ($kc -eq "C") {
            $md = Join-Path $LabHome "models"
            if (-not (Test-Path -LiteralPath $md)) { New-Item -ItemType Directory -Path $md -Force | Out-Null }
            [void](Add-ModelFolder $md)
            $s.Folders = @(Get-ModelFolders)
            $s.FolderSel = [Math]::Max(0, @($s.Folders).Count - 1)
            Scan-SetupFolder $md
            Toast ("created " + $md + " - put a .gguf there, then press R")
            return
        }
        if ($kn -eq "Enter" -and $folders.Count -gt 0) {
            Scan-SetupFolder "$($folders[$s.FolderSel])"
            return
        }
        return
    }

    $all = @(Get-ModelListOrdered)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($s.Sel -gt 0) { $s.Sel-- }; return }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($s.Sel -lt $all.Count - 1) { $s.Sel++ }; return }
    $page = Get-SetupMatchRoom $script:Lay
    if ($kn -eq "PageUp") { $s.Sel = [Math]::Max(0, $s.Sel - $page); return }
    if ($kn -eq "PageDown") { $s.Sel = [Math]::Min([Math]::Max(0, $all.Count - 1), $s.Sel + $page); return }
    if ($kn -eq "Home") { $s.Sel = 0; return }
    if ($kn -eq "End") { $s.Sel = [Math]::Max(0, $all.Count - 1); return }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return }
    if ($kc -eq "T") { [void](Update-SetupMatch); Toast ("matched " + $s.Matched + " models"); return }
    if ($kc -eq "R" -and $s.Scanned) { Scan-SetupFolder $s.Scanned; return }
    if ($kc -eq "E" -and $all.Count -gt 0) {
        $idx = Get-ModelIndex $all[$s.Sel]
        Save-Catalog $script:Cat
        Reload-Catalog
        if ($idx -ge 0) {
            $script:EditIndex = $idx
            $script:Field = 0
            $script:Mode = "editor"
        }
        return
    }
    if ($kc -eq "F") { $s.Stage = "folder"; return }
    if ($kc -eq "P" -and $all.Count -gt 0) {
        $picked = Select-GgufFile "$($all[$s.Sel].gguf)"
        if ($picked) { $all[$s.Sel].gguf = $picked; [void](Update-SetupMatch); return }
        Open-Picker $all[$s.Sel] "setup" 0
        return
    }
    if ($kc -eq "M" -and $all.Count -gt 0) {
        $script:Edit = @{ Prompt = "GGUF path"; Value = "$($all[$s.Sel].gguf)"; Kind = "setup-path"; Key = ""; Model = $all[$s.Sel] }
        return
    }
    if ($kn -eq "Enter") { Finish-Setup $true; return }
}
