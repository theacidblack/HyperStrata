# HyperStrata lab - first start: choose a model folder and fill the covered models.

function Get-ModelBlurb($m) {
    $q = Get-QuantTag ("$($m.title) $($m.name)")
    if (-not $q) { $q = "$($m.title)" }
    $fam = "$($m.family)"
    $r = Get-ArchRow $fam
    if ($r -and $r.Blurbs -and $r.Blurbs.ContainsKey($fam)) { return ($q + "$($r.Blurbs[$fam])") }
    # An unknown family reads like the first row.
    $first = @(Get-ArchTable)[0]
    if ($first -and $first.Blurbs -and $first.Blurbs.ContainsKey("$($first.PresetFamily)")) {
        return ($q + "$($first.Blurbs["$($first.PresetFamily)"])")
    }
    return $q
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
    foreach ($w in @(Get-ArchMatchWords)) {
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
            if ($best.Mmproj) { $m.mmproj = $best.Mmproj }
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
        # The job is a fresh PowerShell. archs.ps1 loads first because the family
        # guess reads its table; when it was left out the job died on its first
        # file and the screen said only "the scan did not finish".
        function Write-ScanError($msg) {
            try {
                $o = [pscustomobject]@{ Error = "$msg" }
                Set-Content -LiteralPath $ResultFile -Value (ConvertTo-Json -InputObject $o -Depth 3) -Encoding UTF8
            } catch { }
        }
        try {
            . (Join-Path $LabCode "archs.ps1")
            . (Join-Path $LabCode "gguf.ps1")
            . (Join-Path $LabCode "data.ps1")
        } catch {
            Write-ScanError ("the scan could not load the lab's readers: " + $_.Exception.Message)
            return
        }
        try {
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
                $mm = ""
                $fam = ""
                try {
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
                    if (-not $problem) {
                        try { $fam = "$(Get-FamilyGuess $f.Name)" } catch { $fam = "" }
                        if ($arch) { try { $mm = "$(Find-Mmproj $f.FullName)" } catch { $mm = "" } }
                    }
                } catch {
                    if (-not $problem) { $problem = "the file could not be read: " + $_.Exception.Message }
                }
                # One unreadable file is a row with a reason, never the end of the scan.
                $out += [pscustomobject]@{
                    Path = $f.FullName; Name = $f.Name; Family = $fam
                    GB = [math]::Round($f.Length / 1GB, 2); Arch = $arch; Mmproj = $mm; Problem = $problem
                }
                $n++
                Set-Content -LiteralPath $ProgressFile -Value ($n.ToString() + "/" + $total) -Encoding ASCII
            }
            $json = ConvertTo-Json -InputObject @($out) -Depth 4
            Set-Content -LiteralPath $ResultFile -Value $json -Encoding UTF8
        } catch {
            Write-ScanError ("the scan stopped: " + $_.Exception.Message)
        }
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
    $runnable = @($s.Files | Where-Object { Test-ScanArch "$($_.Arch)" })
    $unreadable = @($s.Files | Where-Object { "$($_.Problem)" })
    $s.Unreadable = @($unreadable).Count
    $s.Skipped = @($s.Files).Count - @($runnable).Count - @($unreadable).Count
    if ($s.Skipped -lt 0) { $s.Skipped = 0 }
    # Remember the folder that was just scanned, so the next "O" opens on it and
    # an empty list can name it instead of asking the owner to find it again.
    if ("$($s.Scanned)" -and (Test-Path -LiteralPath "$($s.Scanned)")) {
        try { [void](Add-ModelFolder "$($s.Scanned)") } catch { }
    }
    # The scan can finish before the catalog was ever read (a first start whose
    # catalog file was missing), so the list is loaded here rather than assumed.
    if (-not $script:Cat) { $script:Cat = Get-Catalog }
    $script:Cat.models = @(Sync-CatalogFromFiles $runnable)
    # Discovery creates one text launcher per runnable file from its arch
    # preset. Pictures are opt in on that row, so a rescan never adds a second
    # launcher or resets the user's choice.
    Save-Catalog $script:Cat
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
        # A job that dies of a terminating error records the reason here and
        # leaves Error empty, so the reason is the only witness left.
        if (-not $err) {
            try {
                $r = $job.ChildJobs[0].JobStateInfo.Reason
                if ($r) { $err = "$($r.Exception.Message)"; if (-not $err) { $err = "$r" } }
            } catch { }
        }
        try { Remove-Job -Job $job -Force -ErrorAction SilentlyContinue } catch { }
    }
    $files = @()
    $readErr = ""
    $hasResult = Test-Path -LiteralPath $sn.Result
    if ($hasResult) {
        try {
            $raw = "$(Get-Content -LiteralPath $sn.Result -Raw -ErrorAction Stop)"
            if ($raw.Trim()) {
                # Windows PowerShell 5.1 hands a JSON array back as one object,
                # so @() must wrap the parsed value, not the pipeline.
                $parsed = $raw | ConvertFrom-Json
                # The job writes one object with an Error field when it cannot
                # finish, so a failed scan arrives with its own reason.
                $er = ""
                if ($parsed -and -not ($parsed -is [array])) {
                    try { $er = "$($parsed.Error)" } catch { $er = "" }
                }
                if ($er) { $readErr = $er }
                elseif ($null -ne $parsed) { $files = @($parsed) }
            }
        } catch { $readErr = $_.Exception.Message }
    }
    $state = ""
    if ($job) { $state = "$($job.State)" }
    $script:SetupScan = $null
    foreach ($f in @($sn.Progress, $sn.Result)) {
        try { Remove-Item -LiteralPath $f -Force -ErrorAction SilentlyContinue } catch { }
    }
    $why = $readErr
    if (-not $why -and $job -and $state -eq "Failed") { $why = $err }
    # The result file is the job's own last act, so its presence means the scan finished. The job
    # object's state is not a reliable witness: a stop, a removal or a lost child job has reported
    # "did not finish" over a scan whose result was already on disk.
    if (-not $why -and -not $hasResult -and $state -ne "Completed") {
        if ($err) { $why = $err } elseif ($state) { $why = "the scan did not finish (" + $state.ToLowerInvariant() + ")" }
        else { $why = "the scan did not finish" }
    }
    if ($why) {
        $s.Stage = "match"
        $s.Files = @()
        $s.ScanNote = "the scan stopped: " + $why
        Toast ("scan stopped: " + $why)
        return
    }
    try { Complete-SetupScan $files }
    catch {
        # A catalog that cannot be written is one sentence on the setup page,
        # never a dead event loop.
        $s.Stage = "match"
        $s.ScanNote = "the scan finished, but the launchers could not be saved: " + $_.Exception.Message
        Toast ("could not save launchers: " + $_.Exception.Message)
    }
}

# ---------------------------------------------------------------------------
# Scan check: drives the real job path on a synthetic folder, so a reader the
# job forgets to load, a filter that stops working, or a scan that dies on one
# bad file is caught here instead of by the owner.
# ---------------------------------------------------------------------------

function New-TestGguf([string]$path, [string]$arch, [long]$size = 210MB) {
    $dir = Split-Path -Parent $path
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $fs = [IO.File]::Create($path)
    try {
        $bw = New-Object IO.BinaryWriter($fs)
        $bw.Write([Text.Encoding]::ASCII.GetBytes("GGUF"))
        $bw.Write([uint32]3)
        $bw.Write([uint64]0)
        $bw.Write([uint64]1)
        $k = [Text.Encoding]::UTF8.GetBytes("general.architecture")
        $bw.Write([uint64]$k.Length)
        $bw.Write($k)
        $bw.Write([uint32]8)
        $v = [Text.Encoding]::UTF8.GetBytes($arch)
        $bw.Write([uint64]$v.Length)
        $bw.Write($v)
        $bw.Flush()
        $fs.SetLength($size)
    } finally { $fs.Dispose() }
    return $path
}

function Invoke-TestScan([string]$dir, [int]$TimeoutSec = 180) {
    $script:Setup = @{
        Stage = ""; Scanned = ""; Files = @(); Sel = 0; Matched = 0; Skipped = 0; Unreadable = 0
        ScanCount = 0; ScanTotal = 0; ScanNote = ""; Folders = @(); Step = 0
    }
    Start-SetupScan $dir
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ($script:SetupScan -and (Get-Date) -lt $deadline) {
        Update-SetupScan
        if ($script:Setup.ScanNote) { break }
        Start-Sleep -Milliseconds 100
    }
    if ($script:SetupScan) { Update-SetupScan }
    return $script:Setup
}

function Show-ScanCheck {
    $keep = @{
        Env = $env:LAB_HOME; Home = $script:LabHome; Cat = $script:UserCatalog; Build = $script:BuildCfg
        Set = $script:SettingsFile; Logs = $script:Logs; Packs = $script:Packs; Bak = $script:BackupDir
        Catalog = $script:Cat; Setup = $script:Setup; Scan = $script:SetupScan
    }
    $th = New-TestHome
    Use-TestHome $th
    # The owner's catalog was copied into the test home; the check needs a known
    # starting point, so it begins from an empty list.
    Set-Content -LiteralPath (Join-Path $th.Home "models.json") -Value '{"models":[]}' -Encoding UTF8
    $script:Cat = Get-Catalog
    $fails = 0
    $done = 0
    $say = {
        param([bool]$ok, [string]$what, [string]$why)
        if ($ok) { Write-Host ("  ok   " + $what) }
        else { Write-Host ("  FAIL " + $what + " - " + $why); $script:ScanCheckFails++ }
    }
    $script:ScanCheckFails = 0
    $root = Join-Path $th.Home "models"
    $lock = $null
    try {
        # One of each case a real folder holds.
        New-TestGguf (Join-Path $root "good-inkling.gguf") "inkling2" | Out-Null
        New-TestGguf (Join-Path $root "Qwen3.6-35B-A3B-test.gguf") "qwen35moe" | Out-Null
        New-TestGguf (Join-Path $root "nested\deep\deeper\nested.gguf") "flint" | Out-Null
        # A readable GGUF of an arch this engine does not run.
        New-TestGguf (Join-Path $root "unsupported.gguf") "llama" | Out-Null
        # Not a GGUF at all.
        $junk = Join-Path $root "junk.gguf"
        $fs = [IO.File]::Create($junk); $fs.SetLength(210MB); $fs.Dispose()
        # Held open with no sharing, so the scan sees a locked file, not a crash.
        $locked = New-TestGguf (Join-Path $root "locked.gguf") "inkling2"
        $lock = [IO.File]::Open($locked, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::None)
        # A non-ASCII leaf name must survive the job and the JSON file.
        $uni = Join-Path $root ("mod" + [char]0x00E9 + "le.gguf")
        New-TestGguf $uni "inkling2" | Out-Null
        # Filtered: too small, a picture projector, a split part, a temp part.
        New-TestGguf (Join-Path $root "small.gguf") "inkling2" 10MB | Out-Null
        New-TestGguf (Join-Path $root "mmproj-inkling.gguf") "clip" | Out-Null
        New-TestGguf (Join-Path $root "big-00001-of-00002.gguf") "inkling2" | Out-Null
        $part = Join-Path $root "half.part"; $fs = [IO.File]::Create($part); $fs.SetLength(210MB); $fs.Dispose()

        $s = Invoke-TestScan $root
        $files = @($s.Files)
        $by = @{}
        foreach ($f in $files) { $by["$($f.Name)"] = $f }

        & $say (("$($s.ScanNote)" -eq "")) "the scan finishes with no note" ("note: " + $s.ScanNote)
        & $say (("$($s.Stage)" -eq "match")) "the scan reaches the match stage" ("stage: " + $s.Stage)
        & $say (($files.Count -eq 7)) "seven files listed" ("listed " + $files.Count + ": " + (@($files | ForEach-Object { $_.Name }) -join ", "))
        & $say (($by.ContainsKey("good-inkling.gguf") -and $by["good-inkling.gguf"].Arch -eq "inkling2")) "a GGUF's own architecture is read" ("arch: " + $(if ($by.ContainsKey("good-inkling.gguf")) { $by["good-inkling.gguf"].Arch } else { "missing" }))
        & $say (($by.ContainsKey("Qwen3.6-35B-A3B-test.gguf") -and $by["Qwen3.6-35B-A3B-test.gguf"].Family -eq "qwen36")) "the family comes from the arch table" ("family: " + $(if ($by.ContainsKey("Qwen3.6-35B-A3B-test.gguf")) { $by["Qwen3.6-35B-A3B-test.gguf"].Family } else { "missing" }))
        & $say ($by.ContainsKey("nested.gguf")) "a file three folders down is found" "not listed"
        & $say (($by.ContainsKey("junk.gguf") -and $by["junk.gguf"].Problem -match "not a GGUF")) "a junk file is a stated row" ("problem: " + $(if ($by.ContainsKey("junk.gguf")) { $by["junk.gguf"].Problem } else { "missing" }))
        & $say (($by.ContainsKey("locked.gguf") -and $by["locked.gguf"].Problem -match "locked")) "a locked file is a stated row" ("problem: " + $(if ($by.ContainsKey("locked.gguf")) { $by["locked.gguf"].Problem } else { "missing" }))
        & $say ($by.ContainsKey(("mod" + [char]0x00E9 + "le.gguf"))) "a non-ASCII name survives" "not listed"
        & $say (-not $by.ContainsKey("small.gguf")) "a file under 200 MB is skipped" "it was listed"
        & $say (-not $by.ContainsKey("mmproj-inkling.gguf")) "a picture projector is skipped" "it was listed"
        & $say (-not $by.ContainsKey("big-00001-of-00002.gguf")) "a split part is skipped" "it was listed"
        & $say (-not $by.ContainsKey("half.part")) "a .part file is skipped" "it was listed"
        & $say (($s.Unreadable -eq 2)) "two unreadable rows counted" ("unreadable: " + $s.Unreadable)
        & $say (($s.Skipped -eq 1)) "one readable row is not a supported arch" ("skipped: " + $s.Skipped)
        & $say ((@($script:Cat.models).Count -eq 4)) "the catalog took the four supported files" ("rows: " + @($script:Cat.models).Count)
        # The shipped decode lever is per arch: Inkling and Flint route two experts
        # a token, so 2 is free; Qwen routes eight and keeps 6 (2 drops six of
        # eight and the answer turns to token soup). The canonical check below
        # pins the exact value for each arch.
        # Inkling's prefill arm is lookup 2 plus the BF16 loop controllers. A new
        # launcher built without them reads ~450 t/s instead of ~1100.
        # The canonical launcher per arch: the flags a created row must carry,
        # so a user builds on the shipped tuning instead of a bare default.
        $canon = @{
            "qwen35moe" = @{ "--max-context" = "131072"; "--kv" = "q4_0"; "--kv-rotate" = "on"; "--prompt-batch" = "1024"; "--window" = "8"; "--lookup" = "2"; "--tail-skip" = "2"; "--expert-swaps" = "64" }
            "flint"     = @{ "--max-context" = "131072"; "--kv" = "q4_0"; "--kv-rotate" = "on"; "--prompt-batch" = "1024"; "--window" = "1"; "--lookup" = "0"; "--tail-skip" = "2"; "--expert-swaps" = "64"; "--temperature" = "1"; "--top-p" = "0.95"; "--top-k" = "20" }
            "inkling2"  = @{ "--max-context" = "131072"; "--kv" = "q4_0"; "--kv-rotate" = "on"; "--prompt-batch" = "1024"; "--window" = "1"; "--lookup" = "2"; "--tail-skip" = "2"; "--expert-swaps" = "64"; "--attn-requant" = "q5_0"; "--loop-bf16" = "on" }
        }
        $drift = @()
        foreach ($r in @($script:Cat.models)) {
            $want = $canon["$($r.arch)"]
            if (-not $want) { continue }
            $mp = Convert-ArgsToMap $r
            foreach ($k in $want.Keys) {
                $same = ("$($mp[$k])" -eq "$($want[$k])")
                # Sampling is stored as a number: 1 and 1.0 are the same value.
                if (-not $same -and $k -in @("--temperature", "--top-p")) {
                    $a = 0.0; $b = 0.0
                    $same = ([double]::TryParse("$($mp[$k])", [ref]$a) -and [double]::TryParse("$($want[$k])", [ref]$b) -and $a -eq $b)
                }
                if (-not $same) { $drift += "$($r.family) $k=$(if ("$($mp[$k])") { $mp[$k] } else { 'absent' }) want $($want[$k])" }
            }
            # Qwen3.6's template keeps an earlier turn's thinking: the row ships on.
            if ("$($r.arch)" -eq "qwen35moe" -and -not (Test-RowOn (Get-RowField $r "preserve_thinking"))) {
                $drift += "$($r.family) preserve_thinking off"
            }
        }
        & $say ($drift.Count -eq 0) "a created launcher matches its arch's canonical flags" ($drift -join "; ")

        # A folder that is not there must end as an empty list, not an error.
        $s = Invoke-TestScan (Join-Path $root "no-such-folder")
        & $say (("$($s.ScanNote)" -eq "") -and @($s.Files).Count -eq 0) "a missing folder scans to nothing" ("note: " + $s.ScanNote + " files: " + @($s.Files).Count)

        # With the folder list cleared, setup still offers the folder the catalog
        # rows came from, so "O" can rescan without hunting for it again.
        Save-ModelFolders @()
        $mode = $script:Mode
        Start-Setup
        $offered = @($script:Setup.Folders)
        $script:Mode = $mode
        $script:Setup = $null
        & $say (($offered.Count -eq 1 -and "$($offered[0])" -eq $root)) "setup offers the folder the models came from" ("offered: " + ($offered -join ", "))
    } finally {
        if ($lock) { try { $lock.Dispose() } catch { } }
    }
    $fails = $script:ScanCheckFails
    $script:Cat = $keep.Catalog
    $script:Setup = $keep.Setup
    $script:SetupScan = $keep.Scan
    $env:LAB_HOME = $keep.Env
    $script:LabHome = $keep.Home
    $script:UserCatalog = $keep.Cat
    $script:BuildCfg = $keep.Build
    $script:SettingsFile = $keep.Set
    $script:Logs = $keep.Logs
    $script:Packs = $keep.Packs
    $script:BackupDir = $keep.Bak
    Remove-TestHome $th
    Write-Host ("scan:  19 checks, " + $fails + " failed")
    return ($fails -eq 0)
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
    $script:Onboard = $null
    $folders = @(Get-ModelFolders) + @(Get-SearchRoots)
    $folders = @($folders | Select-Object -Unique)
    # No folder remembered (the list was cleared, or this is a fresh home): the
    # rows that are already in the catalog know where they came from, so the one
    # folder that holds all of them is offered instead of an empty screen.
    if ($folders.Count -eq 0) {
        if (-not $script:Cat) { $script:Cat = Get-Catalog }
        $dirs = @()
        foreach ($m in @($script:Cat.models)) {
            if ($m.gguf -and (Test-Path -LiteralPath "$($m.gguf)")) { $dirs += (Split-Path -Parent "$($m.gguf)") }
        }
        $dirs = @($dirs | Select-Object -Unique)
        if ($dirs.Count -gt 0) {
            $common = $dirs[0]
            foreach ($d in $dirs) {
                while ($common -and -not $d.StartsWith($common, [StringComparison]::OrdinalIgnoreCase)) {
                    $common = Split-Path -Parent $common
                }
            }
            if ($common -and (Test-Path -LiteralPath $common)) { $folders = @($common) }
        }
    }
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
        $script:Cat.models = @($script:Cat.models | Where-Object { Test-ScanArch "$($_.arch)" })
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
