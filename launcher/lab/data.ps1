function Select-FileDialog([string]$start, [string]$filter, [string]$title) {
    # A modal dialog that opens behind the console is indistinguishable from a
    # hang. Say what is about to happen on the status row, give the dialog a
    # topmost owner so it comes to the front, then force the next frame.
    Show-StatusNow "opening the file dialog ..."
    $owner = $null
    try {
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        Add-Type -AssemblyName System.Drawing -ErrorAction Stop
        $d = New-Object System.Windows.Forms.OpenFileDialog
        $d.Title = $title
        $d.Filter = $filter
        $d.CheckFileExists = $true
        $d.RestoreDirectory = $true
        if ($start) {
            $dir = Split-Path -Parent $start
            if ($dir -and (Test-Path -LiteralPath $dir)) { $d.InitialDirectory = $dir }
        }
        $owner = New-Object System.Windows.Forms.Form
        $owner.Text = "HyperStrata"
        $owner.TopMost = $true
        $owner.ShowInTaskbar = $false
        $owner.FormBorderStyle = [System.Windows.Forms.FormBorderStyle]::None
        $owner.StartPosition = [System.Windows.Forms.FormStartPosition]::CenterScreen
        $owner.ClientSize = New-Object System.Drawing.Size(1, 1)
        $owner.Show()
        [void]$owner.Activate()
        if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { return $d.FileName }
    } catch { } finally {
        if ($owner) { try { $owner.Close(); $owner.Dispose() } catch { } }
        Reset-LabPaint
    }
    return ""
}
# HyperStrata lab - catalog, hardware, build settings, server state and discovery.

function Get-Heat($file) {
    $counts = @{}
    $layers = 0
    $experts = 0
    $total = [long]0
    if (-not $file -or -not (Test-Path $file)) { return @{ Counts = $counts; Layers = 0; Experts = 0; Total = 0 } }
    foreach ($line in Get-Content $file) {
        $p = $line -split '\s+'
        if ($p.Count -lt 3) { continue }
        $l = 0; $e = 0; $c = [long]0
        if (-not [int]::TryParse($p[0], [ref]$l)) { continue }
        if (-not [int]::TryParse($p[1], [ref]$e)) { continue }
        if (-not [long]::TryParse($p[2], [ref]$c)) { continue }
        if (-not $counts.ContainsKey($l)) { $counts[$l] = @{} }
        $counts[$l][$e] = $c
        if ($l + 1 -gt $layers) { $layers = $l + 1 }
        if ($e + 1 -gt $experts) { $experts = $e + 1 }
        $total += $c
    }
    return @{ Counts = $counts; Layers = $layers; Experts = $experts; Total = $total }
}

function Get-HeatColor($v) {
    $p = [math]::Min(1.0, [math]::Max(0.0, $v))
    if ($p -le 0.35) { $r = [int](180 * ($p / 0.35)); $g = [int](90 * ($p / 0.35)); $b = [int](10 * ($p / 0.35)) }
    elseif ($p -le 0.7) { $q = ($p - 0.35) / 0.35; $r = [int](180 + 60 * $q); $g = [int](90 + 110 * $q); $b = [int](10 + 20 * $q) }
    else { $q = ($p - 0.7) / 0.3; $r = [int](240 + 15 * $q); $g = [int](200 + 30 * $q); $b = [int](30 + 40 * $q) }
    return "$r;$g;$b"
}

# Every lab data file is written this way: the new text goes to <file>.tmp, the
# old file is copied to <file>.bak, then the temp file replaces the original.
# A failed write throws to the caller, which shows one sentence; it never exits
# the lab.
function Write-TextFileAtomic([string]$path, [string]$text) {
    if (-not $path) { throw "no file path to write" }
    $dir = Split-Path -Parent $path
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $tmp = $path + ".tmp"
    Set-Content -LiteralPath $tmp -Value $text -Encoding UTF8 -ErrorAction Stop
    if (Test-Path -LiteralPath $path) {
        Copy-Item -LiteralPath $path -Destination ($path + ".bak") -Force -ErrorAction Stop
    }
    Move-Item -LiteralPath $tmp -Destination $path -Force -ErrorAction Stop
}

# Parse one JSON file and say whether it was readable, without guessing. A
# missing file is not damage. The model list loader uses this so a half-written
# file is never treated as an empty catalog.
function Read-JsonFileState([string]$path) {
    $out = @{ Exists = $false; Ok = $false; Json = $null; Reason = "" }
    if (-not (Test-Path -LiteralPath $path)) { return $out }
    $out.Exists = $true
    try {
        $raw = Get-Content -LiteralPath $path -Raw -ErrorAction Stop
        if ([string]::IsNullOrWhiteSpace($raw)) { $out.Reason = "the file is empty"; return $out }
        $j = $raw | ConvertFrom-Json -ErrorAction Stop
        if ($null -eq $j) { $out.Reason = "the file holds no JSON"; return $out }
        $out.Json = $j
        $out.Ok = $true
    } catch {
        $out.Reason = "the JSON does not parse"
    }
    return $out
}

# ---------------------------------------------------------------------------
# Engine versions: the arch table, the engines.json store, the on-disk rows,
# the backup keep count and the --version reader. One place for each, so the
# screens, the build plan and the launch guard never disagree.
# ---------------------------------------------------------------------------

# The consumer card lanes this engine supports. One table for the lab.
function Get-EngineArchTable {
    return [ordered]@{
        "61"  = "GTX 10"
        "75"  = "GTX 16, RTX 20"
        "86"  = "RTX 30"
        "89"  = "RTX 40"
        "120" = "RTX 50"
    }
}

# The card family name for one arch, or "" when the table does not know it.
function Get-CardArchName([string]$arch) {
    $a = "$arch" -replace '[^0-9]', ''
    $t = Get-EngineArchTable
    if ($a -and $t.Contains($a)) { return "$($t[$a])" }
    return ""
}

# A compute capability ("8.6") and an arch number ("86") are the same fact.
# Only digits are kept, so "86-real" and "12.0" both become a plain number.
function ConvertTo-ArchNumber([string]$v) {
    $d = "$v" -replace '[^0-9]', ''
    return $d
}

# CUDA's own rule: a SASS build runs on a card of the same major with an equal
# or higher minor. Different major does not run, even upward. An empty or
# unreadable list answers "unknown", never "yes".
function Test-ArchRunsHere($archList, $cardCc) {
    $cc = ConvertTo-ArchNumber $cardCc
    if (-not $cc -or $cc.Length -lt 2) { return "unknown" }
    $list = @()
    foreach ($a in @($archList)) {
        if ($null -eq $a) { continue }
        $n = ConvertTo-ArchNumber "$a"
        if ($n) { $list += $n }
    }
    if ($list.Count -eq 0) { return "unknown" }
    $cmaj = [int]$cc.Substring(0, $cc.Length - 1)
    $cmin = [int]$cc.Substring($cc.Length - 1, 1)
    foreach ($n in $list) {
        if ($n.Length -lt 2) { continue }
        $amaj = [int]$n.Substring(0, $n.Length - 1)
        $amin = [int]$n.Substring($n.Length - 1, 1)
        if ($amaj -eq $cmaj -and $cmin -ge $amin) { return "yes" }
    }
    return "no"
}

# The spec name, with the spec's words: runs, no, unknown. The lab's own name
# is Test-ArchRunsHere because every lab test answers yes or no in that form.
function Test-ArchOnCard($archList, $cardArch) {
    $r = Test-ArchRunsHere $archList $cardArch
    if ($r -eq "yes") { return "runs" }
    return $r
}

# engines.json is the only metadata store. A global from hyper_lab.ps1 wins
# when it exists; otherwise the lab home path is built here, so a test can
# point LAB_HOME at a temp folder and nothing else is needed.
function Get-EnginesFilePath {
    $f = ""
    if ($EnginesFile) { $f = "$EnginesFile" }
    if (-not $f) { $f = Join-Path $LabHome "engines.json" }
    return $f
}

# The installed engine path. Never a guess: the lab's own global first.
function Get-EngineOutPath {
    $p = "$EngineOut"
    if (-not $p) { $p = "$script:Engine" }
    if (-not $p) { $p = Join-Path $Root "build\hyper.exe" }
    return $p
}

# One row with every field the screens read, normalized. A damaged field is a
# default, never a crash: the file on disk is still the truth for size and hash.
function ConvertTo-EngineRow($r) {
    $row = [ordered]@{
        id = ""; file = ""; label = ""; version = ""; built = ""
        size = [long]0; sha256 = ""; arch = @(); source = "this-pc"; active = $false
    }
    if ($null -eq $r) { return $row }
    foreach ($k in @($row.Keys)) {
        $v = Get-RowField $r $k
        if ($null -eq $v) { continue }
        if ($k -eq "arch") {
            $vals = @()
            foreach ($a in @($v)) {
                $n = ConvertTo-ArchNumber "$a"
                if ($n -and ($vals -notcontains $n)) { $vals += $n }
            }
            $row.arch = @($vals)
        } elseif ($k -eq "size") {
            $n = [long]0
            if ([long]::TryParse("$v", [ref]$n)) { $row.size = $n }
        } elseif ($k -eq "active") {
            $row.active = [bool]$v
        } else {
            $row[$k] = "$v"
        }
    }
    if (-not $row.source) { $row.source = "this-pc" }
    return $row
}

# Read engines.json. A missing file is not damage: keep 5 and no rows. A file
# that does not parse falls back to the last good .bak, so its rows are kept.
function Read-EnginesState {
    $out = @{ Keep = 5; Engines = @() }
    $file = Get-EnginesFilePath
    $state = Read-JsonFileState $file
    $src = $null
    if ($state.Ok) { $src = $state.Json }
    else {
        $bak = Read-JsonFileState ($file + ".bak")
        if ($bak.Ok) { $src = $bak.Json }
    }
    if ($null -eq $src) { return $out }
    $keep = 5
    $k = 0
    $kp = $src.PSObject.Properties["keep"]
    if ($kp -and [int]::TryParse("$($kp.Value)", [ref]$k)) { $keep = $k }
    if ($keep -lt 1) { $keep = 1 }
    if ($keep -gt 20) { $keep = 20 }
    $rows = @()
    $ep = $src.PSObject.Properties["engines"]
    if ($ep) {
        foreach ($e in @($ep.Value)) {
            if ($null -eq $e) { continue }
            $rows += ConvertTo-EngineRow $e
        }
    }
    return @{ Keep = $keep; Engines = @($rows) }
}

# Write engines.json through the one atomic writer: .tmp, .bak, replace. Keep
# is clamped 1..20 here as well, so a caller cannot store an out-of-range value.
function Save-EnginesState($state) {
    $keep = 5
    $rowsIn = @()
    if ($null -ne $state) {
        if ($state -is [System.Collections.IDictionary]) {
            if ($state.Contains("Keep")) { $keep = [int]$state["Keep"] }
            if ($state.Contains("Engines")) { $rowsIn = @($state["Engines"]) }
        } else {
            $kp = $state.PSObject.Properties["Keep"]
            if ($kp) { $keep = [int]$kp.Value }
            $ep = $state.PSObject.Properties["Engines"]
            if ($ep) { $rowsIn = @($ep.Value) }
        }
    }
    if ($keep -lt 1) { $keep = 1 }
    if ($keep -gt 20) { $keep = 20 }
    $rows = @()
    foreach ($r in @($rowsIn)) {
        if ($null -eq $r) { continue }
        $row = ConvertTo-EngineRow $r
        $o = [ordered]@{}
        foreach ($k in @($row.Keys)) { $o[$k] = $row[$k] }
        $rows += $o
    }
    $json = [ordered]@{ keep = $keep; engines = @($rows) } | ConvertTo-Json -Depth 6
    Write-TextFileAtomic (Get-EnginesFilePath) $json
}

# Keep count, clamped 1..20. The store's value wins; 5 is the default.
function Get-EngineKeep {
    $state = Read-EnginesState
    $k = [int]$state.Keep
    if ($k -lt 1) { $k = 1 }
    if ($k -gt 20) { $k = 20 }
    return $k
}

# Save a new keep count, clamped 1..20, and say so in one sentence.
function Set-EngineKeep($n) {
    $k = 0
    if (-not [int]::TryParse("$n", [ref]$k)) { $k = Get-EngineKeep }
    if ($k -lt 1) { $k = 1 }
    if ($k -gt 20) { $k = 20 }
    $state = Read-EnginesState
    $state.Keep = $k
    Save-EnginesState $state
    if (Get-Command Toast -ErrorAction SilentlyContinue) { Toast ("keep " + $k + " engines") }
    return $k
}

# Size, build time and hash prefix for one engine file, cached by path, length
# and write time. Hashing a 57 MB file on every repaint would be a stall.
function Get-EngineFileIdentity([string]$path) {
    if (-not $path) { return $null }
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $null }
    $fi = $null
    try { $fi = Get-Item -LiteralPath $path -ErrorAction Stop } catch { return $null }
    $key = "$($fi.FullName.ToLowerInvariant())|$($fi.Length)|$($fi.LastWriteTimeUtc.Ticks)"
    if ($null -eq $script:EngineFileCache) { $script:EngineFileCache = @{} }
    if ($script:EngineFileCache.ContainsKey($key)) { return $script:EngineFileCache[$key] }
    $sha = ""
    try {
        $h = (Get-FileHash -LiteralPath $fi.FullName -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
        if ($h.Length -ge 16) { $sha = $h.Substring(0, 16) } else { $sha = $h }
    } catch { }
    $v = @{
        Size = [long]$fi.Length
        Built = $fi.LastWriteTimeUtc.ToString("yyyy-MM-ddTHH:mm:ssZ")
        Sha = $sha
    }
    $script:EngineFileCache[$key] = $v
    return $v
}

# The engine's own two lines, once per file version. A missing flag, a missing
# line or a failed process is unknown, never a guess from the file name.
function Get-EngineVersionInfo([string]$exePath) {
    $out = @{ Version = ""; Arch = @() }
    if (-not $exePath) { return $out }
    if (-not (Test-Path -LiteralPath $exePath -PathType Leaf)) { return $out }
    $fi = $null
    try { $fi = Get-Item -LiteralPath $exePath -ErrorAction Stop } catch { return $out }
    $key = "$($fi.FullName.ToLowerInvariant())|$($fi.Length)|$($fi.LastWriteTimeUtc.Ticks)"
    if ($null -eq $script:EngineVersionCache) { $script:EngineVersionCache = @{} }
    if ($script:EngineVersionCache.ContainsKey($key)) { return $script:EngineVersionCache[$key] }
    $txt = ""
    try {
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $fi.FullName
        $psi.Arguments = "--version"
        $psi.UseShellExecute = $false
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $psi.CreateNoWindow = $true
        $proc = [System.Diagnostics.Process]::Start($psi)
        if ($proc.WaitForExit(5000)) {
            $txt = $proc.StandardOutput.ReadToEnd()
        } else {
            try { $proc.Kill() } catch { }
        }
    } catch { $txt = "" }
    foreach ($line in @("$txt" -split "`r?`n")) {
        if ($line -match '^\s*hyper\s+(\S+)\s*$') { $out.Version = "$($Matches[1])" }
        if ($line -match '^\s*cuda arch ([0-9;,\s]+?)\s*$') {
            $vals = @()
            foreach ($p in @($Matches[1] -split '[;,]')) {
                $n = ConvertTo-ArchNumber "$p"
                if ($n -and ($vals -notcontains $n)) { $vals += $n }
            }
            $out.Arch = @($vals)
        }
    }
    $script:EngineVersionCache[$key] = $out
    return $out
}

# The arch list one engine file reports about itself, or an empty list.
function Get-EngineArchList([string]$exePath) {
    return @((Get-EngineVersionInfo $exePath).Arch)
}

# A version from the source tree when the engine cannot say one.
function Get-ProjectVersion {
    $f = Join-Path $Root "CMakeLists.txt"
    if (-not (Test-Path -LiteralPath $f)) { return "" }
    try {
        foreach ($line in @(Get-Content -LiteralPath $f -ErrorAction Stop)) {
            if ($line -match 'project\s*\(\s*strata\s+VERSION\s+([0-9.]+)') { return "$($Matches[1])" }
        }
    } catch { }
    return ""
}

# A stable id: e-<yyyyMMdd-HHmm>-<arch or x>, with -2, -3 when taken.
function New-EngineRowId($archList) {
    $stamp = (Get-Date).ToString("yyyyMMdd-HHmm")
    $a = "x"
    foreach ($x in @($archList)) {
        $n = ConvertTo-ArchNumber "$x"
        if ($n) { $a = $n; break }
    }
    $base = "e-" + $stamp + "-" + $a
    $state = Read-EnginesState
    $taken = @{}
    foreach ($r in @($state.Engines)) {
        if ("$($r.id)") { $taken["$($r.id)".ToLowerInvariant()] = $true }
    }
    $id = $base
    $n = 2
    while ($taken.ContainsKey($id.ToLowerInvariant())) { $id = $base + "-" + $n; $n++ }
    return $id
}

# The lab's own dated backup name, and the per-arch build name. Only such a
# file may be pruned; nothing else the lab did not create is deleted.
function Test-EngineFilePrunable($row) {
    if (-not $row) { return $false }
    $leaf = Split-Path -Leaf "$($row.file)"
    if ($leaf -match '^hyper-[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{4}\.exe$') { return $true }
    if ($leaf -match '^hyper-[0-9]{8}-[0-9]{6}\.exe$') { return $true }
    if ($leaf -match '^hyper-sm[0-9]+\.exe$' -and "$($row.source)" -eq "chosen-cards") { return $true }
    return $false
}

# The engine files this lab owns: the active engine, the dated backups beside
# it and in the backup folder, and the per-arch builds. Vision and every other
# file are not engines and are never listed.
function Get-EngineFilesOnDisk {
    $out = @()
    $seen = @{}
    $add = {
        param($p)
        if (-not $p -or -not (Test-Path -LiteralPath $p -PathType Leaf)) { return }
        $leaf = Split-Path -Leaf $p
        if ($leaf -eq "hyper-vision.exe" -or $leaf -eq "strata-vision.exe") { return }
        $full = ""
        try { $full = (Get-Item -LiteralPath $p).FullName } catch { return }
        $k = $full.ToLowerInvariant()
        if ($seen.ContainsKey($k)) { return }
        $seen[$k] = $true
        $script:EngineDiskFiles += $full
    }
    $script:EngineDiskFiles = @()
    $outPath = Get-EngineOutPath
    if (Test-Path -LiteralPath $outPath -PathType Leaf) { & $add $outPath }
    $dirs = @()
    if ($outPath) { $d = Split-Path -Parent $outPath; if ($d) { $dirs += $d } }
    if ($BackupDir) { $dirs += "$BackupDir" }
    foreach ($d in @($dirs | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $d)) { continue }
        foreach ($f in @(Get-ChildItem -LiteralPath $d -File -ErrorAction SilentlyContinue)) {
            $leaf = $f.Name
            $ok = $false
            if ($leaf -match '^hyper-[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{4}\.exe$') { $ok = $true }
            if ($leaf -match '^hyper-[0-9]{8}-[0-9]{6}\.exe$') { $ok = $true }
            if ($leaf -match '^hyper-sm[0-9]+\.exe$') { $ok = $true }
            if ($ok) { & $add $f.FullName }
        }
    }
    return @($script:EngineDiskFiles)
}

# A row for a file that has no metadata yet: what the file itself can say.
function New-EngineRowFromFile([string]$path) {
    $row = ConvertTo-EngineRow $null
    $vi = Get-EngineVersionInfo $path
    $idn = Get-EngineFileIdentity $path
    $leaf = [IO.Path]::GetFileNameWithoutExtension($path)
    $row.file = "$path"
    $row.arch = @($vi.Arch)
    $row.id = New-EngineRowId @($vi.Arch)
    if ($vi.Version) {
        $row.version = "$($vi.Version)"
        $row.label = "hyper " + $vi.Version
    } else {
        $row.label = $leaf
    }
    if ($idn) {
        $row.size = [long]$idn.Size
        $row.built = "$($idn.Built)"
        $row.sha256 = "$($idn.Sha)"
    }
    $outPath = Get-EngineOutPath
    $row.active = ("$path".ToLowerInvariant() -eq $outPath.ToLowerInvariant())
    if ($row.active) { $row.source = "this-pc" }
    elseif ($leaf -match '^hyper-sm[0-9]+$') { $row.source = "chosen-cards" }
    elseif ($leaf -match '^hyper-[0-9]') { $row.source = "rollback" }
    return $row
}

# One row per engine file that exists: the active first, then newest built
# first. Metadata is used where it exists; the file fills the rest. Damaged
# rows for missing files are dropped here, because the disk is the truth.
function Get-EngineRows {
    $state = Read-EnginesState
    $outPath = Get-EngineOutPath
    $rows = @()
    $byFile = @{}
    foreach ($r in @($state.Engines)) {
        $f = "$($r.file)"
        if (-not $f) { continue }
        $k = $f.ToLowerInvariant()
        if ($byFile.ContainsKey($k)) { continue }
        if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { continue }
        $byFile[$k] = $r
        $rows += $r
    }
    foreach ($f in @(Get-EngineFilesOnDisk)) {
        $k = "$f".ToLowerInvariant()
        if ($byFile.ContainsKey($k)) { continue }
        $nr = New-EngineRowFromFile $f
        $byFile[$k] = $nr
        $rows += $nr
    }
    foreach ($r in $rows) {
        $idn = Get-EngineFileIdentity "$($r.file)"
        if ($idn) {
            if (-not $r.size) { $r.size = [long]$idn.Size }
            if (-not $r.built) { $r.built = "$($idn.Built)" }
            if (-not $r.sha256) { $r.sha256 = "$($idn.Sha)" }
        }
        if (-not $r.label) { $r.label = [IO.Path]::GetFileNameWithoutExtension("$($r.file)") }
        if (@($r.arch).Count -eq 0) {
            $vi = Get-EngineVersionInfo "$($r.file)"
            if (@($vi.Arch).Count -gt 0) { $r.arch = @($vi.Arch) }
            if (-not $r.version -and $vi.Version) { $r.version = "$($vi.Version)" }
        }
        $r.active = ("$($r.file)".ToLowerInvariant() -eq $outPath.ToLowerInvariant())
    }
    # Stable ids inside one list, even for two files discovered in the same minute.
    $ids = @{}
    foreach ($r in $rows) {
        if (-not "$($r.id)") { $r.id = New-EngineRowId @($r.arch) }
        $id = "$($r.id)"
        $base = $id
        $n = 2
        while ($ids.ContainsKey($id.ToLowerInvariant())) { $id = $base + "-" + $n; $n++ }
        $ids[$id.ToLowerInvariant()] = $true
        $r.id = $id
    }
    return @($rows | Sort-Object @{ Expression = { [int](-not $_.active) } },
        @{ Expression = { "$($_.built)" }; Descending = $true },
        @{ Expression = { "$($_.file)" } })
}

# Add or update the row for one engine file. The id of an existing row is
# stable; no file gets two rows. The active flag follows the installed path.
function Add-EngineRow([string]$path, [string]$source = "this-pc", $arch = @(), [string]$version = "") {
    if (-not $path -or -not (Test-Path -LiteralPath $path -PathType Leaf)) { return $null }
    $full = ""
    try { $full = (Get-Item -LiteralPath $path).FullName } catch { return $null }
    $state = Read-EnginesState
    $outPath = Get-EngineOutPath
    $archs = @()
    foreach ($a in @($arch)) {
        $n = ConvertTo-ArchNumber "$a"
        if ($n -and ($archs -notcontains $n)) { $archs += $n }
    }
    $row = $null
    foreach ($r in @($state.Engines)) {
        if ("$($r.file)".ToLowerInvariant() -eq $full.ToLowerInvariant()) { $row = $r; break }
    }
    if ($null -eq $row) {
        $row = New-EngineRowFromFile $full
        $state.Engines = @($state.Engines) + @($row)
    }
    if ($archs.Count -gt 0) { $row.arch = @($archs) }
    if (-not $row.version) {
        if ($version) { $row.version = "$version" }
        else {
            $vi = Get-EngineVersionInfo $full
            if ($vi.Version) { $row.version = "$($vi.Version)" }
            else { $row.version = Get-ProjectVersion }
        }
    }
    if ($row.version) { $row.label = "hyper " + $row.version }
    if ($source) { $row.source = "$source" }
    $row.active = ($full.ToLowerInvariant() -eq $outPath.ToLowerInvariant())
    if ($row.active) {
        foreach ($r in @($state.Engines)) {
            if (-not [object]::ReferenceEquals($r, $row)) { $r.active = $false }
        }
    }
    Save-EnginesState $state
    return $row
}

# Mark one row active and every other row not. A row object, a path or an id
# is accepted; the installed path is the only truth written.
function Set-ActiveEngineRow($row) {
    if ($null -eq $row) { return $null }
    $state = Read-EnginesState
    $want = ""
    if ($row -is [System.Collections.IDictionary] -or $row.PSObject.Properties["file"]) {
        $want = "$(Get-RowField $row "file")"
    } else {
        $want = "$row"
    }
    if (-not $want) { return $null }
    $hit = $null
    $isPath = (Test-Path -LiteralPath $want -PathType Leaf)
    foreach ($r in @($state.Engines)) {
        $match = $false
        if ($isPath) { $match = ("$($r.file)".ToLowerInvariant() -eq $want.ToLowerInvariant()) }
        else { $match = ("$($r.id)" -eq $want) }
        if ($match) { $hit = $r }
        $r.active = $false
    }
    if ($null -eq $hit) { return $null }
    $hit.active = $true
    Save-EnginesState $state
    return $hit
}

# Keep the newest engines, never the active row, oldest first. Only a file the
# lab created is deleted; its row goes with it, and the store is saved once.
function Prune-EngineRows {
    $state = Read-EnginesState
    $keep = [int]$state.Keep
    if ($keep -lt 1) { $keep = 1 }
    if ($keep -gt 20) { $keep = 20 }
    $outPath = Get-EngineOutPath
    $keepRows = @()
    $cand = @()
    foreach ($r in @($state.Engines)) {
        $isActive = ("$($r.file)".ToLowerInvariant() -eq $outPath.ToLowerInvariant())
        if ($isActive) { $r.active = $true; $keepRows += $r; continue }
        $r.active = $false
        if (-not (Test-Path -LiteralPath "$($r.file)" -PathType Leaf)) { continue }
        if (-not (Test-EngineFilePrunable $r)) { $keepRows += $r; continue }
        $cand += $r
    }
    $cand = @($cand | Sort-Object { "$($_.built)" })
    $excess = $cand.Count - $keep
    $removed = @()
    for ($i = 0; $i -lt $excess; $i++) {
        $r = $cand[$i]
        try { Remove-Item -LiteralPath "$($r.file)" -Force -ErrorAction Stop } catch { $keepRows += $r; continue }
        $removed += "$($r.file)"
    }
    for ($i = [Math]::Max(0, $excess); $i -lt $cand.Count; $i++) { $keepRows += $cand[$i] }
    if ($removed.Count -gt 0) {
        $state.Engines = @($keepRows)
        Save-EnginesState $state
    }
    return @($removed)
}

# This PC's verdict for one engine row, using the same CUDA rule as the plan.
function Test-EngineRunsHere($row) {
    $arch = @()
    if ($null -ne $row) { $arch = @(Get-RowField $row "arch") }
    $specs = Get-SpecsCached
    return Test-ArchRunsHere $arch "$($specs.CC)"
}

# Spec-name aliases, so a screen written against the plan calls the same store.
function Read-Engines { return (Read-EnginesState) }
function Save-Engines($data) { Save-EnginesState $data }
function Add-EngineRecord([string]$path, [string]$source, $arch, [string]$version) {
    return (Add-EngineRow $path $source $arch $version)
}

# A model list is either a bare array or {"models":[...]}.
function ConvertFrom-CatalogJson($j) {
    if ($null -eq $j) { return @() }
    if ($j -is [System.Array]) { return @($j) }
    $names = @($j.PSObject.Properties.Name)
    if ($names -contains "models") { return @($j.models) }
    return @($j)
}

function Read-JsonArray($path) {    if (-not (Test-Path $path)) { return @() }
    try {
        $raw = Get-Content $path -Raw
        if ([string]::IsNullOrWhiteSpace($raw)) { return @() }
        $j = $raw | ConvertFrom-Json
        if ($null -eq $j) { return @() }
        if ($j.PSObject.Properties.Name -contains "models") { return @($j.models) }
        return @($j)
    } catch {
        return @()
    }
}

function Merge-Catalog($defaults, $user) {
    $byId = @{}
    foreach ($m in $defaults) { $byId[$m.id] = $m }
    foreach ($u in $user) {
        if ($byId.ContainsKey($u.id)) {
            $base = $byId[$u.id]
            foreach ($p in $u.PSObject.Properties) { $base | Add-Member -NotePropertyName $p.Name -NotePropertyValue $p.Value -Force }
            $byId[$u.id] = $base
        } else {
            $byId[$u.id] = $u
        }
    }
    $order = @()
    foreach ($m in $defaults) { if ($byId.ContainsKey($m.id)) { $order += $byId[$m.id]; [void]$byId.Remove($m.id) } }
    foreach ($k in $byId.Keys) { $order += $byId[$k] }
    return [ordered]@{ models = $order }
}

# A recovery or repair is said twice: one toast when it happens, and one
# lasting line on the Models page. A Write-Host here vanished behind the first
# frame, so the user was never told what the lab had changed.
function Add-RepairNote([string]$text) {
    if (-not $text) { return }
    $line = "$text".Replace("`r", " ").Replace("`n", " ").Trim()
    $line = [regex]::Replace($line, "\s+", " ")
    if (-not $line) { return }
    if ($null -eq $script:RepairNotes) { $script:RepairNotes = @() }
    if ($script:RepairNotes -notcontains $line) {
        $script:RepairNotes = @($script:RepairNotes) + $line
        if ($script:RepairNotes.Count -gt 6) { $script:RepairNotes = @($script:RepairNotes | Select-Object -Last 6) }
    }
    Toast $line
}

function Get-Catalog {
    # The shipped rows are presets, never models. A fresh lab starts with an
    # empty list: nothing appears until a file exists for it.
    $script:CatalogLoadFailed = $false
    if (-not (Test-Path $UserCatalog)) {
        Write-TextFileAtomic $UserCatalog '{"models":[]}'
        $script:FirstRun = $true
        return [ordered]@{ models = @() }
    }
    $state = Read-JsonFileState $UserCatalog
    $models = @()
    if ($state.Ok) {
        $models = @(ConvertFrom-CatalogJson $state.Json)
    } else {
        # Never load a damaged list as empty and then save over it. Keep the
        # damaged file aside, open the last good copy, and say so once.
        $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
        $bad = "$UserCatalog.bad-$stamp"
        try {
            Move-Item -LiteralPath $UserCatalog -Destination $bad -Force -ErrorAction Stop
            $note = "the model list was damaged (" + $state.Reason + "); the lab opened the last good copy. The damaged file is kept as " + (Split-Path -Leaf $bad)
        } catch {
            $script:CatalogLoadFailed = $true
            $note = "the model list was damaged (" + $state.Reason + ") and could not be moved aside; the lab will not overwrite it"
        }
        Add-RepairNote $note
        $bak = Read-JsonFileState ($UserCatalog + ".bak")
        if ($bak.Ok) { $models = @(ConvertFrom-CatalogJson $bak.Json) }
        else { $models = @() }
    }
    # A preset id with no file is a leftover seed from an older build. Drop it,
    # but keep a row the user made in the editor, which has its own id, and keep
    # every row with a file even when that drive is offline right now.
    $preset = @{}
    foreach ($t in @(Read-JsonArray $CatalogDefaults)) {
        if ($t.id) { $preset["$($t.id)".ToLowerInvariant()] = $true }
    }
    $keep = @($models | Where-Object { $_.gguf -or -not $preset.ContainsKey("$($_.id)".ToLowerInvariant()) })
    if ($keep.Count -ne $models.Count) {
        try {
            Write-TextFileAtomic $UserCatalog ([ordered]@{ models = @($keep) } | ConvertTo-Json -Depth 10)
        } catch {
            Add-RepairNote ("the model list could not be saved: " + $_.Exception.Message)
        }
    }
    return [ordered]@{ models = @($keep) }
}

function Save-Catalog($cat) {
    # args is the launcher's whole configuration. It is written as it stands;
    # the legacy fields are derived display values and never overwrite it. Only
    # the two conflicting pairs and the MTP window are normalized, so the file
    # the engine is sent and the file on disk agree.
    if ($script:CatalogLoadFailed) { throw "the model list could not be read; the lab will not overwrite it" }
    foreach ($m in @($cat.models)) {
        $map = Convert-ArgsToMap $m
        if ($null -eq $map -or $map.Count -eq 0) { [void](Initialize-ModelArgs $m) }
        [void](Normalize-ModelArgs $m)
        Sync-ArgsToModelFields $m
    }
    $json = [ordered]@{ models = @($cat.models) } | ConvertTo-Json -Depth 10
    Write-TextFileAtomic $UserCatalog $json
}

# A launcher id is derived from the file's FULL path, lowercased, so two files
# with the same leaf name in different folders never share an id. A repeat of
# the same derived id gets a numeric suffix. The hash is stable across runs and
# reloads; the caller seeds $script:ModelIdReserved with the ids already taken.
function Get-UniqueModelId($base, $gguf) {
    $a = "$base"
    if (-not $a) { $a = "model" }
    $p = "$gguf"
    $h = ""
    try {
        $sha = [Security.Cryptography.SHA1]::Create()
        $bytes = $sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($p.ToLowerInvariant()))
        $h = (($bytes[0..3] | ForEach-Object { $_.ToString("x2") }) -join "")
    } catch {
        $h = ([Math]::Abs(($p.ToLowerInvariant()).GetHashCode())).ToString("x8")
    }
    $id = $a + "-" + $h
    $taken = $script:ModelIdReserved
    if ($null -eq $taken) {
        $taken = @{}
        if ($script:Cat) {
            foreach ($r in @($script:Cat.models)) { if ("$($r.id)") { $taken["$($r.id)".ToLowerInvariant()] = $true } }
        }
    }
    $try = $id
    $n = 2
    while ($taken.ContainsKey($try.ToLowerInvariant())) {
        $try = $id + "-" + $n
        $n++
    }
    return $try
}

# One row per file the engine can actually run, using the arch from that file's
# own header. Presets are templates, never rows: nothing is listed until a file
# exists for it.
function Sync-CatalogFromFiles($files) {
    if (-not $script:Cat) { Reload-Catalog }
    $tpl = @(Read-JsonArray $CatalogDefaults)
    $byArch = @{}
    foreach ($t in $tpl) {
        $a = "$($t.arch)"
        if ($a -and -not $byArch.ContainsKey($a)) { $byArch[$a] = $t }
    }
    # Keep every row the user configured, even when its file is offline right
    # now: the Models page already shows it as not ready. Drop only a row the
    # user never configured (no file and a preset id) and an arch this engine
    # cannot run. inkling2_loop is not an arch the scan offers.
    $runnable = @("qwen35moe", "clover_moe", "flint", "inkling2")
    $models = @($script:Cat.models | Where-Object {
        $rw = $_
        $hasFile = -not [string]::IsNullOrWhiteSpace("$($rw.gguf)")
        $presetId = $false
        $tplId = "$($rw.id)"
        foreach ($t in $tpl) { if ($tplId -and "$($t.id)" -eq $tplId) { $presetId = $true; break } }
        $archOk = (-not "$($rw.arch)") -or ("$($rw.arch)" -in $runnable)
        ($hasFile -or -not $presetId) -and $archOk
    })
    $have = @{}
    $script:ModelIdReserved = @{}
    foreach ($m in $models) {
        if ($m.gguf) { $have["$($m.gguf)".ToLowerInvariant()] = $true }
        if ("$($m.id)") { $script:ModelIdReserved["$($m.id)".ToLowerInvariant()] = $true }
    }
    foreach ($f in @($files)) {
        $a = "$($f.Arch)"
        if ($a -notin $runnable) { continue }
        $tplm = $null
        if ($byArch.ContainsKey($a)) { $tplm = $byArch[$a] }
        else {
            $famWanted = "qwen36"
            if ($a -eq "flint") { $famWanted = "flint" }
            if ($a -eq "inkling2") { $famWanted = "inkling2" }
            $tplm = @($tpl | Where-Object { $_.family -eq $famWanted })[0]
            if (-not $tplm) { $tplm = $tpl[0] }
        }
        if (-not $tplm) { continue }
        $key = "$($f.Path)".ToLowerInvariant()
        if ($have.ContainsKey($key)) { continue }
        $m = $tplm.PSObject.Copy()
        $leaf = [IO.Path]::GetFileNameWithoutExtension($f.Name)
        $m.id = Get-UniqueModelId $a "$($f.Path)"
        $script:ModelIdReserved["$($m.id)".ToLowerInvariant()] = $true
        $m.name = $leaf
        $m.title = $leaf
        $m.family = "qwen36"
        if ($a -eq "flint") { $m.family = "flint" }
        if ($a -eq "inkling2") { $m.family = "inkling2" }
        $m.arch = $a
        $dp = Get-DefaultPreset "$($m.family)"
        if ($dp) { Apply-Preset $m $dp }
        $m.gguf = $f.Path
        $m.mmproj = ""
        $m.vision = $false
        $m | Add-Member -NotePropertyName variant -NotePropertyValue "text" -Force
        # A discovered file becomes a complete text launcher: args built from
        # the arch template, the preset fields laid over it, and any legacy
        # extra folded in, so the row is runnable without a second pass.
        if (-not (Initialize-ModelArgs $m)) { Sync-ModelFieldsToArgs $m }
        $models += $m
        # A vision-capable file gets both variants here as well. The setup
        # screen also calls New-AutoLaunchers; this keeps a plain rescan honest.
        if ($f.Mmproj -and $a -in @("qwen35moe", "clover_moe", "inkling2")) {
            $v = $m.PSObject.Copy()
            $v | Add-Member -NotePropertyName id -NotePropertyValue ("$($m.id)" + "-vision") -Force
            $v | Add-Member -NotePropertyName title -NotePropertyValue ("$($m.title)" + " pictures") -Force
            $v | Add-Member -NotePropertyName name -NotePropertyValue ("$($m.name)" + " pictures") -Force
            $v | Add-Member -NotePropertyName mmproj -NotePropertyValue "$($f.Mmproj)" -Force
            $v | Add-Member -NotePropertyName vision -NotePropertyValue $true -Force
            $v | Add-Member -NotePropertyName variant -NotePropertyValue "vision" -Force
            $vm = Convert-ArgsToMap $m
            if ($null -ne $vm) {
                $vc = [ordered]@{}
                foreach ($k in $vm.Keys) { $vc[$k] = $vm[$k] }
                Set-ModelArgs $v $vc
            }
            $script:ModelIdReserved["$($v.id)".ToLowerInvariant()] = $true
            $models += $v
        }
        $have[$key] = $true
    }
    $script:ModelIdReserved = $null
    return @($models)
}

# Presets are the tuning half of a launcher: context, sampling, batch, cache.
# They are read from presets.json and keyed by family, so a new file and a new
# hand-made row both get the same choices. The file path, name, title, arch and
# port are never part of a preset.
function Get-PresetFile {
    if ($PresetsDefaults) { return $PresetsDefaults }
    if ($CatalogDefaults) { return (Join-Path (Split-Path -Parent $CatalogDefaults) "presets.json") }
    return ""
}

function Get-PresetList([string]$family) {
    $file = Get-PresetFile
    if (-not $file) { return @() }
    $all = @(Read-JsonArray $file)
    if (-not $family) { return @() }
    # There is one template per engine arch. A Tiel distill is a Qwen3.6
    # family file, so it reads the qwen36 template.
    $fam = "$family"
    if ($fam -eq "tiel36") { $fam = "qwen36" }
    return @($all | Where-Object { "$($_.family)" -eq $fam })
}

function Get-DefaultPreset([string]$family) {
    $list = @(Get-PresetList $family)
    if ($list.Count -eq 0) { return $null }
    return $list[0]
}

function Apply-Preset($m, $p) {
    if (-not $m -or -not $p) { return }
    foreach ($pr in $p.fields.PSObject.Properties) {
        $m | Add-Member -NotePropertyName $pr.Name -NotePropertyValue $pr.Value -Force
    }
    $m | Add-Member -NotePropertyName "preset" -NotePropertyValue "$($p.name)" -Force
    # args is authoritative, so a preset writes the same values into it. A
    # switch the preset does not name (for example --no-graphs) is kept.
    $arch = "$(Get-RowField $m "arch")"
    if ($arch -notin @("qwen35moe", "clover_moe", "flint", "inkling2")) { return }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map -or $map.Count -eq 0) { $map = New-ModelFlags $arch }
    if ($null -eq $map) { return }
    foreach ($k in $script:ArgFieldPairs.Keys) {
        $v = Get-RowField $m $script:ArgFieldPairs[$k]
        if ($null -eq $v) { continue }
        if ("$v" -eq "") { continue }
        $map[$k] = Convert-ArgValue $v
    }
    $draft = Get-RowField $m "draft"
    if ($null -ne $draft) {
        $isDraft = $false
        if ($draft -is [bool]) { $isDraft = [bool]$draft }
        else { $isDraft = ("$draft" -eq "true" -or "$draft" -eq "1" -or "$draft" -eq "on") }
        if ($isDraft) { $map["--no-draft"] = "off" } else { $map["--no-draft"] = "on" }
    }
    Set-RowField $m "extra" (Merge-ExtraToArgs $m $map)
    Set-ModelArgs $m $map
}

function Convert-ArgValue($v) {
    if ($null -eq $v) { return "" }
    if ($v -is [bool]) { if ($v) { return "on" } else { return "off" } }
    return "$v"
}

function Set-ModelArgs($m, $map) {
    if ($m -is [System.Collections.IDictionary]) { $m["args"] = $map; return }
    $m | Add-Member -NotePropertyName args -NotePropertyValue $map -Force
}

# A row's args may come from presets (an ordered map) or from a saved catalog
# (a JSON object). One ordered copy makes both shapes safe to read and write.
function Convert-ArgsToMap($m) {
    $raw = $null
    if ($m -is [System.Collections.IDictionary]) {
        if ($m.Contains("args")) { $raw = $m["args"] }
    } else {
        $raw = $m.args
    }
    if ($null -eq $raw) { return $null }
    $o = [ordered]@{}
    if ($raw -is [System.Collections.IDictionary]) {
        foreach ($k in $raw.Keys) { $o["$k"] = Convert-ArgValue $raw[$k] }
    } else {
        foreach ($p in $raw.PSObject.Properties) { $o["$($p.Name)"] = Convert-ArgValue $p.Value }
    }
    return $o
}

function Get-RowField($r, [string]$name) {
    if ($null -eq $r) { return $null }
    if ($r -is [System.Collections.IDictionary]) {
        if ($r.Contains($name)) { return $r[$name] }
        return $null
    }
    $p = $r.PSObject.Properties[$name]
    if ($p) { return $p.Value }
    return $null
}

function Set-RowField($r, [string]$name, $value) {
    if ($null -eq $r) { return }
    if ($r -is [System.Collections.IDictionary]) { $r[$name] = $value; return }
    $r | Add-Member -NotePropertyName $name -NotePropertyValue $value -Force
}

# The legacy display field each engine flag mirrors. args is the value store; a
# field is refreshed FROM args by Sync-ArgsToModelFields, never the other way,
# so a stale field can never revert an args edit on save.
$script:ArgFieldPairs = [ordered]@{
    "--max-context" = "ctx"; "--kv" = "kv"; "--threads" = "threads"
    "--prompt-batch" = "batch"; "--window" = "window"; "--tail-skip" = "tail_skip"
    "--expert-swaps" = "swaps"; "--ram-experts-mib" = "ram_experts"
    "--vram-reserve-mib" = "vram_reserve"; "--temperature" = "temp"
    "--top-p" = "top_p"; "--top-k" = "top_k"; "--min-p" = "min_p"
    "--lookup" = "lookup"; "--draft-vocab" = "draft_vocab"
    "--draft-model" = "draft_model"; "--batch-mtp" = "batch_mtp"
    "--stage-mib" = "stage_mib"; "--stage-ahead" = "stage_ahead"
    "--stage-read-mib" = "stage_read_mib"; "--cpu-share" = "cpu_share"
}

function Get-ModelArgValue($m, $name) {
    if (-not $name) { return "" }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map -or -not $map.Contains($name)) { return "" }
    return "$($map[$name])"
}

function Sync-ArgsToModelFields($m) {
    if (-not $m) { return }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map) { return }
    foreach ($k in $script:ArgFieldPairs.Keys) {
        if (-not $map.Contains($k)) { continue }
        Set-RowField $m $script:ArgFieldPairs[$k] "$($map[$k])"
    }
    if ($map.Contains("--no-draft")) {
        $nd = "$($map["--no-draft"])"
        if ($nd -eq "on") { Set-RowField $m "draft" $false }
        elseif ($nd -eq "off") { Set-RowField $m "draft" $true }
    }
}

function Set-ModelArgValue($m, $name, $value) {
    if (-not $m -or -not $name) { return }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map) { $map = [ordered]@{} }
    $map[$name] = "$value"
    # Turning the draft block off pulls the window to 1 in the same write, or
    # the MTP rule blocks the run.
    if ($name -eq "--no-draft" -and "$value" -eq "on") {
        $map["--window"] = "1"
        Set-RowField $m "window" "1"
    }
    Set-ModelArgs $m $map
    if ($script:ArgFieldPairs.Contains($name)) { Set-RowField $m $script:ArgFieldPairs[$name] "$value" }
    if ($name -eq "--no-draft") {
        if ("$value" -eq "on") { Set-RowField $m "draft" $false }
        elseif ("$value" -eq "off") { Set-RowField $m "draft" $true }
    }
}

# Move the registry tokens in a row's free-text extra into its args map. A
# token the registry does not know, with its value, stays in extra. Returns the
# text extra should now hold. The map is changed in place.
function Merge-ExtraToArgs($m, $map) {
    $extra = "$(Get-RowField $m "extra")"
    if (-not $extra.Trim()) { return $extra }
    $tokens = @($extra.Trim() -split '\s+' | Where-Object { $_ })
    $keepExtra = New-Object System.Collections.ArrayList
    $i = 0
    while ($i -lt $tokens.Count) {
        $t = "$($tokens[$i])"
        if (-not $t.StartsWith("--")) { [void]$keepExtra.Add($t); $i++; continue }
        $name = $t
        $inline = ""
        if ($t.Contains("=")) {
            $name = $t.Substring(0, $t.IndexOf("="))
            $inline = $t.Substring($t.IndexOf("=") + 1)
        }
        $row = Get-FlagRowByName $name
        $known = ($row -and -not ($row.Env -or $row.Test -or $row.Src) -and (Test-FlagArch $row $m))
        if (-not $known) {
            [void]$keepExtra.Add($t)
            $i++
            if (-not $t.Contains("=") -and $i -lt $tokens.Count -and -not "$($tokens[$i])".StartsWith("--")) {
                [void]$keepExtra.Add("$($tokens[$i])"); $i++
            }
            continue
        }
        if ("$($row.Kind)" -eq "switch") {
            $map[$name] = "on"
            $i++
            continue
        }
        $val = ""
        if ($inline -ne "") { $val = $inline; $i++ }
        elseif (($i + 1) -lt $tokens.Count -and -not "$($tokens[$i + 1])".StartsWith("--")) { $val = "$($tokens[$i + 1])"; $i += 2 }
        else { $i++ }
        $map[$name] = $val
    }
    return (($keepExtra) -join " ")
}

# Build a complete launcher from an old row: the arch template, then the legacy
# fields the row already carries, then the registry tokens in its free-text
# extra. Tokens the registry does not know stay in extra untouched. A row with
# no runnable arch is left alone and reports not ready, rather than being given
# a generic flag set. Returns true when args was created.
function Initialize-ModelArgs($m) {
    if (-not $m) { return $false }
    $existing = Convert-ArgsToMap $m
    if ($null -ne $existing -and $existing.Count -gt 0) { return $false }
    $arch = "$(Get-RowField $m "arch")"
    if (-not $arch) { $arch = "$(Get-RowField $m "family")" }
    if ($arch -notin @("qwen35moe", "clover_moe", "flint", "inkling2")) { return $false }
    $map = New-ModelFlags $arch
    if ($null -eq $map) { return $false }
    # The old fields are the only values such a row has. A blank field means
    # "engine default", so it does not blank a template value.
    foreach ($k in $script:ArgFieldPairs.Keys) {
        $v = Get-RowField $m $script:ArgFieldPairs[$k]
        if ($null -eq $v) { continue }
        if ("$v" -eq "") { continue }
        $map[$k] = Convert-ArgValue $v
    }
    $draft = Get-RowField $m "draft"
    if ($null -ne $draft) {
        $isDraft = $false
        if ($draft -is [bool]) { $isDraft = [bool]$draft }
        else { $isDraft = ("$draft" -eq "true" -or "$draft" -eq "1" -or "$draft" -eq "on") }
        if ($isDraft) { $map["--no-draft"] = "off" } else { $map["--no-draft"] = "on" }
    }
    # Free-text extra: a registry token moves into args; anything else stays.
    Set-RowField $m "extra" (Merge-ExtraToArgs $m $map)
    Set-ModelArgs $m $map
    return $true
}

# One of each conflicting pair is ever emitted. slots beats batch and
# skip-weight beats tail-skip because the parser order is not recorded; an
# MTP-off launcher always has window 1. Returns true when a value changed.
function Normalize-ModelArgs($m) {
    if (-not $m) { return $false }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map) { return $false }
    $changed = $false
    $slots = ""
    if ($map.Contains("--slots")) { $slots = "$($map["--slots"])" }
    if ($slots -ne "") {
        if ($map.Contains("--batch") -and "$($map["--batch"])" -ne "") { $map["--batch"] = ""; $changed = $true }
    }
    $sw = ""
    if ($map.Contains("--skip-weight")) { $sw = "$($map["--skip-weight"])" }
    if ($sw -ne "") {
        if ($map.Contains("--tail-skip") -and "$($map["--tail-skip"])" -ne "") { $map["--tail-skip"] = ""; $changed = $true }
    }
    $nd = ""
    if ($map.Contains("--no-draft")) { $nd = "$($map["--no-draft"])" }
    if ($nd -eq "on") {
        if (-not $map.Contains("--window") -or "$($map["--window"])" -ne "1") { $map["--window"] = "1"; $changed = $true }
    }
    if ($changed) { Set-ModelArgs $m $map }
    return $changed
}

# The preset for an engine arch. clover_moe is the same shape as qwen35moe, and
# an empty or unknown arch falls back through the family table.
function Get-ArchTemplate([string]$arch) {
    $file = Get-PresetFile
    if (-not $file) { return $null }
    $all = @(Read-JsonArray $file)
    $a = "$arch"
    if ($a -eq "clover_moe") { $a = "qwen35moe" }
    if ($a) {
        foreach ($p in $all) { if ("$($p.arch)" -eq $a) { return $p } }
    }
    $fam = Get-FamilyForArch $a
    if (-not $fam) {
        switch ("$arch") {
            "qwen36"   { $fam = "qwen36" }
            "tiel36"   { $fam = "qwen36" }
            "flint"    { $fam = "flint" }
            "inkling2" { $fam = "inkling2" }
        }
    }
    if (-not $fam) { return $null }
    foreach ($p in $all) { if ("$($p.family)" -eq $fam) { return $p } }
    return $null
}

# Every flag this arch can use, in the registry's own order, with its value.
# The arch template wins where it names a value; the table is the fallback. A
# blank value is written to args (so the launcher is complete) but never sent
# to the engine. --threads stays "auto" here and is resolved at run time.
function New-ModelFlags([string]$arch) {
    $orig = "$arch"
    $flagArch = $orig
    switch ($flagArch) {
        "qwen36" { $flagArch = "qwen35moe" }
        "tiel36" { $flagArch = "qwen35moe" }
    }
    $valueArch = $flagArch
    if ($valueArch -eq "clover_moe") { $valueArch = "qwen35moe" }
    if ($valueArch -eq "inkling2_loop") { $valueArch = "inkling2" }
    $tpl = Get-ArchTemplate $arch
    $tf = @{}
    if ($tpl -and $tpl.fields) {
        foreach ($p in $tpl.fields.PSObject.Properties) { $tf["$($p.Name)"] = $p.Value }
    }
    $val = @{
        "--max-context" = "131072"; "--kv" = "q4_0"; "--kv-whole" = "off"
        "--threads" = "auto"; "--expert-swaps" = "64"; "--ram-experts-mib" = ""
        "--lock-experts" = "off"; "--no-gpu-experts" = "off"; "--vram-reserve-mib" = "256"
        "--vram-pool" = "off"; "--layer-split" = "auto"; "--any-node" = "off"
        "--prompt-batch" = "1024"; "--stage-mib" = ""; "--stage-ahead" = ""
        "--stage-read-mib" = ""; "--cpu-share" = ""
        "--window" = "8"; "--lookup" = "3"; "--no-draft" = "off"
        "--draft-model" = ""; "--draft-vocab" = "131072"; "--no-graphs" = "off"
        "--batch" = "0"; "--slots" = ""; "--batch-mtp" = "off"; "--eos-ids" = ""
        "--prompt-cache" = "6"; "--prompt-cache-every" = "2048"
        "--conversation-cache-mib" = "0"; "--conversation-cache-slots" = "4"
        "--conversation-cache-min-tokens" = "1024"; "--conversation-cache-min-free-mib" = "2560"
        "--pinned-session" = ""; "--tail-skip" = "0"; "--skip-weight" = ""
        "--cache-bias" = "0"; "--attn-requant" = ""; "--loop-bf16" = "off"
        "--temperature" = ""; "--top-k" = ""; "--top-p" = ""; "--min-p" = ""
    }
    if ($valueArch -eq "qwen35moe") {
        $val["--ram-experts-mib"] = "-1"
        $val["--tail-skip"] = "6"
        $val["--window"] = "8"
        $val["--lookup"] = "3"
        $val["--no-draft"] = "off"
        $val["--draft-vocab"] = "131072"
        $val["--cache-bias"] = "0"
    } elseif ($valueArch -eq "flint") {
        $val["--ram-experts-mib"] = ""
        $val["--tail-skip"] = "0"
        $val["--window"] = "1"
        $val["--lookup"] = "0"
        $val["--no-draft"] = "on"
        $val["--draft-vocab"] = ""
    } elseif ($valueArch -eq "inkling2") {
        $val["--ram-experts-mib"] = ""
        $val["--tail-skip"] = "4"
        $val["--window"] = "1"
        $val["--lookup"] = "0"
        $val["--no-draft"] = "on"
        $val["--draft-vocab"] = ""
        $val["--attn-requant"] = "q5_0"
        $val["--loop-bf16"] = "off"
    }
    # A template field is the preset's field name, not the flag's.
    $fieldMap = @{
        ctx = "--max-context"; kv = "--kv"; threads = "--threads"; swaps = "--expert-swaps"
        ram_experts = "--ram-experts-mib"; vram_reserve = "--vram-reserve-mib"
        batch = "--prompt-batch"; window = "--window"; tail_skip = "--tail-skip"
        lookup = "--lookup"; draft_vocab = "--draft-vocab"
        stage_mib = "--stage-mib"; stage_ahead = "--stage-ahead"
        stage_read_mib = "--stage-read-mib"; cpu_share = "--cpu-share"
        temp = "--temperature"; top_k = "--top-k"; top_p = "--top-p"; min_p = "--min-p"
    }
    foreach ($fld in $fieldMap.Keys) {
        if (-not $tf.ContainsKey($fld)) { continue }
        $v = Convert-ArgValue $tf[$fld]
        if ($v -eq "") { continue }
        $val[$fieldMap[$fld]] = $v
    }
    if ($tf.ContainsKey("draft")) {
        $isDraft = $false
        if ($tf["draft"] -is [bool]) { $isDraft = [bool]$tf["draft"] }
        else { $isDraft = ("$($tf["draft"])" -eq "true" -or "$($tf["draft"])" -eq "1" -or "$($tf["draft"])" -eq "on") }
        if ($isDraft) { $val["--no-draft"] = "off" } else { $val["--no-draft"] = "on" }
    }
    # The template's extra text carries any flag the fields do not name, such
    # as Inkling 2's --attn-requant. Only this arch's own rows are accepted.
    $ex = ""
    if ($tf.ContainsKey("extra")) { $ex = "$($tf["extra"])" }
    if ($ex.Trim()) {
        $tk = @($ex.Trim() -split '\s+' | Where-Object { $_ })
        $i = 0
        while ($i -lt $tk.Count) {
            $t = "$($tk[$i])"
            if (-not $t.StartsWith("--")) { $i++; continue }
            $xv = ""
            if (($i + 1) -lt $tk.Count -and -not "$($tk[$i + 1])".StartsWith("--")) { $xv = "$($tk[$i + 1])"; $i++ }
            $row = Get-FlagRowByName $t
            if ($row -and -not ($row.Env -or $row.Test -or $row.Src) -and (Test-FlagArch $row @{ arch = $flagArch })) {
                if ("$($row.Kind)" -eq "switch") { $val[$t] = "on" }
                elseif ($xv -ne "") { $val[$t] = $xv }
            }
            $i++
        }
    }
    $out = [ordered]@{}
    foreach ($r in @(Get-FlagAll)) {
        if ($r.Env -or $r.Test -or $r.Src) { continue }
        if (-not (Test-FlagArch $r @{ arch = $flagArch })) { continue }
        $name = "$($r.Name)"
        $v = ""
        if ($val.ContainsKey($name)) { $v = "$($val[$name])" }
        $out[$name] = $v
    }
    return $out
}

# Copy the legacy model fields into args. Save-Catalog calls this for every row
# so the two shapes never diverge. MTP is made explicit here, and a row with no
# draft block pulls the window to 1 unless the window was set on purpose.
function Sync-ModelFieldsToArgs($m) {
    if (-not $m) { return }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map) {
        $a = "$(Get-RowField $m "arch")"
        if (-not $a) { $a = "$(Get-RowField $m "family")" }
        $map = New-ModelFlags $a
    }
    $pairs = [ordered]@{
        ctx = "--max-context"; kv = "--kv"; threads = "--threads"; batch = "--prompt-batch"
        window = "--window"; tail_skip = "--tail-skip"; swaps = "--expert-swaps"
        ram_experts = "--ram-experts-mib"; vram_reserve = "--vram-reserve-mib"
        temp = "--temperature"; top_k = "--top-k"; top_p = "--top-p"; min_p = "--min-p"
        lookup = "--lookup"; draft_vocab = "--draft-vocab"; draft_model = "--draft-model"
        batch_mtp = "--batch-mtp"; stage_mib = "--stage-mib"; stage_ahead = "--stage-ahead"
        stage_read_mib = "--stage-read-mib"; cpu_share = "--cpu-share"
    }
    foreach ($k in $pairs.Keys) {
        $v = Get-RowField $m $k
        if ($null -eq $v) { continue }
        if ("$v" -eq "") { continue }
        $map[$pairs[$k]] = Convert-ArgValue $v
    }
    $draft = Get-RowField $m "draft"
    if ($null -ne $draft) {
        $isDraft = $false
        if ($draft -is [bool]) { $isDraft = [bool]$draft }
        else { $isDraft = ("$draft" -eq "true" -or "$draft" -eq "1" -or "$draft" -eq "on") }
        if ($isDraft) {
            $map["--no-draft"] = "off"
        } else {
            $map["--no-draft"] = "on"
            $map["--window"] = "1"
        }
    }
    Set-ModelArgs $m $map
}

# The engine arguments a launcher writes, in registry order. A switch is sent
# only when its value is "on"; a value flag only when its value is not blank.
# Only one of --batch/--slots and one of --tail-skip/--skip-weight is ever sent,
# even if a hand-edited map still holds both.
function Get-ModelEngineArgs($m) {
    if (-not $m) { return @() }
    $m0 = Convert-ArgsToMap $m
    if ($null -eq $m0 -or $m0.Count -eq 0) { [void](Initialize-ModelArgs $m) }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map) { return @() }
    $slotsSet = ($map.Contains("--slots") -and "$($map["--slots"])" -ne "")
    $skipSet = ($map.Contains("--skip-weight") -and "$($map["--skip-weight"])" -ne "")
    $out = @()
    foreach ($r in @(Get-FlagAll)) {
        if ($r.Env -or $r.Test -or $r.Src) { continue }
        $name = "$($r.Name)"
        if (-not $map.Contains($name)) { continue }
        if ($slotsSet -and $name -eq "--batch") { continue }
        if ($skipSet -and $name -eq "--tail-skip") { continue }
        $v = "$($map[$name])"
        if ("$($r.Kind)" -eq "switch") {
            if ($v -eq "on") { $out += $name }
            continue
        }
        if ($v -ne "") { $out += $name; $out += $v }
    }
    return @($out)
}

# The registry rows this launcher still lacks. The lab SelfTest and
# Get-ModelProblem both read this.
function Test-LauncherComplete($m) {
    $miss = @()
    $map = Convert-ArgsToMap $m
    foreach ($r in @(Get-FlagAll)) {
        if ($r.Env -or $r.Test -or $r.Src) { continue }
        if (-not (Test-FlagArch $r $m)) { continue }
        $name = "$($r.Name)"
        $has = $false
        if ($null -ne $map -and $map.Contains($name)) { $has = $true }
        if (-not $has) { $miss += $name }
    }
    return @($miss)
}

# One line when MTP and the rest of the decode block disagree, else "". It reads
# args (the values the engine is sent), never the legacy fields.
function Test-MtpSetting($m) {
    if (-not $m) { return "" }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map) { return "" }
    $arch = "$(Get-RowField $m "arch")"
    if (-not $arch) { $arch = Get-FlagArch $m }
    $hasNd = $map.Contains("--no-draft")
    $noDraft = ""
    if ($hasNd) { $noDraft = "$($map["--no-draft"])" }
    # Flint and Inkling 2 have no draft block. The launcher must say so; a
    # missing key would silently run the draft path.
    if ($arch -in @("flint", "inkling2", "inkling2_loop") -and $noDraft -ne "on" -and $noDraft -ne "off") {
        return "the launcher must say MTP on or off (--no-draft)"
    }
    $win = ""
    $hasWin = $map.Contains("--window")
    if ($hasWin) { $win = "$($map["--window"])" }
    if ($win -ne "") {
        $w = 0
        if (-not [int]::TryParse($win, [ref]$w) -or $w -lt 1) { return "window must be 1 or more (--window)" }
    }
    if ($noDraft -eq "on") {
        if ($win -eq "" -or $win -ne "1") { return "MTP is off, so window must be 1 (--window)" }
    }
    if ($noDraft -eq "off" -and $arch -in @("flint", "inkling2", "inkling2_loop")) {
        return "this architecture has no draft block; set MTP off (--no-draft)"
    }
    $bmtp = ""
    if ($map.Contains("--batch-mtp")) { $bmtp = "$($map["--batch-mtp"])" }
    if ($bmtp -eq "on") {
        $bv = ""
        if ($map.Contains("--batch")) { $bv = "$($map["--batch"])" }
        $b = 0
        if (-not ($bv -and [int]::TryParse($bv, [ref]$b) -and $b -ge 1)) { return "batch-mtp needs --batch of 1 or more (--batch-mtp)" }
        if ($noDraft -ne "off") { return "batch-mtp needs a draft block (--batch-mtp)" }
    }
    $dm = ""
    if ($map.Contains("--draft-model")) { $dm = "$($map["--draft-model"])" }
    if ($dm -and -not (Test-Path -LiteralPath $dm -PathType Leaf)) { return ("the draft model is not a file: " + $dm) }
    $dv = ""
    if ($map.Contains("--draft-vocab")) { $dv = "$($map["--draft-vocab"])" }
    if ($dv -and $noDraft -ne "off") { return "draft-vocab needs a draft block (--draft-vocab)" }
    return ""
}

function Copy-LauncherRow($m) {
    if ($m -is [System.Collections.IDictionary]) {
        $r = [ordered]@{}
        foreach ($k in $m.Keys) { $r[$k] = $m[$k] }
    } else {
        $r = $m.PSObject.Copy()
    }
    $map = Convert-ArgsToMap $m
    if ($null -ne $map) {
        $copy = [ordered]@{}
        foreach ($k in $map.Keys) { $copy[$k] = $map[$k] }
        Set-ModelArgs $r $copy
    }
    return $r
}

# A real GGUF file whose header names an architecture. A zero-byte placeholder
# or a renamed text file is not one, and pictures never build from it.
function Test-GgufFile([string]$path) {
    if (-not $path) { return $false }
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $false }
    try { return ("$((Read-GgufMeta $path).Arch)" -ne "") } catch { return $false }
}

# One row becomes a text launcher and, when the file has pictures and this arch
# has a projector, a second row with the vision section. The pair is built from
# the base row, and a trailing "-vision" / " pictures" is stripped first, so a
# second call cannot produce "pictures pictures". The text row is always made
# when it passes the gate; a pictures row is made only from a real GGUF with an
# existing mmproj. Flint never gets a picture row. The rows actually created are
# returned.
function New-AutoLaunchers($m, [switch]$All) {
    if (-not $m) { return @() }
    $base = "$(Get-RowField $m "id")"
    if ($base -match '-vision$') { $base = $base.Substring(0, $base.Length - 7) }
    if (-not $base) { return @() }
    $title = "$(Get-RowField $m "title")" -replace ' pictures$', ''
    $name = "$(Get-RowField $m "name")" -replace ' pictures$', ''
    $text = Copy-LauncherRow $m
    Set-RowField $text "id" $base
    Set-RowField $text "variant" "text"
    Set-RowField $text "vision" $false
    Set-RowField $text "mmproj" ""
    Set-RowField $text "title" $title
    Set-RowField $text "name" $name
    $mt = Convert-ArgsToMap $text
    if ($null -eq $mt -or $mt.Count -eq 0) { [void](Initialize-ModelArgs $text) }
    $why = Get-ModelProblem $text
    if ($why) { return @() }
    $rows = @($text)
    $arch = "$(Get-RowField $m "arch")"
    $mmproj = "$(Get-RowField $m "mmproj")"
    if ($mmproj -and $arch -in @("qwen35moe", "clover_moe", "inkling2") -and
        (Test-Path -LiteralPath $mmproj -PathType Leaf) -and
        (Test-GgufFile "$(Get-RowField $m "gguf")") -and
        (Test-GgufFile $mmproj)) {
        $vis = Copy-LauncherRow $m
        Set-RowField $vis "id" ($base + "-vision")
        Set-RowField $vis "variant" "vision"
        Set-RowField $vis "vision" $true
        Set-RowField $vis "mmproj" $mmproj
        Set-RowField $vis "title" ($title + " pictures")
        Set-RowField $vis "name" ($name + " pictures")
        $vp = Get-ModelProblem $vis
        if (-not $vp) { $rows += $vis }
    }
    if (-not $script:Cat) { $script:Cat = [ordered]@{ models = @() } }
    foreach ($row in @($rows)) {
        $id = "$(Get-RowField $row "id")"
        $list = @($script:Cat.models)
        $idx = -1
        for ($i = 0; $i -lt $list.Count; $i++) { if ("$($list[$i].id)" -eq $id) { $idx = $i; break } }
        if ($idx -ge 0) { $list[$idx] = $row } else { $list += $row }
        $script:Cat.models = @($list)
    }
    return @($rows)
}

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

function Get-EngineFlags {
    # The engine's own usage text is the list of flags it takes. Cached by exe
    # mtime, so a launch cannot pass a flag this engine build does not know.
    $key = ""
    try {
        $fi = Get-Item -LiteralPath $script:Engine
        $key = "$($fi.Length)|$($fi.LastWriteTimeUtc.Ticks)"
    } catch { return @{} }
    if ($script:EngineFlagCache -and $script:EngineFlagCache.Key -eq $key) { return $script:EngineFlagCache.Flags }
    $flags = @{}
    try {
        $txt = (& $script:Engine --help 2>&1 | Out-String)
        foreach ($m in [regex]::Matches($txt, '(--[a-z0-9-]+)')) { $flags[$m.Groups[1].Value] = $true }
    } catch { }
    $script:EngineFlagCache = @{ Key = $key; Flags = $flags }
    return $flags
}

function Get-UnknownEngineArgs($list) {
    $known = Get-EngineFlags
    if ($known.Count -eq 0) { return @() }
    return @(@($list) | Where-Object { "$_".StartsWith('--') -and -not $known.ContainsKey("$_") })
}

function Reload-Catalog {
    $cat = Get-Catalog
    # One row per launcher id. Two launchers (text and pictures) share a GGUF on
    # purpose, so the id, not the file path, decides whether a row is a
    # duplicate. The header, not the stored string, says which architecture it
    # is: an older scan could leave an 'inkling2_loop' row on the official file.
    $seen = @{}
    $warned = @{}
    $keep = @()
    $changed = $false
    $script:ModelIdReserved = @{}
    foreach ($m in @($cat.models)) {
        if ("$($m.id)") { $script:ModelIdReserved["$($m.id)".ToLowerInvariant()] = $true }
    }
    foreach ($m in @($cat.models)) {
        $g = "$($m.gguf)"
        $gl = $g.ToLowerInvariant()
        $h = ""
        if ($g -and (Test-Path -LiteralPath $g)) {
            try { $h = "$((Read-GgufMeta $g).Arch)" } catch { $h = "" }
        }
        # Only a file whose own header says inkling2_loop is refused. A path
        # that merely contains a folder named "Mainline" is a normal model.
        $drop = $false
        $why = ""
        if ($h -eq "inkling2_loop") {
            $drop = $true
            $why = "the file's header says inkling2_loop (24 layers), which this engine does not run"
        } elseif (-not $h -and "$($m.arch)" -eq "inkling2_loop") {
            $drop = $true
            $why = "the file is not a readable GGUF and the launcher says inkling2_loop (24 layers), which this engine does not run"
        }
        if ($drop) {
            $changed = $true
            Add-RepairNote ((Split-Path -Leaf $g) + ": " + $why + "; the row was removed")
            continue
        }
        # Duplicates are never deleted silently. Same id and same file keeps one
        # row; a different file under the same id gets a fresh unique id.
        $idk = "$($m.id)".ToLowerInvariant()
        if (-not $idk -and $g) {
            $m.id = Get-UniqueModelId "$($m.arch)" $g
            $script:ModelIdReserved["$($m.id)".ToLowerInvariant()] = $true
            $idk = "$($m.id)".ToLowerInvariant()
            $changed = $true
        }
        if ($idk -and $seen.ContainsKey($idk)) {
            if ("$($seen[$idk])" -eq $gl) {
                if (-not $warned.ContainsKey($idk)) {
                    $warned[$idk] = $true
                    Add-RepairNote ("two launchers have the same id " + "$($m.id)" + "; the lab kept one. Remove the other on the Models page.")
                }
                $changed = $true
                continue
            }
            $old = "$($m.id)"
            $m.id = Get-UniqueModelId "$($m.arch)" $g
            $script:ModelIdReserved["$($m.id)".ToLowerInvariant()] = $true
            $idk = "$($m.id)".ToLowerInvariant()
            $changed = $true
            Add-RepairNote ("two launchers had the same id " + $old + " but different files; the second was renamed " + "$($m.id)" + ". Both were kept.")
        }
        if ($idk) { $seen[$idk] = $gl }
        if ($h -and "$($m.arch)" -ne $h) { $m.arch = $h; $changed = $true }
        if ($h) {
            $fam = Get-FamilyForArch $h
            if ($fam -and "$($m.family)" -ne $fam) { $m.family = $fam; $changed = $true }
        }
        # An old row with no args becomes a complete launcher here, once, and
        # the file is saved once at the end. A row with no runnable arch keeps
        # no args and is reported not ready by Get-ModelProblem.
        $map = Convert-ArgsToMap $m
        if ($null -eq $map -or $map.Count -eq 0) {
            if (Initialize-ModelArgs $m) { $changed = $true }
            $map = Convert-ArgsToMap $m
        }
        # A saved KV that the engine refuses must not fail at load. Inkling 2 is
        # q4_0 only: the engine rejects q8_0 and fp16 for this family.
        $kvs = @(Get-KvFormats $m)
        $kv = ""
        if ($null -ne $map -and $map.Contains("--kv")) { $kv = "$($map["--kv"])" }
        if (-not $kv) { $kv = "$($m.kv)" }
        if ($kv -and ($kvs -notcontains $kv)) {
            if ($null -ne $map) { $map["--kv"] = $kvs[0]; Set-ModelArgs $m $map }
            $m.kv = $kvs[0]
            $changed = $true
            Add-RepairNote ($m.title + ": kv " + $kv + " is not supported for " + "$($m.arch)" + "; set to " + $kvs[0])
        }
        if (Normalize-ModelArgs $m) { $changed = $true }
        $keep += $m
    }
    $script:ModelIdReserved = $null
    if ($changed) { $cat.models = @($keep); Save-Catalog $cat }
    $script:Cat = $cat
    $script:ReadyAt = [datetime]::MinValue
}

function Get-RunConfigPath($m) {
    $dir = Join-Path $LabHome "run"
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    return (Join-Path $dir ($m.id + ".json"))
}

function Get-Specs {
    $gpu = $null; $cc = $null; $vendor = "none"
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $line = (& nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
        if ($line -and ($line -notmatch "not supported")) {
            $gpu = ($line -split ",")[0].Trim(); $cc = ($line -split ",")[1].Trim(); $vendor = "nvidia"
        }
        if (-not $gpu) {
            $gpu = (& nvidia-smi --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1)
            if ($gpu) { $gpu = $gpu.Trim(); $vendor = "nvidia" }
        }
    }
    if (-not $gpu) {
        $vc = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue |
              Where-Object { $_.Name -notmatch 'Basic|Remote|Microsoft' } | Select-Object -First 1
        if ($vc) {
            $gpu = $vc.Name
            if ($gpu -match 'AMD|Radeon') { $vendor = "amd" }
            elseif ($gpu -match 'Intel|Arc') { $vendor = "intel" }
            else { $vendor = "other" }
        }
    }
    if (-not $cc -and $gpu -and $vendor -eq "nvidia") {
        # The card name is the fallback only when the driver does not report a
        # compute capability. Pascal (GTX 10, P100/P40) is 6.1 or 6.0 and is
        # listed first so it never falls into a Turing match.
        if ($gpu -match "GTX\s*10[0-9]{2}|P100|P40|Titan\s*X|Quadro\s*P") { $cc = "6.1" }
        elseif ($gpu -match "RTX\s*50|B[0-9]{3}") { $cc = "12.0" }
        elseif ($gpu -match "RTX\s*40|L4[0-9]|A[0-9]{2}") { $cc = "8.9" }
        elseif ($gpu -match "RTX\s*30|A[0-9]{1,2}") { $cc = "8.6" }
        elseif ($gpu -match "RTX\s*20|GTX\s*16|T[0-9]{3}") { $cc = "7.5" }
    }
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
    $ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 0)
    $arch = ""
    switch ($cc) {
        "6.0" { $arch = "60" } "6.1" { $arch = "61" } "7.0" { $arch = "70" } "7.2" { $arch = "72" }
        "7.5" { $arch = "75" } "8.0" { $arch = "80" } "8.6" { $arch = "86" }
        "8.9" { $arch = "89" } "9.0" { $arch = "90" } "12.0" { $arch = "120" }
    }
    $recThreads = [math]::Max(1, [math]::Floor($cpu.NumberOfCores * 0.75))
    $archReal = $arch
    if ($arch) { $archReal = "$arch-real" }
    return [ordered]@{
        GPU = $gpu; CC = $cc; Arch = $arch; ArchReal = $archReal; Vendor = $vendor
        CPU = $cpu.Name.Trim(); Cores = $cpu.NumberOfCores; Threads = $cpu.NumberOfLogicalProcessors
        RAM = $ram; RecThreads = $recThreads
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
            }
            if (-not $b.Arch) { $b.Arch = $specs.ArchReal; if (-not $b.Arch) { $b.Arch = $specs.Arch } }
            if (-not $b.Jobs) { $b.Jobs = "$([math]::Max(2, $specs.Cores - 1))" }
            if (-not $b.Dir) { $b.Dir = "build-hyper" }
            if (-not $b.Vision) { $b.Vision = "1" }
            if (-not $b.Cuda) { $b.Cuda = "auto" }
            if (-not $b.Generator) { $b.Generator = "auto" }
            if (-not $b.Sm60) { $b.Sm60 = "auto" }
            return $b
        } catch { }
    }
    $jobs = [math]::Max(2, $specs.Cores - 1)
    $arch = $specs.ArchReal
    if (-not $arch) { $arch = $specs.Arch }
    return [ordered]@{ Arch = $arch; Jobs = "$jobs"; Dir = "build-hyper"; Vision = "1"
                       Cuda = "auto"; Generator = "auto"; Sm60 = "auto"; Extra = "" }
}

function Get-TunedBuild($specs) {
    $arch = $specs.ArchReal
    if (-not $arch) { $arch = $specs.Arch }
    $jobs = [math]::Max(2, $specs.Cores - 1)
    # Toolkit, generator and the Pascal/Volta switch go back to auto: the plan
    # then picks what this card needs, so an old saved choice cannot break a
    # tuned build.
    return @{ Arch = $arch; Jobs = "$jobs"; Cuda = "auto"; Generator = "auto"; Sm60 = "auto" }
}

function Save-BuildConfig($b) {
    # A single "-" clears the free-text field; it is stored as empty.
    $extra = "$($b.Extra)"
    if ($extra.Trim() -eq "-") { $extra = "" }
    $json = @{ arch = $b.Arch; jobs = $b.Jobs; dir = $b.Dir; vision = $b.Vision
       cuda = $b.Cuda; generator = $b.Generator; sm60 = $b.Sm60; extra = $extra } | ConvertTo-Json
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
        if ([LabCpuTopo]::GroupCount() -gt 1 -or [LabCpuTopo]::TotalLogical() -gt 64) {
            $script:PinningReason = "more than 64 threads"
            return $script:CpuTopo
        }
        $masks = @([LabCpuTopo]::CoreMasks())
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

# The default skips the first 2 physical cores and takes the primary thread of
# each remaining core, up to the cap. On this 8-core box: cores 2..7, logical
# 4,6,8,10,12,14. A 2-core box has nothing left after the skip, so it takes the
# last core and the reserve cannot be met.
function Get-DefaultCores($specs) {
    $topo = @(Get-CpuTopology)
    $count = $topo.Count
    if ($count -lt 1) { return @() }
    $cap = Get-CoreCap $specs
    $out = @()
    for ($i = 2; $i -lt $count; $i++) {
        if ($out.Count -ge $cap) { break }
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
        return @{ Mode = "threads"; Cores = @($coreList); Threads = $sel; Source = "saved"; Available = $true; Tick = (Get-LabTick) }
    } catch {
        $def.Source = "invalid"
        return $def
    }
}

function Save-LabSettings([string]$mode, $cores, $threads, $tick = $null) {
    if ($mode -ne "threads") { $mode = "cores" }
    # The tick is a fourth field in the same file and the same writer. A caller
    # that does not name one keeps the tick already saved.
    $t = Get-LabTick
    if ($null -ne $tick) { $t = Get-LabTickChoice $tick }
    $json = [ordered]@{
        mode    = $mode
        cores   = @(@($cores) | ForEach-Object { [int]$_ } | Sort-Object -Unique)
        threads = @(@($threads) | ForEach-Object { [int]$_ } | Sort-Object -Unique)
        tick    = $t
    } | ConvertTo-Json
    Write-TextFileAtomic $SettingsFile $json
}

function Get-BuildBlockers($specs, $b) {
    # Every line names what to install or which key to press. The plan adds the
    # arch, toolkit and Ninja lines, so a task never starts on a plan that cannot
    # succeed.
    if (-not $b) { $b = Get-BuildCached }
    $missing = @()
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
        $missing += "CMake is not on PATH; install CMake 3.24+ with Add to PATH"
    }
    if ($specs.Vendor -ne "nvidia") {
        $missing += "no NVIDIA GPU; this engine is CUDA only, so install an NVIDIA card (found: " + $specs.GPU + ")"
    }
    if (@(Get-CudaToolkits).Count -eq 0 -and -not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
        $missing += "no CUDA toolkit found; install CUDA 13.x (or CUDA 12.4 for a card below compute 7.5)"
    }
    if (-not (Test-VsCppTools)) {
        $missing += "Visual Studio C++ tools are missing; install the Desktop development with C++ workload"
    }
    $ccn = 0.0
    if ("$($specs.CC)" -and [double]::TryParse("$($specs.CC)", [ref]$ccn) -and $ccn -lt 6.0) {
        $missing += ("compute capability " + $specs.CC + " is below 6.0; this engine needs a card at 6.0 or above")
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
    $base = Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $base) {
        foreach ($d in @(Get-ChildItem $base -Directory -ErrorAction SilentlyContinue)) { $roots += $d.FullName }
    }
    if ($env:CUDA_PATH) { $roots += $env:CUDA_PATH }
    $seen = @{}
    $list = @()
    foreach ($r in $roots) {
        if (-not $r) { continue }
        $key = "$r".ToLowerInvariant()
        if ($seen.ContainsKey($key)) { continue }
        $nv = Join-Path $r "bin\nvcc.exe"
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

# The CUDA BuildCustomizations the installed Visual Studio carries. The VS
# generator always uses these, so a toolkit whose version is not listed cannot
# be built with that generator, whatever CUDACXX says.
function Get-VsCudaTargets {
    if ($null -ne $script:VsCudaTargets) { return @($script:VsCudaTargets) }
    $script:VsCudaTargets = @()
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { return @() }
    $req = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
    $seen = @{}
    foreach ($vs in @(& $vswhere -latest -products * -requires $req -property installationPath 2>$null)) {
        if (-not $vs) { continue }
        $vc = Join-Path $vs "MSBuild\Microsoft\VC"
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
            $c = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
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
    $cands = @()
    if ($env:ChocolateyInstall) { $cands += (Join-Path $env:ChocolateyInstall "bin\ninja.exe") }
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
    if (-not $archText) { $archText = "$($specs.ArchReal)" }
    if (-not $archText) { $archText = "$($specs.Arch)" }
    $bases = @(Get-ArchBases $archText)
    if ($bases.Count -eq 0) {
        $blockers += "no CUDA arch is set; press C and type one such as 86-real"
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
            $sideFiles += @{ Arch = "$a"; Path = (Join-Path (Join-Path $Root "build") ("hyper-sm" + $a + ".exe")) }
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
            $installNote = "this build installs to build\hyper.exe for arch " + $archList[0]
        }
    }
    $needsSm60 = $false
    foreach ($x in $bases) {
        if ($x -lt 75) { $needsSm60 = $true }
        if ($x -lt 60) { $blockers += ("arch " + $archText + " is below compute 6.0; this engine needs a card at 6.0 or above") }
    }

    $smWant = "$($b.Sm60)"
    if ($smWant -notin @("auto", "on", "off")) { $smWant = "auto" }
    $sm60On = $needsSm60
    if ($smWant -eq "on") { $sm60On = $true }
    if ($smWant -eq "off") { $sm60On = $false }
    if ($needsSm60 -and -not $sm60On) {
        $blockers += ("arch " + $archText + " is below compute 7.5 and needs the Pascal/Volta code; press M and set it to auto or on")
    } elseif ($sm60On -and -not $needsSm60) {
        $notes += "the Pascal/Volta code is on for an arch that does not need it; the build only adds that code"
    }

    # Toolkit: auto takes the newest one that lists every arch in the list.
    $all = @(Get-CudaToolkits)
    $pick = $null
    $cudaWant = "$($b.Cuda)"
    if (-not $cudaWant) { $cudaWant = "auto" }
    if ($cudaWant -eq "auto") {
        foreach ($tk in $all) {
            if ((Test-CudaToolkit $tk $bases).Ok) { $pick = $tk; break }
        }
        if (-not $pick) {
            if ($bases.Count -gt 0) {
                if ($needsSm60) {
                    $blockers += ("no installed CUDA toolkit can build arch " + $archText + "; install CUDA 12.4 (12.x supports sm_60, sm_61 and sm_70)")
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
    if ($gen -eq "ninja") {
        $ninjaExe = Find-Ninja
        if (-not $ninjaExe) {
            $blockers += "Ninja is missing; install it (choco install ninja) or press G for the Visual Studio generator"
        }
        $vcvars = Find-Vcvars64
        if (-not $vcvars) {
            $blockers += "vcvars64.bat is missing; install Visual Studio 2022 Build Tools with the C++ workload"
        }
        $notes += "Ninja needs the Visual Studio environment, so the task calls vcvars64.bat first."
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
    $conf += @("-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON",
               "-DGGML_NATIVE=ON", "-DSTRATA_PORTABLE=OFF")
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
    $srcCache = Join-Path $LabHome "src\llama.cpp"
    if (Test-Path (Join-Path $srcCache "ggml\CMakeLists.txt")) {
        $conf += "-DFETCHCONTENT_SOURCE_DIR_STRATA_LLAMACPP=$srcCache"
    }
    # A single "-" clears the free-text field: the shared input handler refuses an
    # empty value, so the clear arrives as this token.
    $extraText = "$($b.Extra)"
    if ($extraText.Trim() -eq "-") { $extraText = "" }
    foreach ($x in @(Split-ArgText $extraText)) { $conf += $x }

    $build = @("cmake", "--build", $abs)
    if ($gen -eq "vs") { $build += @("--config", "Release") }
    $build += @("--target", "hyper", "--parallel", "$($b.Jobs)")

    $exe = Join-Path $abs "hyper.exe"
    $alt = Join-Path $abs "Release\hyper.exe"
    if ($gen -eq "vs") { $exe = Join-Path $abs "Release\hyper.exe"; $alt = Join-Path $abs "hyper.exe" }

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
        Toolkit = $pick; Generator = $gen; Configure = @($conf); Build = @($build)
        Exe = $exe; ExeAlt = $alt; Dir = $abs; DirName = $dirName; DirAuto = $dirAuto; LaneDir = $laneDir
        NeedsVcvars = ($gen -eq "ninja"); Vcvars = $vcvars; Ninja = $ninjaExe
        Notes = @($notes); Blockers = @($blockers)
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

function Get-PortState($port) {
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
    try {
        $p = Get-CimInstance Win32_Process -Filter ("ProcessId=" + [int]$lpid) -ErrorAction SilentlyContinue
        if ($p) { $name = "$($p.Name)"; $cmd = "$($p.CommandLine)" }
    } catch { }
    if (-not $name) { $name = "another program" }
    return @{ Pid = [int]$lpid; Name = $name; CommandLine = $cmd; IsServer = ($cmd -match 'serve[\\/]server\.py') }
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
    $holderPid = 0
    try {
        $c = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($c) { $holderPid = [int]$c.OwningProcess }
    } catch { }
    if ($holderPid -gt 0) {
        $name = ""
        $cmd = ""
        try {
            $p = Get-CimInstance Win32_Process -Filter ("ProcessId=" + $holderPid) -ErrorAction SilentlyContinue
            if ($p) { $name = "$($p.Name)"; $cmd = "$($p.CommandLine)" }
        } catch { }
        if (-not $name) { $name = "another program" }
        if ($cmd -notmatch 'serve[\\/]server\.py') {
            $out.Refused = $true
            $out.Message = "port " + $Port + " is held by " + $name + " (pid " + $holderPid + "); the lab will not stop it"
            return $out
        }
    }
    $killed = 0
    $used = @()
    $serverPids = @()
    try {
        $filter = "Name='python.exe' OR Name='pythonw.exe' OR Name='python3.exe' OR Name='py.exe'"
        $serverPids = @(Get-CimInstance Win32_Process -Filter $filter -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -and $_.CommandLine -match 'serve[\\/]server\.py' -and
                (-not $Port -or ("$($_.CommandLine)" -match ("--port\s+" + [regex]::Escape("$Port") + "(\s|$)"))) } |
            ForEach-Object { [int]$_.ProcessId })
    } catch { }
    if ($Port -and $serverPids.Count -gt 0) {
        try {
            [void](Invoke-RestMethod -Uri ("http://127.0.0.1:" + $Port + "/unload?wait=1") -Method Post `
                -ContentType "application/json" -Body "{}" -TimeoutSec 5 -ErrorAction Stop)
        } catch { }
    }
    $own = $false
    if ($TreeId -gt 0) {
        try {
            $alive = Get-Process -Id $TreeId -ErrorAction SilentlyContinue
            if ($alive -and $alive.ProcessName -eq "cmd") {
                $q = Get-CimInstance Win32_Process -Filter ("ProcessId=" + $TreeId) -ErrorAction SilentlyContinue
                if ($q -and "$($q.CommandLine)" -match 'hyper-lab-[0-9]+-[0-9]+\.run\.bat') { $own = $true }
            }
        } catch { }
    }
    if ($own) {
        $used += $TreeId
        try { & taskkill /PID $TreeId /T /F 2>$null | Out-Null } catch { }
        if ($LASTEXITCODE -eq 0) { $killed++ }
    }
    foreach ($procId in @($serverPids)) {
        if ($used -contains $procId) { continue }
        $used += $procId
        try { & taskkill /PID $procId /T /F 2>$null | Out-Null } catch { }
        if ($LASTEXITCODE -eq 0) { $killed++ }
    }
    $pending = @()
    $deadline = (Get-Date).AddSeconds(5)
    while ($true) {
        $left = @()
        if ($Port) {
            try {
                $c = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($c) { $left = @([int]$c.OwningProcess) }
            } catch { }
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
    if ($Port) {
        try {
            $c = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
            $listener = [bool]$c
        } catch { }
    }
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
    # the first row in the list (Flint) while Qwen was the one loaded.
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
    # the same list the engine dispatches on. The engine runs the official Inkling 2
    # root file and the inkling2_loop conversion.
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
    if ($arch -and $arch -notin @("qwen35moe", "clover_moe", "flint", "inkling2", "inkling2_loop")) {
        $why = "the engine does not run '" + $arch + "' files"
    }
    $script:RunBlockCache[$key] = $why
    return $why
}

function Get-ModelProblem($m) {
    if (-not $m) { return "no launcher is selected" }
    # The gate validates the args map the engine is sent, not the legacy fields.
    $arch = "$(Get-RowField $m "arch")"
    if ($arch -notin @("qwen35moe", "clover_moe", "flint", "inkling2")) {
        if ($arch) { return ("the launcher's arch '" + $arch + "' is not one this engine runs; use qwen35moe, clover_moe, flint or inkling2") }
        return "the launcher has no arch; set it to qwen35moe, clover_moe, flint or inkling2"
    }
    $gguf = "$(Get-RowField $m "gguf")"
    if ([string]::IsNullOrWhiteSpace($gguf)) { return "set the GGUF path first (Models tab)" }
    if (-not (Test-Path -LiteralPath $gguf)) { return ("the model file does not exist: " + $gguf) }
    $h = ""
    try { $h = "$((Read-GgufMeta $gguf).Arch)" } catch { $h = "" }
    if (-not $h) { return ("the model file is not a readable GGUF: " + $gguf) }
    if ($h -eq "inkling2_loop") { return ("the model file's header says inkling2_loop (24 layers), which this engine does not run") }
    if ($h -notin @("qwen35moe", "clover_moe", "flint", "inkling2")) { return ("the engine does not run '" + $h + "' files") }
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
        $d = 0.0
        if (-not [double]::TryParse($tp, [ref]$d)) { return ("--top-p must be a number") }
        if ($d -le 0 -or $d -gt 1) { return ("--top-p must be above 0 and at most 1") }
    }
    $mp = & $get "--min-p" "min_p"
    if ($mp -ne "") {
        $d = 0.0
        if (-not [double]::TryParse($mp, [ref]$d)) { return ("--min-p must be a number") }
        if ($d -lt 0) { return ("--min-p must be 0 or more") }
    }
    $tmp = & $get "--temperature" "temp"
    if ($tmp -ne "") {
        $d = 0.0
        if (-not [double]::TryParse($tmp, [ref]$d)) { return ("--temperature must be a number") }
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
    $miss = @(Test-LauncherComplete $m)
    if ($miss.Count -gt 0) {
        $few = @($miss | Select-Object -First 5) -join ", "
        return ("launcher is incomplete: " + $few)
    }
    $bad = @(Get-UnknownEngineArgs @(Get-ModelEngineArgs $m))
    if ($bad.Count -gt 0) { return ("this engine does not take " + ($bad -join ", ")) }
    return ""
}

function Get-ModelFolders {
    $f = Join-Path $LabHome "folders.txt"
    if (-not (Test-Path -LiteralPath $f)) { return @() }
    $out = @()
    foreach ($l in @(Get-Content -LiteralPath $f -ErrorAction SilentlyContinue)) {
        $t = "$l".Trim()
        if (-not $t) { continue }
        $out += $t
    }
    return @($out | Select-Object -Unique)
}

function Save-ModelFolders([string[]]$folders) {
    $f = Join-Path $LabHome "folders.txt"
    if (-not (Test-Path $LabHome)) { New-Item -ItemType Directory -Path $LabHome -Force | Out-Null }
    $lines = @($folders | Where-Object { $_ } | Select-Object -Unique)
    $text = (@($lines) -join "`r`n")
    Write-TextFileAtomic $f $text
    return $lines
}

function Add-ModelFolder([string]$path) {
    if (-not $path) { return @(Get-ModelFolders) }
    $list = @(Get-ModelFolders)
    if (-not ($list | Where-Object { $_ -eq $path })) { $list += $path }
    return @(Save-ModelFolders $list)
}

function Remove-ModelFolder([string]$path) {
    $list = @(Get-ModelFolders | Where-Object { $_ -ne $path })
    return @(Save-ModelFolders $list)
}

function Get-SearchRoots {
    # Only folders the user pointed at. No guessed locations, ever.
    $roots = @()
    if ($env:HYPER_MODELS) { $roots += ($env:HYPER_MODELS -split ';') }
    return @($roots | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -Unique)
}

function Skip-GgufValue($br, [int]$type) {
    switch ($type) {
        0 { [void]$br.ReadByte() }
        1 { [void]$br.ReadSByte() }
        2 { [void]$br.ReadUInt16() }
        3 { [void]$br.ReadInt16() }
        4 { [void]$br.ReadUInt32() }
        5 { [void]$br.ReadInt32() }
        6 { [void]$br.ReadSingle() }
        7 { [void]$br.ReadByte() }
        8 { $l = $br.ReadUInt64(); [void]$br.ReadBytes([int]$l) }
        9 {
            $at = [int]$br.ReadUInt32()
            $n = [int]$br.ReadUInt64()
            for ($j = 0; $j -lt $n; $j++) { Skip-GgufValue $br $at }
        }
        10 { [void]$br.ReadUInt64() }
        11 { [void]$br.ReadInt64() }
        12 { [void]$br.ReadDouble() }
    }
}

# Reads general.architecture from the file's own header. The engine dispatches on
# this same key, so a fine-tune of a known architecture needs no new launcher; an
# unknown one is named, never guessed.
function Read-GgufArch([string]$path) {
    try {
        $fs = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        try {
            $br = New-Object IO.BinaryReader($fs)
            if ([Text.Encoding]::ASCII.GetString($br.ReadBytes(4)) -ne "GGUF") { return "" }
            [void]$br.ReadUInt32()
            [void]$br.ReadUInt64()
            $kvs = $br.ReadUInt64()
            $limit = [int][Math]::Min($kvs, 300)
            for ($i = 0; $i -lt $limit; $i++) {
                $klen = [int]$br.ReadUInt64()
                $key = [Text.Encoding]::UTF8.GetString($br.ReadBytes($klen))
                $type = [int]$br.ReadUInt32()
                if ($key -eq "general.architecture") {
                    if ($type -eq 8) {
                        $l = [int]$br.ReadUInt64()
                        return [Text.Encoding]::UTF8.GetString($br.ReadBytes($l))
                    }
                    return ""
                }
                Skip-GgufValue $br $type
            }
            return ""
        } finally { $fs.Dispose() }
    } catch { return "" }
}

function Get-FamilyForArch([string]$arch) {
    switch ($arch) {
        "qwen35moe" { return "qwen36" }
        "clover_moe" { return "qwen36" }
        "flint" { return "flint" }
        "inkling2" { return "inkling2" }
        "inkling2_loop" { return "inkling2" }
        default { return "" }
    }
}

function Get-KvFormats($m) {
    # q4_0 is the standard KV on every family and is always first, so it is the
    # default. The arch decides the list: Qwen and Flint also take q8_0 and fp16.
    # A row with no arch falls back to its family, which is what a preset carries.
    $arch = ""
    if ($m) { $arch = "$($m.arch)" }
    if (-not $arch -and $m) {
        switch ("$($m.family)") {
            "qwen36"   { $arch = "qwen35moe" }
            "tiel36"   { $arch = "qwen35moe" }
            "flint"    { $arch = "flint" }
            "inkling2" { $arch = "inkling2" }
        }
    }
    # Inkling 2 is q4_0 only: the engine refuses q8_0 for this family
    # (engine.cpp) and refuses fp16 (inkling2.cpp) until those lanes exist.
    if ($arch -in @("inkling2", "inkling2_loop")) { return @("q4_0") }
    if ($arch -in @("qwen35moe", "clover_moe", "flint")) {
        return @("q4_0", "q8_0", "fp16")
    }
    return @("q4_0")
}

function Test-ArchFamily([string]$arch, [string]$family) {
    if (-not $arch) { return $true }
    $fam = Get-FamilyForArch $arch
    if (-not $fam) { return $false }
    if ($fam -eq $family) { return $true }
    if ($fam -eq "qwen36" -and $family -eq "tiel36") { return $true }
    return $false
}

function Get-FamilyGuess($name) {
    if ($name -match '(?i)inkling') { return "inkling2" }
    if ($name -match '(?i)flint') { return "flint" }
    if ($name -match '(?i)tiel') { return "tiel36" }
    if ($name -match '(?i)qwen3\.6|qwen36|kat-coder|kat-agent') { return "qwen36" }
    return ""
}

function Find-Ggufs([string[]]$Roots) {
    $scan = @(Get-SearchRoots)
    if ($Roots -and $Roots.Count -gt 0) { $scan = @($Roots) }
    $found = @()
    foreach ($r in $scan) {
        if (-not $r -or -not (Test-Path -LiteralPath $r)) { continue }
        $files = Get-ChildItem -LiteralPath $r -Recurse -Filter *.gguf -File -ErrorAction SilentlyContinue -Depth 3
        foreach ($f in $files) { $found += $f }
    }
    return @($found | Sort-Object FullName -Unique)
}

function Find-Mmproj($gguf) {
    $dir = Split-Path -Parent $gguf
    $c = @(Get-ChildItem $dir -Filter "*mmproj*.gguf" -File -ErrorAction SilentlyContinue)
    if ($c.Count -eq 1) { return $c[0].FullName }
    if ($c.Count -gt 1) {
        $base = (Split-Path -Leaf $gguf) -replace '(?i)(-UD-|-MTP-|\.gguf).*$', ''
        foreach ($x in $c) { if ($x.Name -match [regex]::Escape($base)) { return $x.FullName } }
        return $c[0].FullName
    }
    # Unsloth keeps the mmproj beside the model folder, not inside it.
    $parent = Split-Path -Parent $dir
    if (-not $parent -or -not (Test-Path -LiteralPath $parent)) { return "" }
    $pool = @(Get-ChildItem -LiteralPath $parent -Filter "*mmproj*.gguf" -File -ErrorAction SilentlyContinue)
    foreach ($sub in @(Get-ChildItem -LiteralPath $parent -Directory -ErrorAction SilentlyContinue)) {
        $pool += @(Get-ChildItem -LiteralPath $sub.FullName -Filter "*mmproj*.gguf" -File -ErrorAction SilentlyContinue)
    }
    if ($pool.Count -eq 0) { return "" }
    $tokens = @((Split-Path -Leaf $gguf).ToLowerInvariant() -split '[^a-z0-9.]+' |
        Where-Object { $_.Length -ge 3 -and $_ -notmatch '^(gguf|mtp|ud|q[0-9]|of)$' })
    $best = $null
    $bestScore = 0
    foreach ($x in $pool) {
        $n = $x.Name.ToLowerInvariant()
        $sc = 0
        foreach ($t in $tokens) { if ($n.Contains($t)) { $sc++ } }
        if ($sc -gt $bestScore) { $bestScore = $sc; $best = $x }
    }
    if ($best -and $bestScore -gt 0) { return $best.FullName }
    if ($pool.Count -eq 1) { return $pool[0].FullName }
    return ""
}

function Get-Discovered([string[]]$Roots) {
    $models = @()
    foreach ($f in (Find-Ggufs $Roots)) {
        if ($f.Name -match '(?i)dspark|^mmproj|mmproj-') { continue }
        if ($f.Name -match '(?i)-0000[0-9]-of-|\.part$') { continue }
        if ($f.Length -lt 200MB) { continue }
        $fam = Get-FamilyGuess $f.Name
        $models += [pscustomobject]@{
            Path = $f.FullName; Name = $f.Name; Family = $fam
            GB = [math]::Round($f.Length / 1GB, 2)
            Arch = (Read-GgufArch $f.FullName)
            Mmproj = (Find-Mmproj $f.FullName)
        }
    }
    return @($models | Sort-Object Family, Name)
}

function New-RunConfig($m, $tokenizer, $profile, $out) {
    $dir = Split-Path -Parent $out
    if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    # The pin list is the Settings choice, or the default last-N cores when no
    # settings file exists.  Cores mode pins one primary thread per chosen
    # physical core, never an SMT sibling.  Threads mode pins the chosen logical
    # processors, siblings included.  Measured 2026-11-26, same binary and
    # 2,886-token prompt, prefill: 6 threads 444.7 and 549.7 (two runs), 8
    # threads 561.5, 11 threads 563.6, 16 threads 561.7.  Six threads cost a few
    # percent on average; one early 263.8 reading was an outlier, not a thread
    # cliff.  An explicit row value still wins for --threads; the pin list always
    # comes from Settings.
    $lab = Get-LabSettings
    $pinned = ($lab.Available -ne $false)
    $isThreads = ($pinned -and ("$($lab.Mode)" -eq "threads"))
    if (-not $pinned) {
        $pin = @()
    } elseif ($isThreads) {
        $pin = @($lab.Threads | Sort-Object)
    } else {
        $pin = @($lab.Cores | Sort-Object)
    }
    $argsMap = Convert-ArgsToMap $m
    if ($null -eq $argsMap -or $argsMap.Count -eq 0) { [void](Initialize-ModelArgs $m); $argsMap = Convert-ArgsToMap $m }
    $threads = ""
    if ($null -ne $argsMap -and $argsMap.Contains("--threads")) { $threads = "$($argsMap["--threads"])" }
    if (-not $threads) { $threads = "$($m.threads)" }
    if (-not $threads -or $threads -eq "auto") {
        if ($pin.Count -gt 0) {
            $threads = "$($pin.Count)"
        } else {
            # Pinning unavailable: plain --threads, same 80% / 2-core rule.
            $specs = Get-SpecsCached
            $cores = [int]$specs.Cores
            $threads = "$([Math]::Max(1, [Math]::Min([int][Math]::Floor($cores * 0.8), $cores - 2)))"
        }
    } elseif ($pin.Count -gt 0 -and $threads -match '^\d+$' -and [int]$threads -gt $pin.Count) {
        # An explicit thread count never exceeds the cores the run may use.
        $threads = "$($pin.Count)"
    }
    # The model's args map is the whole launcher configuration. It is already in
    # registry order; --threads is stored as "auto" and resolved here. The pin
    # list comes from Settings, not the model, so it is appended after the map
    # and never duplicated. --model always comes first.
    $ea = @(Get-ModelEngineArgs $m)
    $have = @{}
    foreach ($x in $ea) { if ("$x".StartsWith("--")) { $have["$x"] = $true } }
    $ti = -1
    for ($i = 0; $i -lt ($ea.Count - 1); $i++) { if ("$($ea[$i])" -eq "--threads") { $ti = $i; break } }
    if ($ti -ge 0) { $ea[$ti + 1] = $threads } else { $ea += @("--threads", $threads) }
    if ($pin.Count -gt 0) {
        $pflag = "--cpu-cores"
        if ($isThreads) { $pflag = "--cpu-threads" }
        if (-not $have.ContainsKey($pflag)) { $ea += @($pflag, ($pin -join ",")) }
    }
    if ($profile -and -not $have.ContainsKey("--expert-profile")) { $ea += @("--expert-profile", $profile) }
    $eargs = @("--model", $m.gguf) + $ea
    # Sampling comes from the same map the argv is built from, so one launcher
    # cannot carry two configurations. A blank args value falls back to the
    # legacy field, which is the display twin.
    $sTemp = "$($m.temp)"
    if ($null -ne $argsMap -and $argsMap.Contains("--temperature") -and "$($argsMap["--temperature"])" -ne "") { $sTemp = "$($argsMap["--temperature"])" }
    $sTopK = "$($m.top_k)"
    if ($null -ne $argsMap -and $argsMap.Contains("--top-k") -and "$($argsMap["--top-k"])" -ne "") { $sTopK = "$($argsMap["--top-k"])" }
    $sTopP = "$($m.top_p)"
    if ($null -ne $argsMap -and $argsMap.Contains("--top-p") -and "$($argsMap["--top-p"])" -ne "") { $sTopP = "$($argsMap["--top-p"])" }
    $sMinP = "$($m.min_p)"
    if ($null -ne $argsMap -and $argsMap.Contains("--min-p") -and "$($argsMap["--min-p"])" -ne "") { $sMinP = "$($argsMap["--min-p"])" }
    $cfg = [ordered]@{
        exe          = $script:Engine
        launcher_id  = $m.id
        args         = $eargs
        cwd          = $Root
        tokenizer    = $tokenizer
        model_name   = $m.name
        display_name = $m.title
        log          = (Join-Path $Logs ($m.id + ".engine.log"))
        port         = [int]$m.port
        # The lab is the window. A page that opened on every launch covered it.
        # The key also overrides --open from an older launcher (server.py reads
        # it), so no run can open a browser by accident.
        open_browser = $false
        sampling     = [ordered]@{
            temperature      = [double]$sTemp
            top_p            = [double]$sTopP
            top_k            = [int]$sTopK
            min_p            = [double]$sMinP
            presence_penalty = [double]$m.presence
        }
    }
    # This engine reads --expert-profile and writes it on a clean exit. It has no
    # --expert-profile-save flag, so the server must not add one.
    if ($m.arch) { $cfg.arch = $m.arch }
    # The record Qwen build ran the prompt through the chunked GDN MMA path; without
    # this the prefill takes the slower generic kernel. Decode is unchanged.
    if ($m.family -eq "qwen36" -or $m.family -eq "tiel36") {
        $cfg.env = [ordered]@{ STRATA_GDN_MMA = "1" }
    }
    if ($m.vision -and $m.mmproj -and (Test-Path $script:VisionExe)) {
        # The image encoder always runs on the CPU, in RAM, never on the GPU: no "gpu" key is written.
        $cfg.vision = [ordered]@{
            exe     = $script:VisionExe
            mmproj  = $m.mmproj
            model   = $m.gguf
            elastic = $true
        }
    }
    Write-TextFileAtomic $out ($cfg | ConvertTo-Json -Depth 8)
}
