# HyperStrata lab - engine registry: engines.json, versions, backups and the active row.


# ---------------------------------------------------------------------------
# Engine versions: the arch table, the engines.json store, the on-disk rows,
# the backup keep count and the --version reader. One place for each, so the
# screens, the build plan and the launch guard never disagree.
# ---------------------------------------------------------------------------

# The card lanes this engine can build for. One table for the lab.
# The lane is the CUDA architecture number; the name is what the card is called.
# 61 and 70 need CUDA 12.x and STRATA_EXPERIMENTAL_SM60. 75 and newer build on
# CUDA 13. 110 and 121 are aarch64 devices (Jetson Thor, DGX Spark): the build
# must run on the device itself.
function Get-EngineArchTable {
    return [ordered]@{
        "60"  = "P100 (experimental)"
        "61"  = "GTX 10 (experimental)"
        "70"  = "V100 (experimental)"
        "72"  = "Jetson Xavier (aarch64, experimental)"
        "75"  = "GTX 16, RTX 20, T4"
        "80"  = "A100, A30"
        "86"  = "RTX 30, A10, A40"
        "89"  = "RTX 40, L4, L40"
        "90"  = "H100, H200"
        "100" = "B100, B200"
        "103" = "B300, GB300"
        "110" = "Jetson Thor (aarch64)"
        "120" = "RTX 50"
        "121" = "GB10, DGX Spark (aarch64)"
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
    if (-not $p) { $p = Join-Path $Root $script:EngineRel }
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
# and write time. Hashing a 57 MB file on every repaint would be a stall, and on
# every lab start a 0.6 s one; engines-probe.json keeps the answer on disk.
function Get-EngineFileIdentity([string]$path) {
    if (-not $path) { return $null }
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $null }
    $fi = $null
    try { $fi = Get-Item -LiteralPath $path -ErrorAction Stop } catch { return $null }
    $key = "$($fi.FullName.ToLowerInvariant())|$($fi.Length)|$($fi.LastWriteTimeUtc.Ticks)"
    if ($null -eq $script:EngineFileCache) { $script:EngineFileCache = @{} }
    if ($script:EngineFileCache.ContainsKey($key)) { return $script:EngineFileCache[$key] }
    $pc = Read-EngineProbeCache
    if ($pc.ContainsKey($key) -and "$($pc[$key].Sha)") {
        $v = @{
            Size = [long]$fi.Length
            Built = "$($pc[$key].Built)"
            Sha = "$($pc[$key].Sha)"
        }
        $script:EngineFileCache[$key] = $v
        return $v
    }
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
    if ($sha) {
        $e = $pc[$key]
        if ($null -eq $e) { $e = @{ Version = ""; Arch = @(); Sha = ""; Built = ""; Probed = $false } }
        $e.Sha = $sha
        $e.Built = "$($v.Built)"
        $pc[$key] = $e
        Save-EngineProbeCache
    }
    return $v
}


# The engine's own two lines, once per file version. A missing flag, a missing
# line or a failed process is unknown, never a guess from the file name.
#
# The answers are kept in engines-probe.json beside engines.json, keyed by path,
# length and write time: the hash and the --version lines. Without that file
# every lab start hashed all 10 engine files and asked each one again; three
# 11/26 builds never answer --version, so each cost the 5 s timeout and
# Get-EngineRows took 16.1 s on every launch (measured 2026-11-29), with the load
# screen behind "working: Update-Pending". With the file it is under 0.3 s. A
# rebuilt file has a new write time and is read once more; the same bytes can
# only give the same answer.
function Get-EngineProbeCachePath {
    $d = Split-Path -Parent (Get-EnginesFilePath)
    if (-not $d) { $d = $LabHome }
    return (Join-Path $d "engines-probe.json")
}

function Read-EngineProbeCache {
    if ($null -ne $script:EngineProbeCache) { return $script:EngineProbeCache }
    $script:EngineProbeCache = @{}
    $st = Read-JsonFileState (Get-EngineProbeCachePath)
    if (-not $st.Ok) { return $script:EngineProbeCache }
    $p = $st.Json.PSObject.Properties["probes"]
    if (-not $p) { return $script:EngineProbeCache }
    foreach ($e in @($p.Value)) {
        if ($null -eq $e) { continue }
        $k = "$($e.key)"
        if (-not $k) { continue }
        $arch = @()
        foreach ($a in @($e.arch)) { if ("$a") { $arch += "$a" } }
        # An entry written before the hash was kept has version and arch but no
        # "probed" flag: it was probed, whatever the flag says.
        $probed = ($null -ne $e.PSObject.Properties["version"])
        if ($null -ne $e.PSObject.Properties["probed"]) { $probed = [bool]$e.probed }
        $script:EngineProbeCache[$k] = @{
            Version = "$($e.version)"; Arch = @($arch)
            Sha = "$($e.sha)"; Built = "$($e.built)"; Probed = $probed
        }
    }
    return $script:EngineProbeCache
}

function Save-EngineProbeCache {
    $pc = $script:EngineProbeCache
    if ($null -eq $pc) { return }
    # A file that changes on every build would grow this without end. The 64
    # newest keys stay; each is one small object.
    $keys = @($pc.Keys)
    if ($keys.Count -gt 64) { $keys = @($keys | Select-Object -Last 64) }
    $rows = @()
    foreach ($k in $keys) {
        $v = $pc[$k]
        $rows += [ordered]@{
            key = "$k"; version = "$($v.Version)"; arch = @($v.Arch)
            sha = "$($v.Sha)"; built = "$($v.Built)"; probed = [bool]$v.Probed
        }
    }
    $json = [ordered]@{ probes = @($rows) } | ConvertTo-Json -Depth 4
    try { Write-TextFileAtomic (Get-EngineProbeCachePath) $json } catch { }
}

function Get-EngineVersionInfo([string]$exePath) {
    $out = @{ Version = ""; Arch = @() }
    if (-not $exePath) { return $out }
    if (-not (Test-Path -LiteralPath $exePath -PathType Leaf)) { return $out }
    $fi = $null
    try { $fi = Get-Item -LiteralPath $exePath -ErrorAction Stop } catch { return $out }
    $key = "$($fi.FullName.ToLowerInvariant())|$($fi.Length)|$($fi.LastWriteTimeUtc.Ticks)"
    if ($null -eq $script:EngineVersionCache) { $script:EngineVersionCache = @{} }
    if ($script:EngineVersionCache.ContainsKey($key)) { return $script:EngineVersionCache[$key] }
    $pc = Read-EngineProbeCache
    if ($pc.ContainsKey($key) -and [bool]$pc[$key].Probed) {
        $known = @{ Version = "$($pc[$key].Version)"; Arch = @($pc[$key].Arch) }
        $script:EngineVersionCache[$key] = $known
        return $known
    }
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
        # A working engine answers in about 140 ms. 2 s is generous for a cold
        # disk and keeps an old build that ignores --version from costing 5 s.
        if ($proc.WaitForExit(2000)) {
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
    $e = $pc[$key]
    if ($null -eq $e) { $e = @{ Version = ""; Arch = @(); Sha = ""; Built = ""; Probed = $false } }
    $e.Version = "$($out.Version)"
    $e.Arch = @($out.Arch)
    $e.Probed = $true
    $pc[$key] = $e
    Save-EngineProbeCache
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
# -NoProbe fills nothing but the path and label: the launch path only needs the
# active row, and it must not run --version on every backup it discovers.
function New-EngineRowFromFile([string]$path, [switch]$NoProbe) {
    $row = ConvertTo-EngineRow $null
    $outPath = Get-EngineOutPath
    $row.file = "$path"
    $row.active = ("$path".ToLowerInvariant() -eq $outPath.ToLowerInvariant())
    if ($NoProbe -and -not $row.active) {
        $row.label = [IO.Path]::GetFileNameWithoutExtension($path)
        $leaf0 = $row.label
        if ($leaf0 -match '^hyper-sm[0-9]+$') { $row.source = "chosen-cards" }
        elseif ($leaf0 -match '^hyper-[0-9]') { $row.source = "rollback" }
        return $row
    }
    $vi = Get-EngineVersionInfo $path
    $idn = Get-EngineFileIdentity $path
    $leaf = [IO.Path]::GetFileNameWithoutExtension($path)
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
    if ($row.active) { $row.source = "this-pc" }
    elseif ($leaf -match '^hyper-sm[0-9]+$') { $row.source = "chosen-cards" }
    elseif ($leaf -match '^hyper-[0-9]') { $row.source = "rollback" }
    return $row
}


# One row per engine file that exists: the active first, then newest built
# first. Metadata is used where it exists; the file fills the rest. Damaged
# rows for missing files are dropped here, because the disk is the truth.
function Get-EngineRows([switch]$NoProbe) {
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
        $nr = New-EngineRowFromFile $f -NoProbe:$NoProbe
        $byFile[$k] = $nr
        $rows += $nr
    }
    foreach ($r in $rows) {
        $r.active = ("$($r.file)".ToLowerInvariant() -eq $outPath.ToLowerInvariant())
        # A launch needs the active row and nothing else. -NoProbe skips the hash
        # and the --version run for every backup, so a start never pays for files
        # it does not run. The Build and Engine pages ask in full.
        if (-not $NoProbe -or $r.active) {
            $idn = Get-EngineFileIdentity "$($r.file)"
            if ($idn) {
                if (-not $r.size) { $r.size = [long]$idn.Size }
                if (-not $r.built) { $r.built = "$($idn.Built)" }
                if (-not $r.sha256) { $r.sha256 = "$($idn.Sha)" }
            }
            if (@($r.arch).Count -eq 0) {
                $vi = Get-EngineVersionInfo "$($r.file)"
                if (@($vi.Arch).Count -gt 0) { $r.arch = @($vi.Arch) }
                if (-not $r.version -and $vi.Version) { $r.version = "$($vi.Version)" }
            }
        }
        if (-not $r.label) { $r.label = [IO.Path]::GetFileNameWithoutExtension("$($r.file)") }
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
