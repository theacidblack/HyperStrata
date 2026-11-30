# HyperStrata lab - model folders, GGUF headers and file discovery.


# A real GGUF file whose header names an architecture. A zero-byte placeholder
# or a renamed text file is not one, and pictures never build from it.
function Test-GgufFile([string]$path) {
    if (-not $path) { return $false }
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $false }
    try { return ("$((Read-GgufMeta $path).Arch)" -ne "") } catch { return $false }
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
    # Only a GGUF arch name resolves here. A family or preset name does not.
    if (-not (Test-KnownArch $arch)) { return "" }
    return (Get-ArchFamily $arch)
}


function Get-KvFormats($m) {
    # q4_0 is the standard KV on every family and is always first, so it is the
    # default. The arch row decides the list; a row with no arch falls back to
    # its family, which is what a preset carries.
    $key = ""
    if ($m) { $key = "$($m.arch)" }
    if (-not $key -and $m) { $key = "$($m.family)" }
    $r = Get-ArchRow $key
    if ($r) { return @($r.KvFormats) }
    return @("q4_0")
}


function Test-ArchFamily([string]$arch, [string]$family) {
    if (-not $arch) { return $true }
    $fam = Get-FamilyForArch $arch
    if (-not $fam) { return $false }
    $want = Get-ArchFamily $family
    if (-not $want) { return $false }
    return ($fam -eq $want)
}


function Get-FamilyGuess($name) {
    # The name patterns live on the arch rows.
    return (Get-ArchGuess "$name")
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


# Every projector a model could logically use, with the score that decides.
# The scope is the model's folder, the holder folder above it, and the holder's
# immediate subfolders: a real tree can nest a model two deep, keep the encoder
# in a shared folder, or put it beside the model folder (the Unsloth layout).
# Never above the holder, so a scan root with twenty models is not a pairing rule.
#
#   Score  1000 same folder, 500 the holder, 300 a subfolder of the model's
#          folder, 100 a nearby folder, plus 50 for each name token shared with
#          the model.  A tie goes to the shorter path, then the name order.
#
# A wrong encoder is not a cosmetic bug: it reads the picture at its own size and
# patch grid, so the CPU encode makes a different number of image tokens and the
# vision prefill moves.  The rule therefore prefers the model's own folder above
# everything, and the picker shows where each candidate came from so a misfire on
# a strange tree can be corrected.
function Get-MmprojCandidates($gguf) {
    $out = New-Object System.Collections.ArrayList
    if (-not $gguf) { return @() }
    $dir = Split-Path -Parent $gguf
    if (-not $dir -or -not (Test-Path -LiteralPath $dir)) { return @() }
    $tokens = @((Split-Path -Leaf $gguf).ToLowerInvariant() -split '[^a-z0-9.]+' |
        Where-Object { $_.Length -ge 3 -and $_ -notmatch '^(gguf|mtp|ud|q[0-9]|of)$' })
    $holder = Split-Path -Parent $dir
    $seen = @{}
    $add = {
        param($file, [int]$base, [string]$where)
        $p = "$($file.FullName)"
        $k = $p.ToLowerInvariant()
        if ($seen.ContainsKey($k)) { return }
        $seen[$k] = $true
        $n = $file.Name.ToLowerInvariant()
        $sc = $base
        foreach ($t in $tokens) { if ($n.Contains($t)) { $sc += 50 } }
        [void]$out.Add([pscustomobject]@{ Path = $p; Name = $file.Name; Where = $where; Score = $sc })
    }
    foreach ($f in @(Get-ChildItem -LiteralPath $dir -Filter "*mmproj*.gguf" -File -ErrorAction SilentlyContinue | Sort-Object Name)) {
        & $add $f 1000 "same folder"
    }
    foreach ($f in @(Get-ChildItem -LiteralPath $dir -Filter "*mmproj*.gguf" -File -Recurse -Depth 2 -ErrorAction SilentlyContinue |
        Sort-Object FullName -Unique)) {
        if ((Split-Path -Parent $f.FullName) -ne $dir) { & $add $f 300 "in a subfolder" }
    }
    if ($holder -and (Test-Path -LiteralPath $holder)) {
        foreach ($f in @(Get-ChildItem -LiteralPath $holder -Filter "*mmproj*.gguf" -File -ErrorAction SilentlyContinue | Sort-Object Name)) {
            & $add $f 500 "beside the model"
        }
        foreach ($sub in @(Get-ChildItem -LiteralPath $holder -Directory -ErrorAction SilentlyContinue | Sort-Object Name)) {
            if ($sub.FullName -eq $dir) { continue }
            foreach ($f in @(Get-ChildItem -LiteralPath $sub.FullName -Filter "*mmproj*.gguf" -File -Recurse -Depth 2 -ErrorAction SilentlyContinue |
                Sort-Object FullName -Unique)) {
                & $add $f 100 "in a nearby folder"
            }
        }
    }
    # One composite key keeps the order stable in Windows PowerShell 5.1: score
    # high first, then the file name, and no second sort key to inherit a direction.
    return @($out | Sort-Object { ("{0:D8}" -f (99999999 - [int]$_.Score)) + "|" + $_.Name })
}

# The one projector a model gets: the highest score, or "" when the scope holds
# none.  Always assign the best candidate rather than nothing: a strange tree is
# still a tree, and the picker is the correction.
function Find-Mmproj($gguf) {
    $c = @(Get-MmprojCandidates $gguf)
    if ($c.Count -eq 0) { return "" }
    return "$($c[0].Path)"
}


# The projector files a model could use, best first. The picker shows these so a
# wrong pairing can be corrected without a file dialog, and so a strange tree is a
# choice rather than a failure.
#   Path   the full path the run config will carry
#   Label  "folder/file.gguf", which is what the user recognises
#   Where  "same folder", "beside the model", "in a subfolder" or "in a nearby folder"
function Get-MmprojChoices($gguf) {
    $out = New-Object System.Collections.ArrayList
    foreach ($c in @(Get-MmprojCandidates $gguf)) {
        $folder = Split-Path -Leaf (Split-Path -Parent $c.Path)
        [void]$out.Add([pscustomobject]@{ Path = $c.Path; Label = ($folder + "/" + $c.Name); Where = $c.Where })
    }
    return @($out)
}

# A separate draft file is a small model the engine runs ahead of the real one.
# It is not a second copy of the model, so the gate rejects a full model, the
# model's own file, and any file the catalog already launches. A name marker is
# required: a folder can hold several quants of the same model, and only the
# marker says which one is a drafter.
$script:DraftMaxBytes = 200MB
$script:DraftMaxShare = 0.25

function Test-DraftName([string]$name) {
    return ("$name" -match '(?i)(^|[^a-z])(mtp|draft|dspark|dflash)([^a-z]|$)')
}

# Why a draft file cannot be used with this model, else "". The engine's own
# checks are thin on purpose (Qwen reads only the router shape), so this is the
# gate that stops a wrong family or a wrong vocabulary from being attached.
function Get-DraftProblem($gguf, [string]$draft) {
    if (-not $draft) { return "no file" }
    if (-not (Test-Path -LiteralPath $draft -PathType Leaf)) { return "that file is gone: $draft" }
    $mm = Read-GgufMeta $gguf
    $md = Read-GgufMeta $draft
    if (-not "$($md.Arch)") { return "the drafter has no readable GGUF header" }
    $ma = "$($mm.Arch)"
    $da = "$($md.Arch)"
    if ($da -match '(?i)dflash') {
        if ($ma -ne "inkling2") { return "a dflash drafter belongs to Inkling 2, not to this model" }
    } elseif ($da -ne $ma) {
        return ("the drafter is " + $da + ", not " + $ma + ": a drafter must be the same model family")
    }
    if ([int]$md.Vocab -gt 0 -and [int]$mm.Vocab -gt 0 -and [int]$md.Vocab -ne [int]$mm.Vocab) {
        return ("the drafter's vocabulary is " + $md.Vocab + " tokens, the model's is " + $mm.Vocab)
    }
    return ""
}

# Every draft file a model could use, best first. Same scope and score as the
# projector: the model's folder, a subfolder, the holder, a nearby folder, with
# a shared name token breaking a tie. The gate above is applied on top.
function Get-DraftCandidates($gguf) {
    $out = New-Object System.Collections.ArrayList
    if (-not $gguf) { return @() }
    # A family that runs no separate drafter has no candidates at all; the
    # picker is not offered for it either.
    $arch = "$((Read-GgufMeta $gguf).Arch)"
    if (-not (Test-ArchDraftFile $arch)) { return @() }
    $dir = Split-Path -Parent $gguf
    if (-not $dir -or -not (Test-Path -LiteralPath $dir)) { return @() }
    $modelSize = 0
    try { $modelSize = [long](Get-Item -LiteralPath $gguf).Length } catch { }
    $tokens = @((Split-Path -Leaf $gguf).ToLowerInvariant() -split '[^a-z0-9.]+' |
        Where-Object { $_.Length -ge 3 -and $_ -notmatch '^(gguf|mtp|ud|q[0-9]|of|draft|dflash|dspark)$' })
    $catalog = @{}
    if ($script:Cat -and $script:Cat.models) {
        foreach ($r in @($script:Cat.models)) { if ("$($r.gguf)") { $catalog["$($r.gguf)".ToLowerInvariant()] = $true } }
    }
    $holder = Split-Path -Parent $dir
    $seen = @{}
    $add = {
        param($file, [int]$base, [string]$where)
        $p = "$($file.FullName)"
        $k = $p.ToLowerInvariant()
        if ($seen.ContainsKey($k)) { return }
        $seen[$k] = $true
        if ($k -eq "$gguf".ToLowerInvariant()) { return }
        if ($catalog.ContainsKey($k)) { return }
        if (-not (Test-DraftName $file.Name)) { return }
        $len = 0
        try { $len = [long]$file.Length } catch { }
        if ($len -le 0) { return }
        if ($len -gt $script:DraftMaxBytes) { return }
        if ($modelSize -gt 0 -and $len -gt ($modelSize * $script:DraftMaxShare)) { return }
        $n = $file.Name.ToLowerInvariant()
        $sc = $base
        foreach ($t in $tokens) { if ($n.Contains($t)) { $sc += 50 } }
        [void]$out.Add([pscustomobject]@{ Path = $p; Name = $file.Name; Where = $where; Score = $sc })
    }
    foreach ($f in @(Get-ChildItem -LiteralPath $dir -Filter "*.gguf" -File -ErrorAction SilentlyContinue | Sort-Object Name)) {
        & $add $f 1000 "same folder"
    }
    foreach ($f in @(Get-ChildItem -LiteralPath $dir -Filter "*.gguf" -File -Recurse -Depth 2 -ErrorAction SilentlyContinue | Sort-Object FullName -Unique)) {
        if ((Split-Path -Parent $f.FullName) -ne $dir) { & $add $f 300 "in a subfolder" }
    }
    if ($holder -and (Test-Path -LiteralPath $holder)) {
        foreach ($f in @(Get-ChildItem -LiteralPath $holder -Filter "*.gguf" -File -ErrorAction SilentlyContinue | Sort-Object Name)) {
            & $add $f 500 "beside the model"
        }
        foreach ($sub in @(Get-ChildItem -LiteralPath $holder -Directory -ErrorAction SilentlyContinue | Sort-Object Name)) {
            if ($sub.FullName -eq $dir) { continue }
            foreach ($f in @(Get-ChildItem -LiteralPath $sub.FullName -Filter "*.gguf" -File -Recurse -Depth 2 -ErrorAction SilentlyContinue | Sort-Object FullName -Unique)) {
                & $add $f 100 "in a nearby folder"
            }
        }
    }
    return @($out | Sort-Object { ("{0:D8}" -f (99999999 - [int]$_.Score)) + "|" + $_.Name })
}

# The one draft file a model gets: the best candidate whose family and vocabulary
# fit.  A candidate that fails the check is kept out of the default, and the
# picker still shows it with the reason so the user is not left guessing.
function Find-Draft($gguf) {
    foreach ($c in @(Get-DraftCandidates $gguf)) {
        if (-not (Get-DraftProblem $gguf $c.Path)) { return "$($c.Path)" }
    }
    return ""
}

# The picker's rows: every candidate, with a refusal sentence when it does not
# fit, plus the dialog row.  Empty Path means "ask the OS for a file".
function Get-DraftChoices($gguf) {
    $out = New-Object System.Collections.ArrayList
    foreach ($c in @(Get-DraftCandidates $gguf)) {
        $why = Get-DraftProblem $gguf $c.Path
        $folder = Split-Path -Leaf (Split-Path -Parent $c.Path)
        [void]$out.Add([pscustomobject]@{ Path = $c.Path; Label = ($folder + "/" + $c.Name); Where = $c.Where; Why = $why })
    }
    return @($out)
}



# Every GGUF under the scan roots that is a model the engine runs, with the
# projector its own folder gives it.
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
