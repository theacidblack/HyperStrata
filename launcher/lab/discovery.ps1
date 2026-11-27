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
    $pool = @()
    if ($parent -and (Test-Path -LiteralPath $parent)) {
        $pool = @(Get-ChildItem -LiteralPath $parent -Filter "*mmproj*.gguf" -File -ErrorAction SilentlyContinue)
        foreach ($sub in @(Get-ChildItem -LiteralPath $parent -Directory -ErrorAction SilentlyContinue)) {
            $pool += @(Get-ChildItem -LiteralPath $sub.FullName -Filter "*mmproj*.gguf" -File -ErrorAction SilentlyContinue)
        }
    }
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
    # A model stored flat in the scan folder, as models\*.gguf, pairs with a
    # projector two levels down, as models\mmproj-*\mmproj-*.gguf. Walk only
    # the model's own folder, never a parent or a wider tree.
    $own = @(Get-ChildItem -LiteralPath $dir -Filter "*mmproj*.gguf" -File -Recurse -Depth 2 -ErrorAction SilentlyContinue | Sort-Object FullName -Unique)
    if ($own.Count -eq 0) { return "" }
    $tokens = @((Split-Path -Leaf $gguf).ToLowerInvariant() -split '[^a-z0-9.]+' |
        Where-Object { $_.Length -ge 3 -and $_ -notmatch '^(gguf|mtp|ud|q[0-9]|of)$' })
    $best = $null
    $bestScore = 0
    foreach ($x in $own) {
        $n = $x.Name.ToLowerInvariant()
        $sc = 0
        foreach ($t in $tokens) { if ($n.Contains($t)) { $sc++ } }
        if ($sc -gt $bestScore) { $bestScore = $sc; $best = $x }
    }
    if ($best -and $bestScore -gt 0) { return $best.FullName }
    if ($own.Count -eq 1) { return $own[0].FullName }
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
