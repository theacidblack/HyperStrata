# HyperStrata lab - the model's own header, read without the engine.
# The tokenizer arrays hold hundreds of thousands of strings. They are skipped by
# scanning for their NUL terminators in large blocks, never one string at a time:
# the Qwen header took 21 s that way and takes milliseconds this way.

$script:GgufMetaCache = @{}
$script:ModelCapsCache = @{}
# One model's capabilities for the whole frame. Building the key needs a stat of
# the GGUF, and the editor asks for the same row about thirty times a frame.
$script:CapsFor = $null
$script:CapsNow = $null

if (-not ("GgufScan" -as [type])) {
    Add-Type -TypeDefinition @"
public static class GgufScan {
    // Walk n length-prefixed strings inside one in-memory header block.
    // Returns the position after them, or -1 when the block ends first.
    public static long SkipStrings(byte[] b, long pos, long end, long n) {
        long p = pos;
        for (long i = 0; i < n; i++) {
            if (p + 8 > end) return -1;
            long len = System.BitConverter.ToInt64(b, (int)p);
            if (len < 0 || p + 8 + len > end) return -1;
            p += 8 + len;
        }
        return p;
    }
}
"@ -ErrorAction Stop
}

function Get-GgufTypeSize([int]$type) {
    switch ($type) {
        0 { return 1 }
        1 { return 1 }
        2 { return 2 }
        3 { return 2 }
        4 { return 4 }
        5 { return 4 }
        6 { return 4 }
        7 { return 1 }
        10 { return 8 }
        11 { return 8 }
        12 { return 8 }
        default { return 0 }
    }
}

function Skip-GgufStrings($ms, $buf, [int64]$end, [int64]$n) {
    # Arrays of length-prefixed strings. The walk is one C# call: doing it in
    # PowerShell cost about 250 ms for a 250k-token vocab.
    $at = [GgufScan]::SkipStrings($buf, [int64]$ms.Position, $end, $n)
    if ($at -ge 0) { $ms.Position = $at }
}

function Skip-GgufArray($ms, $buf, [int64]$end, [int]$type, [int64]$n) {
    if ($type -eq 8) { Skip-GgufStrings $ms $buf $end $n; return }
    $size = Get-GgufTypeSize $type
    if ($size -le 0) { return }
    $bytes = [int64]$size * $n
    if ($bytes -gt 0) { $ms.Position = $ms.Position + $bytes }
}

# The launch path reads a model's header before the load screen goes up, and the
# header sits in the first 32 MB of a file of tens of gigabytes. On Windows the
# first time a model file is touched after a boot, the system scans it; that scan
# is what makes the first launch sit on the launchers page for many seconds with
# nothing on screen, and why every launch after it is instant. The parsed header
# is kept as a small file under the lab's data folder, keyed by the model file's
# size and write time, so a launch opens no model file at all. The engine opens
# the file once, on the load screen, where its progress is shown.
function Get-GgufMetaCacheFile([string]$path) {
    if (-not $LabHome) { return "" }
    try {
        $bytes = [Text.Encoding]::UTF8.GetBytes($path.ToLowerInvariant())
        $sha = [Security.Cryptography.SHA256]::Create()
        try { $h = $sha.ComputeHash($bytes) } finally { $sha.Dispose() }
        $id = ([BitConverter]::ToString($h, 0, 8) -replace "-", "").ToLowerInvariant()
        $dir = Join-Path $LabHome "meta"
        if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
        return (Join-Path $dir ($id + ".json"))
    } catch { return "" }
}

# A parsed header from the small file, in the same shape as the read above.
function ConvertFrom-GgufMetaJson($m) {
    $o = [ordered]@{ Arch = ""; Layers = 0; Width = 0; Experts = 0; Used = 0; Context = 0; Vocab = 0; Head = 0; Template = $false; Feed = 0; Nextn = 0 }
    if (-not $m) { return $o }
    try { $o.Arch = "$($m.Arch)" } catch { }
    try { $o.Layers = [int]$m.Layers } catch { }
    try { $o.Width = [int]$m.Width } catch { }
    try { $o.Experts = [int]$m.Experts } catch { }
    try { $o.Used = [int]$m.Used } catch { }
    try { $o.Context = [int]$m.Context } catch { }
    try { $o.Vocab = [int]$m.Vocab } catch { }
    try { $o.Head = [int]$m.Head } catch { }
    try { $o.Template = [bool]$m.Template } catch { }
    try { $o.Feed = [int]$m.Feed } catch { }
    try { $o.Nextn = [int]$m.Nextn } catch { }
    return $o
}

function Read-GgufMeta([string]$path) {
    $o = [ordered]@{ Arch = ""; Layers = 0; Width = 0; Experts = 0; Used = 0; Context = 0; Vocab = 0; Head = 0; Template = $false; Feed = 0; Nextn = 0 }
    if (-not $path -or -not (Test-Path -LiteralPath $path)) { return $o }
    $cacheFile = ""
    $key = ""
    try {
        $fi = Get-Item -LiteralPath $path
        $key = "$path|$($fi.Length)|$($fi.LastWriteTimeUtc.Ticks)"
        if ($script:GgufMetaCache.ContainsKey($key)) { return $script:GgufMetaCache[$key] }
        $cacheFile = Get-GgufMetaCacheFile $path
        if ($cacheFile -and (Test-Path -LiteralPath $cacheFile)) {
            try {
                $j = Get-Content -LiteralPath $cacheFile -Raw -ErrorAction Stop | ConvertFrom-Json
                if ($j -and "$($j.Key)" -eq $key -and "$($j.Meta.Arch)") {
                    $o = ConvertFrom-GgufMetaJson $j.Meta
                    $script:GgufMetaCache[$key] = $o
                    return $o
                }
            } catch { }
        }
    } catch { }
    try {
        $fs = New-Object IO.FileStream($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite, 1048576)
        try {
            # The whole metadata block sits at the front of the file (about 11 MB
            # even for a 250k-token vocab). Read it once and parse in memory: on a
            # file stream every string skip is a syscall, 500k of them take 6 s.
            $take = [int][Math]::Min($fs.Length, 33554432)
            $buf = New-Object byte[] $take
            $got = 0
            while ($got -lt $take) {
                $n = $fs.Read($buf, $got, $take - $got)
                if ($n -le 0) { break }
                $got += $n
            }
            $ms = New-Object IO.MemoryStream($buf, 0, $got)
            $br = New-Object IO.BinaryReader($ms)
            if ([Text.Encoding]::ASCII.GetString($br.ReadBytes(4)) -ne "GGUF") { return $o }
            [void]$br.ReadUInt32()
            [void]$br.ReadUInt64()
            $kvs = $br.ReadUInt64()
            $limit = [int][Math]::Min($kvs, 4000)
            $arch = ""
            for ($i = 0; $i -lt $limit; $i++) {
                $klen = [int]$br.ReadUInt64()
                $name = [Text.Encoding]::UTF8.GetString($br.ReadBytes($klen))
                $type = [int]$br.ReadUInt32()
                if ($type -eq 8) {
                    $l = [int]$br.ReadUInt64()
                    if ($name -eq "general.architecture") {
                        $arch = [Text.Encoding]::UTF8.GetString($br.ReadBytes($l))
                        $o.Arch = $arch
                        continue
                    }
                    if ($name -eq "tokenizer.chat_template") { $o.Template = $true }
                    if ($l -gt 0) { [void]$br.BaseStream.Seek($l, [IO.SeekOrigin]::Current) }
                    continue
                }
                if ($type -eq 9) {
                    $at = [int]$br.ReadUInt32()
                    $n = [int64]$br.ReadUInt64()
                    if ($name -eq "tokenizer.ggml.tokens") { $o.Vocab = $n }
                    Skip-GgufArray $ms $buf $got $at $n
                    continue
                }
                $val = $null
                switch ($type) {
                    0 { $val = $br.ReadByte() }
                    1 { $val = $br.ReadSByte() }
                    2 { $val = $br.ReadUInt16() }
                    3 { $val = $br.ReadInt16() }
                    4 { $val = $br.ReadUInt32() }
                    5 { $val = $br.ReadInt32() }
                    6 { $val = $br.ReadSingle() }
                    7 { $val = $br.ReadByte() }
                    10 { $val = $br.ReadUInt64() }
                    11 { $val = $br.ReadInt64() }
                    12 { $val = $br.ReadDouble() }
                    default { return $o }
                }
                $suffix = ""
                if ($arch -and $name.StartsWith($arch + ".")) { $suffix = $name.Substring($arch.Length + 1) }
                switch ($suffix) {
                    "block_count" { $o.Layers = [int]$val }
                    "embedding_length" { $o.Width = [int]$val }
                    "expert_count" { $o.Experts = [int]$val }
                    "expert_used_count" { $o.Used = [int]$val }
                    "context_length" { $o.Context = [int]$val }
                    "attention.head_count" { $o.Head = [int]$val }
                    "feed_forward_length" { $o.Feed = [int]$val }
                    "nextn_predict_layers" { $o.Nextn = [int]$val }
                }
            }
            try { if ($key) { $script:GgufMetaCache[$key] = $o } } catch { }
            # A header this read could not fill (no arch) is not saved: the next
            # launch must read the file again rather than trust an empty answer.
            if ($cacheFile -and $key -and $o.Arch) {
                try {
                    $doc = [ordered]@{ Key = $key; Meta = $o }
                    $tmp = $cacheFile + ".tmp"
                    $doc | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $tmp -Encoding UTF8 -ErrorAction Stop
                    Move-Item -LiteralPath $tmp -Destination $cacheFile -Force -ErrorAction Stop
                } catch { }
            }
            return $o
        } finally { $fs.Dispose() }
    } catch { return $o }
}

# What this model file can do, read from the file, not from its family. A row
# whose file is offline keeps Known = false so a repair never rewrites choices
# from a header it could not read.
#   Mtp        the file carries a nextn block the engine can draft with
#   VisionArch the family has a picture path at all (Flint does not)
#   Mmproj     a projector file is on disk for this model
#   Vision     both are true
function Get-ModelCaps($m) {
    $o = [ordered]@{ Known = $false; Mtp = $false; Nextn = 0; VisionArch = $false; Mmproj = ""; Vision = $false; MtpWhy = ""; VisionWhy = ""; Arch = ""; DraftFile = $false; DraftWhy = "" }
    if (-not $m) { return $o }
    $gguf = "$(Get-RowField $m "gguf")"
    $arch = "$(Get-RowField $m "arch")"
    if (-not $arch) { try { $arch = Get-FlagArch $m } catch { $arch = "" } }
    $o.Arch = "$arch"
    $o.DraftFile = (Test-ArchDraftFile $arch)
    if (-not $o.DraftFile) { $o.DraftWhy = (Get-ArchDraftWhy $arch) }
    $declared = "$(Get-RowField $m "mmproj")"
    $key = "$gguf|$arch|$declared"
    try {
        if ($gguf) {
            $fi = Get-Item -LiteralPath $gguf -ErrorAction Stop
            $key = "$key|$($fi.Length)|$($fi.LastWriteTimeUtc.Ticks)"
        }
    } catch { }
    if ([object]::ReferenceEquals($script:CapsFor, $m) -and $null -ne $script:CapsNow) { return $script:CapsNow }
    if ($script:ModelCapsCache.ContainsKey($key)) {
        $script:CapsFor = $m
        $script:CapsNow = $script:ModelCapsCache[$key]
        return $script:CapsNow
    }
    if ($gguf -and (Test-Path -LiteralPath $gguf -PathType Leaf)) {
        $meta = Read-GgufMeta $gguf
        if ("$($meta.Arch)") {
            $o.Known = $true
            $o.Nextn = [int]$meta.Nextn
            $o.Mtp = ($o.Nextn -gt 0)
        }
    }
    if ($o.Mtp) {
        $unit = "layers"
        if ($o.Nextn -eq 1) { $unit = "layer" }
        $o.MtpWhy = "MTP: the file carries " + $o.Nextn + " nextn " + $unit
    } else {
        $o.MtpWhy = "this file carries no MTP block (nextn_predict_layers is absent)"
    }
    $o.VisionArch = Test-ArchVision $arch
    if (-not $o.VisionArch) {
        $name = Get-ArchDisplay $arch
        if (-not $name) { $name = "this family" }
        $o.VisionWhy = "the " + $name + " family runs text only"
    }
    $mm = $declared
    if (-not $mm -and $gguf) {
        try { $mm = "$(Find-Mmproj $gguf)" } catch { $mm = "" }
    }
    if ($mm -and (Test-Path -LiteralPath $mm -PathType Leaf)) { $o.Mmproj = $mm }
    $o.Vision = ($o.VisionArch -and [bool]$o.Mmproj)
    if ($o.VisionArch -and -not $o.Mmproj) {
        $o.VisionWhy = "no picture projector (mmproj) is paired with this file"
    }
    try { $script:ModelCapsCache[$key] = $o } catch { }
    $script:CapsFor = $m
    $script:CapsNow = $o
    return $o
}
