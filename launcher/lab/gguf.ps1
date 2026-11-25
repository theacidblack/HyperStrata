# HyperStrata lab - the model's own header, read without the engine.

function Read-GgufMeta([string]$path) {
    $o = [ordered]@{ Arch = ""; Layers = 0; Width = 0; Experts = 0; Used = 0; Context = 0; Vocab = 0; Head = 0; Template = $false; Feed = 0 }
    if (-not $path -or -not (Test-Path -LiteralPath $path)) { return $o }
    try {
        $fs = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        try {
            $br = New-Object IO.BinaryReader($fs)
            if ([Text.Encoding]::ASCII.GetString($br.ReadBytes(4)) -ne "GGUF") { return $o }
            [void]$br.ReadUInt32()
            [void]$br.ReadUInt64()
            $kvs = $br.ReadUInt64()
            $limit = [int][Math]::Min($kvs, 2000)
            $arch = ""
            for ($i = 0; $i -lt $limit; $i++) {
                $klen = [int]$br.ReadUInt64()
                $key = [Text.Encoding]::UTF8.GetString($br.ReadBytes($klen))
                $type = [int]$br.ReadUInt32()
                if ($type -eq 8) {
                    $l = [int]$br.ReadUInt64()
                    $s = [Text.Encoding]::UTF8.GetString($br.ReadBytes($l))
                    if ($key -eq "general.architecture") { $arch = $s; $o.Arch = $s }
                    if ($key -eq "tokenizer.chat_template") { $o.Template = $true }
                    continue
                }
                if ($type -eq 9) {
                    $at = [int]$br.ReadUInt32()
                    $n = [int]$br.ReadUInt64()
                    if ($key -eq "tokenizer.ggml.tokens") { $o.Vocab = $n }
                    for ($j = 0; $j -lt $n; $j++) { Skip-GgufValue $br $at }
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
                }
                $suffix = ""
                if ($arch -and $key.StartsWith($arch + ".")) { $suffix = $key.Substring($arch.Length + 1) }
                if ($key -eq "general.architecture") { }
                switch ($suffix) {
                    "block_count" { $o.Layers = [int]$val }
                    "embedding_length" { $o.Width = [int]$val }
                    "expert_count" { $o.Experts = [int]$val }
                    "expert_used_count" { $o.Used = [int]$val }
                    "context_length" { $o.Context = [int]$val }
                    "attention.head_count" { $o.Head = [int]$val }
                    "feed_forward_length" { $o.Feed = [int]$val }
                }
            }
            return $o
        } finally { $fs.Dispose() }
    } catch { return $o }
}
