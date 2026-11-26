# HyperStrata lab - Architecture page: the selected file's own header, drawn.
# Every number comes from the GGUF file, not from a preset.

$script:ArchSel = 0

function Get-ArcMeta($m) {
    if (-not $m) { return $null }
    if ($script:ArchCache -and $script:ArchCache.Path -eq $m.gguf) { return $script:ArchCache.Meta }
    $meta = Read-GgufMeta "$($m.gguf)"
    $script:ArchCache = @{ Path = "$($m.gguf)"; Meta = $meta }
    return $meta
}

function Screen-Arch($lay) {
    $body = New-Object System.Collections.ArrayList
    if (-not $script:Cat) { Reload-Catalog }
    $all = @($script:Cat.models)
    if ($all.Count -eq 0) {
        [void]$body.Add((Section "ARCHITECTURE"))
        [void]$body.Add("")
        [void]$body.Add((Pad (C $script:Text "No model yet.")))
        [void]$body.Add((Pad (Mute "Models, O scans a folder. Every runnable file appears here.")))
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        return @{ Body = @($body); Hint = (Hints @(@("esc", "back"), @("tab", "tabs"), @("?", "keys")) $lay.Inner); Title = "Architecture" }
    }
    # Follow the model that is serving.
    $run = Get-RunningLauncher
    if ($run) {
        $rid = "$($run.id)|$($run.port)"
        if ($script:ArchRun -ne $rid) {
            $script:ArchRun = $rid
            for ($i = 0; $i -lt $all.Count; $i++) {
                if ("$($all[$i].id)" -eq "$($run.id)") { $script:ArchSel = $i; break }
            }
        }
    } else { $script:ArchRun = "" }
    if ($script:ArchSel -ge $all.Count) { $script:ArchSel = $all.Count - 1 }
    if ($script:ArchSel -lt 0) { $script:ArchSel = 0 }
    $m = $all[$script:ArchSel]
    $meta = Get-ArcMeta $m

    $name = "$($m.title)"
    $page = ($script:ArchSel + 1).ToString() + " / " + $all.Count
    # The model is this page's one list: the same filled bar and > marker the
    # other lists use, with the position count inside it, so w/s has a visible
    # cursor and the page still says which of N is shown.
    $nameW = [Math]::Max(8, $lay.Inner - 6 - $page.Length)
    $plain = "  > " + (PadT (Trunc-End $name $nameW) $nameW) + "  " + $page
    [void]$body.Add((Row-Sel $plain $lay.Inner))
    $where = "no file"
    if ($m.gguf) { $where = $m.gguf }
    [void]$body.Add((Pad (Mute (Trunc-Path $where ([Math]::Max(10, $lay.Inner - 4))))))
    if ($run -and "$($run.id)" -eq "$($m.id)") { [void]$body.Add((Pad (C $script:Ok "running now, port " + $run.port))) }
    [void]$body.Add("")

    if (-not $meta) {
        [void]$body.Add((Pad (C $script:Warn "No file to read. Set the GGUF path on Models.")))
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        $hint = (Get-ScreenHints "Architecture" $lay.Inner)
        return @{ Body = @($body); Hint = $hint; Title = "Architecture" }
    }

    $nz = { param($v) if ($v -and [int]$v -gt 0) { [string]$v } else { "-" } }
    $kvNow = "$($m.kv)"
    if (-not $kvNow) { $kvNow = "q4_0" }
    $kvList = @(Get-KvFormats $m)
    $expertText = "dense: no expert routing"
    if ($meta.Experts -gt 0) { $expertText = "$($meta.Experts) per layer, $($meta.Used) active" }
    $kvText = "$kvNow   q4_0 is the standard"
    if ($kvList.Count -gt 1) { $kvText = "$kvNow   " + ($kvList -join " / ") }
    $rows = @(
        @("arch", "$($meta.Arch)"),
        @("layers", (& $nz $meta.Layers)),
        @("width", (& $nz $meta.Width)),
        @("experts", $expertText),
        @("ffn", (& $nz $meta.Feed)),
        @("heads", (& $nz $meta.Head)),
        @("native ctx", (& $nz $meta.Context)),
        @("vocab", (& $nz $meta.Vocab)),
        @("template", $(if ($meta.Template) { "in the file (jinja)" } else { "not in the file" })),
        @("KV cache", $kvText),
        @("extra flags", $(if ($m.extra) { "$($m.extra)" } else { "none" }))
    )

    [void]$body.Add((Section "FROM THE FILE"))
    if ($lay.Medium) {
        # Two label/value columns so the block fits a 24-line window.
        $half = [int][Math]::Ceiling($rows.Count / 2)
        for ($r = 0; $r -lt $half; $r++) {
            $leftRow = $rows[$r]
            $line = (Pad ((Mute (PadT $leftRow[0] 12)) + (C $script:Text (Trunc-End $leftRow[1] ([Math]::Max(6, [int]($lay.Inner / 2) - 16))))))
            if (($r + $half) -lt $rows.Count) {
                $rightRow = $rows[$r + $half]
                $line = (Fit $line ([int]($lay.Inner / 2))) + (Pad ((Mute (PadT $rightRow[0] 12)) + (C $script:Text (Trunc-End $rightRow[1] ([Math]::Max(6, [int]($lay.Inner / 2) - 16))))))
            }
            [void]$body.Add($line)
        }
    } else {
        foreach ($r in $rows) {
            [void]$body.Add((Pad ((Mute (PadT $r[0] 12)) + (C $script:Text $r[1]))))
        }
    }

    if (($lay.Body - $body.Count) -lt 6) {
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        $hint = (Get-ScreenHints "Architecture" $lay.Inner)
        return @{ Body = @($body); Hint = $hint; Title = "Architecture" }
    }

    [void]$body.Add("")
    [void]$body.Add((Section "SHAPE"))
    $core = 0
    if ($meta.Layers -gt 0) { $core = $meta.Layers }
    $archLine = "tokens > embed > " + $meta.Layers + " x [ attn | router top-k experts | ffn ] > norm > lm_head"
    if ($meta.Experts -le 0) { $archLine = "tokens > embed > " + $meta.Layers + " x [ attn | mlp ] > norm > lm_head   dense, no router" }
    [void]$body.Add((Pad (C $script:Log (Trunc-End $archLine ([Math]::Max(20, $lay.Inner - 4))))))
    if ($meta.Arch -like "inkling2*") {
        $loopCount = Val $meta "LoopCount" 0
        [void]$body.Add((Pad (C $script:Log ("core layers 6..18 applied 3 x, then the tail: " + $loopCount + " loops"))))
    }

    # One cell per layer, wrapped by 16s, whole depth visible.
    $per = 16
    $perLine = 0
    if ($core -gt 0) { $perLine = [Math]::Max(1, [int][Math]::Floor(($lay.Inner - 12) / 2)) }
    if ($core -gt 0) {
        for ($baseL = 0; $baseL -lt $core; $baseL += $perLine) {
            if ($body.Count -ge ($lay.Body - 1)) { break }
            $line = "    " + (Mute (PadT ("L" + $baseL) 5))
            $last = [Math]::Min($core - 1, $baseL + $perLine - 1)
            for ($i = $baseL; $i -le $last; $i++) {
                $glyph = "+"
                if ($meta.Arch -like "inkling2*" -and $i -ge 6 -and $i -lt 18) { $glyph = "*" }
                $line += (C $script:Text $glyph) + " "
            }
            $line = $line.TrimEnd() + "  " + (Mute ("L" + $last))
            [void]$body.Add($line)
        }
        [void]$body.Add((Pad (Mute "+ dense or attention layer    * core layer, applied more than once")))
    }

    # The rest of the file's own facts, then the launcher that carries it. The
    # block only appears when the window has room for its header and a few rows;
    # a short window keeps the header and the shape it always had.
    if (($lay.Body - $body.Count) -ge 4) {
        $fileSize = "-"
        $fileMod = "-"
        if ($m.gguf) {
            try {
                $fi = Get-Item -LiteralPath $m.gguf -ErrorAction Stop
                if ($fi.Length -ge 1GB) { $fileSize = ("{0:N1} GB" -f ($fi.Length / 1GB)) }
                else { $fileSize = ("{0:N0} MB" -f ($fi.Length / 1MB)) }
                $fileMod = $fi.LastWriteTime.ToString("dd MMM yyyy HH:mm")
            } catch { }
        }
        $quant = "-"
        $leaf = ""
        if ($m.gguf) { $leaf = Split-Path -Leaf "$($m.gguf)" }
        if ($leaf -match '(?i)(Q[0-9]+_K_[A-Z0-9_]+|Q[0-9]+_[0-9]+|Q[0-9]+_K|F16|BF16)') { $quant = $Matches[1].ToUpperInvariant() }
        $pic = "off"
        if ("$($m.mmproj)") { $pic = Split-Path -Leaf "$($m.mmproj)" }
        elseif ($m.vision) { $pic = "on, no file" }
        $draft = "off"
        if ($m.draft -is [bool]) { if ($m.draft) { $draft = "on" } }
        elseif ("$($m.draft)".Trim().ToLowerInvariant() -in @("on", "true", "1", "yes")) { $draft = "on" }
        $preset = "$($m.preset)"
        if (-not $preset) { $preset = "none" }
        $valRoom = [Math]::Max(8, $lay.Inner - 14)
        $extra = @()
        $extra += ""
        $extra += (Section "FILE")
        $extra += (Field "size" (C $script:Text $fileSize))
        $extra += (Field "modified" (C $script:Text $fileMod))
        $extra += (Field "quant" (C $script:Text $quant))
        $extra += (Field "pictures" (C $script:Text (Trunc-End $pic $valRoom)))
        $extra += (Section "LAUNCHER")
        $extra += (Field "context" (C $script:Text "$($m.ctx)"))
        $extra += (Field "family" (C $script:Text "$($m.family)"))
        $extra += (Field "preset" (C $script:Text (Trunc-End $preset $valRoom)))
        $extra += (Field "draft" (C $script:Text $draft))
        $extra += (Field "port" (C $script:Text "$($m.port)"))
        $extra += (Field "batch" (C $script:Text "$($m.batch)"))
        $extra += (Field "window" (C $script:Text "$($m.window)"))
        $extra += (Field "swaps" (C $script:Text "$($m.swaps)"))
        foreach ($line in $extra) {
            if ($body.Count -ge $lay.Body) { break }
            [void]$body.Add((Pad $line))
        }
    }

    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    $hint = (Get-ScreenHints "Architecture" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "Architecture" }
}

function Handle-ArchKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $all = @($script:Cat.models)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:ArchSel -gt 0) { $script:ArchSel--; return $true }; return $false }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { Move-Sel ([ref]$script:ArchSel) 1 $all.Count; return $true }
    $page = [Math]::Max(1, $script:Lay.Body - 4)
    if ($kn -eq "PageUp") { $script:ArchSel = [Math]::Max(0, $script:ArchSel - $page); return $true }
    if ($kn -eq "PageDown") { Move-Sel ([ref]$script:ArchSel) $page $all.Count; return $true }
    if ($kn -eq "Home") { $script:ArchSel = 0; return $true }
    if ($kn -eq "End") { $script:ArchSel = [Math]::Max(0, $all.Count - 1); return $true }
    if ($kn -eq "Enter" -and $all.Count -gt 0) { Request-Launch $all[$script:ArchSel]; return $true }
    if ($kc -eq "E" -and $all.Count -gt 0) { Open-Editor $script:ArchSel; return $true }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return $true }
    return $false
}
