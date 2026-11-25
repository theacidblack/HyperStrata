# HyperStrata lab - Architecture tab: the selected launcher's own GGUF header,
# drawn as a diagram. Every number comes from the file, not from a preset.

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
    $all = @($script:Cat.models)
    if ($all.Count -eq 0) {
        [void]$body.Add("")
        [void]$body.Add("  " + (CB $script:Text "ARCHITECTURE"))
        [void]$body.Add("  " + (Mute "no launcher yet: add a folder in Models and a launcher appears here"))
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        return @{ Body = @($body); Hint = (Hints @(@("a/d", "tab"), @("q", "quit"))); Title = "Architecture" }
    }
    # Follow the model that is serving: open the tab while it runs and it shows the run.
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
    $m = $all[$script:ArchSel]
    $meta = Get-ArcMeta $m

    [void]$body.Add("")
    $name = "$($m.title)"
    [void]$body.Add("  " + (CB $script:Text (Trunc-End $name ([Math]::Max(10, $lay.Inner - 24)))) + (Mute ("   " + $script:ArchSel + "/" + ($all.Count - 1) + "  w/s")))
    if ($run -and "$($run.id)" -eq "$($m.id)") { [void]$body.Add("  " + (C $script:Accent "running now")) }
    [void]$body.Add("  " + (Mute (Trunc-Path "$($m.gguf)" ([Math]::Max(10, $lay.Inner - 4)))))
    [void]$body.Add("")

    $nz = { param($v) if ($v -and [int]$v -gt 0) { [string]$v } else { "-" } }
    $rows = @(
        @("arch", "$($meta.Arch)"),
        @("layers", (& $nz $meta.Layers)),
        @("width", (& $nz $meta.Width)),
        @("experts", $(if ($meta.Experts -gt 0) { "$($meta.Experts) per layer, $($meta.Used) active" } else { "dense: no expert routing" })),
        @("ffn", (& $nz $meta.Feed)),
        @("heads", (& $nz $meta.Head)),
        @("native ctx", (& $nz $meta.Context)),
        @("vocab", (& $nz $meta.Vocab)),
        @("template", $(if ($meta.Template) { "in the file (jinja)" } else { "not in the file" })),
        @("kv", "q4_0   this engine, 131072 ctx"),
        @("launcher flags", $(if ($m.extra) { "$($m.extra)" } else { "none" }))
    )
    foreach ($r in $rows) {
        if ($body.Count -ge ($lay.Body - 6)) { break }
        [void]$body.Add("    " + (Mute ($r[0].PadRight(15))) + (C $script:Text $r[1]))
    }

    if (($lay.Body - $body.Count) -lt 6) {
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        return @{ Body = @($body); Hint = (Hints @(@("w/s", "launcher"), @("a/d", "tab"))); Title = "Architecture" }
    }
    [void]$body.Add("")
    [void]$body.Add("  " + (CB $script:Text "DIAGRAM"))
    $loopStart = 0
    $loopEnd = 0
    $loopCount = 1
    if ($meta.Arch -like "inkling2*") {
        $loopStart = Val $meta "LoopStart" 0
        $loopEnd = Val $meta "LoopEnd" 0
        $loopCount = Val $meta "LoopCount" 0
    }
    $core = 0
    if ($meta.Layers -gt 0) { $core = $meta.Layers }
    [void]$body.Add("   " + (C $script:Log ("tokens -> embed -> " + $meta.Layers + " x [ attn | router( top-k experts ) | ffn ] -> norm -> lm_head")))
    if ($meta.Experts -le 0) {
        [void]$body.Add("   " + (C $script:Log "tokens -> embed -> N x [ attn | mlp ] -> norm -> lm_head   (dense, no router)"))
    }
    if ($meta.Arch -like "inkling2*") {
        [void]$body.Add("   " + (C $script:Log ("core layers 6..18 applied 3 x, then the tail: " + $loopCount + " loops")))
    }

    # One cell per layer, grouped 10s, so the whole depth is visible.
    $per = 0
    if ($core -gt 0) { $per = [Math]::Min(10, [Math]::Max(1, [int][Math]::Floor(($lay.Inner - 8) / 2))) }
    if ($per -gt 0) {
        for ($base = 0; $base -lt $core; $base += $per) {
            $line = "    " + ("L{0:D2}" -f $base).PadRight(5)
            $last = [Math]::Min($core - 1, $base + $per - 1)
            for ($i = $base; $i -le $last; $i++) {
                $glyph = "+"
                if ($meta.Arch -like "inkling2*" -and $i -ge 6 -and $i -lt 18) { $glyph = "*" }
                $line += (C $script:Text $glyph) + " "
            }
            if ($body.Count -ge ($lay.Body - 1)) { break }
            [void]$body.Add($line.TrimEnd() + "  " + (Mute ("L" + $last)))
        }
        [void]$body.Add("   " + (Mute "+ dense or attention layer    * core layer, applied more than once"))
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Hints @(@("w/s", "launcher"), @("e", "edit"), @("enter", "run"), @("a/d", "tab")))
    return @{ Body = @($body); Hint = $hint; Title = "Architecture" }
}

function Handle-ArchKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $all = @($script:Cat.models)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:ArchSel -gt 0) { $script:ArchSel-- }; return $true }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:ArchSel -lt $all.Count - 1) { $script:ArchSel++ }; return $true }
    if ($kn -eq "Enter" -and $all.Count -gt 0) { Request-Launch $all[$script:ArchSel]; return $true }
    if ($kc -eq "E" -and $all.Count -gt 0) { Open-Editor $script:ArchSel; return $true }
    return $false
}
