# HyperStrata lab - Dashboard tab.

function Screen-Dashboard($lay) {
    if (-not $script:Cat) { Reload-Catalog }
    $all = @($script:Cat.models)
    if ($all.Count -eq 0) { $script:DashSel = 0 }
    elseif ($script:DashSel -ge $all.Count) { $script:DashSel = $all.Count - 1 }
    elseif ($script:DashSel -lt 0) { $script:DashSel = 0 }
    $ready = Get-ReadyMap
    $readyCount = 0
    foreach ($m in $all) { if ($ready["$($m.id)"]) { $readyCount++ } }

    $body = New-Object System.Collections.ArrayList
    if ($lay.Wide) {
        $lw = [int][Math]::Floor($lay.Inner * 0.56)
        $rw = $lay.Inner - $lw - 1
        if ($rw -lt 20) { $rw = 20; $lw = $lay.Inner - $rw - 1 }
        $left = New-Object System.Collections.ArrayList
        $right = New-Object System.Collections.ArrayList

        [void]$left.Add("")
        [void]$left.Add("  " + (CB $script:Text "MODELS") + (Mute ("   " + $readyCount + " of " + $all.Count + " files ready")))
        [void]$left.Add("")
        $nw = [Math]::Max(10, $lw - 30)
        [void]$left.Add("    " + (Mute "MODEL".PadRight($nw)) + "  " + (Mute "CTX".PadLeft(7)) + "  " + (Mute "KV".PadRight(5)) + "  " + (Mute "FILE"))
        $i = 0
        foreach ($m in $all) {
            $ok = [bool]$ready["$($m.id)"]
            $title = "$($m.title)"
            if ($title.Length -gt $nw) { $title = $title.Substring(0, [Math]::Max(1, $nw - 3)) + "..." }
            $file = "no file"
            if ($ok) { $file = "ready" }
            $pics = ""
            if ($m.vision) { $pics = " +pics" }
            if ($i -eq $script:DashSel) {
                $plain = "  > " + $title.PadRight($nw) + "  " + "$($m.ctx)".PadLeft(7) + "  " + "$($m.kv)".PadRight(5) + "  " + $file + $pics
                [void]$left.Add((Row-Sel $plain $lw))
            } else {
                $col = $script:Warn
                if ($ok) { $col = $script:Ok }
                [void]$left.Add("    " + (C $script:Text $title.PadRight($nw)) + "  " + (Mute "$($m.ctx)".PadLeft(7)) + "  " + (C $script:Accent2 "$($m.kv)".PadRight(5)) + "  " + (C $col $file) + (Mute $pics))
            }
            $i++
        }

        [void]$right.Add("  " + (CB $script:Text "ENGINE"))
        if (Test-Path $script:Engine) {
            $e = Get-Item $script:Engine
            $rel = $e.FullName
            if ($rel.StartsWith($Root)) { $rel = $rel.Substring($Root.Length).TrimStart('\') }
            [void]$right.Add("   " + (C $script:Ok $rel))
            [void]$right.Add("   " + (Mute ([math]::Round($e.Length / 1MB, 1).ToString() + " MB   built " + $e.LastWriteTime.ToString("dd MMM HH:mm"))))
        } else {
            [void]$right.Add("   " + (C $script:Bad "not built") + (Mute "   press B on the Build tab"))
        }
        $pic = "not built"
        if (Test-Path $script:VisionExe) { $pic = "ready" }
        [void]$right.Add("   " + (Mute "pictures  ") + (C $script:Muted $pic))
        [void]$right.Add("")
        [void]$right.Add("  " + (CB $script:Text "SERVER"))
        $si = Get-ServerInfoCached
        if ($si.Running) {
            [void]$right.Add("   " + (C $script:Ok "running") + (C $script:Text ("   " + $si.Model)))
            [void]$right.Add("   " + (Mute ("http://127.0.0.1:" + $si.Port + "/v1")))
        } else {
            [void]$right.Add("   " + (Mute "stopped"))
            [void]$right.Add("")
        }
        [void]$right.Add("")
        [void]$right.Add("  " + (CB $script:Text "LIVE"))
        $lv = $script:Live
        if ($lv) {
            $tok = Fmt (Val $lv "live.tok_s" $null) 1
            $sparkW = [Math]::Max(8, $rw - 16)
            [void]$right.Add("   " + (Mute "tok/s ") + (C $script:Text $tok.PadLeft(5)) + "  " + (C $script:Accent (Spark $script:HistTok $sparkW)))
            $gu = Val $lv "hardware.gpu_util" $null
            $gf = 0.0; if ($null -ne $gu) { $gf = [double]$gu / 100.0 }
            [void]$right.Add("   " + (Mute "GPU  ") + (C (Bar-Color $gf) (Bar $gf 10)) + " " + (C $script:Text ((Fmt $gu 0) + "%")))
            $mu = Val $lv "hardware.gpu_mem_used" $null
            $mt = Val $lv "hardware.gpu_mem_total" $null
            $mf = 0.0
            if ($null -ne $mu -and $null -ne $mt) { $mtv = [double]$mt; if ($mtv -gt 0) { $mf = [double]$mu / $mtv } }
            [void]$right.Add("   " + (Mute "VRAM ") + (C (Bar-Color $mf) (Bar $mf 10)) + " " + (C $script:Text ((Fmt ([double]$mu / 1024.0) 1) + "/" + (Fmt ([double]$mt / 1024.0) 1) + " GB")))
            $cu = Val $lv "hardware.cpu" $null
            $cf = 0.0; if ($null -ne $cu) { $cf = [double]$cu / 100.0 }
            [void]$right.Add("   " + (Mute "CPU  ") + (C (Bar-Color $cf) (Bar $cf 10)) + " " + (C $script:Text ((Fmt $cu 0) + "%")))
            $ru = Val $lv "hardware.ram_used" $null
            $rt = Val $lv "hardware.ram_total" $null
            $rf = 0.0
            if ($null -ne $ru -and $null -ne $rt) { $rtv = [double]$rt; if ($rtv -gt 0) { $rf = [double]$ru / $rtv } }
            [void]$right.Add("   " + (Mute "RAM  ") + (C (Bar-Color $rf) (Bar $rf 10)) + " " + (C $script:Text ((Fmt ([double]$ru / 1024.0) 1) + "/" + (Fmt ([double]$rt / 1024.0) 1) + " GB")))
        } else {
            [void]$right.Add("   " + (Mute "idle   no server"))
            [void]$right.Add("   " + (Mute "start a model with enter"))
        }
        $labBlock = @(
            ("  " + (CB $script:Text "LAB")),
            ("   " + (Mute "data  ") + (C $script:Muted (Trunc-Path $LabHome ($rw - 8)))),
            ("   " + (Mute "port  ") + (C $script:Muted "8080"))
        )
        $padR = $lay.Body - $right.Count - $labBlock.Count
        if ($padR -gt 0) { for ($j = 0; $j -lt $padR; $j++) { [void]$right.Add("") } }
        foreach ($bl in $labBlock) { [void]$right.Add($bl) }

        $runLines = @($script:RunTail.Lines)
        $siRun = Get-ServerInfoCached
        $runTitle = "RUN"
        if (-not $siRun.Running -and $runLines.Count -gt 0) { $runTitle = "LAST RUN" }
        [void]$left.Add("")
        [void]$left.Add("  " + (CB $script:Text $runTitle))
        if ($runLines.Count -eq 0) {
            $free = $lay.Body - $left.Count - 2
            $pad = [Math]::Max(0, [int]($free / 2))
            for ($j = 0; $j -lt $pad; $j++) { [void]$left.Add("") }
            [void]$left.Add("   " + (Mute "no run output yet"))
            [void]$left.Add("   " + (Mute "start a model with Enter and the engine feed appears here"))
        } else {
            $rs = Get-RunState $runLines
            $pcol = Get-PhaseColor $rs.Phase
            $head = "   " + (Mute "phase   ") + (C $pcol $rs.Phase)
            if ($rs.Rate) { $head += "   " + (C $script:Text ($rs.Rate + " tok/s")) }
            [void]$left.Add($head)
            $pf = "   " + (Mute "prefill ") + (C $script:Text $(if ($rs.Prefill) { $rs.Prefill } else { "-" }))
            if ($rs.Tokens) { $pf += "   " + (Mute "tokens ") + (C $script:Text $rs.Tokens) }
            [void]$left.Add($pf)
            $dr = "   " + (Mute "drafts  ") + (C $script:Text $(if ($rs.Drafts) { $rs.Drafts } else { "-" }))
            if ($rs.Cache) { $dr += "   " + (Mute "cache ") + (C $script:Text $rs.Cache) }
            [void]$left.Add($dr)
            [void]$left.Add("")
            $room = $lay.Body - $left.Count - 1
            if ($room -lt 3) { $room = 3 }
            if ($room -gt 0) {
                $start = [Math]::Max(0, $runLines.Count - $room)
                for ($j = $start; $j -lt $runLines.Count; $j++) { [void]$left.Add("   " + (C $script:Log $runLines[$j])) }
            }
        }

        for ($i = 0; $i -lt $lay.Body; $i++) {
            $l = ""
            if ($i -lt $left.Count) { $l = $left[$i] }
            $r = ""
            if ($i -lt $right.Count) { $r = $right[$i] }
            [void]$body.Add((Fit $l $lw) + " " + (Fit $r $rw))
        }
    } else {
        [void]$body.Add("")
        if (Test-Path $script:Engine) {
            $e = Get-Item $script:Engine
            [void]$body.Add("  " + (C $script:Muted "ENGINE  ") + (C $script:Ok "ready") + (Mute ("   " + [math]::Round($e.Length / 1MB, 1) + " MB   " + $e.LastWriteTime.ToString("dd MMM HH:mm"))))
        } else {
            [void]$body.Add("  " + (C $script:Muted "ENGINE  ") + (C $script:Bad "not built") + (Mute "   press B on the Build tab"))
        }
        $si = Get-ServerInfoCached
        if ($si.Running) {
            [void]$body.Add("  " + (C $script:Muted "SERVER  ") + (C $script:Ok "running") + (Mute ("   " + $si.Model + "   :" + $si.Port)))
        } else {
            [void]$body.Add("  " + (C $script:Muted "SERVER  ") + (Mute "stopped"))
        }
        $lv = $script:Live
        if ($lv) {
            $tok = Fmt (Val $lv "live.tok_s" $null) 1
            $gu = Val $lv "hardware.gpu_util" $null
            $gf = 0.0; if ($null -ne $gu) { $gf = [double]$gu / 100.0 }
            [void]$body.Add("  " + (C $script:Muted "LIVE    ") + (C $script:Text ($tok + " tok/s")) + "  " + (C $script:Accent (Spark $script:HistTok ([Math]::Max(6, $lay.Inner - 24)))))
            [void]$body.Add("  " + (C $script:Muted "GPU     ") + (C (Bar-Color $gf) (Bar $gf 10)) + " " + (C $script:Text ((Fmt $gu 0) + "%")))
        } else {
            [void]$body.Add("  " + (C $script:Muted "LIVE    ") + (Mute "idle   no server"))
        }
        $runLines = @($script:RunTail.Lines)
        if ($runLines.Count -gt 0) {
            $rs = Get-RunState $runLines
            $pcol = Get-PhaseColor $rs.Phase
            $sum = "$($rs.Phase)"
            if ($rs.Prefill) { $sum += "   " + $rs.Prefill + " prefill" }
            if ($rs.Rate) { $sum += "   " + $rs.Rate + " tok/s" }
            [void]$body.Add("  " + (CB $script:Text "RUN") + "  " + (C $pcol $sum))
            if ($body.Count -lt ($lay.Body - 1)) { [void]$body.Add("   " + (C $script:Log $rs.Last)) }
        }
        [void]$body.Add("")
        [void]$body.Add("  " + (CB $script:Text "MODELS") + (Mute ("   " + $readyCount + " of " + $all.Count + " files ready")))
        $showMeta = -not $lay.Compact
        if ($showMeta) { $nw = [Math]::Max(10, $lay.Inner - 30) } else { $nw = [Math]::Max(10, $lay.Inner - 12) }
        $i = 0
        foreach ($m in $all) {
            if ($body.Count -ge $lay.Body) { break }
            $ok = [bool]$ready["$($m.id)"]
            $title = "$($m.title)"
            if ($title.Length -gt $nw) { $title = $title.Substring(0, [Math]::Max(1, $nw - 3)) + "..." }
            $file = "no file"
            if ($ok) { $file = "ready" }
            $col = $script:Warn
            if ($ok) { $col = $script:Ok }
            if ($showMeta) {
                if ($i -eq $script:DashSel) {
                    $plain = "  > " + $title.PadRight($nw) + "  " + "$($m.ctx)".PadLeft(7) + "  " + "$($m.kv)".PadRight(5) + "  " + $file
                    [void]$body.Add((Row-Sel $plain $lay.Inner))
                } else {
                    [void]$body.Add("    " + (C $script:Text $title.PadRight($nw)) + "  " + (Mute "$($m.ctx)".PadLeft(7)) + "  " + (C $script:Accent2 "$($m.kv)".PadRight(5)) + "  " + (C $col $file))
                }
            } else {
                if ($i -eq $script:DashSel) {
                    $plain = "  > " + $title.PadRight($nw) + "  " + $file
                    [void]$body.Add((Row-Sel $plain $lay.Inner))
                } else {
                    [void]$body.Add("    " + (C $script:Text $title.PadRight($nw)) + "  " + (C $col $file))
                }
            }
            $i++
        }
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Hints @(@("w/s", "select"), @("enter", "run"), @("x", "stop"), @("n", "new"), @("a/d", "tab"), @("q", "quit")))
    return @{ Body = @($body); Hint = $hint; Title = "Dashboard" }
}

function Handle-DashboardKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $all = @($script:Cat.models)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:DashSel -gt 0) { $script:DashSel--; return $true }; return $false }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { Move-Sel ([ref]$script:DashSel) 1 $all.Count; return $true }
    if ($kn -eq "Enter") {
        if ($all.Count -eq 0) { $script:Tab = "Models"; return $true }
        $m = $all[$script:DashSel]
        $ready = Get-ReadyMap
        if ([bool]$ready["$($m.id)"]) { Request-Launch $m }
        else { Open-Editor $script:DashSel }
        return $true
    }
    if ($kc -eq "X") { Request-Stop; return $true }
    if ($kc -eq "N") { New-Model; return $true }
    if ($kc -eq "R") { Reload-Catalog; $script:LiveAt = [datetime]::MinValue; Toast "refreshed"; return $true }
    if ($kc -match '^[1-9]$') {
        $idx = [int]$kc - 1
        if ($idx -lt $all.Count) { $script:DashSel = $idx; Request-Launch $all[$idx] }
        return $true
    }
    return $false
}
