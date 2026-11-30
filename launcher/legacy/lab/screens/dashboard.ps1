# HyperStrata lab - Launchers page: the model list, the run and the system.

function Get-DashBar([double]$frac, [int]$room) {
    $w = [Math]::Max(6, $room)
    return (C (Bar-Color $frac) (Bar $frac $w))
}

# The server names its model by id when it can, and by title otherwise. Both
# lists use this one match so the running row is the same everywhere.
function Get-RunRef($info = $null) {
    if (-not $info) { $info = Get-ServerInfoCached }
    if (-not $info -or -not $info.Running) { return $null }
    return @{ Id = "$($info.Id)"; Title = "$($info.Model)"; Port = $info.Port }
}

function Test-RunMatch($m, $runRef) {
    if (-not $runRef) { return $false }
    if ($runRef.Id -and "$($m.id)" -eq $runRef.Id) { return $true }
    if (-not $runRef.Id -and $runRef.Title -and "$($m.title)" -eq $runRef.Title) { return $true }
    return $false
}

# A selected row that is also the running one. The filled bar stays so the
# cursor is never lost, but Row-Sel paints one flat foreground and would erase
# the accent that marks the running model. This keeps the fill and lets the
# row's own colour runs show through.
function Row-Sel-Run([string]$rich, [int]$width) {
    # Same rule as Row-Sel: a full-width bar is inset one cell from each edge; a
    # bar inside a column keeps that inset on both sides so the divider stays clear.
    $fill = $width
    if ($script:RowInner -gt 0 -and $width -lt $script:RowInner) { $fill = [Math]::Max(1, $width - 2) }
    if (-not $script:Ansi) { return (" " + (PadT (Vis $rich) $fill)) }
    return " $script:E[48;2;$($script:SelBg)m" + (Fit $rich $fill) + "$script:E[0m"
}

# The order and the row text are derived from the catalog, the ready map and the
# running server, and they only change when one of those changes. They are built
# once and reused, so a repaint formats the rows on screen and nothing else.
$script:DashListCmd = $null
$script:DashListCmdReady = $false
$script:DashPicsCmd = $null
$script:DashPicsCmdReady = $false
$script:DashOrderCat = $null
$script:DashOrderKey = ""
$script:DashOrder = @()
$script:DashRowsKey = ""
$script:DashRows = @()
$script:DashHintKey = ""
$script:DashHint = ""

# The catalog file's own identity. Every save rewrites it, and a reload builds a
# new catalog object, so the two together cover both kinds of change.
function Get-DashCatKey {
    $key = "catalog"
    try {
        if ($UserCatalog -and (Test-Path -LiteralPath $UserCatalog)) {
            $fi = Get-Item -LiteralPath $UserCatalog
            $key = "$($fi.Length)|$($fi.LastWriteTimeUtc.Ticks)"
        }
    } catch { }
    return $key
}

# The list order here is the Models order: the text row first, its pictures row
# right after it, so the pair reads as one model with two launchers.
function Get-DashOrdered {
    $key = Get-DashCatKey
    if ([object]::ReferenceEquals($script:DashOrderCat, $script:Cat) -and $key -eq $script:DashOrderKey) {
        return $script:DashOrder
    }
    if (-not $script:DashListCmdReady) {
        $script:DashListCmd = Get-Command Get-ModelListOrdered -ErrorAction SilentlyContinue
        $script:DashListCmdReady = $true
    }
    $out = @()
    if ($script:DashListCmd) { $out = @(& $script:DashListCmd) }
    else { $out = @($script:Cat.models) }
    $script:DashOrderCat = $script:Cat
    $script:DashOrderKey = $key
    $script:DashOrder = @($out)
    return $script:DashOrder
}

function Get-DashIndex($m) {
    $idxCmd = Get-Command Get-ModelIndex -ErrorAction SilentlyContinue
    if ($idxCmd) { return (& $idxCmd $m) }
    if (-not $m) { return -1 }
    $all = @($script:Cat.models)
    for ($i = 0; $i -lt $all.Count; $i++) { if ("$($all[$i].id)" -eq "$($m.id)") { return $i } }
    return -1
}

# One title cell. The pictures launcher says so here, so no KIND column is
# needed and the title column gets the room back.
function Get-DashTitle($m) {
    $t = "$($m.title)"
    if (-not $script:DashPicsCmdReady) {
        $script:DashPicsCmd = Get-Command Test-ModelIsPictures -ErrorAction SilentlyContinue
        $script:DashPicsCmdReady = $true
    }
    $pics = (("$($m.variant)" -eq "vision") -or ("$($m.id)" -like "*-vision"))
    if ($script:DashPicsCmd) { $pics = [bool](& $script:DashPicsCmd $m) }
    if ($pics) {
        if ($t -notmatch 'pictures') { $t += " pictures" }
    } elseif ($m.vision) {
        $t += " +pics"
    }
    return $t
}

# One state word for a launcher row. The word carries the meaning; colour is
# only a second cue.
function Get-DashState($m, $ready, $runRef) {
    $ok = [bool]$ready["$($m.id)"]
    $s = @{ Text = "no file"; Col = $script:Warn; Run = $false }
    if ($ok) { $s = @{ Text = "ready"; Col = $script:Ok; Run = $false } }
    if ($ok -and (Get-RunBlock $m.gguf)) { $s = @{ Text = "not ready"; Col = $script:Bad; Run = $false } }
    if (Test-RunMatch $m $runRef) { $s = @{ Text = "running"; Col = $script:Accent; Run = $true } }
    return $s
}

# Title and state for every launcher, in list order, cached on the catalog
# file, the catalog object, the ready-map generation and the run identity.
# Get-RunBlock stats each model file, so this is the call the cache exists for.
function Get-DashRows($all, $ready, $runRef) {
    $run = "none"
    if ($runRef) { $run = "$($runRef.Id)|$($runRef.Title)|$($runRef.Port)" }
    $sig = ""
    if ($all.Count -gt 0) { $sig = "$($all[0].id)|$($all[$all.Count - 1].id)" }
    $key = (Get-DashCatKey) + "|" + $script:ReadyAt.Ticks + "|" + $run + "|" + $all.Count + "|" + $sig
    if ($key -eq $script:DashRowsKey) { return $script:DashRows }
    $rows = New-Object System.Collections.ArrayList
    foreach ($m in $all) {
        $st = Get-DashState $m $ready $runRef
        [void]$rows.Add(@{ Title = (Get-DashTitle $m); Text = "$($st.Text)"; Col = "$($st.Col)"; Run = [bool]$st.Run })
    }
    $script:DashRowsKey = $key
    $script:DashRows = @($rows)
    return $script:DashRows
}

# The unselected rows are pure text, so they are formatted once per row cache,
# column width and window width. A repaint formats only the selected row.
$script:DashFmtKey = ""
$script:DashFmt = @()

function Get-DashFormat($rows, [int]$nw, [int]$stateW, [int]$width) {
    $key = $script:DashRowsKey + "|" + $nw + "|" + $stateW + "|" + $width
    if ($key -eq $script:DashFmtKey) { return $script:DashFmt }
    $fmt = New-Object System.Collections.ArrayList
    foreach ($r in $rows) { [void]$fmt.Add((Format-DashRow $r $nw $stateW $false $width)) }
    $script:DashFmtKey = $key
    $script:DashFmt = @($fmt)
    return $script:DashFmt
}

# One launcher row at a fixed width. The selected row is the only filled row;
# a running row keeps its word and a star in the marker column.
function Format-DashRow($row, [int]$nw, [int]$stateW, [bool]$sel, [int]$width) {
    $title = Trunc-End "$($row.Title)" $nw
    if ($sel) {
        if ($row.Run) {
            $plain = (C $script:Accent "  > ") + (C $script:Accent (PadT $title $nw)) + "  " + (C $script:Accent (PadT $row.Text $stateW))
            return (Row-Sel-Run $plain $width)
        }
        $plain = "  > " + (PadT $title $nw) + "  " + (PadT $row.Text $stateW)
        return (Row-Sel $plain $width)
    }
    $mark = "    "
    if ($row.Run) { $mark = (C $script:Accent "  * ") }
    return $mark + (C $script:Text (PadT $title $nw)) + "  " + (C $row.Col (PadT $row.Text $stateW))
}

# One policy for every section on this page: a section that is not the first
# in its column is preceded by exactly one blank row. No screen path adds the
# blank by hand, so a section can never get zero or two.
function Add-DashSection($col, [string]$title, [string]$right = "") {
    if ($col.Count -gt 0) { [void]$col.Add("") }
    [void]$col.Add((Section $title $right))
}

# Read-only profile facts for the chosen model. The engine owns the file: this
# reads the path, the file's size and time, the binding header and the newest
# profile line in the engine log. It never writes, truncates or deletes it. A
# missing file is the normal first run, not a warning.
function Get-ProfileLines($m, [int]$room) {
    $out = New-Object System.Collections.ArrayList
    if (-not $m) {
        [void]$out.Add((Pad (Mute "no model selected")))
        return @($out)
    }
    $pi = Get-ExpertProfileInfo $m
    $rel = Join-Path (Join-Path "packs" (Get-PackKey $m)) "expert-profile.txt"
    $w = [Math]::Max(12, $room - $script:Gutter - 2)
    [void]$out.Add((Pad (C $script:Text (Trunc-Path $rel $w))))
    if (-not $pi.Exists) {
        [void]$out.Add((Pad (Mute "not created yet: the engine writes it after the first run")))
    } else {
        $stamp = $pi.Modified.ToString("dd MMM HH:mm", [Globalization.CultureInfo]::InvariantCulture)
        $bits = "exists   " + (Format-ProfileSize $pi.Length) + "   " + $stamp + "   " + (Format-ProfileAge $pi.Modified)
        [void]$out.Add((Pad (Mute (Trunc-End $bits $w))))
        if ($pi.DifferentModel) {
            [void]$out.Add((Pad (C $script:Warn "profile is for another build of this model")))
        }
    }
    $run = Get-ProfileRunState $m
    [void]$out.Add((Pad ((Mute "last run  ") + (C $run.Col $run.Text))))
    return @($out)
}

function Screen-Dashboard($lay) {
    if (-not $script:Cat) { Reload-Catalog }
    $all = @(Get-DashOrdered)
    if ($all.Count -eq 0) { $script:DashSel = 0 }
    elseif ($script:DashSel -ge $all.Count) { $script:DashSel = $all.Count - 1 }
    elseif ($script:DashSel -lt 0) { $script:DashSel = 0 }
    $ready = Get-ReadyMap
    $readyCount = 0
    foreach ($m in $all) { if ($ready["$($m.id)"]) { $readyCount++ } }

    $si = Get-ServerInfoCached
    $runRef = Get-RunRef $si
    $rs = Get-RunStatus
    $lv = $script:Live
    $rows = @(Get-DashRows $all $ready $runRef)
    $selM = $null
    if ($all.Count -gt 0) {
        $selAt = [Math]::Min([Math]::Max(0, [int]$script:DashSel), $all.Count - 1)
        $selM = $all[$selAt]
    }
    $body = New-Object System.Collections.ArrayList
    $stateW = 9
    $count = ""
    if ($all.Count -gt 0) { $count = "$readyCount of $($all.Count) ready" }

    if ($lay.Wide) {
        $lw = [int][Math]::Floor($lay.Inner * 0.57)
        $rw = $lay.Inner - $lw - 1
        if ($rw -lt 24) { $rw = 24; $lw = $lay.Inner - $rw - 1 }
        $left = New-Object System.Collections.ArrayList
        $rightCol = New-Object System.Collections.ArrayList

        # ---- launchers ----
        # The run block is a status, not a log: the log has one home, the Logs
        # tab. It shows a phase and the numbers behind it.
        $rawLines = @($script:RunTail.Lines)
        $rs = Get-RunStatus
        $runH = 0
        if ($rs.Kind -ne "off") { $runH = 4 + 2 }
        $listRoom = [Math]::Max(2, $lay.Body - 2 - $runH)
        $first = Win-Start $script:DashSel $listRoom $all.Count
        $label = Win-Label $first $listRoom $all.Count
        # The key handler pages by this exact room, so PageDown paints the next
        # screen and never skips a row.
        $script:DashPage = $listRoom
        Add-DashSection $left "MODELS" $(if ($label) { $label.Trim() } else { $count })

        $nw = [Math]::Max(8, $lw - 4 - 2 - $stateW)
        [void]$left.Add("    " + (Mute (PadT "MODEL" $nw)) + "  " + (Mute (PadT "STATE" $stateW)))
        if ($all.Count -eq 0) {
            [void]$left.Add("    " + (C $script:Text "No models yet."))
        }
        $fmt = @(Get-DashFormat $rows $nw $stateW $lw)
        $i = $first
        while ($i -lt $all.Count -and $left.Count -lt (2 + $listRoom)) {
            if ($i -eq $script:DashSel) { [void]$left.Add((Format-DashRow $rows[$i] $nw $stateW $true $lw)) }
            else { [void]$left.Add($fmt[$i]) }
            $i++
        }

        if ($runH -gt 0) {
            $runTitle = "RUN"
            if ($rs.Kind -eq "off") { $runTitle = "LAST RUN" }
            Add-DashSection $left $runTitle
            $now = Get-LiveNow $rawLines
            $line = (Field "state" ((C $rs.Col $rs.Word) + $(if ("$($rs.Detail)") { "   " + (Mute $rs.Detail) } else { "" })))
            [void]$left.Add($line)
            $chunks = @()
            if ("$($now.N)") { $chunks += (C $script:Text (Srv-Tokens $now)) }
            if ("$($now.Rate)") { $chunks += (C $script:Text ($now.Rate + " tok/s")) }
            if ($chunks.Count -eq 0) { $chunks += (Mute "-") }
            [void]$left.Add((Field "now" ($chunks -join (Mute "   "))))
        }

        # ---- status ----
        Add-DashSection $rightCol "ENGINE"
        if (Test-Path $script:Engine) {
            $e = Get-Item $script:Engine
            $rel = $e.FullName
            if ($rel.StartsWith($Root)) { $rel = $rel.Substring($Root.Length).TrimStart('\') }
            [void]$rightCol.Add((Pad (C $script:Ok (Trunc-Path $rel ($rw - 4)))))
            [void]$rightCol.Add((Pad (Mute ([math]::Round($e.Length / 1MB, 1).ToString() + " MB   built " + $e.LastWriteTime.ToString("dd MMM HH:mm")))))
        } else {
            [void]$rightCol.Add((Pad (C $script:Bad "not built")))
        }

        Add-DashSection $rightCol "SERVER"
        if ($si.Running) {
            $name = Trunc-End "$($si.Model)" ([Math]::Max(6, $rw - 12))
            [void]$rightCol.Add((Pad ((C $rs.Col $rs.Word) + (C $script:Text ("   " + $name)))))
            [void]$rightCol.Add((Pad (Mute ("http://127.0.0.1:" + $si.Port + "/v1"))))
        } else {
            [void]$rightCol.Add((Pad (Mute "no model loaded")))
        }

        # The chosen model's expert profile, read only. The last-run fact comes
        # from that model's own engine log, never from the row being selected.
        Add-DashSection $rightCol "PROFILE"
        foreach ($pl in @(Get-ProfileLines $selM $rw)) { [void]$rightCol.Add($pl) }

        if ($lv -and $null -ne (Val $lv "live.state" $null)) {
            Add-DashSection $rightCol "LIVE"
            $tok = Fmt (Val $lv "live.tok_s" $null) 1
            $sparkW = [Math]::Max(8, $rw - 18)
            $sp = ""
            if ($script:HistTok.Count -ge 2) { $sp = "  " + (C $script:Accent (Spark $script:HistTok $sparkW)) }
            [void]$rightCol.Add((Pad ((Mute "tok/s ") + (C $script:Text (PadL $tok 5)) + $sp)))
            $gu = Val $lv "hardware.gpu_util" $null
            $gf = 0.0; if ($null -ne $gu) { $gf = [double]$gu / 100.0 }
            $gTxt = "-"; if ($null -ne $gu) { $gTxt = (Fmt $gu 0) + "%" }
            [void]$rightCol.Add((Pad ((Mute "GPU  ") + (Get-DashBar $gf ($rw - 20)) + " " + (C $script:Text (PadL $gTxt 5)))))
            $mu = Val $lv "hardware.gpu_mem_used" $null
            $mt = Val $lv "hardware.gpu_mem_total" $null
            $mf = 0.0
            $vTxt = "-"
            if ($null -ne $mu -and $null -ne $mt) {
                $mtv = [double]$mt
                if ($mtv -gt 0) { $mf = [double]$mu / $mtv }
                $vTxt = (Fmt ([double]$mu / 1024.0) 1) + "/" + (Fmt ([double]$mt / 1024.0) 1) + "G"
            }
            [void]$rightCol.Add((Pad ((Mute "VRAM ") + (Get-DashBar $mf ($rw - 20)) + " " + (C $script:Text (PadL $vTxt 5)))))
            $cu = Val $lv "hardware.cpu" $null
            $cf = 0.0; if ($null -ne $cu) { $cf = [double]$cu / 100.0 }
            $cTxt = "-"; if ($null -ne $cu) { $cTxt = (Fmt $cu 0) + "%" }
            [void]$rightCol.Add((Pad ((Mute "CPU  ") + (Get-DashBar $cf ($rw - 20)) + " " + (C $script:Text (PadL $cTxt 5)))))
            $ru = Val $lv "hardware.ram_used" $null
            $rt = Val $lv "hardware.ram_total" $null
            $rf = 0.0
            $rTxt = "-"
            if ($null -ne $ru -and $null -ne $rt) {
                $rtv = [double]$rt
                if ($rtv -gt 0) { $rf = [double]$ru / $rtv }
                $rTxt = (Fmt ([double]$ru / 1024.0) 1) + "/" + (Fmt ([double]$rt / 1024.0) 1) + "G"
            }
            [void]$rightCol.Add((Pad ((Mute "RAM  ") + (Get-DashBar $rf ($rw - 20)) + " " + (C $script:Text (PadL $rTxt 5)))))
        }

        $lPad = " " * $lw
        $rPad = " " * $rw
        for ($i = 0; $i -lt $lay.Body; $i++) {
            $l = $lPad
            if ($i -lt $left.Count -and "$($left[$i])".Length -gt 0) { $l = Fit $left[$i] $lw }
            $r = $rPad
            if ($i -lt $rightCol.Count -and "$($rightCol[$i])".Length -gt 0) { $r = Fit $rightCol[$i] $rw }
            [void]$body.Add($l + " " + $r)
        }
    } else {
        # One column: the server line first, then the list. The run lives on
        # Server; this page states the port and the state in one row.
        Add-DashSection $body "SERVER"
        if ($si.Running) {
            $name = Trunc-End "$($si.Model)" ([Math]::Max(6, $lay.Inner - 22))
            [void]$body.Add((Pad ((C $rs.Col $rs.Word) + (C $script:Text ("   " + $name + "   :" + $si.Port)))))
        } else {
            [void]$body.Add((Pad (Mute "no model loaded")))
        }
        if ($lv) {
            $tok = Fmt (Val $lv "live.tok_s" $null) 1
            $sp = ""
            if ($script:HistTok.Count -ge 2) { $sp = "  " + (C $script:Accent (Spark $script:HistTok ([Math]::Max(6, $lay.Inner - 26)))) }
            [void]$body.Add((Pad ((Mute "tok/s   ") + (C $script:Text (PadL $tok 5)) + $sp)))
        }
        Add-DashSection $body "PROFILE"
        foreach ($pl in @(Get-ProfileLines $selM $lay.Inner)) { [void]$body.Add($pl) }
        # The blank the section helper will add is counted here, so the window
        # matches the rows the list will paint.
        $pre = $body.Count
        if ($pre -gt 0) { $pre++ }
        $room = [Math]::Max(2, $lay.Body - $pre - 2)
        $first = Win-Start $script:DashSel $room $all.Count
        $label = Win-Label $first $room $all.Count
        if ($label) { $count = $label.Trim() }
        $script:DashPage = $room
        Add-DashSection $body "MODELS" $count
        if ($all.Count -eq 0) {
            [void]$body.Add("    " + (C $script:Text "No models yet."))
        } else {
            $nw = [Math]::Max(10, $lay.Inner - 4 - 2 - $stateW)
            [void]$body.Add("    " + (Mute (PadT "MODEL" $nw)) + "  " + (Mute (PadT "STATE" $stateW)))
            $fmt = @(Get-DashFormat $rows $nw $stateW $lay.Inner)
            $i = $first
            while ($i -lt $all.Count -and $body.Count -lt $lay.Body) {
                if ($i -eq $script:DashSel) { [void]$body.Add((Format-DashRow $rows[$i] $nw $stateW $true $lay.Inner)) }
                else { [void]$body.Add($fmt[$i]) }
                $i++
            }
        }
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    $hintKey = "Launchers|" + $lay.Inner
    if ($hintKey -ne $script:DashHintKey) {
        $script:DashHint = (Get-ScreenHints "Launchers" $lay.Inner)
        $script:DashHintKey = $hintKey
    }
    return @{ Body = @($body); Hint = $script:DashHint; Title = "Launchers" }
}

function Handle-DashboardKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $all = @(Get-DashOrdered)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:DashSel -gt 0) { $script:DashSel--; return $true }; return $false }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { Move-Sel ([ref]$script:DashSel) 1 $all.Count; return $true }
    # Page by the room the list painted, so PageDown moves by exactly one
    # screen and no item is skipped.
    $page = 0
    if ($null -ne $script:DashPage) { $page = [int]$script:DashPage }
    if ($page -lt 1) { $page = [Math]::Max(1, $script:Lay.Body - 6) }
    if ($kn -eq "PageUp") { $script:DashSel = [Math]::Max(0, $script:DashSel - $page); return $true }
    if ($kn -eq "PageDown") { Move-Sel ([ref]$script:DashSel) $page $all.Count; return $true }
    if ($kn -eq "Home") { $script:DashSel = 0; return $true }
    if ($kn -eq "End") { $script:DashSel = [Math]::Max(0, $all.Count - 1); return $true }
    # Copy the selected launcher under a new name: the way to keep the same file
    # at two contexts, or one text launcher and one pictures launcher.
    if ($kc -eq "Y") {
        if ($all.Count -eq 0) { Toast "there is nothing to copy"; return $true }
        if ($script:DashSel -lt 0 -or $script:DashSel -ge $all.Count) { Toast "nothing is selected"; return $true }
        $src = $all[$script:DashSel]
        $script:EditIndex = Get-ModelIndex $src
        $script:Edit = @{ Prompt = "copy name"; Value = "$($src.name)-copy"; Kind = "copy"; Key = ""; Model = $src }
        return $true
    }
    if ($kn -eq "Enter") {
        if ($all.Count -eq 0) { $script:Tab = "Models"; return $true }
        $m = $all[$script:DashSel]
        # The row that is already loaded returns to its run instead of starting
        # a second one on the same port.
        $info = Get-ServerInfoCached
        $same = $false
        if ($info.Running) {
            if ("$($m.id)" -eq "$($info.Id)") { $same = $true }
            elseif (-not $info.Id -and "$($info.Model)" -eq "$($m.title)") { $same = $true }
        }
        if ($same) {
            if ($script:Task) {
                $script:Mode = "task"
                $script:TaskOff = 0
                $script:TaskFollow = $true
            } else {
                $script:Tab = "Server"
            }
            return $true
        }
        $ready = Get-ReadyMap
        if ([bool]$ready["$($m.id)"]) { Request-Launch $m }
        else {
            $idx = Get-DashIndex $m
            if ($idx -ge 0) { Open-Editor $idx }
        }
        return $true
    }
    if ($kc -eq "E" -and $all.Count -gt 0) {
        $idx = Get-DashIndex $all[$script:DashSel]
        if ($idx -ge 0) { Open-Editor $idx }
        return $true
    }
    if ($kc -eq "C" -and $all.Count -gt 0) {
        $idx = Get-DashIndex $all[$script:DashSel]
        if ($idx -ge 0) { Open-Context $idx }
        return $true
    }
    if ($kc -eq "X") { Request-Stop; return $true }
    if ($kc -eq "N") { New-Model; return $true }
    if ($kc -eq "R") { Reload-Catalog; $script:LiveAt = [datetime]::MinValue; Toast "refreshed"; return $true }
    if ($kn -eq "Delete" -and $all.Count -gt 0) {
        $at = [Math]::Min([Math]::Max(0, $script:DashSel), $all.Count - 1)
        $m = $all[$at]
        $idx = Get-DashIndex $m
        if ($idx -lt 0) { return $true }
        if (Get-Command Test-ModelRunning -ErrorAction SilentlyContinue) {
            if (Test-ModelRunning $m) { Toast ("stop " + $m.title + " first: it is running"); return $true }
        }
        $title = "$($script:Cat.models[$idx].title)"
        $text = "remove launcher " + $title + "? the model file stays on disk."
        if (Get-Command Get-RemoveText -ErrorAction SilentlyContinue) { $text = Get-RemoveText $m }
        $script:Confirm = @{ Text = $text; Kind = "remove-model"; Index = $idx; Title = $title }
        return $true
    }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return $true }
    return $false
}
