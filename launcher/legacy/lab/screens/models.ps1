# HyperStrata lab - Models page: the catalog of launchable files.

# The GGUF file's size, read once a path.  Right-aligned in the list so a column of sizes reads straight down.
function Get-ModelSizeText($m) {
    if ($null -eq $script:ModelSizeCache) { $script:ModelSizeCache = @{} }
    $p = "$($m.gguf)"
    if (-not $p) { return "-" }
    if ($script:ModelSizeCache.ContainsKey($p)) { return $script:ModelSizeCache[$p] }
    $t = "-"
    try {
        $fi = New-Object System.IO.FileInfo $p
        if ($fi.Exists -and $fi.Length -gt 0) { $t = ('{0:0.0} GB' -f ($fi.Length / 1GB)) }
    } catch { }
    $script:ModelSizeCache[$p] = $t
    return $t
}

function Get-ModelState($m, $ready) {
    if (-not [bool]$ready["$($m.id)"]) {
        # A row with a path that no longer resolves is a moved file, not an empty
        # row. The detail line under the list shows the full path.
        if ("$($m.gguf)") { return @{ Text = "missing"; Col = $script:Warn } }
        return @{ Text = "no file"; Col = $script:Warn }
    }
    $block = Get-RunBlock $m.gguf
    if ($block) { return @{ Text = "not ready"; Col = $script:Bad } }
    return @{ Text = "ready"; Col = $script:Ok }
}

# A pictures row is the second launcher of one model: it has its own id and the
# vision section. The text row keeps the plain id.
function Test-ModelIsPictures($m) {
    if (-not $m) { return $false }
    if ("$($m.variant)" -eq "vision") { return $true }
    return ("$($m.id)" -like "*-vision")
}

# The list order: a text row first, its pictures row right after it. The screen
# and the key handler both read this, so a selection index means one row.
function Get-ModelListOrdered {
    $all = @($script:Cat.models)
    $byId = @{}
    foreach ($m in $all) { $byId["$($m.id)"] = $m }
    $seen = @{}
    $out = New-Object System.Collections.ArrayList
    foreach ($m in $all) {
        $id = "$($m.id)"
        if ($seen.ContainsKey($id)) { continue }
        if (Test-ModelIsPictures $m) { continue }
        [void]$out.Add($m)
        $seen[$id] = $true
        $vid = $id + "-vision"
        if ($byId.ContainsKey($vid) -and -not $seen.ContainsKey($vid)) {
            [void]$out.Add($byId[$vid])
            $seen[$vid] = $true
        }
    }
    foreach ($m in $all) {
        $id = "$($m.id)"
        if ($seen.ContainsKey($id)) { continue }
        [void]$out.Add($m)
        $seen[$id] = $true
    }
    return @($out)
}

# The catalog holds the rows, the screens hold a position in the ordered list.
function Get-ModelIndex($model) {
    if (-not $model) { return -1 }
    $all = @($script:Cat.models)
    for ($i = 0; $i -lt $all.Count; $i++) {
        if ([object]::ReferenceEquals($all[$i], $model)) { return $i }
    }
    for ($i = 0; $i -lt $all.Count; $i++) {
        if ("$($all[$i].id)" -eq "$($model.id)") { return $i }
    }
    return -1
}

# Whether New-AutoLaunchers adds a pictures row: the arch has a projector and
# the model carries an mmproj. An arch without vision never gets one.
function Test-AutoPictures($m) {
    if (-not $m) { return $false }
    if (-not (Test-ArchVision "$($m.arch)")) { return $false }
    return (-not [string]::IsNullOrWhiteSpace("$($m.mmproj)"))
}

# The pictures row that belongs to a text row, if the catalog still has it.
function Get-PairedPicturesRow($m) {
    if (-not $m) { return $null }
    if (Test-ModelIsPictures $m) { return $null }
    $vid = "$($m.id)" + "-vision"
    if (-not $script:Cat) { return $null }
    foreach ($x in @($script:Cat.models)) {
        if ("$($x.id)" -eq $vid) { return $x }
    }
    return $null
}

# A running launcher is never removed from under the server. The pair counts:
# removing either half removes both.
function Test-ModelRunning($m) {
    if (-not $m) { return $false }
    if (-not (Get-Command Get-RunRef -ErrorAction SilentlyContinue)) { return $false }
    if (-not (Get-Command Test-RunMatch -ErrorAction SilentlyContinue)) { return $false }
    $runRef = $null
    try { $runRef = Get-RunRef } catch { $runRef = $null }
    if (-not $runRef) { return $false }
    if (Test-RunMatch $m $runRef) { return $true }
    $v = Get-PairedPicturesRow $m
    if ($v -and (Test-RunMatch $v $runRef)) { return $true }
    return $false
}

# The one sentence a remove confirm shows. The file is not touched, and a text
# row takes its pictures row with it.
function Get-RemoveText($m) {
    $t = "remove launcher " + "$($m.title)"
    $v = Get-PairedPicturesRow $m
    if ($v) { $t += " and its pictures launcher " + "$($v.title)" }
    return ($t + "? the model file stays on disk.")
}

# The text row a launcher is built from. A scan keeps the mmproj on the
# pictures row only, so fill it back from the pair; otherwise G and L would
# build a text-only launcher for a model that has a projector.
function Get-LauncherSource($m) {
    if (-not $m) { return $null }
    if (Test-ModelIsPictures $m) {
        # Build from the text row so the title does not carry the pictures
        # suffix into both new rows; keep the projector from the pictures row.
        $base = "$($m.id)" -replace '-vision$', ''
        foreach ($x in @($script:Cat.models)) {
            if ("$($x.id)" -eq $base) {
                $src = $x.PSObject.Copy()
                if ("$($m.mmproj)") {
                    $src | Add-Member -NotePropertyName mmproj -NotePropertyValue "$($m.mmproj)" -Force
                    $src | Add-Member -NotePropertyName vision -NotePropertyValue $true -Force
                }
                return $src
            }
        }
        return $m
    }
    if (Test-AutoPictures $m) { return $m }
    $pair = Get-PairedPicturesRow $m
    if (-not $pair -or -not (Test-AutoPictures $pair)) { return $m }
    $src = $m.PSObject.Copy()
    $src | Add-Member -NotePropertyName mmproj -NotePropertyValue "$($pair.mmproj)" -Force
    $src | Add-Member -NotePropertyName vision -NotePropertyValue $true -Force
    return $src
}

# One save for the whole batch: New-AutoLaunchers replaces a launcher by id, so
# a second press never makes a duplicate.
function Complete-AutoLaunchers($rows) {
    if (-not (Get-Command New-AutoLaunchers -ErrorAction SilentlyContinue)) {
        Toast "auto launchers are not available in this lab build"
        return
    }
    $made = @()
    foreach ($m in @($rows)) {
        if (-not $m) { continue }
        $made += @(New-AutoLaunchers $m)
    }
    Save-Catalog $script:Cat
    Reload-Catalog
    $n = @($made).Count
    if ($n -eq 0) { Toast "no launcher was created"; return }
    $word = "launchers"
    if ($n -eq 1) { $word = "launcher" }
    Toast ("created " + $n + " " + $word)
}

function Screen-Models($lay) {
    if (-not $script:Cat) { Reload-Catalog }
    $all = @(Get-ModelListOrdered)
    if ($all.Count -eq 0) { $script:ModelSel = 0 }
    elseif ($script:ModelSel -ge $all.Count) { $script:ModelSel = $all.Count - 1 }
    elseif ($script:ModelSel -lt 0) { $script:ModelSel = 0 }
    $ready = Get-ReadyMap
    $readyCount = 0
    foreach ($m in $all) { if ($ready["$($m.id)"]) { $readyCount++ } }

    $body = New-Object System.Collections.ArrayList
    $detailH = 3
    # A repair line sits under the detail and takes room from the list, never
    # from the frame. It is the lasting copy of the toast that said it first.
    $repairs = @($script:RepairNotes | Where-Object { "$_" })
    $noteH = 0
    if ($repairs.Count -gt 0) { $noteH = 1 + [Math]::Min(2, $repairs.Count) }
    $room = [Math]::Max(2, $lay.Body - 2 - $detailH - $noteH)
    $first = Win-Start $script:ModelSel $room $all.Count
    $win = Win-Label $first $room $all.Count

    $right = ""
    if ($all.Count -gt 0) { $right = "$readyCount of $($all.Count) ready" }
    if ($win) { $right = $win.Trim() }

    if ($all.Count -eq 0) {
        # The hint bar names the keys; the page states the one fact only.
        [void]$body.Add((Pad (C $script:Text "No models yet.")))
        $folders = @(Get-ModelFolders)
        $line = "O scans a folder for model files."
        if ($folders.Count -gt 0) {
            $line = "O rescans " + (Trunc-Path "$($folders[0])" ([Math]::Max(12, $lay.Inner - 30))) + " for model files."
        }
        [void]$body.Add((Pad (Mute $line)))
    } else {
        [void]$body.Add(((" " * $script:Gutter) + (C $script:Text $right)))
        $archW = 10
        $stateW = 9
        $sizeW = 9
        # The cursor, one two-cell gap per column and the three fixed columns are
        # taken first, so the title column never spills past the layout edge.
        $nameW = [Math]::Max(10, $lay.Inner - 4 - 2 - $archW - 2 - $sizeW - 2 - $stateW)

        $head = "    " + (Mute (PadT "MODEL" $nameW)) + "  " + (Mute (PadT "FAMILY" $archW)) + "  " + (Mute (PadL "SIZE" $sizeW)) + "  " + (Mute (PadT "STATE" $stateW))
        [void]$body.Add($head)

        $i = $first
        while ($i -lt $all.Count -and $body.Count -lt (2 + $room)) {
            $m = $all[$i]
            $st = Get-ModelState $m $ready
            # The list shows the three families, never the GGUF header string:
            # qwen35moe, clover_moe and tiel36 are all Qwen3.6.
            $arch = Get-ArchDisplay "$($m.arch)"
            if (-not $arch) { $arch = Get-ArchDisplay "$($m.family)" }
            if (-not $arch) { $arch = "$($m.arch)" }
            $title = Trunc-End "$($m.title)" $nameW
            $size = Get-ModelSizeText $m
            $isSel = ($i -eq $script:ModelSel)
            if ($isSel) {
                # One filled bar is the only strong row on the page.
                $plain = "  > " + (PadT $title $nameW) + "  " + (PadT $arch $archW) + "  " + (PadL $size $sizeW) + "  " + (PadT $st.Text $stateW)
                [void]$body.Add((Row-Sel $plain $lay.Inner))
            } else {
                $line = "    " + (C $script:Text (PadT $title $nameW)) + "  " + (C $script:Muted (PadT $arch $archW)) + "  " + (C $script:Muted (PadL $size $sizeW)) + "  " + (C $st.Col (PadT $st.Text $stateW))
                [void]$body.Add($line)
            }
            $i++
        }
    }

    # Selected model detail: the flag summary, then the reason it is not ready
    # or the file path. The full value sits here when the row must shorten it.
    $sel = $null
    if ($all.Count -gt 0) { $sel = $all[$script:ModelSel] }
    if ($sel) {
        $st = Get-ModelState $sel $ready
        [void]$body.Add((Rule $lay.Inner))
        $bits = @()
        if ($sel.preset) { $bits += "preset " + $sel.preset }
        $selCaps = Get-ModelCaps $sel
        if (Test-ModelIsPictures $sel) { $bits += "pictures" }
        elseif ($sel.vision) { $bits += "pictures" }
        elseif (-not $selCaps.VisionArch) { $bits += "text only" }
        $bits += "$($sel.ctx) ctx"
        $bits += "KV " + $(if ($sel.kv) { $sel.kv } else { "q4_0" })
        $bits += "$($sel.threads) threads"
        $titleShow = Trunc-End "$($sel.title)" ([Math]::Max(12, $lay.Inner - 34))
        $bitRoom = [Math]::Max(8, $lay.Inner - $script:Gutter - $titleShow.Length - 3)
        $bitShow = Trunc-End ($bits -join " | ") $bitRoom
        [void]$body.Add((Pad ((C $script:Text $titleShow) + (Mute ("   " + $bitShow)))))
        $noteW = [Math]::Max(8, $lay.Inner - $script:Gutter - $st.Text.Length - 3)
        if ($st.Text -eq "ready") {
            $note = "no file"
            if ($sel.gguf) { $note = Trunc-Path "$($sel.gguf)" $noteW }
        } else {
            $note = ""
            if ($sel.gguf) { $note = "$(Get-RunBlock $sel.gguf)" }
            if (-not $note) { try { $note = "$(Get-ModelProblem $sel)" } catch { $note = "" } }
            if (-not $note) { $note = "the file is not ready" }
            $note = Trunc-End $note $noteW
        }
        [void]$body.Add((Pad ((C $st.Col $st.Text) + (Mute ("   " + $note)))))
    }

    if ($repairs.Count -gt 0) {
        [void]$body.Add((Rule $lay.Inner))
        $i = 0
        foreach ($rn in $repairs) {
            if ($i -ge 2) { break }
            $txt = Trunc-End $rn ([Math]::Max(8, $lay.Inner - $script:Gutter - 10))
            [void]$body.Add((Pad ((C $script:Warn "repaired  ") + (Mute $txt))))
            $i++
        }
    }

    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    $redHint = @()
    $hideHint = @()
    if ($all.Count -gt 0 -and $script:ModelSel -ge 0 -and $script:ModelSel -lt $all.Count) {
        $selv = $all[$script:ModelSel]
        $selvCaps = Get-ModelCaps $selv
        if (-not $selvCaps.VisionArch) {
            # Never a picture path in this family: no key is offered at all.
            $hideHint = @("v")
        } else {
            $vav = Get-FieldAvailability $selv "vision"
            if (-not $vav.Ok) { $redHint = @("v") }
        }
    }
    $hint = (Get-ScreenHints "Models" $lay.Inner $redHint $hideHint)
    return @{ Body = @($body); Hint = $hint; Title = "Models" }
}

function Handle-ModelsKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $all = @(Get-ModelListOrdered)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:ModelSel -gt 0) { $script:ModelSel--; return $true }; return $false }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { Move-Sel ([ref]$script:ModelSel) 1 $all.Count; return $true }
    # One page is the room the list paints: the body less the detail block and
    # the repair notes, so a page never skips a row the user expected.
    $noteH = 0
    $repairs = @($script:RepairNotes | Where-Object { "$_" })
    if ($repairs.Count -gt 0) { $noteH = 1 + [Math]::Min(2, $repairs.Count) }
    $page = [Math]::Max(1, $script:Lay.Body - 5 - $noteH)
    if ($kn -eq "PageUp") { $script:ModelSel = [Math]::Max(0, $script:ModelSel - $page); return $true }
    if ($kn -eq "PageDown") { Move-Sel ([ref]$script:ModelSel) $page $all.Count; return $true }
    if ($kn -eq "Home") { $script:ModelSel = 0; return $true }
    if ($kn -eq "End") { $script:ModelSel = [Math]::Max(0, $all.Count - 1); return $true }
    # Copy the selected launcher under a new name, so one file can carry two
    # tunings. The copy is a full launcher; edit it and save.
    if ($kc -eq "Y") {
        if ($all.Count -eq 0) { Toast "there is nothing to copy"; return $true }
        if ($script:ModelSel -lt 0 -or $script:ModelSel -ge $all.Count) { Toast "nothing is selected"; return $true }
        $src = $all[$script:ModelSel]
        $script:EditIndex = Get-ModelIndex $src
        $script:Edit = @{ Prompt = "copy name"; Value = "$($src.name)-copy"; Kind = "copy"; Key = ""; Model = $src }
        return $true
    }
    if ($kn -eq "Enter") {
        if ($all.Count -gt 0) {
            $idx = Get-ModelIndex $all[$script:ModelSel]
            if ($idx -ge 0) { Open-Editor $idx }
        }
        return $true
    }
    if ($kc -eq "L") {
        if ($all.Count -eq 0) { Toast "there is no model to make a launcher for"; return $true }
        $m = $all[$script:ModelSel]
        if (-not $m.gguf -or -not (Test-Path -LiteralPath $m.gguf)) {
            Toast (Get-ModelProblem $m)
            return $true
        }
        # Name the real reason before offering the confirm. A missing mmproj or a
        # window clash used to fail after the yes with no explanation.
        $p = ""
        try { $p = "$(Get-ModelProblem $m)" } catch { $p = "" }
        if ($p) { Toast $p; return $true }
        $idx = Get-ModelIndex $m
        if ($idx -lt 0) { return $true }
        # Capture the row before the closure. $script: inside a GetNewClosure
        # block is the closure's own scope, not the lab's, so reading the catalog
        # there would pass $null and create nothing.
        $row = Get-LauncherSource $m
        $what = "create 1 launcher for " + $m.title + "? pictures stay off until you press V on it"
        $act = { Complete-AutoLaunchers @($row) }.GetNewClosure()
        $script:Confirm = @{ Text = $what; Kind = "auto-launchers"; Index = $idx; Yes = $act }
        return $true
    }
    if ($kc -eq "G") {
        # One launcher per model file. Pictures are a toggle on that launcher,
        # never a second row.
        $rows = @()
        $seen = @{}
        foreach ($m in @($script:Cat.models)) {
            if (Test-ModelIsPictures $m) { continue }
            if (-not $m.gguf -or -not (Test-Path -LiteralPath $m.gguf)) { continue }
            $id = "$($m.id)"
            if ($seen.ContainsKey($id)) { continue }
            $seen[$id] = $true
            $rows += (Get-LauncherSource $m)
        }
        if ($rows.Count -eq 0) { Toast "no model file is on this PC yet"; return $true }
        $what = "create " + $rows.Count + " launchers, one per model file? pictures stay off until you press V"
        $batch = @($rows)
        $act = { Complete-AutoLaunchers @($batch) }.GetNewClosure()
        $script:Confirm = @{ Text = $what; Kind = "auto-launchers"; Yes = $act }
        return $true
    }
    if ($kc -eq "N") { New-Model; return $true }
    if ($kc -eq "O") { Start-Setup; return $true }
    if ($kc -eq "P" -and $all.Count -gt 0) { Open-Picker $all[$script:ModelSel] "tab" 0; return $true }
    if ($kc -eq "T" -and $all.Count -gt 0) {
        $idx = Get-ModelIndex $all[$script:ModelSel]
        if ($idx -ge 0) { $script:EditIndex = $idx; Open-PresetPicker }
        return $true
    }
    if ($kc -eq "V" -and $all.Count -gt 0) {
        $m = $all[$script:ModelSel]
        $av = Get-FieldAvailability $m "vision"
        if (-not $av.Ok) { Toast $av.Why; return $true }
        $on = -not $m.vision
        $r = Set-ModelVision $m $on
        if (-not $r.Ok) { Toast $r.Why; return $true }
        Save-Catalog $script:Cat
        Reload-Catalog
        $word = "off"
        if ($on) { $word = "on" }
        Toast ("pictures " + $word + " for " + $m.title)
        return $true
    }
    if ($kc -eq "C" -and $all.Count -gt 0) {
        $idx = Get-ModelIndex $all[$script:ModelSel]
        if ($idx -ge 0) {
            $script:CtxIndex = $idx
            $script:CtxBackTab = "Models"
            Open-Context $idx
        }
        return $true
    }
    if ($kc -eq "K" -and $all.Count -gt 0) {
        $m = $all[$script:ModelSel]
        $now = 0
        [void][int]::TryParse("$($m.ctx)", [ref]$now)
        $vals = @($script:CtxValues)
        $i = -1
        for ($x = 0; $x -lt $vals.Count; $x++) { if ([int]$vals[$x] -eq [int]$now) { $i = $x; break } }
        $next = [int]$vals[0]
        if ($i -ge 0) { $next = [int]$vals[($i + 1) % $vals.Count] }
        Set-ModelArgValue $m '--max-context' "$next"
        Save-Catalog $script:Cat
        Reload-Catalog
        Toast ("context " + $next + " for " + $m.title + "; applies on the next start")
        return $true
    }
    if ($kn -eq "Delete" -and $all.Count -gt 0) {
        $m = $all[$script:ModelSel]
        $idx = Get-ModelIndex $m
        if ($idx -lt 0) { return $true }
        if (Test-ModelRunning $m) { Toast ("stop " + $m.title + " first: it is running"); return $true }
        $title = "$($script:Cat.models[$idx].title)"
        $script:Confirm = @{ Text = (Get-RemoveText $m); Kind = "remove-model"; Index = $idx; Title = $title }
        return $true
    }
    return $false
}

function New-Model {
    if (-not $script:Cat) { Reload-Catalog }
    # One blank row at a time. A second N means "fill the empty row that is
    # already there", not another empty row: an unwatched key press must never
    # bury the real list under identical stubs.
    $stub = @($script:Cat.models | Where-Object {
        "$($_.title)" -eq "New model" -and "$($_.gguf)" -eq "" -and "$($_.source)" -eq ""
    } | Select-Object -First 1)
    if ($stub.Count -gt 0) {
        $si = Get-ModelIndex $stub[0]
        if ($si -ge 0) {
            $script:ModelSel = $si
            $script:EditIndex = $si
            $script:Field = 0
            $script:Mode = "editor"
            $script:Tab = "Models"
            Toast "a blank model is already here: fill it in, or delete it with del"
            return
        }
    }
    $dm = @(Get-ArchTable)[0]
    $nm = [pscustomobject]@{
        id = "custom-" + (Get-Date -Format "HHmmss"); family = "$($dm.PresetFamily)"
        name = "custom"; title = "New model"; source = ""
        arch = "$(@($dm.Archs)[0])"; gguf = ""; mmproj = ""; vision = $false
        ctx = 131072; temp = 0.6; top_p = 0.95; top_k = 20; min_p = 0.0; presence = 0.0
        batch = 1024; window = 8; tail_skip = "$($dm.TailSkip)"; swaps = 64; threads = 6
        kv = "q4_0"; extra = ""; ram_experts = ""; port = 8080; vram_reserve = ""
    }
    $script:Cat.models += $nm
    $nm | Add-Member -NotePropertyName args -NotePropertyValue (New-ModelFlags "$($nm.arch)") -Force
    Save-Catalog $script:Cat
    Reload-Catalog
    $script:EditIndex = @($script:Cat.models).Count - 1
    $script:Field = 0
    $script:Mode = "editor"
    $script:Tab = "Models"
}

function Remove-ModelByIndex([int]$idx) {
    $all = @($script:Cat.models)
    if ($idx -lt 0 -or $idx -ge $all.Count) { return }
    $m = $all[$idx]
    # Removing a text launcher also removes the pictures launcher made from it;
    # otherwise the pictures row is left as the only row for that file.
    $ids = @("$($m.id)")
    $v = Get-PairedPicturesRow $m
    if ($v) { $ids += "$($v.id)" }
    $script:Cat.models = @($script:Cat.models | Where-Object { $ids -notcontains "$($_.id)" })
    Save-Catalog $script:Cat
    Reload-Catalog
    $script:ModelSel = [Math]::Max(0, $script:ModelSel - 1)
    # DashSel is a position, not a model: removing the last row leaves it past
    # the new count, so it clamps here too.
    $script:DashSel = [Math]::Max(0, [Math]::Min($script:DashSel, @($script:Cat.models).Count - 1))
}
