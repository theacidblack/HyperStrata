# launcher/lab/screens/mmproj.ps1 - the picture-projector picker.
#
# A projector belongs to the folder the model sits in.  When that folder holds
# several, or when a model was scanned before its projector arrived, the row can
# end up pointing at a file from another model.  A wrong encoder is not cosmetic:
# it reads the picture at its own size and patch grid, so the CPU encode makes a
# different number of image tokens and the prefill looks slower.  This picker
# lists the files near the model, nearest first, with the folder name visible, and
# keeps the system file dialog as the last row for anything else.

function Open-MmprojList($m) {
    if (-not $m) { return }
    $script:MmprojRow = $m
    $script:MmprojSel = 0
    $script:MmprojPick = $true
    $rows = @(Get-MmprojRows $m)
    $cur = "$($m.mmproj)"
    for ($i = 0; $i -lt $rows.Count; $i++) {
        if ($cur -and "$($rows[$i].Path)".ToLowerInvariant() -eq $cur.ToLowerInvariant()) { $script:MmprojSel = $i }
    }
}

function Close-MmprojList {
    $script:MmprojPick = $false
    $script:MmprojRow = $null
}

# The candidates plus the dialog row.  Empty Path means "ask the OS for a file".
function Get-MmprojRows($m) {
    $rows = New-Object System.Collections.ArrayList
    foreach ($c in @(Get-MmprojChoices "$(Get-RowField $m "gguf")")) { [void]$rows.Add($c) }
    [void]$rows.Add([pscustomobject]@{ Path = ""; Label = "Browse for another file..."; Where = "file dialog" })
    return @($rows)
}

# A label is "folder/file.gguf".  When the window is narrow the folder is the
# part to lose: the file name says which quant and which encoder, so keep it
# whole and cut the folder with a middle ellipsis.  Only a file name that is
# itself too long is cut, and then from the front, so the quant suffix survives.
function Show-MmprojLabel([string]$label, [int]$n) {
    if (-not $label) { return "" }
    if ($label.Length -le $n) { return $label }
    if ($n -lt 8) { return $label.Substring(0, $n) }
    $cut = $label.LastIndexOf("/")
    $file = $label
    if ($cut -ge 0) { $file = $label.Substring($cut) }
    if ($file.Length -gt ($n - 3)) { return "..." + $file.Substring($file.Length - ($n - 3)) }
    $head = $n - 3 - $file.Length
    if ($head -lt 2) { return "..." + $file }
    return $label.Substring(0, $head) + "..." + $file
}

function Screen-MmprojList($lay) {
    $m = $script:MmprojRow
    $rows = @(Get-MmprojRows $m)
    $n = $rows.Count
    if ($script:MmprojSel -ge $n) { $script:MmprojSel = $n - 1 }
    if ($script:MmprojSel -lt 0) { $script:MmprojSel = 0 }
    $inner = $lay.Inner
    $cur = ""
    if ($m) { $cur = "$($m.mmproj)" }
    $body = New-Object System.Collections.ArrayList
    $head = "* pictures for " + (Split-Path -Leaf "$(Get-RowField $m "gguf")")
    [void]$body.Add((Pad (C $script:Accent (Trunc-End (One-Line $head) ($inner - $script:Gutter)))))
    [void]$body.Add((Pad (Mute (Trunc-End "nearest first; the model folder wins; a name match breaks a tie" ($inner - $script:Gutter)))))
    [void]$body.Add("")
    # The label takes what is left after the mark and the "where" column, which
    # is sized to the longest phrase this picker can print.
    $whereW = 11
    foreach ($r in $rows) { if ("$($r.Where)".Length -gt $whereW) { $whereW = "$($r.Where)".Length } }
    $labelW = [Math]::Max(24, $inner - 4 - $whereW)
    $room = [Math]::Max(1, $lay.Body - 6)
    if ($n -gt $room) { $room = [Math]::Max(1, $room - 1) }
    $first = Win-Start $script:MmprojSel $room $n
    $last = [Math]::Min($n, $first + $room)
    for ($i = $first; $i -lt $last; $i++) {
        $r = $rows[$i]
        $mark = "  "
        if ($r.Path -and $cur -and "$($r.Path)".ToLowerInvariant() -eq $cur.ToLowerInvariant()) { $mark = "* " }
        $line = $mark + (PadT (Show-MmprojLabel "$($r.Label)" $labelW) $labelW) + "  " + "$($r.Where)"
        $line = Trunc-End $line $inner
        if ($i -eq $script:MmprojSel) { [void]$body.Add((Pad (C $script:Accent (PadT $line ($inner - $script:Gutter))))) }
        else { [void]$body.Add((Pad (C $script:Text $line))) }
    }
    if ($n -gt $room) { [void]$body.Add((Pad (Mute (Win-Label $first $room $n)))) }
    if ($n -eq 1) {
        [void]$body.Add((Pad (C $script:Warn "no projector file is near this model; use Browse")))
    }
    # Two notes, never one long line: the file in use, and what Enter would set.
    $sel = $rows[$script:MmprojSel]
    $noteA = "in use:     " + $(if ($cur) { $cur } else { "no projector" })
    $noteB = "enter sets: " + $(if ("$($sel.Path)") { "$($sel.Path)" } else { "a file from the system dialog" })
    $noteA = Trunc-End (One-Line $noteA) ($inner - $script:Gutter)
    $noteB = Trunc-End (One-Line $noteB) ($inner - $script:Gutter)
    while ($body.Count -lt ($lay.Body - 2)) { [void]$body.Add("") }
    [void]$body.Add((Pad (C $script:Dim $noteA)))
    [void]$body.Add((Pad (C $script:Dim $noteB)))
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    return @{ Body = @($body); Hint = (Get-ScreenHints "MmprojList" $inner); Title = "Picture projector" }
}

# Apply one row: the file becomes the row's projector, and pictures turn on when
# the family has a picture path.  A family without one is told so, never given a
# projector it cannot use.  The fields-only half is separate so a test can call it.
function Set-ModelMmprojFields($m, [string]$path) {
    if (-not $m) { return @{ Ok = $false; Why = "no model" } }
    if (-not $path) { return @{ Ok = $false; Why = "no file" } }
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        return @{ Ok = $false; Why = ("that file is gone: " + $path) }
    }
    $arch = "$(Get-RowField $m "arch")"
    if ($arch -and -not (Test-ArchVision $arch)) {
        return @{ Ok = $false; Why = ("this file is " + (Get-ArchDisplay $arch) + ", which reads text only; no projector is set") }
    }
    Set-RowField $m "mmproj" $path
    if ($arch) { Set-RowField $m "vision" $true }
    return @{ Ok = $true; Why = "" }
}

function Set-ModelMmproj($m, [string]$path) {
    $r = Set-ModelMmprojFields $m $path
    if (-not $r.Ok) { Toast $r.Why; return }
    [void](Save-EditorChange)
    Reload-Catalog
    $tail = Split-Path -Leaf $path
    $dir = Split-Path -Leaf (Split-Path -Parent $path)
    Toast ("pictures: " + $dir + "/" + $tail)
}

function Handle-MmprojListKey($k) {
    $kn = $k.Key.ToString()
    $kc = Get-KeyChar $k
    $m = $script:MmprojRow
    $rows = @(Get-MmprojRows $m)
    $n = $rows.Count
    if ($script:MmprojSel -ge $n) { $script:MmprojSel = $n - 1 }
    if ($script:MmprojSel -lt 0) { $script:MmprojSel = 0 }
    if ($kn -eq "Escape" -or $kn -eq "Backspace") { Close-MmprojList; return $true }
    $page = [Math]::Max(1, $script:Lay.Body - 6)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:MmprojSel -gt 0) { $script:MmprojSel-- }; return $true }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:MmprojSel -lt ($n - 1)) { $script:MmprojSel++ }; return $true }
    if ($kn -eq "PageUp") { $script:MmprojSel = [Math]::Max(0, $script:MmprojSel - $page); return $true }
    if ($kn -eq "PageDown") { $script:MmprojSel = [Math]::Min([Math]::Max(0, $n - 1), $script:MmprojSel + $page); return $true }
    if ($kn -eq "Home") { $script:MmprojSel = 0; return $true }
    if ($kn -eq "End") { $script:MmprojSel = [Math]::Max(0, $n - 1); return $true }
    if ($kn -eq "Enter") {
        $sel = $rows[$script:MmprojSel]
        if ("$($sel.Path)") {
            Set-ModelMmproj $m "$($sel.Path)"
            Close-MmprojList
            return $true
        }
        $picked = Select-FileDialog "$(Get-RowField $m "gguf")" "mmproj (*.gguf)|*mmproj*.gguf|GGUF (*.gguf)|*.gguf" "Choose the picture encoder file"
        if ($picked) {
            Set-ModelMmproj $m $picked
            Close-MmprojList
        } else {
            Toast "no file chosen"
        }
        return $true
    }
    return $false
}
