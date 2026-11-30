# launcher/lab/screens/draft.ps1 - the separate-draft picker.
#
# Qwen3.6 runs a block inside the model file and can also take a separate small
# drafter; Inkling 2 drafts only from a dflash file; Flint drafts from nothing.
# The engine's own checks are thin (Qwen reads only the router shape), so this
# picker applies the family and vocabulary gate before a file is attached, and
# says why a candidate is refused instead of hiding it.

# The file the row runs now. The args map is the store, the field is a mirror.
function Get-ModelDraftPath($m) {
    if (-not $m) { return "" }
    $row = Get-FlagRowForField "draft_model"
    if ($row) {
        $v = Get-FlagValue $m $row
        if ("$v" -eq "-") { $v = "" }
        return "$v"
    }
    return "$(Get-RowField $m "draft_model")"
}

function Open-DraftList($m) {    if (-not $m) { return }
    $arch = "$(Get-RowField $m "arch")"
    $why = Get-ArchDraftWhy $arch
    if ($why) { Toast $why; return }
    $caps = Get-ModelCaps $m
    if ($caps.Mtp) {
        Toast "this model has its own MTP block; a separate draft head is used only when the model has none"
        return
    }
    $script:DraftRow = $m
    $script:DraftSel = 0
    $script:DraftPick = $true
    $rows = @(Get-DraftRows $m)
    $cur = Get-ModelDraftPath $m
    for ($i = 0; $i -lt $rows.Count; $i++) {
        if ($cur -and "$($rows[$i].Path)".ToLowerInvariant() -eq $cur.ToLowerInvariant()) { $script:DraftSel = $i }
    }
}

function Close-DraftList {
    $script:DraftPick = $false
    $script:DraftRow = $null
}

# The candidates plus the dialog row. Empty Path means "ask the OS for a file".
function Get-DraftRows($m) {
    $rows = New-Object System.Collections.ArrayList
    foreach ($c in @(Get-DraftChoices "$(Get-RowField $m "gguf")")) { [void]$rows.Add($c) }
    [void]$rows.Add([pscustomobject]@{ Path = ""; Label = "Browse for another file..."; Where = "file dialog"; Why = "" })
    return @($rows)
}

# Keep the file name: the folder is the part to lose on a narrow window.
function Show-DraftLabel([string]$label, [int]$n) {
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

function Screen-DraftList($lay) {
    $m = $script:DraftRow
    $rows = @(Get-DraftRows $m)
    $n = $rows.Count
    if ($script:DraftSel -ge $n) { $script:DraftSel = $n - 1 }
    if ($script:DraftSel -lt 0) { $script:DraftSel = 0 }
    $inner = $lay.Inner
    $cur = ""
    if ($m) { $cur = Get-ModelDraftPath $m }
    $body = New-Object System.Collections.ArrayList
    $head = "* draft file for " + (Split-Path -Leaf "$(Get-RowField $m "gguf")")
    [void]$body.Add((Pad (C $script:Accent (Trunc-End (One-Line $head) ($inner - $script:Gutter)))))
    [void]$body.Add((Pad (Mute (Trunc-End "a drafter is a small model, never a second copy; the family and vocabulary must match" ($inner - $script:Gutter)))))
    [void]$body.Add("")
    $whereW = 11
    foreach ($r in $rows) { if ("$($r.Where)".Length -gt $whereW) { $whereW = "$($r.Where)".Length } }
    $labelW = [Math]::Max(24, $inner - 4 - $whereW)
    $room = [Math]::Max(1, $lay.Body - 6)
    if ($n -gt $room) { $room = [Math]::Max(1, $room - 1) }
    $first = Win-Start $script:DraftSel $room $n
    $last = [Math]::Min($n, $first + $room)
    for ($i = $first; $i -lt $last; $i++) {
        $r = $rows[$i]
        $mark = "  "
        if ($r.Path -and $cur -and "$($r.Path)".ToLowerInvariant() -eq $cur.ToLowerInvariant()) { $mark = "* " }
        $line = $mark + (PadT (Show-DraftLabel "$($r.Label)" $labelW) $labelW) + "  " + "$($r.Where)"
        $line = Trunc-End $line $inner
        if ($i -eq $script:DraftSel) { [void]$body.Add((Pad (C $script:Accent (PadT $line ($inner - $script:Gutter))))) }
        else { [void]$body.Add((Pad (C $script:Text $line))) }
    }
    if ($n -gt $room) { [void]$body.Add((Pad (Mute (Win-Label $first $room $n)))) }
    if ($n -eq 1) {
        [void]$body.Add((Pad (C $script:Warn "no draft file is near this model; use Browse")))
    }
    $sel = $rows[$script:DraftSel]
    $noteA = "in use:     " + $(if ($cur) { $cur } else { "the model's own MTP block only" })
    if ("$($sel.Why)") { $noteB = "refused:    " + $sel.Why }
    else { $noteB = "enter sets: " + $(if ("$($sel.Path)") { "$($sel.Path)" } else { "a file from the system dialog" }) }
    $noteA = Trunc-End (One-Line $noteA) ($inner - $script:Gutter)
    $noteB = Trunc-End (One-Line $noteB) ($inner - $script:Gutter)
    while ($body.Count -lt ($lay.Body - 2)) { [void]$body.Add("") }
    [void]$body.Add((Pad (C $script:Dim $noteA)))
    if ("$($sel.Why)") { [void]$body.Add((Pad (C $script:Warn $noteB))) }
    else { [void]$body.Add((Pad (C $script:Dim $noteB))) }
    if ($body.Count -gt $lay.Body) { [void]$body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    return @{ Body = @($body); Hint = (Get-ScreenHints "DraftList" $inner); Title = "Draft file" }
}

# Apply one file.  The fields-only half is separate so a test can call it.
function Set-ModelDraftFields($m, [string]$path) {
    if (-not $m) { return @{ Ok = $false; Why = "no model" } }
    $arch = "$(Get-RowField $m "arch")"
    $why = Get-ArchDraftWhy $arch
    if ($why) { return @{ Ok = $false; Why = $why } }
    if (-not $path) { return @{ Ok = $false; Why = "no file" } }
    $prob = Get-DraftProblem "$(Get-RowField $m "gguf")" $path
    if ($prob) { return @{ Ok = $false; Why = $prob } }
    # MTP and a draft head are two different things: the block is part of the
    # model file, and the engine's separate draft head is used only when the
    # model has no block of its own.
    if ("$((Read-GgufMeta "$(Get-RowField $m "gguf")").Nextn)" -gt 0) {
        return @{ Ok = $false; Why = "this model has its own MTP block; a separate draft head is used only when the model has none" }
    }
    # Inkling 2's drafter is checked only on the q4_0 cache. Refuse rather than
    # silently change a cache format the user chose.
    if ($arch -eq "inkling2" -and "$(Get-RowField $m "kv")" -ne "q4_0") {
        return @{ Ok = $false; Why = "Inkling 2 drafts only with q4_0; set the KV cache to q4_0 first" }
    }
    Set-RowField $m "draft_model" $path
    # A draft window of one would make the drafter inert; these are the values
    # the Qwen preset uses and a sane start for any family that drafts.
    if ([int]"$(Get-RowField $m "window")" -lt 2) { Set-RowField $m "window" 8 }
    if ([int]"$(Get-RowField $m "lookup")" -lt 1) { Set-RowField $m "lookup" 2 }
    $row = Get-FlagRowForField "draft_model"
    if ($row) { Set-FlagRowValue $m $row $path }
    $nd = Get-FlagRowByName "--no-draft"
    if ($nd) { Set-FlagRowValue $m $nd "off" }
    return @{ Ok = $true; Why = "" }
}

function Set-ModelDraft($m, [string]$path) {
    $r = Set-ModelDraftFields $m $path
    if (-not $r.Ok) { Toast $r.Why; return }
    [void](Save-EditorChange)
    Reload-Catalog
    Toast ("draft: " + (Split-Path -Leaf $path))
}

function Handle-DraftListKey($k) {
    $kn = $k.Key.ToString()
    $kc = Get-KeyChar $k
    $m = $script:DraftRow
    $rows = @(Get-DraftRows $m)
    $n = $rows.Count
    if ($script:DraftSel -ge $n) { $script:DraftSel = $n - 1 }
    if ($script:DraftSel -lt 0) { $script:DraftSel = 0 }
    if ($kn -eq "Escape" -or $kn -eq "Backspace") { Close-DraftList; return $true }
    $page = [Math]::Max(1, $script:Lay.Body - 6)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:DraftSel -gt 0) { $script:DraftSel-- }; return $true }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:DraftSel -lt ($n - 1)) { $script:DraftSel++ }; return $true }
    if ($kn -eq "PageUp") { $script:DraftSel = [Math]::Max(0, $script:DraftSel - $page); return $true }
    if ($kn -eq "PageDown") { $script:DraftSel = [Math]::Min([Math]::Max(0, $n - 1), $script:DraftSel + $page); return $true }
    if ($kn -eq "Home") { $script:DraftSel = 0; return $true }
    if ($kn -eq "End") { $script:DraftSel = [Math]::Max(0, $n - 1); return $true }
    if ($kn -eq "Enter") {
        $sel = $rows[$script:DraftSel]
        if ("$($sel.Why)") { Toast $sel.Why; return $true }
        if ("$($sel.Path)") {
            Set-ModelDraft $m "$($sel.Path)"
            Close-DraftList
            return $true
        }
        $picked = Select-FileDialog "$(Get-RowField $m "gguf")" "GGUF (*.gguf)|*.gguf" "Choose the draft model file"
        if ($picked) {
            Set-ModelDraft $m $picked
            Close-DraftList
        } else {
            Toast "no file chosen"
        }
        return $true
    }
    return $false
}
