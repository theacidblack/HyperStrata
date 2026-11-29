# HyperStrata lab - model editor: one launcher, grouped fields, live values.

# Editor state defaults, so a key handled before the first paint never indexes
# an unset value.
if ($null -eq $script:FlagSel) { $script:FlagSel = 0 }
if ($null -eq $script:EdFocus) { $script:EdFocus = "fields" }
if ($null -eq $script:FlagEdit) { $script:FlagEdit = $null }
if ($null -eq $script:PresetBack) { $script:PresetBack = "editor" }
if ($null -eq $script:CtxIndex) { $script:CtxIndex = -1 }

$script:Fields = @(
    @{ k = "gguf";         g = "MODEL";    label = "GGUF file" },
    @{ k = "family";       g = "";         label = "family" },
    @{ k = "vision";       g = "";         label = "pictures" },
    @{ k = "mmproj";       g = "";         label = "mmproj file" },
    @{ k = "ctx";          g = "CONTEXT";  label = "context" },
    @{ k = "threads";      g = "";         label = "threads" },
    @{ k = "batch";        g = "";         label = "prefill batch (tokens)" },
    @{ k = "window";       g = "";         label = "window" },
    @{ k = "tail_skip";    g = "";         label = "tail skip" },
    @{ k = "swaps";        g = "";         label = "decode expert swaps" },
    @{ k = "stage_read_mib"; g = "";       label = "prefill stage MiB" },
    @{ k = "stage_mib";    g = "";         label = "decode stage MiB" },
    @{ k = "phase_prefill"; g = "";        label = "swap: prefill free MiB" },
    @{ k = "phase_decode"; g = "";         label = "swap: decode free MiB" },
    @{ k = "kv";           g = "";         label = "KV cache" },
    @{ k = "kv_whole";     g = "";         label = "KV whole" },
    @{ k = "kv_rotate";    g = "";         label = "KV rotate" },
    @{ k = "draft";        g = "MTP";      label = "draft (MTP)" },
    @{ k = "lookup";       g = "";         label = "lookup" },
    @{ k = "draft_vocab";  g = "";         label = "draft vocab" },
    @{ k = "draft_model";  g = "";         label = "draft model" },
    @{ k = "batch_mtp";    g = "";         label = "batch MTP" },
    @{ k = "temp";         g = "SAMPLING"; label = "temperature" },
    @{ k = "top_p";        g = "";         label = "top_p" },
    @{ k = "top_k";        g = "";         label = "top_k" },
    @{ k = "min_p";        g = "";         label = "min_p" },
    @{ k = "presence";     g = "";         label = "presence" },
    # The chat template's own switch, not an engine flag. Only a family whose
    # template has it draws the row; the arch table says which one.
    @{ k = "preserve_thinking"; g = "";   label = "preserve thinking"; cap = "PreserveThinking" },
    @{ k = "ram_experts";  g = "";         label = "RAM experts (-1 = all)" },
    @{ k = "vram_reserve"; g = "";         label = "VRAM reserve MiB" },
    @{ k = "port";         g = "";         label = "port" }
)

$script:FieldHelp = @{
    gguf = "the model file this launcher runs"
    family = (Get-ArchFamilyText) + "; sets the presets. Each model keeps its own pack"
    vision = "on adds the picture encoder; V toggles it"
    mmproj = "the picture encoder file; needed when pictures are on"
    ctx = "tokens the model can hold; h/l or -/+ steps by 4096"
    threads = "CPU threads for the expert work; h/l or -/+ steps by one"
    batch = "prompt batch size; 1024 is the tested value on all three arches"
    window = "the most tokens that go through the model at once"
    tail_skip = "experts a window ranks past N are left out"
    swaps = "experts on their way into VRAM while an answer is written"
    stage_read_mib = "VRAM a prompt read's expert staging buffer may grow to; 2048 default, 0 never"
    stage_mib = "VRAM an answer's expert staging buffer holds; 128 default on an NVIDIA card"
    phase_prefill = "free VRAM the expert cache gives up while a prompt is read; 0 keeps the cache"
    phase_decode = "free VRAM left when the cache fills back for the answer; 0 fills it all back"
    kv = "q4_0 is the standard, q8_0 and fp16 use more VRAM"
    kv_whole = "give the attention caches the whole context at load; off grows them as needed"
    kv_rotate = "turn each KV head by an orthonormal Hadamard so q4_0 keeps more of it; off by default"
    draft = "on runs the block that guesses ahead; enter toggles it"
    lookup = "guess what followed a repeat of the last N tokens; 0 is off"
    draft_vocab = "the block guesses among the first N ids (0 = all)"
    draft_model = "a file of the same model to take the draft block from"
    batch_mtp = "with a batch: each answer checks its own guess; enter toggles it"
    temp = "sampling temperature"
    top_p = "nucleus cut"
    top_k = "top-k cut"
    min_p = "minimum probability"
    presence = "presence penalty"
    preserve_thinking = "keep an earlier turn's thinking in the prompt; Qwen3.6's template has this switch"
    ram_experts = "expert memory to keep in RAM; -1 keeps all"
    vram_reserve = "VRAM left free for the desktop, in MiB"
    port = "the server port; 8080 is the one the lab watches"
}

# MTP sits in the saved row as a boolean (or the word the JSON round trip
# leaves behind). One reading for the pane, the stepper and the toggle.
function Test-MtpOn($v) {
    if ($null -eq $v) { return $false }
    if ($v -is [bool]) { return $v }
    $s = "$v".Trim().ToLowerInvariant()
    return ($s -eq "on" -or $s -eq "true" -or $s -eq "1" -or $s -eq "yes")
}

function Get-FieldValue($m, $key) {
    if ($key -eq "draft" -or $key -eq "batch_mtp") {
        if (Test-MtpOn $m.$key) { return "on" }
        return "off"
    }
    if ($key -eq "vision") { if ($m.vision) { return "on" } else { return "off" } }
    if ($key -eq "preserve_thinking") { if (Test-RowOn (Get-RowField $m "preserve_thinking")) { return "on" } else { return "off" } }
    if ($key -eq "kv_whole") { if (Test-MtpOn $m.kv_whole) { return "on" } else { return "off" } }
    if ($key -eq "kv_rotate") { if (Test-MtpOn $m.kv_rotate) { return "on" } else { return "off" } }
    if ($key -eq "kv") { $v = "$($m.kv)"; if (-not $v) { $v = "q4_0" }; return $v }
    $v = "$($m.$key)"
    if ([string]::IsNullOrWhiteSpace($v)) { return "-" }
    return $v
}

# Left/right steps the selected field. Only the numeric fields step; the rest
# answer false so the key falls through to tab switching.
function Adjust-Field($m, [string]$key, [int]$d) {
    $av = Get-FieldAvailability $m $key
    if (-not $av.Ok) { Toast $av.Why; return $false }
    # MTP is a switch, not a number: either step flips it through the flags map.
    if ($key -eq "draft" -or $key -eq "batch_mtp" -or $key -eq "kv_whole" -or $key -eq "kv_rotate" -or $key -eq "preserve_thinking") {
        $row = $null
        if ($key -eq "kv_whole") { $row = Get-FlagRowByName "--kv-whole" }
        elseif ($key -eq "kv_rotate") { $row = Get-FlagRowByName "--kv-rotate" }
        else { $row = Get-FlagRowForField $key }
        $on = Test-MtpOn $m.$key
        if ($key -eq "draft") {
            # The field is "draft on", the flag is "--no-draft": they invert.
            $next = "off"
            if ($on) { $next = "on" }
        } else {
            $next = "on"
            if ($on) { $next = "off" }
        }
        if ($row) { Set-FlagRowValue $m $row $next }
        else { Set-RowField $m $key (-not $on) }
        Save-Catalog $script:Cat
        return $true
    }
    $steps = @{
        ctx = 4096; threads = 1; batch = 128; window = 1; tail_skip = 1
        swaps = 8; vram_reserve = 64; port = 1
        lookup = 1; draft_vocab = 4096
        stage_read_mib = 128; stage_mib = 32
        phase_prefill = 128; phase_decode = 128
    }
    $flt = @{ temp = 0.05; top_p = 0.05; top_k = 1; min_p = 0.01; presence = 0.1 }
    $isInt = $false
    $n = 0
    $f = 0.0
    if ($steps.ContainsKey($key)) {
        [void][int]::TryParse("$($m.$key)", [ref]$n)
        $n += ($steps[$key] * $d)
        if ($key -eq "ctx") { if ($n -lt 1024) { $n = 1024 }; if ($n -gt 262144) { $n = 262144 } }
        elseif ($key -eq "threads") { if ($n -lt 1) { $n = 1 }; if ($n -gt 64) { $n = 64 } }
        elseif ($key -eq "batch") { if ($n -lt 128) { $n = 128 }; if ($n -gt 4096) { $n = 4096 } }
        elseif ($key -eq "port") { if ($n -lt 1024) { $n = 1024 }; if ($n -gt 65535) { $n = 65535 } }
        elseif ($key -eq "lookup") { if ($n -lt 0) { $n = 0 }; if ($n -gt 8) { $n = 8 } }
        elseif ($key -eq "draft_vocab") { if ($n -lt 0) { $n = 0 }; if ($n -gt 262144) { $n = 262144 } }
        elseif ($n -lt 0) { $n = 0 }
        $isInt = $true
    } elseif ($flt.ContainsKey($key)) {
        [void][double]::TryParse("$($m.$key)", [ref]$f)
        $f = [Math]::Round($f + ($flt[$key] * $d), 2)
        if ($f -lt 0) { $f = 0 }
        if ($key -eq "top_p" -and $f -gt 1) { $f = 1 }
    } else {
        return $false
    }
    # Write through the flag map when the field has a flag, so the args map and
    # the legacy field change together. Port and presence have no engine flag.
    $row = Get-FlagRowForField $key
    if ($row) {
        if ($isInt) { Set-FlagRowValue $m $row "$n" } else { Set-FlagRowValue $m $row "$f" }
    } else {
        if ($isInt) { $m.$key = [int]$n } else { $m.$key = $f }
    }
    Save-Catalog $script:Cat
    return $true
}

# A field that belongs to one family only is drawn for that family alone: the
# field names the arch-table capability, and the table says which row has it.
# A field with no capability is drawn for every model.
function Test-EditorFieldShown($m, $f) {
    if (-not $f) { return $false }
    if (-not $f.cap) { return $true }
    $row = Get-ArchRow (Get-FlagArch $m)
    if (-not $row) { return $false }
    return [bool]$row["$($f.cap)"]
}

# The indexes into $script:Fields that the current model draws, in order.
function Get-EditorFieldIndexes($m) {
    $out = @()
    for ($i = 0; $i -lt $script:Fields.Count; $i++) {
        if (Test-EditorFieldShown $m $script:Fields[$i]) { $out += $i }
    }
    return @($out)
}

# Keep the cursor on a row this model draws. A family change can hide the row
# it was on, and no key should land on a row that is not drawn.
function Sync-EditorFieldIndex($m) {
    $idx = @(Get-EditorFieldIndexes $m)
    if ($idx.Count -eq 0) { $script:Field = 0; return }
    if ($idx -contains [int]$script:Field) { return }
    $best = $idx[0]
    foreach ($i in $idx) { if ($i -lt [int]$script:Field) { $best = $i } }
    $script:Field = $best
}

# Step to the next or previous drawn field, skipping any the family hides.
function Step-EditorField($m, [int]$d) {
    $idx = @(Get-EditorFieldIndexes $m)
    if ($idx.Count -eq 0) { return }
    $at = [Array]::IndexOf($idx, [int]$script:Field)
    if ($at -lt 0) { Sync-EditorFieldIndex $m; return }
    $at += $d
    if ($at -lt 0) { $at = 0 }
    if ($at -gt ($idx.Count - 1)) { $at = $idx.Count - 1 }
    $script:Field = $idx[$at]
}

# The field rows of the left pane: one header before each group, then its
# fields. The selection is an index into $script:Fields.
function Get-EditorFieldRows($m) {
    $rows = @()
    $fi = 0
    foreach ($f in $script:Fields) {
        if (-not (Test-EditorFieldShown $m $f)) { $fi++; continue }
        if ($f.g) { $rows += @{ T = "g"; Text = $f.g } }
        $rows += @{ T = "f"; I = $fi; F = $f }
        $fi++
    }
    return @($rows)
}

# One line of the fields pane at a given width. Focused, the selected row is a
# filled bar; unfocused, it keeps the marker in the accent colour.
function Get-EditorFieldLine($m, $row, [int]$width, [int]$labelW, [bool]$sel, [bool]$bar) {
    $f = $row.F
    $val = Get-FieldValue $m $f.k
    $av = Get-FieldAvailability $m $f.k
    $maxV = [Math]::Max(4, $width - $labelW - 11)
    if ($val.Length -gt $maxV) { $val = Trunc-End $val $maxV }
    if ($sel -and $bar) {
        $plain = "  > " + (PadT $f.label $labelW) + $val
        if (-not $av.Ok) { $plain += "  n/a" }
        return (Row-Sel $plain $width)
    }
    $mark = "    "
    if ($sel) { $mark = (C $script:Accent "  > ") }
    if (-not $av.Ok) {
        return $mark + (Mute (PadT $f.label $labelW)) + (C $script:Dim $val) + (Mute "  n/a")
    }
    return $mark + (Mute (PadT $f.label $labelW)) + (C $script:Text $val)
}

# The field rows with one blank line above every group and none below it. The
# display list keeps the scroll window and the cursor on the same rows.
function Get-EditorDisplayRows($fRows) {
    $out = @()
    foreach ($row in $fRows) {
        if ($row.T -eq "g" -and $out.Count -gt 0) { $out += @{ T = "b" } }
        $out += $row
    }
    return @($out)
}

# One line of the reference pane: the flag muted, its value kind, the value the
# model would pass now.
function Get-EditorFlagLine($m, $row, [int]$width, [bool]$sel, [bool]$bar) {
    $nameW = [Math]::Min(34, [Math]::Max(12, $width - 22))
    $kind = "$($row.Kind)"
    if ($row.Env) { $kind = "env" }
    $av = Get-FlagAvailability $m $row
    if (-not $av.Ok) { $kind = "n/a" }
    $kindW = 6
    $val = Get-FlagValue $m $row
    $valW = [Math]::Max(3, $width - $nameW - $kindW - 7)
    if ($val.Length -gt $valW) { $val = Trunc-End $val $valW }
    if ($sel -and $bar) {
        $plain = "  > " + (PadT $row.Name $nameW) + " " + (PadT $kind $kindW) + " " + $val
        return (Row-Sel $plain $width)
    }
    $mark = "    "
    if ($sel) { $mark = (C $script:Accent "  > ") }
    if (-not $av.Ok) {
        return $mark + (Mute (PadT $row.Name $nameW)) + " " + (Mute (PadT $kind $kindW)) + " " + (C $script:Dim $val)
    }
    return $mark + (Mute (PadT $row.Name $nameW)) + " " + (Mute (PadT $kind $kindW)) + " " + (C $script:Text $val)
}

# The row position of a row in a pane list, so Win-Start keeps it in view.
function Get-PaneSelRow($rows, [string]$kind, [int]$index) {
    for ($r = 0; $r -lt $rows.Count; $r++) {
        if ($kind -eq "f" -and $rows[$r].T -eq "f" -and $rows[$r].I -eq $index) { return $r }
        if ($kind -eq "r" -and $rows[$r].T -eq "r" -and $rows[$r].P -eq $index) { return $r }
    }
    return 0
}

function Screen-Editor($lay) {
    if (-not $script:Cat) { Reload-Catalog }
    $all = @($script:Cat.models)
    if ($script:EditIndex -lt 0 -or $script:EditIndex -ge $all.Count) {
        return @{ Body = @((Pad (C $script:Text "No model is selected.")), (Pad (Mute "Esc goes back to Models."))); Hint = ""; Title = "Editor" }
    }
    $m = $all[$script:EditIndex]
    if ($script:Field -lt 0) { $script:Field = 0 }
    if ($script:Field -ge $script:Fields.Count) { $script:Field = $script:Fields.Count - 1 }
    Sync-EditorFieldIndex $m
    if (-not $script:EdFocus) { $script:EdFocus = "fields" }

    $fRows = @(Get-EditorFieldRows $m)
    $rRows = @(Get-FlagRows $m)
    $pick = @(Get-FlagPickRows $m)
    if ($script:FlagSel -lt 0) { $script:FlagSel = 0 }
    if ($script:FlagSel -ge $pick.Count) { $script:FlagSel = [Math]::Max(0, $pick.Count - 1) }

    # The split needs 110 inner cells, not 110 terminal columns. Below that the
    # focused pane takes the whole width and f swaps which one it is.
    $split = ($lay.Inner -ge 110)
    if (-not $split -and $pick.Count -eq 0) { $script:EdFocus = "fields" }
    $focusRef = ($script:EdFocus -eq "ref")
    $fieldsFocus = -not $focusRef

    $selR = Get-PaneSelRow $rRows "r" $script:FlagSel

    $body = New-Object System.Collections.ArrayList
    $st = Get-ModelState $m (Get-ReadyMap)
    $head = (C $script:Text (Trunc-End "$($m.title)" ([Math]::Max(14, $lay.Inner - 30))))
    $head += (Mute ("   " + $m.family + " / " + $m.arch))
    [void]$body.Add((Pad $head))
    $presetName = "none, T applies one"
    if ($m.preset) { $presetName = "$($m.preset)" }
    $sub = (Mute "preset ") + (C $script:Accent $presetName) + (Mute "   file ") + (C $st.Col $st.Text)
    [void]$body.Add((Pad $sub))
    # The draft block decides decode speed, so its state is on the page, not
    # only in the fields pane.
    $headExtra = 0
    $mtp = ""
    if (Get-Command Get-MtpSummary -ErrorAction SilentlyContinue) {
        try { $mtp = "$(Get-MtpSummary $m)" } catch { $mtp = "" }
    }
    if ($mtp) {
        [void]$body.Add((Pad ((Mute "mtp ") + (C $script:Text (Trunc-End $mtp ([Math]::Max(10, $lay.Inner - 8)))))))
        $headExtra = 1
    }

    if ($split) {
        $leftW = [Math]::Max(30, [int][Math]::Floor($lay.Inner * 0.4))
        $rightW = $lay.Inner - $leftW - 1
        $divider = (C $script:Dim $script:B.V)
        $ltitle = (Mute "  FIELDS")
        if ($fieldsFocus) { $ltitle = (CB $script:Accent "  FIELDS") }
        $rtitle = (Mute "  ENGINE FLAGS")
        if ($focusRef) { $rtitle = (CB $script:Accent "  ENGINE FLAGS") }

        $disp = @(Get-EditorDisplayRows $fRows)
        $selFd = 0
        for ($i = 0; $i -lt $disp.Count; $i++) {
            if ($disp[$i].T -eq "f" -and $disp[$i].I -eq $script:Field) { $selFd = $i; break }
        }
        $paneH = [Math]::Max(1, $lay.Body - 4 - $headExtra)
        $fstart = Win-Start-Mid $selFd $paneH $disp.Count
        $rstart = Win-Start-Mid $selR $paneH $rRows.Count
        # Both panes say which slice is shown; a split pane has no other
        # position cue.
        $flabel = Win-Label $fstart $paneH $disp.Count
        $rlabel = Win-Label $rstart $paneH $rRows.Count
        if ($flabel) { $ltitle += (Mute ("   " + $flabel.Trim())) }
        if ($rlabel) { $rtitle += (Mute ("   " + $rlabel.Trim())) }
        [void]$body.Add((Fit $ltitle $leftW) + $divider + (Fit $rtitle $rightW))
        $labelW = $script:LabelW + 2

        $leftLines = @()
        for ($r = $fstart; $r -lt $disp.Count -and $leftLines.Count -lt $paneH; $r++) {
            $row = $disp[$r]
            if ($row.T -eq "b") { $leftLines += ""; continue }
            if ($row.T -eq "g") { $leftLines += (Fit (Section $row.Text) $leftW); continue }
            $leftLines += (Get-EditorFieldLine $m $row $leftW $labelW ($row.I -eq $script:Field) $fieldsFocus)
        }
        $rightLines = @()
        for ($r = $rstart; $r -lt $rRows.Count -and $rightLines.Count -lt $paneH; $r++) {
            $row = $rRows[$r]
            if ($row.T -eq "g") { $rightLines += (Fit (Section $row.Text) $rightW); continue }
            $rightLines += (Get-EditorFlagLine $m $row.Row $rightW ($row.P -eq $script:FlagSel) $focusRef)
        }
        for ($i = 0; $i -lt $paneH; $i++) {
            $l = ""
            if ($i -lt $leftLines.Count) { $l = $leftLines[$i] }
            $rr = ""
            if ($i -lt $rightLines.Count) { $rr = $rightLines[$i] }
            [void]$body.Add((Fit $l $leftW) + $divider + (Fit $rr $rightW))
        }
    } elseif ($focusRef) {
        # The pane fills to the help line, so the room is the rows between the
        # title and that line. The page key uses the same number.
        $paneH = [Math]::Max(1, $lay.Body - 5 - $headExtra)
        $rstart = Win-Start-Mid $selR $paneH $rRows.Count
        $rtitle = (CB $script:Accent "  ENGINE FLAGS")
        $rlabel = Win-Label $rstart $paneH $rRows.Count
        if ($rlabel) { $rtitle += (Mute ("   " + $rlabel.Trim())) }
        else { $rtitle += (Mute ("   " + $rRows.Count + " rows")) }
        [void]$body.Add($rtitle)
        $drawn = 0
        for ($r = $rstart; $r -lt $rRows.Count -and $drawn -lt $paneH; $r++) {
            $row = $rRows[$r]
            if ($row.T -eq "g") { [void]$body.Add((Fit (Section $row.Text) $lay.Inner)); $drawn++; continue }
            [void]$body.Add((Get-EditorFlagLine $m $row.Row $lay.Inner ($row.P -eq $script:FlagSel) $true))
            $drawn++
        }
    } else {
        $disp = @(Get-EditorDisplayRows $fRows)
        $selFd = 0
        for ($i = 0; $i -lt $disp.Count; $i++) {
            if ($disp[$i].T -eq "f" -and $disp[$i].I -eq $script:Field) { $selFd = $i; break }
        }
        $viewRows = [Math]::Max(3, $lay.Body - 4 - $headExtra)
        $start = Win-Start-Mid $selFd $viewRows $disp.Count
        $win = Win-Label $start $viewRows $disp.Count
        if ($win) { $body[1] = (Pad ($sub + (Mute ("   " + $win)))) }
        $labelW = $script:LabelW + 2
        for ($r = $start; $r -lt $disp.Count -and $body.Count -lt ($lay.Body - 1); $r++) {
            $row = $disp[$r]
            if ($row.T -eq "b") { [void]$body.Add(""); continue }
            if ($row.T -eq "g") { [void]$body.Add((Section $row.Text)); continue }
            [void]$body.Add((Get-EditorFieldLine $m $row $lay.Inner $labelW ($row.I -eq $script:Field) $true))
        }
    }

    $help = $script:FieldHelp[$script:Fields[$script:Field].k]
    if (-not $help) { $help = "" }
    $fav = Get-FieldAvailability $m $script:Fields[$script:Field].k
    if (-not $fav.Ok) { $help = $fav.Why }
    if ($script:FlagEdit) {
        $help = "> " + "$($script:FlagEdit.Prompt)" + ": " + "$($script:FlagEdit.Value)" + "_"
    } elseif ($focusRef -and $script:FlagSel -ge 0 -and $script:FlagSel -lt $pick.Count) {
        $help = Get-FlagHelpLine $pick[$script:FlagSel]
        $rav = Get-FlagAvailability $m $pick[$script:FlagSel]
        if (-not $rav.Ok) { $help = $rav.Why }
    }
    while ($body.Count -lt ($lay.Body - 1)) { [void]$body.Add("") }
    if ($body.Count -gt ($lay.Body - 1)) { $body.RemoveRange(($lay.Body - 1), $body.Count - ($lay.Body - 1)) }
    [void]$body.Add((Pad (Mute (Trunc-End $help ([Math]::Max(12, $lay.Inner - 6))))))

    $redHint = @()
    $vev = Get-FieldAvailability $m "vision"
    if (-not $vev.Ok) { $redHint = @("v") }
    if ($focusRef) {
        $hint = (Get-ScreenHints "EditorRef" $lay.Inner $redHint)
    } elseif (-not $split) {
        $hint = (Get-EditorHintNarrow $lay.Inner)
    } else {
        $hint = (Get-ScreenHints "Editor" $lay.Inner $redHint)
    }
    if ($script:FlagEdit) { $hint = (Hints @(@("enter", "ok"), @("esc", "cancel")) $lay.Inner) }
    return @{ Body = @($body); Hint = $hint; Title = "Edit " + $m.title }
}

function Edit-CurrentField {
    if (-not $script:Cat) { Reload-Catalog }
    $all = @($script:Cat.models)
    if ($script:EditIndex -lt 0 -or $script:EditIndex -ge $all.Count) { return }
    $m = $all[$script:EditIndex]
    $f = $script:Fields[$script:Field]
    $key = $f.k
    $av = Get-FieldAvailability $m $key
    if (-not $av.Ok) { Toast $av.Why; return }
    if ($key -eq "draft" -or $key -eq "batch_mtp" -or $key -eq "kv_whole" -or $key -eq "kv_rotate" -or $key -eq "preserve_thinking") { [void](Adjust-Field $m $key 1); Reload-Catalog; return }
    if ($key -eq "vision") {
        $r = Set-ModelVision $m (-not $m.vision)
        if (-not $r.Ok) { Toast $r.Why; return }
        Save-Catalog $script:Cat; Reload-Catalog; return
    }
    if ($key -eq "kv") {
        # The registry owns the lane list, so both panes offer the same values
        # for this arch: Inkling 2 has q4_0 alone.
        $kvRow = Get-FlagRowByName "--kv"
        $list = @(Get-FlagValues $m $kvRow)
        if ($list.Count -eq 0) { $list = @(Get-KvFormats $m) }
        $cur = "$($m.kv)"
        if (-not $cur) { $cur = $list[0] }
        $next = $list[0]
        for ($i = 0; $i -lt $list.Count; $i++) {
            if ($list[$i] -eq $cur) { $next = $list[($i + 1) % $list.Count]; break }
        }
        if ($kvRow) { Set-FlagRowValue $m $kvRow $next } else { $m.kv = $next }
        Save-Catalog $script:Cat
        Reload-Catalog
        $why = ": the standard, smallest KV"
        if ($next -eq "q8_0") { $why = ": about twice the q4_0 VRAM, slightly different answers" }
        if ($next -eq "fp16") { $why = ": full precision KV, the most VRAM" }
        Toast ("KV " + $next + $why)
        return
    }
    if ($key -eq "gguf") {
        $picked = Select-FileDialog "$($m.gguf)" "GGUF model (*.gguf)|*.gguf|All files (*.*)|*.*" "Choose the model file"
        if ($picked) {
            $m.gguf = $picked
            $arch = Read-GgufArch $picked
            if ($arch) {
                $m.arch = $arch
                $fam = Get-FamilyForArch $arch
                if ($fam) { $m.family = $fam }
                if (-not $m.preset) {
                    $dp = Get-DefaultPreset "$($m.family)"
                    if ($dp) { Apply-Preset $m $dp }
                }
            }
            $mm = Find-Mmproj $picked
            if ($mm) { $m.mmproj = $mm }
            Save-Catalog $script:Cat
            Reload-Catalog
            Toast ("model file: " + (Split-Path -Leaf $picked))
            return
        }
        Open-Picker $m "editor" 0
        return
    }
    if ($key -eq "mmproj") {
        $picked = Select-FileDialog "$($m.gguf)" "mmproj (*.gguf)|*mmproj*.gguf|GGUF (*.gguf)|*.gguf" "Choose the picture encoder file"
        if ($picked) {
            $m.mmproj = $picked
            Save-Catalog $script:Cat
            Reload-Catalog
            Toast ("mmproj: " + (Split-Path -Leaf $picked))
            return
        }
    }
    # The MTP values that live in args get the same flag box the reference pane
    # uses, so the edit reaches the args map and its legacy twin.
    if ($key -eq "lookup" -or $key -eq "draft_vocab" -or $key -eq "draft_model") {
        $mtpRow = Get-FlagRowForField $key
        if ($mtpRow) {
            $cur = Get-FlagValue $m $mtpRow
            if ($cur -eq "-") { $cur = "" }
            $script:FlagEdit = @{ Row = $mtpRow; Prompt = $f.label; Value = $cur; Fresh = ($cur.Length -gt 0) }
            return
        }
    }
    $val = Get-FieldValue $m $key
    if ($val -eq "-") { $val = "" }
    $script:Edit = @{ Prompt = $f.label; Value = $val; Kind = "field"; Key = $key; Model = $m }
}

function Get-EditorModel {
    if (-not $script:Cat) { Reload-Catalog }
    $all = @($script:Cat.models)
    if ($script:EditIndex -lt 0 -or $script:EditIndex -ge $all.Count) { return $null }
    return $all[$script:EditIndex]
}

# Enter on a reference row. A switch toggles, a closed set steps, a row with a
# model field opens the same box the fields pane uses, the rest opens the flag
# box below. A row the lab or the engine owns is read only and says why.
function Invoke-FlagAction($m, $row) {
    if (-not $m -or -not $row) { return }
    if ($row.Env) { Toast ("a run variable, not a flag: set it before the server starts"); return }
    if ($row.Test) { Toast ("test only: never written to a run config"); return }
    if ($row.Src -eq "settings") { Toast ("the core pin lives in Settings"); return }
    if ($row.Src -eq "run") { Toast ("the lab passes the expert profile on every run"); return }
    $av = Get-FlagAvailability $m $row
    if (-not $av.Ok) { Toast $av.Why; return }
    $list = @(Get-FlagValues $m $row)
    if ("$($row.Kind)" -eq "switch") {
        $next = "on"
        if ((Get-FlagValue $m $row) -eq "on") { $next = "off" }
        Set-FlagRowValue $m $row $next
        Save-Catalog $script:Cat
        Reload-Catalog
        Toast ($row.Name + " " + $next)
        return
    }
    if ($list.Count -gt 0) {
        $cur = Get-FlagValue $m $row
        $at = [Array]::IndexOf($list, $cur)
        if ($at -lt 0) { $at = 0 }
        $next = $list[($at + 1) % $list.Count]
        Set-FlagRowValue $m $row $next
        Save-Catalog $script:Cat
        Reload-Catalog
        Toast ($row.Name + " " + $next)
        return
    }
    if ($row.Field) {
        $val = Get-FlagValue $m $row
        if ($val -eq "-") { $val = "" }
        $script:Edit = @{ Prompt = "$($row.Name)"; Value = $val; Kind = "field"; Key = "$($row.Field)"; Model = $m }
        return
    }
    $cur = Get-FlagValue $m $row
    if ($cur -eq "-") { $cur = "" }
    $script:FlagEdit = @{ Row = $row; Prompt = "$($row.Name)"; Value = $cur; Fresh = ($cur.Length -gt 0) }
}

function Handle-FlagEditKey($k) {
    $in = $script:FlagEdit
    if (-not $in) { return }
    $kn = $k.Key.ToString()
    if ($kn -eq "Escape") { $script:FlagEdit = $null; return }
    if ($kn -eq "Enter") {
        $script:FlagEdit = $null
        $m = Get-EditorModel
        if ($m) {
            Set-FlagRowValue $m $in.Row "$($in.Value)"
            Save-Catalog $script:Cat
            Reload-Catalog
            $nv = Get-FlagValue $m $in.Row
            if ($nv -eq "-") { Toast ($in.Row.Name + " uses the engine default") }
            else { Toast ($in.Row.Name + " " + $nv) }
        }
        return
    }
    if ($kn -eq "Backspace") {
        $in.Fresh = $false
        if ("$($in.Value)".Length -gt 0) { $in.Value = "$($in.Value)".Substring(0, "$($in.Value)".Length - 1) }
        return
    }
    $c = $k.KeyChar
    if ($c -and [int][char]$c -ge 32) {
        if ($in.Fresh) { $in.Value = "$c"; $in.Fresh = $false } else { $in.Value = "$($in.Value)$c" }
    }
}

# A .GetNewClosure() confirm action runs in its own module, so a $script: write
# inside it would miss the session. The named writer keeps the state change here.
function Complete-ModelRemove([int]$idx, [string]$title) {
    Remove-ModelByIndex $idx
    $script:Mode = "tab"
    $script:Tab = "Models"
    Toast ("removed launcher " + $title + "; the model file stays on disk")
}

# Below the split the fields pane is the whole width, so the sideways pane key
# does nothing. The hint keeps every other key and drops that one.
function Get-EditorHintNarrow([int]$width) {
    $sec = Get-ScreenSection "Editor"
    $pairs = New-Object System.Collections.ArrayList
    if ($sec) {
        if ($sec.List) {
            [void]$pairs.Add(@("w/s", $sec.Nav))
            [void]$pairs.Add(@("pgup/pgdn", "page"))
            [void]$pairs.Add(@("home/end", "ends"))
        }
        if ("$($sec.EnterHint)") { [void]$pairs.Add(@("enter", $sec.EnterHint)) }
        foreach ($class in @("primary", "secondary", "destructive")) {
            foreach ($row in @($sec.Keys)) {
                if ("$($row.Class)" -eq $class -and "$($row.HintKey)") { [void]$pairs.Add(@("$($row.HintKey)", "$($row.Hint)")) }
            }
        }
        if ($sec.CanRemove) { [void]$pairs.Add(@("del", "remove (asks)")) }
        if ("$($sec.EscHint)") { [void]$pairs.Add(@("esc", $sec.EscHint)) }
    }
    [void]$pairs.Add(@("?", "keys"))
    return (Hints @($pairs) $width)
}

function Handle-EditorKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    if ($script:FlagEdit) { Handle-FlagEditKey $k; return }
    $m = Get-EditorModel
    if (-not $m) { $script:Mode = "tab"; $script:Tab = "Models"; return }
    if (-not $script:EdFocus) { $script:EdFocus = "fields" }
    $layout = Get-Layout
    $split = ($layout.Inner -ge 110)

    if ($kn -eq "Escape" -or $kn -eq "Backspace") {
        Save-Catalog $script:Cat
        Reload-Catalog
        $script:Mode = "tab"
        $script:Tab = "Models"
        return
    }
    if ($kc -eq "F") {
        if ($script:EdFocus -eq "ref") { $script:EdFocus = "fields" } else { $script:EdFocus = "ref" }
        return
    }

    $page = [Math]::Max(1, $layout.Body - 5)
    if ($script:EdFocus -ne "ref") {
        # The fields pane keeps every key it had.
        if ($kn -eq "UpArrow" -or $kc -eq "W") { Step-EditorField $m -1; return }
        if ($kn -eq "DownArrow" -or $kc -eq "S") { Step-EditorField $m 1; return }
        if ($kn -eq "PageUp") { Step-EditorField $m (-$page); return }
        if ($kn -eq "PageDown") { Step-EditorField $m $page; return }
        if ($kn -eq "Home") { Sync-EditorFieldIndex $m; $idx = @(Get-EditorFieldIndexes $m); if ($idx.Count -gt 0) { $script:Field = $idx[0] }; return }
        if ($kn -eq "End") { Sync-EditorFieldIndex $m; $idx = @(Get-EditorFieldIndexes $m); if ($idx.Count -gt 0) { $script:Field = $idx[$idx.Count - 1] }; return }
        if ($kc -eq "-" -or $kc -eq "_" -or $kc -eq "H") { [void](Adjust-Field $m $script:Fields[$script:Field].k -1); return }
        if ($kc -eq "+" -or $kc -eq "=" -or $kc -eq "L") { [void](Adjust-Field $m $script:Fields[$script:Field].k 1); return }
        if ($kn -eq "Enter" -or $kn -eq "Spacebar") { Edit-CurrentField; return }
        if (($kn -eq "RightArrow" -or $kc -eq "D") -and $split) { $script:EdFocus = "ref"; return }
    } else {
        # The reference pane: its own selection, its own scroll window.
        $pick = @(Get-FlagPickRows $m)
        if ($null -eq $script:FlagSel -or $script:FlagSel -lt 0) { $script:FlagSel = 0 }
        if ($pick.Count -gt 0 -and $script:FlagSel -ge $pick.Count) { $script:FlagSel = $pick.Count - 1 }
        if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:FlagSel -gt 0) { $script:FlagSel-- }; return }
        if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:FlagSel -lt $pick.Count - 1) { $script:FlagSel++ }; return }
        if ($kn -eq "PageUp") { $script:FlagSel = [Math]::Max(0, $script:FlagSel - $page); return }
        if ($kn -eq "PageDown") { $script:FlagSel = [Math]::Min([Math]::Max(0, $pick.Count - 1), $script:FlagSel + $page); return }
        if ($kn -eq "Home") { $script:FlagSel = 0; return }
        if ($kn -eq "End") { $script:FlagSel = [Math]::Max(0, $pick.Count - 1); return }
        if ($pick.Count -gt 0) {
            $row = $pick[$script:FlagSel]
            if ($kc -eq "-" -or $kc -eq "_" -or $kc -eq "H") {
                if (Step-FlagRow $m $row -1) { Save-Catalog $script:Cat; Reload-Catalog } else { Toast "this row has no step" }
                return
            }
            if ($kc -eq "+" -or $kc -eq "=" -or $kc -eq "L") {
                if (Step-FlagRow $m $row 1) { Save-Catalog $script:Cat; Reload-Catalog } else { Toast "this row has no step" }
                return
            }
            if ($kn -eq "Enter" -or $kn -eq "Spacebar") { Invoke-FlagAction $m $row; return }
            if ($kc -eq "X") {
                if ($row.Env -or $row.Test -or $row.Src) { Toast "this row is read only"; return }
                if ("$($row.Kind)" -eq "switch") {
                    Set-FlagRowValue $m $row "off"
                    Save-Catalog $script:Cat
                    Reload-Catalog
                    Toast ($row.Name + " off")
                } elseif ($row.Field) {
                    Set-FlagRowValue $m $row ""
                    Save-Catalog $script:Cat
                    Reload-Catalog
                    Toast ($row.Name + " uses the engine default")
                } else {
                    Set-ModelArgValue $m "$($row.Name)" ""
                    Save-Catalog $script:Cat
                    Reload-Catalog
                    Toast ($row.Name + " uses the engine default")
                }
                return
            }
        }
        if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return }
        if ($kn -eq "LeftArrow" -or $kc -eq "A") { $script:EdFocus = "fields"; return }
    }

    if ($kc -eq "P") { Open-Picker $m "editor" 0; return }
    if ($kc -eq "T") { Open-PresetPicker; return }
    if ($kc -eq "V") {
        $vav = Get-FieldAvailability $m "vision"
        if (-not $vav.Ok) { Toast $vav.Why; return }
        $r = Set-ModelVision $m (-not $m.vision)
        if (-not $r.Ok) { Toast $r.Why; return }
        Save-Catalog $script:Cat; Reload-Catalog; return
    }
    # R is the run key here, so the arch template reset sits on G.
    if ($kc -eq "G") {
        if (-not (Get-Command Reset-ModelToArchTemplate -ErrorAction SilentlyContinue)) {
            Toast "resetting to the arch template is not available in this lab build"
            return
        }
        $title = "$($m.title)"
        $act = {
            $mm = Get-EditorModel
            if (-not $mm) { return }
            if ([string]::IsNullOrWhiteSpace("$($mm.arch)")) {
                Toast "no architecture is set for this launcher, so there is no template to reset to"
                return
            }
            if (Reset-ModelToArchTemplate $mm) {
                Reload-Catalog
                Toast "reset to the arch template"
            } else {
                Toast "the arch template could not be applied; the flags are unchanged"
            }
        }
        $script:Confirm = @{ Text = ("reset " + $title + " to its arch template? every flag goes back to the default. Y to reset, N to keep"); Yes = $act }
        return
    }
    if ($kc -eq "R") {
        $script:Mode = "tab"
        $script:Tab = "Launchers"
        Request-Launch $m
        return
    }
    if ($kc -eq "C") {
        $script:Edit = @{ Prompt = "copy name"; Value = ($m.name + "-copy"); Kind = "copy"; Key = ""; Model = $m }
        return
    }
    if ($kn -eq "Delete") {
        $idx = $script:EditIndex
        $title = $m.title
        if (Get-Command Test-ModelRunning -ErrorAction SilentlyContinue) {
            if (Test-ModelRunning $m) { Toast ("stop " + $title + " first: it is running"); return }
        }
        $act = {
            Complete-ModelRemove $idx $title
        }.GetNewClosure()
        $what = "remove " + $title + "?"
        if (Get-Command Get-RemoveText -ErrorAction SilentlyContinue) { $what = Get-RemoveText $m }
        $script:Confirm = @{ Text = $what; Yes = $act }
        return
    }
}

# The values a preset writes, in the order a reader checks them. A field the
# preset leaves empty falls back to the launcher's own value, and KV comes from
# the launcher because presets never change it.
function Get-PresetDetailRows($m, $p) {
    $f = $p.fields
    $kv = ""
    if ($f -and $null -ne $f.kv) { $kv = "$($f.kv)" }
    if (-not $kv -and $m) { $kv = "$($m.kv)" }
    if (-not $kv) { $kv = "q4_0" }
    $val = {
        param($name)
        if ($f -and $null -ne $f.$name -and "$($f.$name)" -ne "") { return "$($f.$name)" }
        if ($m -and $null -ne $m.$name -and "$($m.$name)" -ne "") { return "$($m.$name)" }
        return "-"
    }
    $rot = "off"
    if ($f -and $null -ne $f.kv_rotate) { if (Test-RowOn $f.kv_rotate) { $rot = "on" } }
    elseif ($m -and $null -ne $m.kv_rotate) { if (Test-RowOn $m.kv_rotate) { $rot = "on" } }
    return @(
        @("context", (& $val "ctx")),
        @("KV cache", $kv),
        @("KV rotate", $rot),
        @("temperature", (& $val "temp")),
        @("top_p", (& $val "top_p")),
        @("top_k", (& $val "top_k")),
        @("min_p", (& $val "min_p")),
        @("presence", (& $val "presence")),
        @("prompt batch", (& $val "batch")),
        @("window", (& $val "window")),
        @("expert swaps", (& $val "swaps")),
        @("tail skip", (& $val "tail_skip")),
        @("threads", (& $val "threads")),
        @("RAM experts", (& $val "ram_experts")),
        @("VRAM reserve", (& $val "vram_reserve")),
        @("extra", (& $val "extra"))
    )
}

# One layout for the screen and its page key: a list that fits on the page
# leaves room for the value block; a list that fills the page keeps the whole
# window and scrolls page by page.
function Get-PresetLayout($lay, [int]$count) {
    $body = $lay.Body
    $room = [Math]::Max(1, $body - 7)
    $detail = 0
    if ($count -le $room) {
        $detail = [Math]::Min(15, [Math]::Max(0, $body - 4 - $count - 3))
        if ($detail -gt 0) { $room = [Math]::Max(1, $body - 4 - $detail - 3) }
    }
    return @{ Room = $room; Detail = $detail }
}

function Screen-Preset($lay) {
    if (-not $script:Cat) { Reload-Catalog }
    $all = @($script:Cat.models)
    if ($script:EditIndex -lt 0 -or $script:EditIndex -ge $all.Count) {
        return @{ Body = @((Pad (C $script:Text "No model is selected.")), (Pad (Mute "Esc goes back to Models."))); Hint = ""; Title = "Presets" }
    }
    $m = $all[$script:EditIndex]
    $list = @(Get-PresetList "$($m.family)")
    if ($script:PresetSel -ge $list.Count) { $script:PresetSel = [Math]::Max(0, $list.Count - 1) }
    if ($script:PresetSel -lt 0) { $script:PresetSel = 0 }

    $leaf = "no file picked"
    if ($m.gguf) { $leaf = Split-Path -Leaf "$($m.gguf)" }
    $body = New-Object System.Collections.ArrayList
    if ($list.Count -eq 0) {
        [void]$body.Add((Pad (C $script:Text ("No preset is defined for " + $m.family + "."))))
        [void]$body.Add((Pad (Mute "Esc goes back to the editor; set the fields by hand.")))
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        $hint = (Get-ScreenHints "Preset" $lay.Inner)
        return @{ Body = @($body); Hint = $hint; Title = "Presets" }
    }

    $layout = Get-PresetLayout $lay $list.Count
    $room = [int]$layout.Room
    $detail = [int]$layout.Detail
    $first = Win-Start $script:PresetSel $room $list.Count
    $win = Win-Label $first $room $list.Count
    $right = "$($m.family)"
    if ($win) { $right += "   " + $win.Trim() }
    $leafRoom = [Math]::Max(8, $lay.Inner - 11 - $right.Length - 3)
    $right += "   " + (Trunc-End $leaf $leafRoom)
    [void]$body.Add((Section "TUNING" $right))
    [void]$body.Add((Pad (Mute "Tuning only: context, sampling, batch, cache. File, name and port stay.")))
    [void]$body.Add("")
    [void]$body.Add("    " + (Mute (PadT "NAME" 20)) + "  " + (Mute (PadT "CONTEXT" 10)) + "  " + (Mute "NOTE"))
    $i = $first
    while ($i -lt $list.Count -and ($i - $first) -lt $room) {
        $p = $list[$i]
        $ctx = "$($p.fields.ctx)"
        $note = "$($p.note)"
        $noteMax = [Math]::Max(6, $lay.Inner - 38)
        if ($note.Length -gt $noteMax) { $note = Trunc-End $note $noteMax }
        $mark = "  "
        if ("$($m.preset)" -eq "$($p.name)") { $mark = "* " }
        if ($i -eq $script:PresetSel) {
            $plain = "  > " + (PadT "$($p.name)" 20) + "  " + (PadT $ctx 10) + "  " + $note
            [void]$body.Add((Row-Sel $plain $lay.Inner))
        } else {
            [void]$body.Add("  " + (C $script:Accent $mark) + (C $script:Text (PadT "$($p.name)" 20)) + "  " + (C $script:Muted (PadT $ctx 10)) + "  " + (C $script:Muted $note))
        }
        $i++
    }
    [void]$body.Add("")
    if ($detail -gt 0 -and $script:PresetSel -ge 0 -and $script:PresetSel -lt $list.Count) {
        $sel = $list[$script:PresetSel]
        [void]$body.Add((Section "VALUES" (Trunc-End "$($sel.name)" ([Math]::Max(8, $lay.Inner - 24)))))
        $rows = @(Get-PresetDetailRows $m $sel)
        $valRoom = [Math]::Max(4, (Field-Room $lay.Inner))
        for ($d = 0; $d -lt $detail -and $d -lt $rows.Count; $d++) {
            $r = $rows[$d]
            [void]$body.Add((Field $r[0] (C $script:Text (Trunc-End "$($r[1])" $valRoom))))
        }
    }
    [void]$body.Add((Pad (Mute "* is the preset this launcher carries now.")))
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    $hint = (Get-ScreenHints "Preset" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "Presets" }
}

function Apply-PresetAndSave($m, $p) {
    if (-not $m -or -not $p) { return }
    Apply-Preset $m $p
    Save-Catalog $script:Cat
    Reload-Catalog
    $script:Mode = $script:PresetBack
    Toast ("preset " + $p.name + " applied to " + $m.title)
}

function Handle-PresetKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    if (-not $script:Cat) { Reload-Catalog }
    $all = @($script:Cat.models)
    if ($script:EditIndex -lt 0 -or $script:EditIndex -ge $all.Count) { $script:Mode = "editor"; return }
    $m = $all[$script:EditIndex]
    $list = @(Get-PresetList "$($m.family)")
    if ($kn -eq "Escape" -or $kn -eq "Backspace") { $script:Mode = $script:PresetBack; return }
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:PresetSel -gt 0) { $script:PresetSel-- }; return }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:PresetSel -lt $list.Count - 1) { $script:PresetSel++ }; return }
    $page = [int]((Get-PresetLayout $script:Lay $list.Count).Room)
    if ($kn -eq "PageUp") { $script:PresetSel = [Math]::Max(0, $script:PresetSel - $page); return }
    if ($kn -eq "PageDown") { $script:PresetSel = [Math]::Min([Math]::Max(0, $list.Count - 1), $script:PresetSel + $page); return }
    if ($kn -eq "Home") { $script:PresetSel = 0; return }
    if ($kn -eq "End") { $script:PresetSel = [Math]::Max(0, $list.Count - 1); return }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return }
    if (($kn -eq "Enter" -or $kn -eq "Spacebar") -and $list.Count -gt 0) {
        $p = $list[$script:PresetSel]
        # A preset replaces the whole tuning, so ask first. N keeps it; only Y
        # applies.
        $pm = $m
        $pp = $p
        $act = { Apply-PresetAndSave $pm $pp }.GetNewClosure()
        $script:Confirm = @{ Text = ("apply preset " + $p.name + " to " + $m.title + "? this replaces the launcher's current tuning. Y to apply, N to keep"); Yes = $act }
        return
    }
}

function Open-PresetPicker {
    $script:PresetBack = $script:Mode
    $script:PresetSel = 0
    if (-not $script:Cat) { Reload-Catalog }
    $all = @($script:Cat.models)
    if ($script:EditIndex -ge 0 -and $script:EditIndex -lt $all.Count) {
        $m = $all[$script:EditIndex]
        $list = @(Get-PresetList "$($m.family)")
        for ($i = 0; $i -lt $list.Count; $i++) {
            if ("$($list[$i].name)" -eq "$($m.preset)") { $script:PresetSel = $i; break }
        }
    }
    $script:Mode = "preset"
}

function Open-Editor([int]$idx) {
    $script:EditIndex = $idx
    $script:Field = 0
    $script:FlagSel = 0
    $script:FlagEdit = $null
    $script:EdFocus = "fields"
    $script:Mode = "editor"
    $script:Tab = "Models"
}
